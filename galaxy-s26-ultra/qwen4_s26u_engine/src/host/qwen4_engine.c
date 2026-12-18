#define _GNU_SOURCE
#include "qwen4_engine.h"
#include "qwen4_math.h"
#ifdef QW4_WITH_METAL
#include "metal_backend.h"
#endif
#include <errno.h>
#include <fcntl.h>
#include <math.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>
#if defined(__ARM_NEON) || defined(__aarch64__)
#include <arm_neon.h>
#endif

enum {
    LR_ATTN_HC_NORM = 0, LR_ATTN_HC_DOWN, LR_ATTN_HC_UP, LR_ATTN_HC_INJ,
    LR_MLP_HC_NORM, LR_MLP_HC_DOWN, LR_MLP_HC_UP, LR_MLP_HC_INJ,
    LR_LIN_QKV, LR_LIN_Z, LR_LIN_A, LR_LIN_B, LR_LIN_CONV, LR_LIN_ALOG, LR_LIN_DT, LR_LIN_NORM, LR_LIN_OUT,
    LR_ATTN_Q, LR_ATTN_K, LR_ATTN_V, LR_ATTN_O, LR_ATTN_QN, LR_ATTN_KN, LR_ATTN_IQK, LR_ATTN_IQN, LR_ATTN_IKN,
    LR_MLP_GATE, LR_MLP_SGATE, LR_MLP_SUP, LR_MLP_SDN, LR_MLP_SHG
};

#ifdef __APPLE__
#include <mach/mach.h>
#endif

#ifdef QW4_WITH_HEXAGON_V81
#include "qwen4_npu.h"
#include "remote.h"
#include "rpcmem.h"
#include "AEEStdErr.h"
#endif

typedef struct {
    uint32_t n_comp_groups;
    uint32_t tail_len;
    float   *tail_k;
    float   *tail_cos;
    float   *tail_sin;
} Qw4QsaSnap;
static uint64_t qw4_now_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

double qw4_get_rss_mb(void) {
#ifdef __APPLE__
    struct mach_task_basic_info info;
    mach_msg_type_number_t count = MACH_TASK_BASIC_INFO_COUNT;
    if (task_info(mach_task_self(), MACH_TASK_BASIC_INFO, (task_info_t)&info, &count) == KERN_SUCCESS) {
        return (double)info.resident_size / (1024.0 * 1024.0);
    }
#elif defined(__linux__)
    FILE *f = fopen("/proc/self/statm", "r");
    if (f) {
        unsigned long size = 0, rss = 0;
        if (fscanf(f, "%lu %lu", &size, &rss) == 2) {
            fclose(f);
            long pg = sysconf(_SC_PAGESIZE);
            return (double)rss * (double)(pg > 0 ? pg : 4096L) / (1024.0 * 1024.0);
        }
        fclose(f);
    }
#endif
    return 0.0;
}

static void *qw4_alloc_shared(size_t bytes, Qw4BackendMode backend, int *fd_out) {
    *fd_out = -1;
    if (bytes == 0) return NULL;
#ifdef QW4_WITH_HEXAGON_V81
    if (backend == QW4_BACKEND_HEXAGON_V81) {
        void *p = rpcmem_alloc2(RPCMEM_HEAP_ID_SYSTEM, RPCMEM_DEFAULT_FLAGS, bytes);
        if (p) {
            int fd = rpcmem_to_fd(p);
            if (fd >= 0 && fastrpc_mmap(CDSP_DOMAIN_ID, fd, p, 0, bytes, FASTRPC_MAP_FD) == 0) {
                *fd_out = fd;
                return p;
            }
            rpcmem_free(p);
        }
    }
#else
    (void)backend;
#endif
    void *p = NULL;
    size_t abytes = (bytes + 16383ULL) & ~16383ULL;
    if (posix_memalign(&p, 16384, abytes) != 0) return NULL;
    return p;
}

static void qw4_free_shared(void *p, size_t bytes, int fd) {
    if (!p) return;
#ifdef QW4_WITH_HEXAGON_V81
    if (fd >= 0) {
        fastrpc_munmap(CDSP_DOMAIN_ID, fd, p, bytes);
        rpcmem_free(p);
        return;
    }
#else
    (void)bytes;
    (void)fd;
#endif
    free(p);
}

static const Qw4TensorRef *find_tensor(const Qw4Engine *e, const char *name) {
    for (uint32_t i = 0; i < e->n_tensors; i++) {
        if (strcmp(e->tensors[i].meta.name, name) == 0) {
            return &e->tensors[i];
        }
    }
    return NULL;
}

static const Qw4TensorRef *find_layer_tensor(const Qw4Engine *e, int is_mtp, int layer, const char *suffix) {
    char buf[128];
    if (is_mtp) {
        snprintf(buf, sizeof(buf), "mtp.layers.%d.%s", layer, suffix);
    } else {
        snprintf(buf, sizeof(buf), "layers.%d.%s", layer, suffix);
    }
    return find_tensor(e, buf);
}

static inline const Qw4TensorRef *get_lref(const Qw4Engine *e, int is_mtp, int layer, int slot) {
    uint32_t gl = is_mtp ? e->hdr.num_hidden_layers : (uint32_t)layer;
    return e->ref_layer_ptrs[gl][slot];
}

static void resolve_all_refs(Qw4Engine *e) {
    e->ref_embed       = find_tensor(e, "embed_tokens");
    e->ref_lm_head     = find_tensor(e, "lm_head");
    e->ref_hc_norm     = find_tensor(e, "hyper_connection_mixer.hc_norm.weight");
    e->ref_hc_down     = find_tensor(e, "hyper_connection_mixer.input_mix_weight_down.weight");
    e->ref_hc_up       = find_tensor(e, "hyper_connection_mixer.input_mix_weight_up.weight");
    e->ref_mtp_pre_emb = find_tensor(e, "mtp.pre_fc_norm_embedding.weight");
    e->ref_mtp_pre_hid = find_tensor(e, "mtp.pre_fc_norm_hidden.weight");
    e->ref_mtp_fc_emb  = find_tensor(e, "mtp.fc_embedding.weight");
    e->ref_mtp_fc_hid  = find_tensor(e, "mtp.fc_hidden.weight");
    e->ref_mtp_hc_norm = find_tensor(e, "mtp.hyper_connection_mixer.hc_norm.weight");
    e->ref_mtp_hc_down = find_tensor(e, "mtp.hyper_connection_mixer.input_mix_weight_down.weight");
    e->ref_mtp_hc_up   = find_tensor(e, "mtp.hyper_connection_mixer.input_mix_weight_up.weight");
    static const struct { int slot; const char *suf; } tbl[] = {
        {LR_ATTN_HC_NORM, "attn_hyper_connection.hc_norm.weight"},
        {LR_ATTN_HC_DOWN, "attn_hyper_connection.input_mix_weight_down.weight"},
        {LR_ATTN_HC_UP,   "attn_hyper_connection.input_mix_weight_up.weight"},
        {LR_ATTN_HC_INJ,  "attn_hyper_connection.block_inject_weight.weight"},
        {LR_MLP_HC_NORM,  "mlp_hyper_connection.hc_norm.weight"},
        {LR_MLP_HC_DOWN,  "mlp_hyper_connection.input_mix_weight_down.weight"},
        {LR_MLP_HC_UP,    "mlp_hyper_connection.input_mix_weight_up.weight"},
        {LR_MLP_HC_INJ,   "mlp_hyper_connection.block_inject_weight.weight"},
        {LR_LIN_QKV,      "linear_attn.in_proj_qkv.weight"},
        {LR_LIN_Z,        "linear_attn.in_proj_z.weight"},
        {LR_LIN_A,        "linear_attn.in_proj_a.weight"},
        {LR_LIN_B,        "linear_attn.in_proj_b.weight"},
        {LR_LIN_CONV,     "linear_attn.conv1d.weight"},
        {LR_LIN_ALOG,     "linear_attn.A_log"},
        {LR_LIN_DT,       "linear_attn.dt_bias"},
        {LR_LIN_NORM,     "linear_attn.norm.weight"},
        {LR_LIN_OUT,      "linear_attn.out_proj.weight"},
        {LR_ATTN_Q,       "self_attn.q_proj.weight"},
        {LR_ATTN_K,       "self_attn.k_proj.weight"},
        {LR_ATTN_V,       "self_attn.v_proj.weight"},
        {LR_ATTN_O,       "self_attn.o_proj.weight"},
        {LR_ATTN_QN,      "self_attn.q_norm.weight"},
        {LR_ATTN_KN,      "self_attn.k_norm.weight"},
        {LR_ATTN_IQK,     "self_attn.indexer.index_qk_proj.weight"},
        {LR_ATTN_IQN,     "self_attn.indexer.q_layernorm.weight"},
        {LR_ATTN_IKN,     "self_attn.indexer.k_layernorm.weight"},
        {LR_MLP_GATE,     "mlp.gate.weight"},
        {LR_MLP_SGATE,    "mlp.shared_expert.gate_proj.weight"},
        {LR_MLP_SUP,      "mlp.shared_expert.up_proj.weight"},
        {LR_MLP_SDN,      "mlp.shared_expert.down_proj.weight"},
        {LR_MLP_SHG,      "mlp.shared_expert_gate.weight"},
    };
    uint32_t L = e->hdr.num_hidden_layers;
    for (uint32_t l = 0; l < L && l < QW4_MAX_LAYERS; l++) {
        for (size_t i = 0; i < sizeof(tbl) / sizeof(tbl[0]); i++) {
            e->ref_layer_ptrs[l][tbl[i].slot] = find_layer_tensor(e, 0, (int)l, tbl[i].suf);
        }
    }
    if (e->hdr.mtp_enabled && L <= QW4_MAX_LAYERS) {
        for (size_t i = 0; i < sizeof(tbl) / sizeof(tbl[0]); i++) {
            e->ref_layer_ptrs[L][tbl[i].slot] = find_layer_tensor(e, 1, 0, tbl[i].suf);
        }
    }
}

/* Expert LRU cache lookup / miss load off UFS */
static const uint8_t *get_expert_ptr(Qw4Engine *e, int is_mtp, int layer_idx, int exp_idx, int *was_hit) {
    uint32_t global_layer = is_mtp ? e->hdr.num_hidden_layers : (uint32_t)layer_idx;
    if (global_layer >= e->exp_cache.num_layers || (uint32_t)exp_idx >= e->exp_cache.num_experts) {
        *was_hit = 0;
        return NULL;
    }
    size_t lidx = (size_t)global_layer * (size_t)e->exp_cache.num_experts + (size_t)exp_idx;
    uint64_t disk_off = e->hdr.routed_offset + (uint64_t)lidx * e->hdr.expert_stride_bytes;

    int32_t slot_id = e->exp_cache.lookup[lidx];
    if (slot_id >= 0) {
        e->exp_cache.slots[slot_id].lru_tick = ++e->exp_cache.tick;
        e->exp_cache.hits++;
        *was_hit = 1;
        return e->exp_cache.pool + e->exp_cache.slots[slot_id].slot_offset;
    }

    /* Cache miss: evict LRU slot and stream from UFS via O_DIRECT */
    *was_hit = 0;
    e->exp_cache.misses++;

    uint32_t victim = 0;
    uint64_t oldest = UINT64_MAX;
    for (uint32_t s = 0; s < e->exp_cache.n_slots; s++) {
        if (!e->exp_cache.slots[s].valid) {
            victim = s;
            break;
        }
        if (e->exp_cache.slots[s].lru_tick < oldest) {
            oldest = e->exp_cache.slots[s].lru_tick;
            victim = s;
        }
    }

    if (e->exp_cache.slots[victim].valid) {
        size_t old_lidx = (size_t)e->exp_cache.slots[victim].layer * (size_t)e->exp_cache.num_experts +
                          (size_t)e->exp_cache.slots[victim].expert;
        e->exp_cache.lookup[old_lidx] = -1;
    }

    uint8_t *dst = e->exp_cache.pool + e->exp_cache.slots[victim].slot_offset;
    if (qw4_direct_pread(&e->model_direct, disk_off, (size_t)e->hdr.expert_stride_bytes, dst) != 0) {
        e->exp_cache.slots[victim].valid = 0;
        return NULL;
    }

    e->exp_cache.slots[victim].layer = (int32_t)global_layer;
    e->exp_cache.slots[victim].expert = (int32_t)exp_idx;
    e->exp_cache.slots[victim].lru_tick = ++e->exp_cache.tick;
    e->exp_cache.slots[victim].valid = 1;
    e->exp_cache.lookup[lidx] = (int32_t)victim;
    return dst;
}

static void init_layer_state(Qw4LayerState *st, const Qw4ModelHeader *h, Qw4LayerType ltype, uint32_t max_ctx) {
    memset(st, 0, sizeof(*st));
    if (ltype == QW4_LAYER_LINEAR_ATTN) {
        size_t conv_dim = (size_t)h->linear_num_key_heads * h->linear_key_head_dim * 2ULL +
                          (size_t)h->linear_num_value_heads * h->linear_value_head_dim;
        size_t klen = (h->linear_conv_kernel_dim > 1) ? (h->linear_conv_kernel_dim - 1U) : 0U;
        if (klen > 0) st->dn_conv_state = (float *)calloc(klen * conv_dim, sizeof(float));
        st->dn_state_elems = (size_t)h->linear_num_value_heads * h->linear_key_head_dim * h->linear_value_head_dim;
        st->dn_state = (float *)calloc(st->dn_state_elems, sizeof(float));
    } else {
        size_t kv_dim = (size_t)h->num_key_value_heads * h->head_dim;
        uint32_t kv_dt = (h->routed_quant_type == QW4_TYPE_FP16) ? QW4_TYPE_F32 : QW4_TYPE_Q4_G64;
        st->kv_row_bytes = qw4_row_bytes(kv_dt, kv_dim);
        st->k_cache_q4 = (uint8_t *)calloc((size_t)max_ctx, st->kv_row_bytes);
        st->v_cache_q4 = (uint8_t *)calloc((size_t)max_ctx, st->kv_row_bytes);
        uint32_t cr = h->indexer_compress_ratio ? h->indexer_compress_ratio : 4U;
        uint32_t max_groups = (max_ctx / cr) + 2U;
        st->idx_k_comp = (float *)calloc((size_t)max_groups * h->indexer_kv_heads * h->indexer_head_dim, sizeof(float));
        st->idx_tail_k = (float *)calloc((size_t)cr * h->indexer_kv_heads * h->indexer_head_dim, sizeof(float));
        uint32_t rdim = (uint32_t)((float)h->head_dim * h->partial_rotary_factor);
        st->idx_tail_cos = (float *)calloc((size_t)cr * rdim, sizeof(float));
        st->idx_tail_sin = (float *)calloc((size_t)cr * rdim, sizeof(float));
    }
}

static void reset_layer_state(Qw4LayerState *st, const Qw4ModelHeader *h, Qw4LayerType ltype, uint32_t max_ctx) {
    if (ltype == QW4_LAYER_LINEAR_ATTN) {
        size_t conv_dim = (size_t)h->linear_num_key_heads * h->linear_key_head_dim * 2ULL +
                          (size_t)h->linear_num_value_heads * h->linear_value_head_dim;
        size_t klen = (h->linear_conv_kernel_dim > 1) ? (h->linear_conv_kernel_dim - 1U) : 0U;
        if (st->dn_conv_state && klen > 0) memset(st->dn_conv_state, 0, klen * conv_dim * sizeof(float));
        if (st->dn_state) memset(st->dn_state, 0, st->dn_state_elems * sizeof(float));
        if (st->dn_state_f16) memset(st->dn_state_f16, 0, st->dn_state_elems * sizeof(uint16_t));
    } else {
        if (st->k_cache_q4) memset(st->k_cache_q4, 0, (size_t)max_ctx * st->kv_row_bytes);
        if (st->v_cache_q4) memset(st->v_cache_q4, 0, (size_t)max_ctx * st->kv_row_bytes);
        st->n_comp_groups = 0;
        st->tail_len = 0;
    }
}

static void free_layer_state(Qw4LayerState *st) {
    if (!st->dn_pooled) {
        free(st->dn_conv_state);
        free(st->dn_state);
    }
    free(st->k_cache_q4);
    free(st->v_cache_q4);
    free(st->idx_k_comp);
    free(st->idx_tail_k);
    free(st->idx_tail_cos);
    free(st->idx_tail_sin);
    memset(st, 0, sizeof(*st));
}

int qw4_engine_init(Qw4Engine *e, const char *model_path, const char *engram_path,
                    const char *tok_path, Qw4BackendMode backend, size_t expert_cache_mb,
                    uint32_t max_ctx, int enable_mtp) {
    memset(e, 0, sizeof(*e));
    e->backend = backend;
    e->resident_fd = -1;
    e->resident_mmap_fd = -1;
    e->exp_cache.pool_fd = -1;
    e->max_ctx = max_ctx ? max_ctx : 2048U;

    if (qw4_direct_open(&e->model_direct, model_path, 4 * 1024 * 1024) != 0) {
        fprintf(stderr, "Failed to open model binary: %s\n", model_path);
        return -1;
    }
    if (qw4_direct_pread(&e->model_direct, 0, sizeof(Qw4ModelHeader), &e->hdr) != 0 ||
        memcmp(e->hdr.magic, QW4_MAGIC, 8) != 0) {
        fprintf(stderr, "Invalid Qwen4 S26U header in %s\n", model_path);
        qw4_engine_free(e);
        return -1;
    }

    e->enable_mtp = (enable_mtp && e->hdr.mtp_enabled) ? 1 : 0;

    /* Load tensor table */
    e->n_tensors = e->hdr.n_tensors;
    e->tensors = (Qw4TensorRef *)calloc(e->n_tensors, sizeof(Qw4TensorRef));
    Qw4TensorEntry *tmp_entries = (Qw4TensorEntry *)calloc(e->n_tensors, sizeof(Qw4TensorEntry));
    if (!e->tensors || !tmp_entries ||
        qw4_direct_pread(&e->model_direct, e->hdr.tensor_table_offset,
                         (size_t)e->n_tensors * sizeof(Qw4TensorEntry), tmp_entries) != 0) {
        free(tmp_entries);
        qw4_engine_free(e);
        return -1;
    }

    /* Map resident dense/attn/shared/lm_head pool read-only from disk (zero dirty anonymous RAM) */
    if (e->hdr.resident_size > 0) {
        long pg = sysconf(_SC_PAGESIZE);
        uint64_t psz = (pg > 0) ? (uint64_t)pg : 4096ULL;
        uint64_t aligned_off = e->hdr.resident_offset & ~(psz - 1ULL);
        size_t delta = (size_t)(e->hdr.resident_offset - aligned_off);
        size_t map_len = (delta + (size_t)e->hdr.resident_size + (size_t)psz - 1ULL) & ~((size_t)psz - 1ULL);
        int mfd = open(model_path, O_RDONLY);
        if (mfd >= 0) {
            struct stat mst;
            if (fstat(mfd, &mst) == 0 && aligned_off + map_len > (uint64_t)mst.st_size) {
                map_len = delta + (size_t)e->hdr.resident_size;
            }
            void *mp = mmap(NULL, map_len, PROT_READ, MAP_SHARED, mfd, (off_t)aligned_off);
            if (mp != MAP_FAILED) {
                e->resident_mmap_fd = mfd;
                e->resident_mmap_base = (uint8_t *)mp;
                e->resident_mmap_len = map_len;
                e->resident_buf = e->resident_mmap_base + delta;
                madvise(mp, map_len, MADV_WILLNEED);
            } else {
                close(mfd);
            }
        }
    }
    if (!e->resident_buf) {
        e->resident_buf = (uint8_t *)qw4_alloc_shared((size_t)e->hdr.resident_size, QW4_BACKEND_CPU, &e->resident_fd);
        if (!e->resident_buf ||
            qw4_direct_pread(&e->model_direct, e->hdr.resident_offset,
                             (size_t)e->hdr.resident_size, e->resident_buf) != 0) {
            free(tmp_entries);
            qw4_engine_free(e);
            return -1;
        }
    }

    for (uint32_t i = 0; i < e->n_tensors; i++) {
        e->tensors[i].meta = tmp_entries[i];
        if (strcmp(tmp_entries[i].name, "embed_tokens") == 0 && (e->hdr.flags & 2U)) {
            e->tensors[i].ptr = NULL; /* streamed via O_DIRECT */
        } else {
            e->tensors[i].ptr = e->resident_buf + tmp_entries[i].offset;
        }
    }
    free(tmp_entries);
    resolve_all_refs(e);

    /* Open Engram table if configured */
    if (engram_path && engram_path[0] && e->hdr.ple_layer_idx >= 0) {
        if (qw4_engram_open(&e->engram, engram_path) != 0) {
            fprintf(stderr, "Failed to open Engram file: %s\n", engram_path);
            qw4_engine_free(e);
            return -1;
        }
        e->has_engram = 1;
    }

    /* Init tokenizer */
    if (tok_path && tok_path[0]) {
        if (qw4_tok_load(&e->tok, tok_path) != 0) {
            qw4_tok_init_fallback(&e->tok, e->hdr.vocab_size, e->hdr.bos_token_id, e->hdr.eos_token_id);
        }
    } else {
        qw4_tok_init_fallback(&e->tok, e->hdr.vocab_size, e->hdr.bos_token_id, e->hdr.eos_token_id);
    }

    /* Configure bounded LRU expert cache */
    uint32_t total_expert_layers = e->hdr.num_hidden_layers + (e->hdr.mtp_enabled ? 1U : 0U);
    uint64_t total_experts = (uint64_t)total_expert_layers * (uint64_t)e->hdr.num_experts;
    size_t cache_cap = expert_cache_mb * 1024ULL * 1024ULL;
    size_t stride = (size_t)e->hdr.expert_stride_bytes;
    uint32_t max_slots = (stride > 0) ? (uint32_t)(cache_cap / stride) : 0U;
    uint32_t min_slots = e->hdr.num_experts_per_tok ? e->hdr.num_experts_per_tok : 8U;
    if (max_slots < min_slots && total_experts > 0) {
        max_slots = (total_experts < min_slots) ? (uint32_t)total_experts : min_slots;
    }
    if ((uint64_t)max_slots >= total_experts) {
        max_slots = (uint32_t)total_experts;
        e->exp_cache.all_resident = 1;
    }

    e->exp_cache.num_layers = total_expert_layers;
    e->exp_cache.num_experts = e->hdr.num_experts;
    e->exp_cache.slot_bytes = stride;
    e->exp_cache.n_slots = max_slots;
    e->exp_cache.pool_bytes = (size_t)max_slots * stride;
    e->exp_pool_alloc_bytes = (e->exp_cache.pool_bytes + 16383ULL) & ~16383ULL;

#ifdef QW4_WITH_HEXAGON_V81
    if (backend == QW4_BACKEND_HEXAGON_V81) {
        struct remote_rpc_control_unsigned_module unsign = {0};
        unsign.domain = CDSP_DOMAIN_ID;
        unsign.enable = 1;
        int unsign_ret = remote_session_control(DSPRPC_CONTROL_UNSIGNED_MODULE, &unsign, sizeof(unsign));
        if (unsign_ret != 0) {
            fprintf(stderr, "[v81] DSPRPC_CONTROL_UNSIGNED_MODULE failed: ret=0x%x\n", (unsigned)unsign_ret);
        }
        remote_handle64 h = 0;
        const char *uri = "file:///libqwen4_npu_skel.so?qwen4_npu_skel_handle_invoke&_modver=1.0&_dom=cdsp";
        AEEResult open_ret = qwen4_npu_open(uri, &h);
        if (open_ret == AEE_SUCCESS) {
            e->dsp_handle = (uint64_t)h;
        } else {
            fprintf(stderr, "[v81] qwen4_npu_open failed: ret=0x%x (falling back to CPU)\n", (unsigned)open_ret);
        }
    }
#endif

    e->exp_cache.pool = (uint8_t *)qw4_alloc_shared(e->exp_cache.pool_bytes, backend, &e->exp_cache.pool_fd);
    e->exp_cache.slots = (Qw4ExpertSlot *)calloc(max_slots, sizeof(Qw4ExpertSlot));
    e->exp_cache.lookup = (int32_t *)malloc((size_t)total_experts * sizeof(int32_t));
    if (!e->exp_cache.pool || !e->exp_cache.slots || !e->exp_cache.lookup) {
        qw4_engine_free(e);
        return -1;
    }
    for (uint64_t i = 0; i < total_experts; i++) e->exp_cache.lookup[i] = -1;

#ifdef QW4_WITH_HEXAGON_V81
    if (backend == QW4_BACKEND_HEXAGON_V81 && e->dsp_handle) {
        if (e->exp_cache.pool_fd >= 0) {
            int32_t vtcm_mb = 0;
            uint8_t meta_dummy[8] = {0};
            AEEResult init_ret = qwen4_npu_init((remote_handle64)e->dsp_handle, -1, 0,
                                                e->exp_cache.pool_fd, (uint64_t)e->exp_cache.pool_bytes,
                                                meta_dummy, 8, &vtcm_mb);
            if (init_ret == AEE_SUCCESS) {
                e->dsp_active = 1;
                e->dsp_vtcm_mb = vtcm_mb;
                fprintf(stderr, "[v81] DSP active: vtcm=%d MB, expert_cache=%zu MB (fd=%d)\n",
                        vtcm_mb, (size_t)(e->exp_cache.pool_bytes / (1024ULL * 1024ULL)), e->exp_cache.pool_fd);
            } else {
                fprintf(stderr, "[v81] qwen4_npu_init failed: ret=0x%x (falling back to CPU)\n", (unsigned)init_ret);
                qwen4_npu_close((remote_handle64)e->dsp_handle);
                e->dsp_handle = 0;
            }
        } else {
            fprintf(stderr, "[v81] rpcmem/fastrpc_mmap failed for %zu MB (falling back to CPU)\n",
                    (size_t)(e->exp_cache.pool_bytes / (1024ULL * 1024ULL)));
            qwen4_npu_close((remote_handle64)e->dsp_handle);
            e->dsp_handle = 0;
        }
    }
#endif

    /* Pre-warm cache up to n_slots in order (hits RAM immediately for layer 0..k) */
    for (uint32_t s = 0; s < max_slots; s++) {
        e->exp_cache.slots[s].slot_offset = (uint64_t)s * stride;
        uint32_t l = s / e->hdr.num_experts;
        uint32_t ex = s % e->hdr.num_experts;
        uint64_t disk_off = e->hdr.routed_offset + (uint64_t)s * (uint64_t)stride;
        if (qw4_direct_pread(&e->model_direct, disk_off, stride, e->exp_cache.pool + (size_t)s * stride) == 0) {
            e->exp_cache.slots[s].layer = (int32_t)l;
            e->exp_cache.slots[s].expert = (int32_t)ex;
            e->exp_cache.slots[s].lru_tick = 1;
            e->exp_cache.slots[s].valid = 1;
            e->exp_cache.lookup[s] = (int32_t)s;
        }
    }
    e->exp_cache.tick = 1;

    /* Layer states (contiguous 16KB-aligned DeltaNet pools for zero-copy Metal sharing) */
    e->layer_states = (Qw4LayerState *)calloc(e->hdr.num_hidden_layers, sizeof(Qw4LayerState));
    size_t dn_conv_dim = (size_t)e->hdr.linear_num_key_heads * e->hdr.linear_key_head_dim * 2ULL +
                         (size_t)e->hdr.linear_num_value_heads * e->hdr.linear_value_head_dim;
    size_t dn_klen = (e->hdr.linear_conv_kernel_dim > 1U) ? (e->hdr.linear_conv_kernel_dim - 1U) : 0U;
    size_t dn_conv_per_layer = dn_klen * dn_conv_dim;
    size_t dn_state_per_layer = (size_t)e->hdr.linear_num_value_heads * e->hdr.linear_key_head_dim * e->hdr.linear_value_head_dim;

    for (uint32_t l = 0; l < e->hdr.num_hidden_layers; l++) {
        if (e->hdr.layer_types[l] == QW4_LAYER_LINEAR_ATTN) {
            e->total_dn_elems += dn_state_per_layer;
            e->total_dn_conv_elems += dn_conv_per_layer;
        }
    }
    const char *dnf16 = getenv("QW4_DN_F16");
    e->dn_state_is_f16 = (dnf16 && atoi(dnf16) > 0 && backend == QW4_BACKEND_CPU && e->hdr.routed_quant_type != QW4_TYPE_FP16 && !e->enable_mtp) ? 1 : 0;
    if (e->total_dn_elems > 0) {
        size_t elem_sz = e->dn_state_is_f16 ? sizeof(uint16_t) : sizeof(float);
        size_t sbytes = ((e->total_dn_elems * elem_sz) + 16383ULL) & ~16383ULL;
        void *sp = NULL;
        if (posix_memalign(&sp, 16384, sbytes) == 0 && sp) {
            memset(sp, 0, sbytes);
            if (e->dn_state_is_f16) e->dn_state_f16_pool = (uint16_t *)sp;
            else e->dn_state_pool = (float *)sp;
            e->dn_state_pool_bytes = sbytes;
        }
    }
    if (e->total_dn_conv_elems > 0) {
        size_t cbytes = ((e->total_dn_conv_elems * sizeof(float)) + 16383ULL) & ~16383ULL;
        void *cp = NULL;
        if (posix_memalign(&cp, 16384, cbytes) == 0 && cp) {
            memset(cp, 0, cbytes);
            e->dn_conv_pool = (float *)cp;
            e->dn_conv_pool_bytes = cbytes;
        }
    }
    size_t dn_scur = 0, dn_ccur = 0;
    for (uint32_t l = 0; l < e->hdr.num_hidden_layers; l++) {
        if (e->hdr.layer_types[l] == QW4_LAYER_LINEAR_ATTN && (e->dn_state_pool || e->dn_state_f16_pool)) {
            Qw4LayerState *st = &e->layer_states[l];
            memset(st, 0, sizeof(*st));
            st->dn_pooled = 1;
            st->dn_state_elems = dn_state_per_layer;
            if (e->dn_state_is_f16) {
                st->dn_state_f16 = e->dn_state_f16_pool + dn_scur;
                if (l < QW4_MAX_LAYERS) e->dn_state_offs[l] = dn_scur * sizeof(uint16_t);
            } else {
                st->dn_state = e->dn_state_pool + dn_scur;
                if (l < QW4_MAX_LAYERS) e->dn_state_offs[l] = dn_scur * sizeof(float);
            }
            dn_scur += dn_state_per_layer;
            if (e->dn_conv_pool && dn_conv_per_layer > 0) {
                st->dn_conv_state = e->dn_conv_pool + dn_ccur;
                if (l < QW4_MAX_LAYERS) e->dn_conv_offs[l] = dn_ccur * sizeof(float);
                dn_ccur += dn_conv_per_layer;
            }
        } else {
            init_layer_state(&e->layer_states[l], &e->hdr, (Qw4LayerType)e->hdr.layer_types[l], e->max_ctx);
        }
    }
    if (e->hdr.mtp_enabled) {
        init_layer_state(&e->mtp_state, &e->hdr, QW4_LAYER_FULL_ATTN, e->max_ctx);
    }

    size_t H = e->hdr.hidden_size;
    size_t hcH = (size_t)e->hdr.hc_count * H;
    if (e->hdr.ple_layer_idx >= 0) {
        e->ple_conv_hist_len = (size_t)(e->hdr.ple_conv_kernel_size - 1U) * e->hdr.ngram_size;
        e->ple_conv_hist = (float *)calloc(e->ple_conv_hist_len * hcH, sizeof(float));
    }

    uint32_t rdim = (uint32_t)((float)e->hdr.head_dim * e->hdr.partial_rotary_factor);
    e->cos_row = (float *)calloc(rdim > 0 ? rdim : 1U, sizeof(float));
    e->sin_row = (float *)calloc(rdim > 0 ? rdim : 1U, sizeof(float));

    size_t max_buf = hcH > (size_t)e->hdr.moe_intermediate_size * 4ULL ? hcH : (size_t)e->hdr.moe_intermediate_size * 4ULL;
    if (max_buf < 16384) max_buf = 16384;
    e->hyper = (float *)calloc(hcH, sizeof(float));
    e->hyper_norm = (float *)calloc(hcH, sizeof(float));
    e->x_mixed = (float *)calloc(H, sizeof(float));
    e->block_out = (float *)calloc(H, sizeof(float));
    e->moe_out = (float *)calloc(H, sizeof(float));
    e->logits = (float *)calloc(e->hdr.vocab_size, sizeof(float));
    e->mtp_last_hidden = (float *)calloc(H, sizeof(float));
    e->mtp_last_hyper = (float *)calloc(hcH, sizeof(float));
    size_t moe_par_slots = (e->hdr.num_experts_per_tok > 8U) ? (size_t)e->hdr.num_experts_per_tok : 8ULL;
    e->sc_moe_par = (float *)calloc(moe_par_slots * H, sizeof(float));

#ifdef QW4_WITH_METAL
    if (backend == QW4_BACKEND_METAL) {
        if (qw4_metal_init(e) != 0) {
            fprintf(stderr, "[metal] Initialization failed; falling back to CPU\n");
            e->backend = QW4_BACKEND_CPU;
        }
    }
#endif

    e->rss_mb = qw4_get_rss_mb();
    return 0;
}

void qw4_engine_free(Qw4Engine *e) {
#ifdef QW4_WITH_METAL
    if (e->metal_ctx) qw4_metal_free(e);
#endif
#ifdef QW4_WITH_HEXAGON_V81
    if (e->dsp_active && e->dsp_handle) {
        qwen4_npu_deinit((remote_handle64)e->dsp_handle);
    }
#endif
    if (e->layer_states) {
        for (uint32_t l = 0; l < e->hdr.num_hidden_layers; l++) {
            free_layer_state(&e->layer_states[l]);
        }
        free(e->layer_states);
    }
    free(e->dn_state_pool);
    free(e->dn_state_f16_pool);
    free(e->dn_conv_pool);
    free_layer_state(&e->mtp_state);
    free(e->ple_conv_hist);
    free(e->cos_row);
    free(e->sin_row);
    free(e->hyper);
    free(e->hyper_norm);
    free(e->x_mixed);
    free(e->block_out);
    free(e->moe_out);
    free(e->logits);
    free(e->mtp_last_hidden);
    free(e->mtp_last_hyper);
    free(e->sc_moe_par);
    free(e->mtp_dn_backup);
    free(e->mtp_dn_conv_backup);
    free(e->mtp_ple_backup);
    if (e->mtp_qsa_backup) {
        Qw4QsaSnap *sn = (Qw4QsaSnap *)e->mtp_qsa_backup;
        size_t snaps = e->mtp_qsa_snaps ? e->mtp_qsa_snaps : 2ULL;
        size_t total_sn = snaps * e->mtp_qsa_count;
        for (size_t i = 0; i < total_sn; i++) {
            free(sn[i].tail_k);
            free(sn[i].tail_cos);
            free(sn[i].tail_sin);
        }
        free(e->mtp_qsa_backup);
    }
    free(e->sc_mtp_logits);
    free(e->mtp_last_hyper_batch);
    free(e->sc_batch_logits);
    free(e->sc_batch_hyper);
    free(e->sc_batch_norm);
    free(e->sc_batch_mix);
    free(e->sc_batch_out);
    free(e->sc_batch_moe);
    free(e->sc_batch_par);
    free(e->sc_dn);
    free(e->sc_qsa);
    free(e->sc_ple);
    free(e->sc_kv_k);
    free(e->sc_kv_v);
    free(e->sc_scores);
    free(e->sc_sel_pos);
    free(e->sc_gscore);

    qw4_tok_free(&e->tok);
    if (e->has_engram) qw4_engram_close(&e->engram);

    qw4_free_shared(e->exp_cache.pool, e->exp_cache.pool_bytes, e->exp_cache.pool_fd);
    free(e->exp_cache.slots);
    free(e->exp_cache.lookup);

#ifdef QW4_WITH_HEXAGON_V81
    if (e->dsp_handle) {
        qwen4_npu_close((remote_handle64)e->dsp_handle);
    }
#endif

    if (e->resident_mmap_base && e->resident_mmap_base != MAP_FAILED) {
        munmap(e->resident_mmap_base, e->resident_mmap_len);
    } else {
        qw4_free_shared(e->resident_buf, (size_t)e->hdr.resident_size, e->resident_fd);
    }
    if (e->resident_mmap_fd >= 0) close(e->resident_mmap_fd);
    free(e->tensors);
    qw4_direct_close(&e->model_direct);
    memset(e, 0, sizeof(*e));
}

void qw4_engine_reset(Qw4Engine *e) {
    e->cur_pos = 0;
    if (e->has_engram) qw4_engram_reset(&e->engram);
    for (uint32_t l = 0; l < e->hdr.num_hidden_layers; l++) {
        reset_layer_state(&e->layer_states[l], &e->hdr, (Qw4LayerType)e->hdr.layer_types[l], e->max_ctx);
    }
    if (e->hdr.mtp_enabled) reset_layer_state(&e->mtp_state, &e->hdr, QW4_LAYER_FULL_ATTN, e->max_ctx);
    if (e->ple_conv_hist) {
        memset(e->ple_conv_hist, 0, e->ple_conv_hist_len * e->hdr.hc_count * e->hdr.hidden_size * sizeof(float));
    }
    e->mtp_drafted = 0;
    e->mtp_accepted = 0;
}

static void compute_rope_sincos(uint32_t pos, uint32_t rotary_dim, float theta, float *cos_out, float *sin_out) {
    uint32_t half = rotary_dim / 2U;
    for (uint32_t i = 0; i < half; i++) {
        double inv_f = 1.0 / pow((double)theta, (double)(2U * i) / (double)rotary_dim);
        double ang = (double)pos * inv_f;
        float c = (float)cos(ang);
        float s = (float)sin(ang);
        cos_out[i] = c;
        cos_out[i + half] = c;
        sin_out[i] = s;
        sin_out[i + half] = s;
    }
}

static void apply_partial_rope(float *vec, uint32_t head_dim, uint32_t rotary_dim,
                               const float *cos_r, const float *sin_r) {
    uint32_t half = rotary_dim / 2U;
    for (uint32_t i = 0; i < half; i++) {
        float x1 = vec[i];
        float x2 = vec[i + half];
        vec[i]        = x1 * cos_r[i]        - x2 * sin_r[i];
        vec[i + half] = x2 * cos_r[i + half] + x1 * sin_r[i + half];
    }
    (void)head_dim;
}

static inline void qw4_vec_add_scaled(float *dst, const float *src, float sc, uint32_t n) {
    uint32_t i = 0;
#if defined(__ARM_NEON) || defined(__aarch64__)
    float32x4_t vsc = vdupq_n_f32(sc);
    for (; i + 8U <= n; i += 8U) {
        vst1q_f32(dst + i,      vfmaq_f32(vld1q_f32(dst + i),      vld1q_f32(src + i),      vsc));
        vst1q_f32(dst + i + 4U, vfmaq_f32(vld1q_f32(dst + i + 4U), vld1q_f32(src + i + 4U), vsc));
    }
    for (; i + 4U <= n; i += 4U) {
        vst1q_f32(dst + i, vfmaq_f32(vld1q_f32(dst + i), vld1q_f32(src + i), vsc));
    }
#endif
    for (; i < n; i++) dst[i] += src[i] * sc;
}

typedef struct {
    const uint8_t     *t_up_ptr;
    uint32_t           t_up_dtype;
    size_t             rb;
    const float       *low;
    const Qw4QuantX   *qx_low;
    const float       *normed_scratch;
    float             *mixed_out;
    uint32_t           H;
    uint32_t           hc;
    uint32_t           lr;
    float              inv_hc;
    atomic_uint        next_i;
} HcUpMixCtx;

static void hc_up_mix_worker(void *vctx, int tid, int nt) {
    (void)tid; (void)nt;
    HcUpMixCtx *c = (HcUpMixCtx *)vctx;
    const uint32_t H = c->H;
    const uint32_t hc = c->hc;
    const uint32_t lr = c->lr;
    const size_t rb = c->rb;
    const float inv_hc = c->inv_hc;
    float acc[64], tmp[64];
    for (;;) {
        uint32_t i0 = atomic_fetch_add_explicit(&c->next_i, 64U, memory_order_relaxed);
        if (i0 >= H) break;
        uint32_t n = H - i0;
        if (n > 64U) n = 64U;
        memset(acc, 0, (size_t)n * sizeof(float));
        for (uint32_t ch = 0; ch < hc; ch++) {
            const uint8_t *w_ptr = c->t_up_ptr + ((size_t)ch * H + i0) * rb;
            const float *h_c = c->normed_scratch + (size_t)ch * H + i0;
            qw4_matvec_range_st(w_ptr, c->t_up_dtype, n, lr, c->low, c->qx_low, tmp, 0);
            qw4_sigmoid_vec(tmp, n);
            uint32_t j = 0;
#if defined(__ARM_NEON) || defined(__aarch64__)
            float32x4_t vinv = vdupq_n_f32(inv_hc);
            for (; j + 4U <= n; j += 4U) {
                float32x4_t m = vmulq_f32(vmulq_f32(vld1q_f32(tmp + j), vld1q_f32(h_c + j)), vinv);
                vst1q_f32(acc + j, vaddq_f32(vld1q_f32(acc + j), m));
            }
#endif
            for (; j < n; j++) acc[j] += tmp[j] * h_c[j] * inv_hc;
        }
        memcpy(c->mixed_out + i0, acc, (size_t)n * sizeof(float));
    }
}

static void run_gated_residual(const Qw4Engine *e, int is_mtp, int layer, const char *prefix,
                               const float *hyper, float *normed_scratch, float *mixed_out,
                               float *inj_weights_out, int use_combine) {
    const uint32_t H = e->hdr.hidden_size;
    const uint32_t hc = e->hdr.hc_count;
    const uint32_t hcH = hc * H;
    const uint32_t lr = e->hdr.hc_lowrank;

    const Qw4TensorRef *t_norm = NULL, *t_down = NULL, *t_up = NULL, *t_inj = NULL;
    if (is_mtp < 0) {
        t_norm = e->ref_hc_norm;
        t_down = e->ref_hc_down;
        t_up   = e->ref_hc_up;
    } else {
        int is_mlp = (prefix && prefix[0] == 'm');
        t_norm = get_lref(e, is_mtp, layer, is_mlp ? LR_MLP_HC_NORM : LR_ATTN_HC_NORM);
        t_down = get_lref(e, is_mtp, layer, is_mlp ? LR_MLP_HC_DOWN : LR_ATTN_HC_DOWN);
        t_up   = get_lref(e, is_mtp, layer, is_mlp ? LR_MLP_HC_UP   : LR_ATTN_HC_UP);
        if (use_combine) {
            t_inj = get_lref(e, is_mtp, layer, is_mlp ? LR_MLP_HC_INJ : LR_ATTN_HC_INJ);
        }
    }

    qw4_prof_set_cat(5);
    qw4_rmsnorm_1pw(hyper, t_norm->ptr, t_norm->meta.dtype, hcH, H, e->hdr.rms_norm_eps, normed_scratch);

    float *low = (float *)alloca((size_t)lr * sizeof(float));
    Qw4QuantX qx_n;
    qw4_quantize_x_g64(normed_scratch, hcH, &qx_n);
    if (use_combine && t_inj && inj_weights_out) {
        Qw4MatvecTask hc_tasks[2] = {
            { t_down->ptr, t_down->meta.dtype, lr, low,             0 },
            { t_inj->ptr,  t_inj->meta.dtype,  hc, inj_weights_out, 0 }
        };
        qw4_matvec_multi(hc_tasks, 2, hcH, normed_scratch, &qx_n);
    } else {
        qw4_matvec_preq(t_down->ptr, t_down->meta.dtype, lr, hcH, normed_scratch, &qx_n, low, 0);
    }
    for (uint32_t r = 0; r < lr; r++) {
        low[r] = qw4_siluf(low[r] / (float)hc);
    }

    float inv_hc = 1.0f / (float)hc;
    size_t up_rb = qw4_row_bytes(t_up->meta.dtype, lr);
    uint64_t pt_up = qw4_prof_enabled() ? qw4_now_ns() : 0;
    Qw4QuantX qx_low;
    qw4_quantize_x_g64(low, lr, &qx_low);
    HcUpMixCtx hctx = {
        (const uint8_t *)t_up->ptr, t_up->meta.dtype, up_rb,
        low, &qx_low, normed_scratch, mixed_out,
        H, hc, lr, inv_hc, 0
    };
    qw4_parallel_for(hc_up_mix_worker, &hctx);
    if (pt_up) qw4_prof_add_cat(5, qw4_now_ns() - pt_up, (uint64_t)hcH * up_rb);

    if (use_combine && t_inj && inj_weights_out) {
        for (uint32_t c = 0; c < hc; c++) {
            inj_weights_out[c] = 2.0f * qw4_sigmoidf(inj_weights_out[c] * inv_hc);
        }
    }
    qw4_prof_set_cat(0);
}

static int run_ple_layer(Qw4Engine *e, int layer, int32_t token_id, float *hyper) {
    const uint32_t H = e->hdr.hidden_size;
    const uint32_t hc = e->hdr.hc_count;
    const uint32_t hcH = hc * H;
    const uint32_t pe = e->hdr.ple_embed_dim;
    const uint32_t K = e->hdr.ple_conv_kernel_size;
    size_t need_floats = (size_t)pe + 5ULL * hcH + H + (size_t)hcH * K;
    if (e->sc_ple_cap < need_floats) {
        free(e->sc_ple);
        e->sc_ple = (float *)malloc(need_floats * sizeof(float));
        e->sc_ple_cap = e->sc_ple ? need_floats : 0;
    }
    if (!e->sc_ple) return -1;
    float *emb = e->sc_ple;
    float *key_raw = emb + pe;
    float *key_nrm = key_raw + hcH;
    float *qry_nrm = key_nrm + hcH;
    float *val     = qry_nrm + hcH;
    float *gv      = val + H;
    float *gv_nrm  = gv + hcH;
    float *cw      = gv_nrm + hcH;
    memset(emb, 0, (size_t)pe * sizeof(float));

    uint64_t pt0 = qw4_prof_enabled() ? qw4_now_ns() : 0;
    if (qw4_engram_step(&e->engram, token_id, emb) != 0) return -1;
    if (pt0) qw4_prof_add_cat(6, qw4_now_ns() - pt0, (uint64_t)pe * sizeof(float));

    qw4_prof_set_cat(4);
    const Qw4TensorRef *kproj = find_layer_tensor(e, 0, layer, "ple.key_proj.weight");
    const Qw4TensorRef *vproj = find_layer_tensor(e, 0, layer, "ple.value_proj.weight");
    const Qw4TensorRef *nkey  = find_layer_tensor(e, 0, layer, "ple.norm_key.weight");
    const Qw4TensorRef *nqry  = find_layer_tensor(e, 0, layer, "ple.norm_query.weight");
    const Qw4TensorRef *ncnv  = find_layer_tensor(e, 0, layer, "ple.norm_conv.weight");
    const Qw4TensorRef *convw = find_layer_tensor(e, 0, layer, "ple.conv1d.weight");

    qw4_matvec(kproj->ptr, kproj->meta.dtype, hcH, pe, emb, key_raw);
    qw4_rmsnorm_1pw(key_raw, nkey->ptr, nkey->meta.dtype, hcH, H, e->hdr.rms_norm_eps, key_nrm);
    qw4_matvec(vproj->ptr, vproj->meta.dtype, H, pe, emb, val);
    qw4_rmsnorm_1pw(hyper, nqry->ptr, nqry->meta.dtype, hcH, H, e->hdr.rms_norm_eps, qry_nrm);

    float inv_sq = 1.0f / sqrtf((float)H);
    for (uint32_t c = 0; c < hc; c++) {
        const float *kc = key_nrm + (size_t)c * H;
        const float *qc = qry_nrm + (size_t)c * H;
        double dot = 0.0;
        for (uint32_t i = 0; i < H; i++) dot += (double)kc[i] * (double)qc[i];
        float g = (float)dot * inv_sq;
        float sgn = (g > 0.0f) ? 1.0f : ((g < 0.0f) ? -1.0f : 0.0f);
        float gs = sqrtf(fmaxf(fabsf(g), 1e-6f)) * sgn;
        float sig = qw4_sigmoidf(gs);
        float *dst = gv + (size_t)c * H;
        for (uint32_t i = 0; i < H; i++) dst[i] = sig * val[i];
    }

    qw4_rmsnorm_1pw(gv, ncnv->ptr, ncnv->meta.dtype, hcH, H, e->hdr.rms_norm_eps, gv_nrm);

    uint32_t D = e->hdr.ngram_size;
    qw4_dequant_row(convw->ptr, convw->meta.dtype, hcH * K, cw);

    for (uint32_t ch = 0; ch < hcH; ch++) {
        float acc = cw[ch * K + (K - 1U)] * gv_nrm[ch];
        for (uint32_t k = 0; k + 1U < K; k++) {
            uint32_t ago = (K - 1U - k) * D;
            size_t hidx = e->ple_conv_hist_len - ago;
            acc += cw[ch * K + k] * e->ple_conv_hist[hidx * hcH + ch];
        }
        hyper[ch] += gv[ch] + qw4_siluf(acc);
    }

    if (e->ple_conv_hist_len > 1U) {
        memmove(e->ple_conv_hist, e->ple_conv_hist + hcH,
                (e->ple_conv_hist_len - 1U) * hcH * sizeof(float));
    }
    memcpy(e->ple_conv_hist + (e->ple_conv_hist_len - 1U) * hcH, gv_nrm, hcH * sizeof(float));
    qw4_prof_set_cat(0);
    return 0;
}

typedef struct {
    float *Q, *Ke, *V, *z, *a, *b, *alog, *dtbias, *core_o;
    float *dn_state;
    uint16_t *dn_state_f16;
    const Qw4TensorRef *w_norm;
    uint32_t nvh, rep, dk, dv;
    float q_scale, rms_eps;
    atomic_uint next_vh;
} DnHeadCtx;

static void dn_head_worker(void *vctx, int tid, int nt) {
    (void)tid; (void)nt;
    DnHeadCtx *c = (DnHeadCtx *)vctx;
    for (;;) {
        uint32_t vh = atomic_fetch_add_explicit(&c->next_vh, 1U, memory_order_relaxed);
        if (vh >= c->nvh) break;
        uint32_t kh = vh / c->rep;
        float qh[256], khv[256];
        memcpy(qh,  c->Q  + kh * c->dk, c->dk * sizeof(float));
        memcpy(khv, c->Ke + kh * c->dk, c->dk * sizeof(float));
        qw4_l2norm_vec(qh, c->dk, 1e-6f);
        qw4_l2norm_vec(khv, c->dk, 1e-6f);
        for (uint32_t i = 0; i < c->dk; i++) qh[i] *= c->q_scale;

        float *vhp = c->V + vh * c->dv;
        float beta = qw4_sigmoidf(c->b[vh]);
        float g_dec = -expf(c->alog[vh]) * qw4_softplusf(c->a[vh] + c->dtbias[vh]);
        float decay = expf(g_dec);
        float *yo = c->core_o + vh * c->dv;
        float kv_mem[256] = {0};
        float delta[256];

        if (c->dn_state_f16) {
            uint16_t *S16 = c->dn_state_f16 + (size_t)vh * c->dk * c->dv;
#if defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC)
            if ((c->dv & 15U) == 0U) {
                for (uint32_t k = 0; k < c->dk; k++) {
                    const uint16_t *Sk = S16 + (size_t)k * c->dv;
                    if (k + 2U < c->dk) __builtin_prefetch(Sk + 2ULL * c->dv, 0, 0);
                    float32x4_t vk = vdupq_n_f32(khv[k] * decay);
                    for (uint32_t v = 0; v < c->dv; v += 16) {
                        float16x8_t h0 = vreinterpretq_f16_u16(vld1q_u16(Sk + v));
                        float16x8_t h1 = vreinterpretq_f16_u16(vld1q_u16(Sk + v + 8));
                        vst1q_f32(kv_mem + v,      vfmaq_f32(vld1q_f32(kv_mem + v),      vcvt_f32_f16(vget_low_f16(h0)), vk));
                        vst1q_f32(kv_mem + v + 4,  vfmaq_f32(vld1q_f32(kv_mem + v + 4),  vcvt_high_f32_f16(h0),          vk));
                        vst1q_f32(kv_mem + v + 8,  vfmaq_f32(vld1q_f32(kv_mem + v + 8),  vcvt_f32_f16(vget_low_f16(h1)), vk));
                        vst1q_f32(kv_mem + v + 12, vfmaq_f32(vld1q_f32(kv_mem + v + 12), vcvt_high_f32_f16(h1),          vk));
                    }
                }
            } else
#endif
            {
                for (uint32_t k = 0; k < c->dk; k++) {
                    float kd = khv[k] * decay;
                    const uint16_t *Sk = S16 + (size_t)k * c->dv;
                    for (uint32_t v = 0; v < c->dv; v++) kv_mem[v] += qw4_fp16_to_fp32(Sk[v]) * kd;
                }
            }
            {
                uint32_t v = 0;
#if defined(__ARM_NEON) || defined(__aarch64__)
                float32x4_t vb = vdupq_n_f32(beta);
                for (; v + 4U <= c->dv; v += 4U) {
                    vst1q_f32(delta + v, vmulq_f32(vsubq_f32(vld1q_f32(vhp + v), vld1q_f32(kv_mem + v)), vb));
                }
#endif
                for (; v < c->dv; v++) delta[v] = (vhp[v] - kv_mem[v]) * beta;
            }
            memset(yo, 0, c->dv * sizeof(float));
#if defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC)
            if ((c->dv & 15U) == 0U) {
                float32x4_t vdec = vdupq_n_f32(decay);
                for (uint32_t k = 0; k < c->dk; k++) {
                    uint16_t *Sk = S16 + (size_t)k * c->dv;
                    if (k + 2U < c->dk) __builtin_prefetch(Sk + 2ULL * c->dv, 1, 0);
                    float32x4_t vk = vdupq_n_f32(khv[k]);
                    float32x4_t vq = vdupq_n_f32(qh[k]);
                    for (uint32_t v = 0; v < c->dv; v += 16) {
                        float16x8_t h0 = vreinterpretq_f16_u16(vld1q_u16(Sk + v));
                        float16x8_t h1 = vreinterpretq_f16_u16(vld1q_u16(Sk + v + 8));
                        float32x4_t sv0 = vfmaq_f32(vmulq_f32(vcvt_f32_f16(vget_low_f16(h0)), vdec), vk, vld1q_f32(delta + v));
                        float32x4_t sv1 = vfmaq_f32(vmulq_f32(vcvt_high_f32_f16(h0),          vdec), vk, vld1q_f32(delta + v + 4));
                        float32x4_t sv2 = vfmaq_f32(vmulq_f32(vcvt_f32_f16(vget_low_f16(h1)), vdec), vk, vld1q_f32(delta + v + 8));
                        float32x4_t sv3 = vfmaq_f32(vmulq_f32(vcvt_high_f32_f16(h1),          vdec), vk, vld1q_f32(delta + v + 12));
                        vst1q_u16(Sk + v,     vreinterpretq_u16_f16(vcombine_f16(vcvt_f16_f32(sv0), vcvt_f16_f32(sv1))));
                        vst1q_u16(Sk + v + 8, vreinterpretq_u16_f16(vcombine_f16(vcvt_f16_f32(sv2), vcvt_f16_f32(sv3))));
                        vst1q_f32(yo + v,      vfmaq_f32(vld1q_f32(yo + v),      sv0, vq));
                        vst1q_f32(yo + v + 4,  vfmaq_f32(vld1q_f32(yo + v + 4),  sv1, vq));
                        vst1q_f32(yo + v + 8,  vfmaq_f32(vld1q_f32(yo + v + 8),  sv2, vq));
                        vst1q_f32(yo + v + 12, vfmaq_f32(vld1q_f32(yo + v + 12), sv3, vq));
                    }
                }
            } else
#endif
            {
                for (uint32_t k = 0; k < c->dk; k++) {
                    float kk = khv[k], qk = qh[k];
                    uint16_t *Sk = S16 + (size_t)k * c->dv;
                    for (uint32_t v = 0; v < c->dv; v++) {
                        float nv = qw4_fp16_to_fp32(Sk[v]) * decay + kk * delta[v];
                        Sk[v] = qw4_fp32_to_fp16(nv);
                        yo[v] += nv * qk;
                    }
                }
            }
        } else {
        float *S = c->dn_state + (size_t)vh * c->dk * c->dv;
#if defined(__ARM_NEON) || defined(__aarch64__)
        if ((c->dv & 15U) == 0U) {
            for (uint32_t k = 0; k < c->dk; k++) {
                const float *Sk = S + (size_t)k * c->dv;
                if (k + 2U < c->dk) __builtin_prefetch(Sk + 2ULL * c->dv, 0, 0);
                float32x4_t vk = vdupq_n_f32(khv[k] * decay);
                for (uint32_t v = 0; v < c->dv; v += 16) {
                    vst1q_f32(kv_mem + v,      vfmaq_f32(vld1q_f32(kv_mem + v),      vld1q_f32(Sk + v),      vk));
                    vst1q_f32(kv_mem + v + 4,  vfmaq_f32(vld1q_f32(kv_mem + v + 4),  vld1q_f32(Sk + v + 4),  vk));
                    vst1q_f32(kv_mem + v + 8,  vfmaq_f32(vld1q_f32(kv_mem + v + 8),  vld1q_f32(Sk + v + 8),  vk));
                    vst1q_f32(kv_mem + v + 12, vfmaq_f32(vld1q_f32(kv_mem + v + 12), vld1q_f32(Sk + v + 12), vk));
                }
            }
        } else if ((c->dv & 3U) == 0U) {
            for (uint32_t k = 0; k < c->dk; k++) {
                float32x4_t vk = vdupq_n_f32(khv[k] * decay);
                const float *Sk = S + (size_t)k * c->dv;
                for (uint32_t v = 0; v < c->dv; v += 4) {
                    vst1q_f32(kv_mem + v, vfmaq_f32(vld1q_f32(kv_mem + v), vld1q_f32(Sk + v), vk));
                }
            }
        } else
#endif
        {
            for (uint32_t k = 0; k < c->dk; k++) {
                float kd = khv[k] * decay;
                const float *Sk = S + (size_t)k * c->dv;
                for (uint32_t v = 0; v < c->dv; v++) {
                    kv_mem[v] += Sk[v] * kd;
                }
            }
        }
        {
            uint32_t v = 0;
#if defined(__ARM_NEON) || defined(__aarch64__)
            float32x4_t vb = vdupq_n_f32(beta);
            for (; v + 4U <= c->dv; v += 4U) {
                vst1q_f32(delta + v, vmulq_f32(vsubq_f32(vld1q_f32(vhp + v), vld1q_f32(kv_mem + v)), vb));
            }
#endif
            for (; v < c->dv; v++) delta[v] = (vhp[v] - kv_mem[v]) * beta;
        }

        memset(yo, 0, c->dv * sizeof(float));
#if defined(__ARM_NEON) || defined(__aarch64__)
        if ((c->dv & 15U) == 0U) {
            float32x4_t vdec = vdupq_n_f32(decay);
            for (uint32_t k = 0; k < c->dk; k++) {
                float *Sk = S + (size_t)k * c->dv;
                if (k + 2U < c->dk) __builtin_prefetch(Sk + 2ULL * c->dv, 1, 0);
                float32x4_t vk = vdupq_n_f32(khv[k]);
                float32x4_t vq = vdupq_n_f32(qh[k]);
                for (uint32_t v = 0; v < c->dv; v += 16) {
                    float32x4_t sv0 = vfmaq_f32(vmulq_f32(vld1q_f32(Sk + v),      vdec), vk, vld1q_f32(delta + v));
                    float32x4_t sv1 = vfmaq_f32(vmulq_f32(vld1q_f32(Sk + v + 4),  vdec), vk, vld1q_f32(delta + v + 4));
                    float32x4_t sv2 = vfmaq_f32(vmulq_f32(vld1q_f32(Sk + v + 8),  vdec), vk, vld1q_f32(delta + v + 8));
                    float32x4_t sv3 = vfmaq_f32(vmulq_f32(vld1q_f32(Sk + v + 12), vdec), vk, vld1q_f32(delta + v + 12));
                    vst1q_f32(Sk + v,      sv0); vst1q_f32(Sk + v + 4,  sv1);
                    vst1q_f32(Sk + v + 8,  sv2); vst1q_f32(Sk + v + 12, sv3);
                    vst1q_f32(yo + v,      vfmaq_f32(vld1q_f32(yo + v),      sv0, vq));
                    vst1q_f32(yo + v + 4,  vfmaq_f32(vld1q_f32(yo + v + 4),  sv1, vq));
                    vst1q_f32(yo + v + 8,  vfmaq_f32(vld1q_f32(yo + v + 8),  sv2, vq));
                    vst1q_f32(yo + v + 12, vfmaq_f32(vld1q_f32(yo + v + 12), sv3, vq));
                }
            }
        } else if ((c->dv & 3U) == 0U) {
            float32x4_t vdec = vdupq_n_f32(decay);
            for (uint32_t k = 0; k < c->dk; k++) {
                float32x4_t vk = vdupq_n_f32(khv[k]);
                float32x4_t vq = vdupq_n_f32(qh[k]);
                float *Sk = S + (size_t)k * c->dv;
                for (uint32_t v = 0; v < c->dv; v += 4) {
                    float32x4_t sv = vfmaq_f32(vmulq_f32(vld1q_f32(Sk + v), vdec), vk, vld1q_f32(delta + v));
                    vst1q_f32(Sk + v, sv);
                    vst1q_f32(yo + v, vfmaq_f32(vld1q_f32(yo + v), sv, vq));
                }
            }
        } else
#endif
        {
            for (uint32_t k = 0; k < c->dk; k++) {
                float kk = khv[k];
                float qk = qh[k];
                float *Sk = S + (size_t)k * c->dv;
                for (uint32_t v = 0; v < c->dv; v++) {
                    float nv = Sk[v] * decay + kk * delta[v];
                    Sk[v] = nv;
                    yo[v] += nv * qk;
                }
            }
        }
        }
        qw4_rmsnorm_gated(yo, c->w_norm->ptr, c->w_norm->meta.dtype, c->z + vh * c->dv, c->dv, c->rms_eps, yo);
    }
}

static void run_deltanet_layer(Qw4Engine *e, int layer, const float *x_in, float *out) {
    const uint32_t H = e->hdr.hidden_size;
    const uint32_t nkh = e->hdr.linear_num_key_heads;
    const uint32_t nvh = e->hdr.linear_num_value_heads;
    const uint32_t dk  = e->hdr.linear_key_head_dim;
    const uint32_t dv  = e->hdr.linear_value_head_dim;
    const uint32_t kdim = nkh * dk;
    const uint32_t vdim = nvh * dv;
    const uint32_t conv_dim = kdim * 2U + vdim;
    const uint32_t K = e->hdr.linear_conv_kernel_dim;
    Qw4LayerState *st = &e->layer_states[layer];

    size_t need_floats = 2ULL * conv_dim + 2ULL * vdim + 4ULL * nvh + (size_t)conv_dim * K;
    if (e->sc_dn_cap < need_floats) {
        free(e->sc_dn);
        e->sc_dn = (float *)malloc(need_floats * sizeof(float));
        e->sc_dn_cap = e->sc_dn ? need_floats : 0;
    }
    float *raw_qkv = e->sc_dn;
    float *qkv     = raw_qkv + conv_dim;
    float *z       = qkv + conv_dim;
    float *a       = z + vdim;
    float *b       = a + nvh;
    float *cw      = b + nvh;
    float *alog    = cw + (size_t)conv_dim * K;
    float *dtbias  = alog + nvh;
    float *core_o  = dtbias + nvh;

    const Qw4TensorRef *w_qkv  = get_lref(e, 0, layer, LR_LIN_QKV);
    const Qw4TensorRef *w_z    = get_lref(e, 0, layer, LR_LIN_Z);
    const Qw4TensorRef *w_a    = get_lref(e, 0, layer, LR_LIN_A);
    const Qw4TensorRef *w_b    = get_lref(e, 0, layer, LR_LIN_B);
    const Qw4TensorRef *w_conv = get_lref(e, 0, layer, LR_LIN_CONV);
    const Qw4TensorRef *w_alog = get_lref(e, 0, layer, LR_LIN_ALOG);
    const Qw4TensorRef *w_dt   = get_lref(e, 0, layer, LR_LIN_DT);
    const Qw4TensorRef *w_norm = get_lref(e, 0, layer, LR_LIN_NORM);
    const Qw4TensorRef *w_out  = get_lref(e, 0, layer, LR_LIN_OUT);

    qw4_prof_set_cat(4);
    Qw4QuantX qx_in;
    qw4_quantize_x_g64(x_in, H, &qx_in);
    Qw4MatvecTask dn_tasks[4] = {
        { w_qkv->ptr, w_qkv->meta.dtype, conv_dim, raw_qkv, 0 },
        { w_z->ptr,   w_z->meta.dtype,   vdim,     z,       0 },
        { w_a->ptr,   w_a->meta.dtype,   nvh,      a,       0 },
        { w_b->ptr,   w_b->meta.dtype,   nvh,      b,       0 }
    };
    qw4_matvec_multi(dn_tasks, 4, H, x_in, &qx_in);
    qw4_dequant_row(w_conv->ptr, w_conv->meta.dtype, conv_dim * K, cw);
    qw4_dequant_row(w_alog->ptr, w_alog->meta.dtype, nvh, alog);
    qw4_dequant_row(w_dt->ptr,   w_dt->meta.dtype,   nvh, dtbias);

    /* Causal depthwise conv1d + SiLU */
    uint32_t hist_k = (K > 1U) ? (K - 1U) : 0U;
    for (uint32_t ch = 0; ch < conv_dim; ch++) {
        float acc = cw[ch * K + (K - 1U)] * raw_qkv[ch];
        for (uint32_t k = 0; k < hist_k; k++) {
            acc += cw[ch * K + k] * st->dn_conv_state[k * conv_dim + ch];
        }
        qkv[ch] = acc;
    }
    qw4_silu_vec(qkv, conv_dim);
    if (hist_k > 1U) {
        memmove(st->dn_conv_state, st->dn_conv_state + conv_dim,
                (hist_k - 1U) * conv_dim * sizeof(float));
    }
    if (hist_k > 0U) {
        memcpy(st->dn_conv_state + (hist_k - 1U) * conv_dim, raw_qkv, conv_dim * sizeof(float));
    }

    float *Q = qkv;
    float *Ke = qkv + kdim;
    float *V = qkv + 2U * kdim;
    uint32_t rep = nvh / nkh;
    float q_scale = 1.0f / sqrtf((float)dk);

    qw4_prof_set_cat(0);
    uint64_t pt_dn = qw4_prof_enabled() ? qw4_now_ns() : 0;
    DnHeadCtx dctx = {
        Q, Ke, V, z, a, b, alog, dtbias, core_o, st->dn_state, st->dn_state_f16, w_norm,
        nvh, rep, dk, dv, q_scale, e->hdr.rms_norm_eps, 0
    };
    qw4_parallel_for(dn_head_worker, &dctx);
    if (pt_dn) {
        uint64_t sb = st->dn_state_f16 ? sizeof(uint16_t) : sizeof(float);
        qw4_prof_add_cat(6, qw4_now_ns() - pt_dn, (uint64_t)nvh * dk * dv * sb);
    }

    qw4_prof_set_cat(4);
    qw4_matvec(w_out->ptr, w_out->meta.dtype, H, vdim, core_o, out);
    qw4_prof_set_cat(0);
}

typedef struct {
    const Qw4LayerState *st;
    uint32_t kv_dt;
    uint32_t max_ctx;
    size_t kv_stride;
    const uint32_t *sel_pos;
    uint32_t n_sel;
    float *sc_kv_k;
    float *sc_kv_v;
    atomic_uint next_si;
} QsaDqCtx;

static void qsa_dq_worker(void *vctx, int tid, int nt) {
    (void)tid; (void)nt;
    QsaDqCtx *c = (QsaDqCtx *)vctx;
    for (;;) {
        uint32_t si = atomic_fetch_add_explicit(&c->next_si, 1U, memory_order_relaxed);
        if (si >= c->n_sel) break;
        uint32_t p = c->sel_pos[si] % c->max_ctx;
        qw4_dequant_row(c->st->k_cache_q4 + (size_t)p * c->st->kv_row_bytes,
                        c->kv_dt, c->kv_stride, c->sc_kv_k + (size_t)si * c->kv_stride);
        qw4_dequant_row(c->st->v_cache_q4 + (size_t)p * c->st->kv_row_bytes,
                        c->kv_dt, c->kv_stride, c->sc_kv_v + (size_t)si * c->kv_stride);
    }
}

typedef struct {
    const float *q;
    const float *kv_k;
    const float *kv_v;
    const uint32_t *sel_pos;
    float *attn_out;
    float *scores_pool;
    uint32_t nh, n_rep, hd, n_sel;
    size_t kv_stride;
    float attn_scale;
    atomic_uint next_h;
} QsaHeadCtx;

static void qsa_head_worker(void *vctx, int tid, int nt) {
    (void)nt;
    QsaHeadCtx *c = (QsaHeadCtx *)vctx;
    float *scores = c->scores_pool + (size_t)tid * c->n_sel;
    for (;;) {
        uint32_t h = atomic_fetch_add_explicit(&c->next_h, 1U, memory_order_relaxed);
        if (h >= c->nh) break;
        uint32_t kh = h / c->n_rep;
        const float *qh = c->q + (size_t)h * c->hd;
        float mx = -1e30f;
        for (uint32_t si = 0; si < c->n_sel; si++) {
            const float *kk = c->kv_k + (size_t)si * c->kv_stride + (size_t)kh * c->hd;
            float d = 0.0f;
#if defined(__ARM_NEON) || defined(__aarch64__)
            float32x4_t acc = vdupq_n_f32(0.0f);
            uint32_t i = 0;
            for (; i + 4U <= c->hd; i += 4U) {
                acc = vfmaq_f32(acc, vld1q_f32(qh + i), vld1q_f32(kk + i));
            }
            d = vaddvq_f32(acc);
            for (; i < c->hd; i++) d += qh[i] * kk[i];
#else
            for (uint32_t i = 0; i < c->hd; i++) d += qh[i] * kk[i];
#endif
            float sc = d * c->attn_scale;
            scores[si] = sc;
            if (sc > mx) mx = sc;
        }
        double expsum = 0.0;
        for (uint32_t si = 0; si < c->n_sel; si++) {
            scores[si] = expf(scores[si] - mx);
            expsum += (double)scores[si];
        }
        float inv_sum = 1.0f / (float)expsum;
        float *ah = c->attn_out + (size_t)h * c->hd;
        for (uint32_t si = 0; si < c->n_sel; si++) {
            float prob = scores[si] * inv_sum;
            const float *vv = c->kv_v + (size_t)si * c->kv_stride + (size_t)kh * c->hd;
#if defined(__ARM_NEON) || defined(__aarch64__)
            float32x4_t vp = vdupq_n_f32(prob);
            uint32_t i = 0;
            for (; i + 4U <= c->hd; i += 4U) {
                vst1q_f32(ah + i, vfmaq_f32(vld1q_f32(ah + i), vp, vld1q_f32(vv + i)));
            }
            for (; i < c->hd; i++) ah[i] += prob * vv[i];
#else
            for (uint32_t i = 0; i < c->hd; i++) ah[i] += prob * vv[i];
#endif
        }
    }
}

static void run_qsa_attention_layer(Qw4Engine *e, int is_mtp, int layer, const float *x_in, float *out, uint32_t pos) {
    const uint32_t H = e->hdr.hidden_size;
    const uint32_t nh = e->hdr.num_attention_heads;
    const uint32_t nkv = e->hdr.num_key_value_heads;
    const uint32_t hd = e->hdr.head_dim;
    const uint32_t rdim = (uint32_t)((float)hd * e->hdr.partial_rotary_factor);
    const uint32_t inh = e->hdr.indexer_n_heads;
    const uint32_t ikvh = e->hdr.indexer_kv_heads;
    const uint32_t ihd = e->hdr.indexer_head_dim;
    const uint32_t cr = e->hdr.indexer_compress_ratio ? e->hdr.indexer_compress_ratio : 4U;
    Qw4LayerState *st = is_mtp ? &e->mtp_state : &e->layer_states[layer];

    const Qw4TensorRef *w_q   = get_lref(e, is_mtp, layer, LR_ATTN_Q);
    const Qw4TensorRef *w_k   = get_lref(e, is_mtp, layer, LR_ATTN_K);
    const Qw4TensorRef *w_v   = get_lref(e, is_mtp, layer, LR_ATTN_V);
    const Qw4TensorRef *w_o   = get_lref(e, is_mtp, layer, LR_ATTN_O);
    const Qw4TensorRef *w_qn  = get_lref(e, is_mtp, layer, LR_ATTN_QN);
    const Qw4TensorRef *w_kn  = get_lref(e, is_mtp, layer, LR_ATTN_KN);

    const Qw4TensorRef *w_iqk = get_lref(e, is_mtp, layer, LR_ATTN_IQK);
    const Qw4TensorRef *w_iqn = get_lref(e, is_mtp, layer, LR_ATTN_IQN);
    const Qw4TensorRef *w_ikn = get_lref(e, is_mtp, layer, LR_ATTN_IKN);

    uint32_t iq_len = inh * ihd;
    uint32_t ik_len = ikvh * ihd;
    size_t need_qsa = (size_t)nh * hd * 5ULL + (size_t)nkv * hd * 2ULL + iq_len + ik_len * 2ULL;
    if (e->sc_qsa_cap < need_qsa) {
        free(e->sc_qsa);
        e->sc_qsa = (float *)malloc(need_qsa * sizeof(float));
        e->sc_qsa_cap = e->sc_qsa ? need_qsa : 0;
    }
    float *qg       = e->sc_qsa;
    float *q        = qg + (size_t)nh * hd * 2ULL;
    float *g        = q + (size_t)nh * hd;
    float *attn_out = g + (size_t)nh * hd;
    float *k        = attn_out + (size_t)nh * hd;
    float *v        = k + (size_t)nkv * hd;
    float *iqk      = v + (size_t)nkv * hd;
    float *k_mean   = iqk + iq_len + ik_len;
    memset(attn_out, 0, (size_t)nh * hd * sizeof(float));

    qw4_prof_set_cat(4);
    Qw4QuantX qx_in;
    qw4_quantize_x_g64(x_in, H, &qx_in);
    Qw4MatvecTask qsa_tasks[4] = {
        { w_q->ptr,   w_q->meta.dtype,   (size_t)nh * hd * 2U, qg,  0 },
        { w_k->ptr,   w_k->meta.dtype,   (size_t)nkv * hd,     k,   0 },
        { w_v->ptr,   w_v->meta.dtype,   (size_t)nkv * hd,     v,   0 },
        { w_iqk->ptr, w_iqk->meta.dtype, iq_len + ik_len,      iqk, 0 }
    };
    qw4_matvec_multi(qsa_tasks, 4, H, x_in, &qx_in);

    for (uint32_t h = 0; h < nh; h++) {
        memcpy(q + (size_t)h * hd, qg + (size_t)h * 2U * hd,      hd * sizeof(float));
        memcpy(g + (size_t)h * hd, qg + (size_t)h * 2U * hd + hd, hd * sizeof(float));
        qw4_rmsnorm_1pw(q + (size_t)h * hd, w_qn->ptr, w_qn->meta.dtype, hd, hd, e->hdr.rms_norm_eps, q + (size_t)h * hd);
        apply_partial_rope(q + (size_t)h * hd, hd, rdim, e->cos_row, e->sin_row);
    }
    for (uint32_t kh = 0; kh < nkv; kh++) {
        qw4_rmsnorm_1pw(k + (size_t)kh * hd, w_kn->ptr, w_kn->meta.dtype, hd, hd, e->hdr.rms_norm_eps, k + (size_t)kh * hd);
        apply_partial_rope(k + (size_t)kh * hd, hd, rdim, e->cos_row, e->sin_row);
    }

    uint32_t kv_dt = (e->hdr.routed_quant_type == QW4_TYPE_FP16) ? QW4_TYPE_F32 : QW4_TYPE_Q4_G64;
    uint32_t slot = pos % e->max_ctx;
    if (kv_dt == QW4_TYPE_F32) {
        memcpy(st->k_cache_q4 + (size_t)slot * st->kv_row_bytes, k, (size_t)nkv * hd * sizeof(float));
        memcpy(st->v_cache_q4 + (size_t)slot * st->kv_row_bytes, v, (size_t)nkv * hd * sizeof(float));
    } else {
        qw4_quant_q4_g64(k, (size_t)nkv * hd, st->k_cache_q4 + (size_t)slot * st->kv_row_bytes);
        qw4_quant_q4_g64(v, (size_t)nkv * hd, st->v_cache_q4 + (size_t)slot * st->kv_row_bytes);
    }

    float *iq = iqk;
    float *ik = iqk + iq_len;
    for (uint32_t h = 0; h < inh; h++) {
        qw4_rmsnorm_1pw(iq + (size_t)h * ihd, w_iqn->ptr, w_iqn->meta.dtype, ihd, ihd, e->hdr.rms_norm_eps, iq + (size_t)h * ihd);
        apply_partial_rope(iq + (size_t)h * ihd, ihd, rdim, e->cos_row, e->sin_row);
    }

    uint32_t max_groups = (e->max_ctx / cr) + 2U;
    memcpy(st->idx_tail_k + (size_t)st->tail_len * ik_len, ik, ik_len * sizeof(float));
    memcpy(st->idx_tail_cos + (size_t)st->tail_len * rdim, e->cos_row, rdim * sizeof(float));
    memcpy(st->idx_tail_sin + (size_t)st->tail_len * rdim, e->sin_row, rdim * sizeof(float));
    st->tail_len++;

    if (st->tail_len == cr) {
        if (st->n_comp_groups < max_groups) {
            memset(k_mean, 0, ik_len * sizeof(float));
            for (uint32_t t = 0; t < cr; t++) {
                const float *src = st->idx_tail_k + (size_t)t * ik_len;
                for (uint32_t i = 0; i < ik_len; i++) k_mean[i] += src[i] / (float)cr;
            }
            float *k_comp = st->idx_k_comp + (size_t)st->n_comp_groups * ik_len;
            qw4_rmsnorm_1pw(k_mean, w_ikn->ptr, w_ikn->meta.dtype, ik_len, ihd, e->hdr.rms_norm_eps, k_comp);
            apply_partial_rope(k_comp, ihd, rdim, st->idx_tail_cos, st->idx_tail_sin);
            st->n_comp_groups++;
        }
        st->tail_len = 0;
    }

    uint64_t pt_qsa = qw4_prof_enabled() ? qw4_now_ns() : 0;
    uint32_t kv_len = pos + 1U;
    if (kv_len > e->max_ctx) kv_len = e->max_ctx;
    uint32_t sel_cap = kv_len + cr;
    typedef struct { float score; uint32_t gid; } GScore;
    if (e->sc_sel_cap < sel_cap) {
        free(e->sc_scores);
        free(e->sc_sel_pos);
        free(e->sc_gscore);
        e->sc_scores  = (float *)malloc((size_t)sel_cap * sizeof(float));
        e->sc_sel_pos = (uint32_t *)malloc((size_t)sel_cap * sizeof(uint32_t));
        e->sc_gscore  = malloc((size_t)max_groups * sizeof(GScore));
        e->sc_sel_cap = sel_cap;
    }
    uint32_t *sel_pos = e->sc_sel_pos;
    float *scores     = e->sc_scores;
    uint32_t n_sel = 0;
    uint32_t group_budget = e->hdr.indexer_budget / cr;

    if (st->n_comp_groups <= group_budget || e->hdr.indexer_budget == 0) {
        for (uint32_t t = 0; t < kv_len && n_sel < sel_cap; t++) sel_pos[n_sel++] = t;
    } else {
        uint32_t ng = st->n_comp_groups;
        GScore *gs = (GScore *)e->sc_gscore;
        float idx_scale = 1.0f / sqrtf((float)ihd);
        for (uint32_t gid = 0; gid < ng; gid++) {
            const float *ck = st->idx_k_comp + (size_t)gid * ik_len;
            float sum_relu = 0.0f;
            for (uint32_t h = 0; h < inh; h++) {
                const float *qh = iq + (size_t)h * ihd;
                float d = 0.0f;
                for (uint32_t i = 0; i < ihd; i++) d += qh[i] * ck[i];
                if (d > 0.0f) sum_relu += d;
            }
            gs[gid].score = sum_relu * idx_scale;
            gs[gid].gid = gid;
        }
        for (uint32_t i = 0; i < group_budget; i++) {
            uint32_t best = i;
            for (uint32_t j = i + 1; j < ng; j++) {
                if (gs[j].score > gs[best].score) best = j;
            }
            if (best != i) { GScore tmp = gs[i]; gs[i] = gs[best]; gs[best] = tmp; }
            for (uint32_t o = 0; o < cr; o++) {
                uint32_t p = gs[i].gid * cr + o;
                if (p < kv_len && n_sel < sel_cap) sel_pos[n_sel++] = p;
            }
        }
        for (uint32_t p = ng * cr; p < kv_len && n_sel < sel_cap; p++) sel_pos[n_sel++] = p;
    }

    /* Dequantize selected K and V rows ONCE across all GQA heads */
    size_t kv_stride = (size_t)nkv * hd;
    size_t need_kv = (size_t)(n_sel > 0 ? n_sel : 1U) * kv_stride;
    if (e->sc_kv_cap < need_kv) {
        free(e->sc_kv_k);
        free(e->sc_kv_v);
        e->sc_kv_k = (float *)malloc(need_kv * sizeof(float));
        e->sc_kv_v = (float *)malloc(need_kv * sizeof(float));
        e->sc_kv_cap = (e->sc_kv_k && e->sc_kv_v) ? need_kv : 0;
    }
    if (n_sel >= 16U) {
        QsaDqCtx dqctx = { st, kv_dt, e->max_ctx, kv_stride, sel_pos, n_sel, e->sc_kv_k, e->sc_kv_v, 0 };
        qw4_parallel_for(qsa_dq_worker, &dqctx);
    } else {
        for (uint32_t si = 0; si < n_sel; si++) {
            uint32_t p = sel_pos[si] % e->max_ctx;
            qw4_dequant_row(st->k_cache_q4 + (size_t)p * st->kv_row_bytes, kv_dt, kv_stride, e->sc_kv_k + (size_t)si * kv_stride);
            qw4_dequant_row(st->v_cache_q4 + (size_t)p * st->kv_row_bytes, kv_dt, kv_stride, e->sc_kv_v + (size_t)si * kv_stride);
        }
    }

    float attn_scale = 1.0f / sqrtf((float)hd);
    uint32_t n_rep = nh / nkv;
    if (n_sel > 0 && nh >= 4U && (size_t)n_sel * 16ULL <= 65536ULL) {
        float *scores_pool = (float *)malloc((size_t)n_sel * 16ULL * sizeof(float));
        if (scores_pool) {
            QsaHeadCtx hctx = { q, e->sc_kv_k, e->sc_kv_v, sel_pos, attn_out, scores_pool,
                                nh, n_rep, hd, n_sel, kv_stride, attn_scale, 0 };
            qw4_parallel_for(qsa_head_worker, &hctx);
            free(scores_pool);
        } else {
            for (uint32_t h = 0; h < nh; h++) {
                uint32_t kh = h / n_rep;
                const float *qh = q + (size_t)h * hd;
                float mx = -1e30f;
                for (uint32_t si = 0; si < n_sel; si++) {
                    const float *kk = e->sc_kv_k + (size_t)si * kv_stride + (size_t)kh * hd;
                    double d = 0.0;
                    for (uint32_t i = 0; i < hd; i++) d += (double)qh[i] * (double)kk[i];
                    float sc = (float)d * attn_scale;
                    scores[si] = sc;
                    if (sc > mx) mx = sc;
                }
                double expsum = 0.0;
                for (uint32_t si = 0; si < n_sel; si++) {
                    scores[si] = expf(scores[si] - mx);
                    expsum += (double)scores[si];
                }
                float inv_sum = 1.0f / (float)expsum;
                float *ah = attn_out + (size_t)h * hd;
                for (uint32_t si = 0; si < n_sel; si++) {
                    float prob = scores[si] * inv_sum;
                    const float *vv = e->sc_kv_v + (size_t)si * kv_stride + (size_t)kh * hd;
                    for (uint32_t i = 0; i < hd; i++) ah[i] += prob * vv[i];
                }
            }
        }
    } else {
        for (uint32_t h = 0; h < nh; h++) {
            uint32_t kh = h / n_rep;
            const float *qh = q + (size_t)h * hd;
            float mx = -1e30f;
            for (uint32_t si = 0; si < n_sel; si++) {
                const float *kk = e->sc_kv_k + (size_t)si * kv_stride + (size_t)kh * hd;
                double d = 0.0;
                for (uint32_t i = 0; i < hd; i++) d += (double)qh[i] * (double)kk[i];
                float sc = (float)d * attn_scale;
                scores[si] = sc;
                if (sc > mx) mx = sc;
            }
            double expsum = 0.0;
            for (uint32_t si = 0; si < n_sel; si++) {
                scores[si] = expf(scores[si] - mx);
                expsum += (double)scores[si];
            }
            float inv_sum = 1.0f / (float)expsum;
            float *ah = attn_out + (size_t)h * hd;
            for (uint32_t si = 0; si < n_sel; si++) {
                float prob = scores[si] * inv_sum;
                const float *vv = e->sc_kv_v + (size_t)si * kv_stride + (size_t)kh * hd;
                for (uint32_t i = 0; i < hd; i++) ah[i] += prob * vv[i];
            }
        }
    }

    qw4_sigmoid_vec(g, (size_t)nh * hd);
    for (size_t i = 0; i < (size_t)nh * hd; i++) {
        attn_out[i] *= g[i];
    }
    if (pt_qsa) {
        qw4_prof_add_cat(6, qw4_now_ns() - pt_qsa, (uint64_t)n_sel * kv_stride * 2ULL);
    }
    qw4_matvec(w_o->ptr, w_o->meta.dtype, H, (size_t)nh * hd, attn_out, out);
    qw4_prof_set_cat(0);
}

/* Parallel overlapped expert-miss I/O pool */
typedef struct {
    int fd;
    uint8_t *dst;
    uint64_t off;
    size_t len;
    int rc;
    int32_t lidx;
    int32_t slot;
} Qw4IoJob;

static struct {
    pthread_mutex_t mu;
    pthread_cond_t  cv_work;
    pthread_cond_t  cv_done;
    Qw4IoJob       *jobs;
    int             njobs;
    int             next;
    int             pending;
    int             nthreads;
    int             started;
    int             disabled;
} g_io = {
    PTHREAD_MUTEX_INITIALIZER, PTHREAD_COND_INITIALIZER, PTHREAD_COND_INITIALIZER,
    NULL, 0, 0, 0, 0, 0, 0
};

static void qw4_io_do_job(Qw4IoJob *j) {
    size_t done = 0;
    j->rc = 0;
    while (done < j->len) {
        ssize_t n = pread(j->fd, j->dst + done, j->len - done, (off_t)(j->off + done));
        if (n < 0) {
            if (errno == EINTR) continue;
            j->rc = -1;
            return;
        }
        if (n == 0) {
            j->rc = -1;
            return;
        }
        done += (size_t)n;
    }
}

static void *qw4_io_worker(void *arg) {
    (void)arg;
    pthread_mutex_lock(&g_io.mu);
    for (;;) {
        while (g_io.next >= g_io.njobs) {
            pthread_cond_wait(&g_io.cv_work, &g_io.mu);
        }
        Qw4IoJob *j = &g_io.jobs[g_io.next++];
        pthread_mutex_unlock(&g_io.mu);
        qw4_io_do_job(j);
        pthread_mutex_lock(&g_io.mu);
        if (--g_io.pending == 0) pthread_cond_broadcast(&g_io.cv_done);
    }
    return NULL;
}

static void qw4_io_init(void) {
    if (g_io.started) return;
    g_io.started = 1;
    const char *s = getenv("QW4_IO_THREADS");
#ifdef __APPLE__
    int n = s ? atoi(s) : 6;
#else
    int n = s ? atoi(s) : 4;
#endif
    if (n <= 0) { g_io.disabled = 1; return; }
    if (n > 8) n = 8;
    for (int i = 0; i < n; i++) {
        pthread_t th;
        if (pthread_create(&th, NULL, qw4_io_worker, NULL) != 0) break;
        pthread_detach(th);
        g_io.nthreads++;
    }
    if (g_io.nthreads == 0) g_io.disabled = 1;
}

static int issue_expert_loads(Qw4Engine *e, int is_mtp, int layer, const int32_t *top_ids,
                              uint32_t topk, Qw4IoJob *jobs) {
    qw4_io_init();
    if (g_io.disabled || e->exp_cache.all_resident || e->model_direct.fd < 0) return 0;
    uint32_t gl = is_mtp ? e->hdr.num_hidden_layers : (uint32_t)layer;
    if (gl >= e->exp_cache.num_layers) return 0;
    Qw4ExpertCache *c = &e->exp_cache;
    if (c->n_slots < topk + 1U) return 0;

    /* Pass 1: touch existing hits so none are evicted for this layer's misses */
    for (uint32_t k = 0; k < topk; k++) {
        if ((uint32_t)top_ids[k] >= c->num_experts) return 0;
        size_t lidx = (size_t)gl * c->num_experts + (size_t)top_ids[k];
        int32_t sid = c->lookup[lidx];
        if (sid >= 0) c->slots[sid].lru_tick = ++c->tick;
    }

    int nj = 0;
    for (uint32_t k = 0; k < topk; k++) {
        size_t lidx = (size_t)gl * c->num_experts + (size_t)top_ids[k];
        if (c->lookup[lidx] >= 0) continue;
        uint32_t victim = 0;
        uint64_t oldest = UINT64_MAX;
        for (uint32_t s = 0; s < c->n_slots; s++) {
            if (!c->slots[s].valid) { victim = s; break; }
            if (c->slots[s].lru_tick < oldest) { oldest = c->slots[s].lru_tick; victim = s; }
        }
        if (c->slots[victim].valid) {
            size_t old_lidx = (size_t)c->slots[victim].layer * c->num_experts + (size_t)c->slots[victim].expert;
            c->lookup[old_lidx] = -1;
        }
        c->misses++;
        c->hits--; /* cancelled when get_expert_ptr hits this populated slot */
        c->slots[victim].layer = (int32_t)gl;
        c->slots[victim].expert = top_ids[k];
        c->slots[victim].lru_tick = ++c->tick;
        c->slots[victim].valid = 1;
        c->lookup[lidx] = (int32_t)victim;
        jobs[nj].fd = e->model_direct.fd;
        jobs[nj].dst = c->pool + c->slots[victim].slot_offset;
        jobs[nj].off = e->hdr.routed_offset + (uint64_t)lidx * e->hdr.expert_stride_bytes;
        jobs[nj].len = (size_t)e->hdr.expert_stride_bytes;
        jobs[nj].rc = 0;
        jobs[nj].lidx = (int32_t)lidx;
        jobs[nj].slot = (int32_t)victim;
        nj++;
    }
    if (nj == 0) return 0;

    pthread_mutex_lock(&g_io.mu);
    g_io.jobs = jobs;
    g_io.njobs = nj;
    g_io.next = 0;
    g_io.pending = nj;
    pthread_cond_broadcast(&g_io.cv_work);
    pthread_mutex_unlock(&g_io.mu);
    return nj;
}

static void wait_expert_loads(Qw4Engine *e, Qw4IoJob *jobs, int nj) {
    if (nj <= 0) return;
    uint64_t t0 = qw4_now_ns();
    for (;;) {
        pthread_mutex_lock(&g_io.mu);
        if (g_io.next < g_io.njobs) {
            Qw4IoJob *j = &g_io.jobs[g_io.next++];
            pthread_mutex_unlock(&g_io.mu);
            qw4_io_do_job(j);
            pthread_mutex_lock(&g_io.mu);
            if (--g_io.pending == 0) pthread_cond_broadcast(&g_io.cv_done);
        }
        if (g_io.pending == 0) {
            pthread_mutex_unlock(&g_io.mu);
            break;
        }
        if (g_io.next >= g_io.njobs) pthread_cond_wait(&g_io.cv_done, &g_io.mu);
        int done = (g_io.pending == 0);
        pthread_mutex_unlock(&g_io.mu);
        if (done) break;
    }
    uint64_t wait_ns = qw4_now_ns() - t0;
    uint64_t bytes = 0;
    for (int i = 0; i < nj; i++) {
        if (jobs[i].rc != 0) {
            Qw4ExpertCache *c = &e->exp_cache;
            c->slots[jobs[i].slot].valid = 0;
            c->lookup[jobs[i].lidx] = -1;
        } else {
            bytes += jobs[i].len;
        }
    }
    qw4_prof_add_io(wait_ns, bytes, (uint64_t)nj);
}

static void run_moe_experts_chunked(Qw4Engine *e, const uint8_t * const *eptrs, const int *io_pend,
                                    int want_pend, uint32_t topk, const float *x_in, const Qw4QuantX *qx_in) {
    const uint32_t H = e->hdr.hidden_size;
    const uint32_t mi = e->hdr.moe_intermediate_size;
    const uint32_t qtype = e->hdr.routed_quant_type;
    const uint64_t gu_bytes = e->hdr.expert_gate_up_bytes;

    uint32_t act_k[32];
    int n_act = 0;
    for (uint32_t k = 0; k < topk && n_act < 32; k++) {
        if (io_pend && io_pend[k] != want_pend) continue;
        if (!eptrs[k]) continue;
        act_k[n_act++] = k;
    }
    if (n_act == 0) return;

    qw4_prof_set_cat(2);
    float *eg_buf = (float *)alloca((size_t)n_act * 2ULL * mi * sizeof(float));
    float *eh_buf = (float *)alloca((size_t)n_act * (size_t)mi * sizeof(float));
    size_t nb_mi = (mi + 63U) / 64U;
    int can_sdot_mi = ((qtype == QW4_TYPE_Q4_G64 || qtype == QW4_TYPE_Q1_G64) && (mi % 64U == 0U));
    int8_t *eh_xq   = can_sdot_mi ? (int8_t *)alloca((size_t)n_act * (size_t)mi) : NULL;
    float  *eh_xsc  = can_sdot_mi ? (float *)alloca((size_t)n_act * nb_mi * sizeof(float)) : NULL;
    float  *eh_xsum = can_sdot_mi ? (float *)alloca((size_t)n_act * nb_mi * sizeof(float)) : NULL;

    Qw4MatvecTask  gu_tasks[32];
    Qw4MatvecTaskX dn_tasks[32];
    for (int a = 0; a < n_act; a++) {
        gu_tasks[a].W = eptrs[act_k[a]];
        gu_tasks[a].dtype = qtype;
        gu_tasks[a].rows = 2U * mi;
        gu_tasks[a].out = eg_buf + (size_t)a * 2ULL * mi;
        gu_tasks[a].add_mode = 0;
    }
    qw4_matvec_multi(gu_tasks, n_act, H, x_in, qx_in);

    for (int a = 0; a < n_act; a++) {
        const float *eg_a = eg_buf + (size_t)a * 2ULL * mi;
        float *eh_a = eh_buf + (size_t)a * (size_t)mi;
        qw4_silu_mul_vec(eg_a, eg_a + mi, eh_a, mi);
        int8_t *xq_a   = can_sdot_mi ? (eh_xq + (size_t)a * (size_t)mi) : NULL;
        float  *xsc_a  = can_sdot_mi ? (eh_xsc + (size_t)a * nb_mi) : NULL;
        float  *xsum_a = can_sdot_mi ? (eh_xsum + (size_t)a * nb_mi) : NULL;
        if (can_sdot_mi) qw4_quantize_x_g64_buf(eh_a, mi, xq_a, xsc_a, xsum_a);

        dn_tasks[a].W = eptrs[act_k[a]] + gu_bytes;
        dn_tasks[a].dtype = qtype;
        dn_tasks[a].rows = H;
        dn_tasks[a].cols = mi;
        dn_tasks[a].x = eh_a;
        dn_tasks[a].xq = xq_a;
        dn_tasks[a].xsc = xsc_a;
        dn_tasks[a].xsum = xsum_a;
        dn_tasks[a].out = e->sc_moe_par + (size_t)act_k[a] * H;
        dn_tasks[a].add_mode = 0;
    }
    qw4_matvec_multi_x(dn_tasks, n_act);
    qw4_prof_set_cat(0);
}

static void run_moe_layer(Qw4Engine *e, int is_mtp, int layer, const float *x_in, float *out) {
    const uint32_t H = e->hdr.hidden_size;
    const uint32_t E = e->hdr.num_experts;
    const uint32_t topk = e->hdr.num_experts_per_tok;
    const uint32_t si = e->hdr.shared_expert_intermediate_size;

    const Qw4TensorRef *w_gate  = get_lref(e, is_mtp, layer, LR_MLP_GATE);
    const Qw4TensorRef *w_sgate = get_lref(e, is_mtp, layer, LR_MLP_SGATE);
    const Qw4TensorRef *w_sup   = get_lref(e, is_mtp, layer, LR_MLP_SUP);
    const Qw4TensorRef *w_sdn   = get_lref(e, is_mtp, layer, LR_MLP_SDN);
    const Qw4TensorRef *w_shg   = get_lref(e, is_mtp, layer, LR_MLP_SHG);

    Qw4QuantX qx_in;
    qw4_quantize_x_g64(x_in, H, &qx_in);

    float *r_probs = (float *)alloca((size_t)E * sizeof(float));
    qw4_matvec_preq(w_gate->ptr, w_gate->meta.dtype, E, H, x_in, &qx_in, r_probs, 0);
    qw4_softmax(r_probs, E);

    int32_t *top_ids = (int32_t *)alloca((size_t)topk * sizeof(int32_t));
    float   *top_w   = (float *)alloca((size_t)topk * sizeof(float));
    int     *used    = (int *)alloca((size_t)E * sizeof(int));
    memset(used, 0, (size_t)E * sizeof(int));
    for (uint32_t k = 0; k < topk; k++) {
        int best = -1;
        for (uint32_t ei = 0; ei < E; ei++) {
            if (!used[ei] && (best < 0 || r_probs[ei] > r_probs[best])) best = (int)ei;
        }
        used[best] = 1;
        top_ids[k] = best;
        top_w[k] = r_probs[best];
    }

    /* Adaptive tail routing under tight RAM: keep top min_k experts always + any tail experts already in cache */
    uint32_t eff_k = topk;
    if (!e->exp_cache.all_resident && !e->dsp_active && e->hdr.routed_quant_type != QW4_TYPE_FP16 && topk >= 6U) {
        static int min_k_cfg = -1;
        if (min_k_cfg < 0) {
            const char *me = getenv("QW4_MIN_EXPERTS");
            min_k_cfg = (me && atoi(me) > 0) ? atoi(me) : 0;
        }
        uint32_t mk = (uint32_t)min_k_cfg;
        if (mk > 0U && mk < topk) {
            uint32_t gl = is_mtp ? e->hdr.num_hidden_layers : (uint32_t)layer;
            uint32_t kept = 0;
            for (uint32_t k = 0; k < topk; k++) {
                int in_cache = (gl < e->exp_cache.num_layers && (uint32_t)top_ids[k] < e->exp_cache.num_experts &&
                                e->exp_cache.lookup[(size_t)gl * e->exp_cache.num_experts + (size_t)top_ids[k]] >= 0);
                if (k < mk || in_cache) {
                    top_ids[kept] = top_ids[k];
                    top_w[kept]   = top_w[k];
                    kept++;
                }
            }
            if (kept > 0) eff_k = kept;
        }
    }

    float wsum = 0.0f;
    for (uint32_t k = 0; k < eff_k; k++) wsum += top_w[k];
    if ((e->hdr.flags & 4U) && wsum > 0.0f) {
        for (uint32_t k = 0; k < eff_k; k++) top_w[k] /= wsum;
    }

    Qw4IoJob io_jobs[32];
    int n_io = (eff_k <= 32U) ? issue_expert_loads(e, is_mtp, layer, top_ids, eff_k, io_jobs) : 0;

    /* Shared expert + shared gate fused (overlapped with async miss I/O) */
    qw4_prof_set_cat(1);
    float *sg = (float *)alloca((size_t)si * sizeof(float));
    float *su = (float *)alloca((size_t)si * sizeof(float));
    float sh_logit = 0.0f;
    Qw4MatvecTask sh_tasks[3] = {
        { w_sgate->ptr, w_sgate->meta.dtype, si, sg,        0 },
        { w_sup->ptr,   w_sup->meta.dtype,   si, su,        0 },
        { w_shg->ptr,   w_shg->meta.dtype,   1,  &sh_logit, 0 }
    };
    qw4_matvec_multi(sh_tasks, 3, H, x_in, &qx_in);
    qw4_silu_mul_vec(sg, su, sg, si);
    qw4_matvec(w_sdn->ptr, w_sdn->meta.dtype, H, si, sg, out);
    qw4_prof_set_cat(0);

    float sh_scale = qw4_sigmoidf(sh_logit);
    {
        uint32_t i = 0;
#if defined(__ARM_NEON) || defined(__aarch64__)
        float32x4_t vsc = vdupq_n_f32(sh_scale);
        for (; i + 8U <= H; i += 8U) {
            vst1q_f32(out + i,      vmulq_f32(vld1q_f32(out + i),      vsc));
            vst1q_f32(out + i + 4U, vmulq_f32(vld1q_f32(out + i + 4U), vsc));
        }
#endif
        for (; i < H; i++) out[i] *= sh_scale;
    }

    /* Populate / lookup routed expert slots */
    const uint8_t **eptrs = (const uint8_t **)alloca((size_t)eff_k * sizeof(uint8_t *));
    uint64_t *eoffs = (uint64_t *)alloca((size_t)eff_k * sizeof(uint64_t));
    for (uint32_t k = 0; k < eff_k; k++) {
        int hit = 0;
        eptrs[k] = get_expert_ptr(e, is_mtp, layer, top_ids[k], &hit);
        eoffs[k] = eptrs[k] ? (uint64_t)(eptrs[k] - e->exp_cache.pool) : 0ULL;
    }

    int *io_pend = (int *)alloca((size_t)eff_k * sizeof(int));
    int n_pend = 0;
    for (uint32_t k = 0; k < eff_k; k++) {
        io_pend[k] = 0;
        uint32_t gl = is_mtp ? e->hdr.num_hidden_layers : (uint32_t)layer;
        int32_t lidx = (int32_t)((size_t)gl * e->exp_cache.num_experts + (size_t)top_ids[k]);
        for (int j = 0; j < n_io; j++) {
            if (io_jobs[j].lidx == lidx) { io_pend[k] = 1; n_pend++; break; }
        }
    }

#ifdef QW4_WITH_HEXAGON_V81
    if (e->dsp_active) {
        wait_expert_loads(e, io_jobs, n_io);
        n_io = 0;
        uint16_t *xin_h  = (uint16_t *)alloca((size_t)H * sizeof(uint16_t));
        uint16_t *xout_h = (uint16_t *)alloca((size_t)H * sizeof(uint16_t));
        for (uint32_t i = 0; i < H; i++) xin_h[i] = qw4_fp32_to_fp16(x_in[i]);
        if (qwen4_npu_run_moe_experts((remote_handle64)e->dsp_handle,
                                      eoffs, (int)eff_k,
                                      top_w, (int)eff_k, e->hdr.routed_quant_type,
                                      H, e->hdr.moe_intermediate_size, xin_h, (int)H, xout_h, (int)H) == AEE_SUCCESS) {
            for (uint32_t i = 0; i < H; i++) out[i] += qw4_fp16_to_fp32(xout_h[i]);
            return;
        }
    }
#endif

    /* Deterministic row-chunked routed experts across all cores */
    run_moe_experts_chunked(e, eptrs, n_io > 0 ? io_pend : NULL, 0, eff_k, x_in, &qx_in);
    if (n_io > 0) {
        wait_expert_loads(e, io_jobs, n_io);
        for (uint32_t q = 0; q < eff_k; q++) {
            if (!io_pend[q]) continue;
            uint32_t gl = is_mtp ? e->hdr.num_hidden_layers : (uint32_t)layer;
            if (e->exp_cache.lookup[(size_t)gl * e->exp_cache.num_experts + (size_t)top_ids[q]] < 0) {
                int hit = 0;
                eptrs[q] = get_expert_ptr(e, is_mtp, layer, top_ids[q], &hit);
            }
        }
        run_moe_experts_chunked(e, eptrs, io_pend, 1, eff_k, x_in, &qx_in);
    }
    for (uint32_t k = 0; k < eff_k; k++) {
        if (eptrs[k]) qw4_vec_add_scaled(out, e->sc_moe_par + (size_t)k * H, top_w[k], H);
    }
    (void)n_pend;
}

static int fetch_token_embedding(Qw4Engine *e, int32_t token_id, float *dst) {
    const Qw4TensorRef *emb = e->ref_embed;
    if (!emb) return -1;
    const uint32_t H = e->hdr.hidden_size;
    size_t rb = qw4_row_bytes(emb->meta.dtype, H);
    if ((uint32_t)token_id >= e->hdr.vocab_size) token_id = 0;
    uint64_t row_off = (uint64_t)(uint32_t)token_id * (uint64_t)rb;
    if (emb->ptr) {
        qw4_dequant_row(emb->ptr + row_off, emb->meta.dtype, H, dst);
        return 0;
    }
    uint8_t *tmp = (uint8_t *)alloca(rb);
    if (qw4_direct_pread(&e->model_direct, e->hdr.embed_offset + emb->meta.offset + row_off, rb, tmp) != 0) {
        return -1;
    }
    qw4_dequant_row(tmp, emb->meta.dtype, H, dst);
    return 0;
}

int qw4_host_fetch_embedding(Qw4Engine *e, int32_t token_id, float *dst) {
    return fetch_token_embedding(e, token_id, dst);
}

int qw4_host_run_ple(Qw4Engine *e, int layer, int32_t token_id, float *hyper) {
    return run_ple_layer(e, layer, token_id, hyper);
}

void qw4_host_compute_rope_sincos(uint32_t pos, uint32_t rotary_dim, float theta, float *cos_out, float *sin_out) {
    compute_rope_sincos(pos, rotary_dim, theta, cos_out, sin_out);
}

void qw4_host_qsa_finish(Qw4Engine *e, int is_mtp, int layer,
                         const float *qg, float *k, float *v, float *iqk,
                         float *attn_out, uint32_t pos) {
    const uint32_t nh = e->hdr.num_attention_heads;
    const uint32_t nkv = e->hdr.num_key_value_heads;
    const uint32_t hd = e->hdr.head_dim;
    const uint32_t rdim = (uint32_t)((float)hd * e->hdr.partial_rotary_factor);
    const uint32_t inh = e->hdr.indexer_n_heads;
    const uint32_t ikvh = e->hdr.indexer_kv_heads;
    const uint32_t ihd = e->hdr.indexer_head_dim;
    const uint32_t cr = e->hdr.indexer_compress_ratio ? e->hdr.indexer_compress_ratio : 4U;
    Qw4LayerState *st = is_mtp ? &e->mtp_state : &e->layer_states[layer];

    const Qw4TensorRef *w_qn  = get_lref(e, is_mtp, layer, LR_ATTN_QN);
    const Qw4TensorRef *w_kn  = get_lref(e, is_mtp, layer, LR_ATTN_KN);
    const Qw4TensorRef *w_iqn = get_lref(e, is_mtp, layer, LR_ATTN_IQN);
    const Qw4TensorRef *w_ikn = get_lref(e, is_mtp, layer, LR_ATTN_IKN);

    uint32_t iq_len = inh * ihd;
    uint32_t ik_len = ikvh * ihd;
    size_t need_qsa = (size_t)nh * hd * 2ULL + ik_len;
    if (e->sc_qsa_cap < need_qsa) {
        free(e->sc_qsa);
        e->sc_qsa = (float *)malloc(need_qsa * sizeof(float));
        e->sc_qsa_cap = e->sc_qsa ? need_qsa : 0;
    }
    float *q      = e->sc_qsa;
    float *g      = q + (size_t)nh * hd;
    float *k_mean = g + (size_t)nh * hd;
    memset(attn_out, 0, (size_t)nh * hd * sizeof(float));

    for (uint32_t h = 0; h < nh; h++) {
        memcpy(q + (size_t)h * hd, qg + (size_t)h * 2U * hd,      hd * sizeof(float));
        memcpy(g + (size_t)h * hd, qg + (size_t)h * 2U * hd + hd, hd * sizeof(float));
        qw4_rmsnorm_1pw(q + (size_t)h * hd, w_qn->ptr, w_qn->meta.dtype, hd, hd, e->hdr.rms_norm_eps, q + (size_t)h * hd);
        apply_partial_rope(q + (size_t)h * hd, hd, rdim, e->cos_row, e->sin_row);
    }
    for (uint32_t kh = 0; kh < nkv; kh++) {
        qw4_rmsnorm_1pw(k + (size_t)kh * hd, w_kn->ptr, w_kn->meta.dtype, hd, hd, e->hdr.rms_norm_eps, k + (size_t)kh * hd);
        apply_partial_rope(k + (size_t)kh * hd, hd, rdim, e->cos_row, e->sin_row);
    }

    uint32_t kv_dt = (e->hdr.routed_quant_type == QW4_TYPE_FP16) ? QW4_TYPE_F32 : QW4_TYPE_Q4_G64;
    uint32_t slot = pos % e->max_ctx;
    size_t kv_stride = (size_t)nkv * hd;
    if (kv_dt == QW4_TYPE_F32) {
        memcpy(st->k_cache_q4 + (size_t)slot * st->kv_row_bytes, k, kv_stride * sizeof(float));
        memcpy(st->v_cache_q4 + (size_t)slot * st->kv_row_bytes, v, kv_stride * sizeof(float));
    } else {
        qw4_quant_q4_g64(k, kv_stride, st->k_cache_q4 + (size_t)slot * st->kv_row_bytes);
        qw4_quant_q4_g64(v, kv_stride, st->v_cache_q4 + (size_t)slot * st->kv_row_bytes);
    }

    float *iq = iqk;
    float *ik = iqk + iq_len;
    for (uint32_t h = 0; h < inh; h++) {
        qw4_rmsnorm_1pw(iq + (size_t)h * ihd, w_iqn->ptr, w_iqn->meta.dtype, ihd, ihd, e->hdr.rms_norm_eps, iq + (size_t)h * ihd);
        apply_partial_rope(iq + (size_t)h * ihd, ihd, rdim, e->cos_row, e->sin_row);
    }

    uint32_t max_groups = (e->max_ctx / cr) + 2U;
    memcpy(st->idx_tail_k + (size_t)st->tail_len * ik_len, ik, ik_len * sizeof(float));
    if (rdim > 0) {
        memcpy(st->idx_tail_cos + (size_t)st->tail_len * rdim, e->cos_row, rdim * sizeof(float));
        memcpy(st->idx_tail_sin + (size_t)st->tail_len * rdim, e->sin_row, rdim * sizeof(float));
    }
    st->tail_len++;
    if (st->tail_len == cr) {
        if (st->n_comp_groups < max_groups) {
            memset(k_mean, 0, ik_len * sizeof(float));
            for (uint32_t t = 0; t < cr; t++) {
                const float *src = st->idx_tail_k + (size_t)t * ik_len;
                for (uint32_t i = 0; i < ik_len; i++) k_mean[i] += src[i] / (float)cr;
            }
            float *k_comp = st->idx_k_comp + (size_t)st->n_comp_groups * ik_len;
            qw4_rmsnorm_1pw(k_mean, w_ikn->ptr, w_ikn->meta.dtype, ik_len, ihd, e->hdr.rms_norm_eps, k_comp);
            apply_partial_rope(k_comp, ihd, rdim, st->idx_tail_cos, st->idx_tail_sin);
            st->n_comp_groups++;
        }
        st->tail_len = 0;
    }

    uint32_t kv_len = pos + 1U;
    if (kv_len > e->max_ctx) kv_len = e->max_ctx;
    uint32_t sel_cap = kv_len + cr;
    typedef struct { float score; uint32_t gid; } GScore;
    if (e->sc_sel_cap < sel_cap) {
        free(e->sc_scores); free(e->sc_sel_pos); free(e->sc_gscore);
        e->sc_scores  = (float *)malloc((size_t)sel_cap * sizeof(float));
        e->sc_sel_pos = (uint32_t *)malloc((size_t)sel_cap * sizeof(uint32_t));
        e->sc_gscore  = malloc((size_t)max_groups * sizeof(GScore));
        e->sc_sel_cap = sel_cap;
    }
    uint32_t *sel_pos = e->sc_sel_pos;
    float *scores = e->sc_scores;
    uint32_t n_sel = 0;
    uint32_t group_budget = e->hdr.indexer_budget / cr;
    if (st->n_comp_groups <= group_budget || e->hdr.indexer_budget == 0) {
        for (uint32_t t = 0; t < kv_len && n_sel < sel_cap; t++) sel_pos[n_sel++] = t;
    } else {
        uint32_t ng = st->n_comp_groups;
        GScore *gs = (GScore *)e->sc_gscore;
        float idx_scale = 1.0f / sqrtf((float)ihd);
        for (uint32_t gid = 0; gid < ng; gid++) {
            const float *ck = st->idx_k_comp + (size_t)gid * ik_len;
            float sum_relu = 0.0f;
            for (uint32_t h = 0; h < inh; h++) {
                const float *qh = iq + (size_t)h * ihd;
                float d = 0.0f;
                for (uint32_t i = 0; i < ihd; i++) d += qh[i] * ck[i];
                if (d > 0.0f) sum_relu += d;
            }
            gs[gid].score = sum_relu * idx_scale;
            gs[gid].gid = gid;
        }
        for (uint32_t i = 0; i < group_budget; i++) {
            uint32_t best = i;
            for (uint32_t j = i + 1; j < ng; j++) if (gs[j].score > gs[best].score) best = j;
            if (best != i) { GScore tmp = gs[i]; gs[i] = gs[best]; gs[best] = tmp; }
            for (uint32_t o = 0; o < cr; o++) {
                uint32_t p = gs[i].gid * cr + o;
                if (p < kv_len && n_sel < sel_cap) sel_pos[n_sel++] = p;
            }
        }
        for (uint32_t p = ng * cr; p < kv_len && n_sel < sel_cap; p++) sel_pos[n_sel++] = p;
    }

    size_t need_kv = (size_t)(n_sel > 0 ? n_sel : 1U) * kv_stride;
    if (e->sc_kv_cap < need_kv) {
        free(e->sc_kv_k); free(e->sc_kv_v);
        e->sc_kv_k = (float *)malloc(need_kv * sizeof(float));
        e->sc_kv_v = (float *)malloc(need_kv * sizeof(float));
        e->sc_kv_cap = (e->sc_kv_k && e->sc_kv_v) ? need_kv : 0;
    }
    if (n_sel >= 16U) {
        QsaDqCtx dqctx = { st, kv_dt, e->max_ctx, kv_stride, sel_pos, n_sel, e->sc_kv_k, e->sc_kv_v, 0 };
        qw4_parallel_for(qsa_dq_worker, &dqctx);
    } else {
        for (uint32_t si = 0; si < n_sel; si++) {
            uint32_t p = sel_pos[si] % e->max_ctx;
            qw4_dequant_row(st->k_cache_q4 + (size_t)p * st->kv_row_bytes, kv_dt, kv_stride, e->sc_kv_k + (size_t)si * kv_stride);
            qw4_dequant_row(st->v_cache_q4 + (size_t)p * st->kv_row_bytes, kv_dt, kv_stride, e->sc_kv_v + (size_t)si * kv_stride);
        }
    }

    float attn_scale = 1.0f / sqrtf((float)hd);
    uint32_t n_rep = nh / nkv;
    if (n_sel > 0 && nh >= 4U && (size_t)n_sel * 16ULL <= 65536ULL) {
        float *scores_pool = (float *)malloc((size_t)n_sel * 16ULL * sizeof(float));
        if (scores_pool) {
            QsaHeadCtx hctx = { q, e->sc_kv_k, e->sc_kv_v, sel_pos, attn_out, scores_pool,
                                nh, n_rep, hd, n_sel, kv_stride, attn_scale, 0 };
            qw4_parallel_for(qsa_head_worker, &hctx);
            free(scores_pool);
        } else {
            for (uint32_t h = 0; h < nh; h++) {
                uint32_t kh = h / n_rep;
                const float *qh = q + (size_t)h * hd;
                float mx = -1e30f;
                for (uint32_t si = 0; si < n_sel; si++) {
                    const float *kk = e->sc_kv_k + (size_t)si * kv_stride + (size_t)kh * hd;
                    double d = 0.0;
                    for (uint32_t i = 0; i < hd; i++) d += (double)qh[i] * (double)kk[i];
                    float sc = (float)d * attn_scale;
                    scores[si] = sc;
                    if (sc > mx) mx = sc;
                }
                double expsum = 0.0;
                for (uint32_t si = 0; si < n_sel; si++) {
                    scores[si] = expf(scores[si] - mx);
                    expsum += (double)scores[si];
                }
                float inv_sum = 1.0f / (float)expsum;
                float *ah = attn_out + (size_t)h * hd;
                for (uint32_t si = 0; si < n_sel; si++) {
                    float prob = scores[si] * inv_sum;
                    const float *vv = e->sc_kv_v + (size_t)si * kv_stride + (size_t)kh * hd;
                    for (uint32_t i = 0; i < hd; i++) ah[i] += prob * vv[i];
                }
            }
        }
    } else {
        for (uint32_t h = 0; h < nh; h++) {
            uint32_t kh = h / n_rep;
            const float *qh = q + (size_t)h * hd;
            float mx = -1e30f;
            for (uint32_t si = 0; si < n_sel; si++) {
                const float *kk = e->sc_kv_k + (size_t)si * kv_stride + (size_t)kh * hd;
                double d = 0.0;
                for (uint32_t i = 0; i < hd; i++) d += (double)qh[i] * (double)kk[i];
                float sc = (float)d * attn_scale;
                scores[si] = sc;
                if (sc > mx) mx = sc;
            }
            double expsum = 0.0;
            for (uint32_t si = 0; si < n_sel; si++) {
                scores[si] = expf(scores[si] - mx);
                expsum += (double)scores[si];
            }
            float inv_sum = 1.0f / (float)expsum;
            float *ah = attn_out + (size_t)h * hd;
            for (uint32_t si = 0; si < n_sel; si++) {
                float prob = scores[si] * inv_sum;
                const float *vv = e->sc_kv_v + (size_t)si * kv_stride + (size_t)kh * hd;
                for (uint32_t i = 0; i < hd; i++) ah[i] += prob * vv[i];
            }
        }
    }

    qw4_sigmoid_vec(g, (size_t)nh * hd);
    for (size_t i = 0; i < (size_t)nh * hd; i++) attn_out[i] *= g[i];
}

int qw4_host_prepare_moe(Qw4Engine *e, int is_mtp, int layer, const int32_t *top_ids,
                         void *io_jobs_buf, int *n_io_out,
                         uint64_t *eoffs_out, int *io_pend_out) {
    uint32_t topk = e->hdr.num_experts_per_tok;
    uint32_t gl = is_mtp ? e->hdr.num_hidden_layers : (uint32_t)layer;
    Qw4IoJob *jobs = (Qw4IoJob *)io_jobs_buf;
    int n_io = (topk <= 32U) ? issue_expert_loads(e, is_mtp, layer, top_ids, topk, jobs) : 0;
    *n_io_out = n_io;
    for (uint32_t k = 0; k < topk; k++) {
        int hit = 0;
        const uint8_t *ep = get_expert_ptr(e, is_mtp, layer, top_ids[k], &hit);
        eoffs_out[k] = ep ? (uint64_t)(ep - e->exp_cache.pool) : 0ULL;
        io_pend_out[k] = 0;
        int32_t lidx = (int32_t)((size_t)gl * e->exp_cache.num_experts + (size_t)top_ids[k]);
        for (int j = 0; j < n_io; j++) {
            if (jobs[j].lidx == lidx) { io_pend_out[k] = 1; break; }
        }
    }
    return 0;
}

void qw4_host_wait_moe(Qw4Engine *e, int is_mtp, int layer, const int32_t *top_ids,
                       void *io_jobs_buf, int n_io, const int *io_pend,
                       uint64_t *eoffs_out) {
    if (n_io <= 0) return;
    uint32_t gl = is_mtp ? e->hdr.num_hidden_layers : (uint32_t)layer;
    Qw4IoJob *jobs = (Qw4IoJob *)io_jobs_buf;
    wait_expert_loads(e, jobs, n_io);
    uint32_t topk = e->hdr.num_experts_per_tok;
    for (uint32_t q = 0; q < topk; q++) {
        if (!io_pend[q]) continue;
        if (e->exp_cache.lookup[(size_t)gl * e->exp_cache.num_experts + (size_t)top_ids[q]] < 0) {
            int hit = 0;
            const uint8_t *ep = get_expert_ptr(e, is_mtp, layer, top_ids[q], &hit);
            eoffs_out[q] = ep ? (uint64_t)(ep - e->exp_cache.pool) : 0ULL;
        }
    }
}

int qw4_host_prepare_moe_m2(Qw4Engine *e, int layer,
                            const int32_t *top_ids0, const float *top_w0,
                            const int32_t *top_ids1, const float *top_w1,
                            void *io_jobs_buf, int *n_io_out,
                            int32_t *u_ids_out, uint64_t *u_eoffs_out,
                            uint32_t *u_masks_out, float *u_w0_out, float *u_w1_out,
                            int *u_io_pend_out, int *n_u_out) {
    uint32_t topk = e->hdr.num_experts_per_tok;
    uint32_t n_u = 0;
    const int32_t *tids[2] = { top_ids0, top_ids1 };
    const float *tws[2] = { top_w0, top_w1 };
    for (int m = 0; m < 2; m++) {
        for (uint32_t k = 0; k < topk; k++) {
            int32_t id = tids[m][k];
            uint32_t found = n_u;
            for (uint32_t ui = 0; ui < n_u; ui++) {
                if (u_ids_out[ui] == id) { found = ui; break; }
            }
            if (found == n_u && n_u < 16U) {
                u_ids_out[n_u] = id;
                u_masks_out[n_u] = 0;
                u_w0_out[n_u] = 0.0f;
                u_w1_out[n_u] = 0.0f;
                n_u++;
            }
            if (found < 16U) {
                u_masks_out[found] |= (1U << m);
                if (m == 0) u_w0_out[found] += tws[m][k];
                else        u_w1_out[found] += tws[m][k];
            }
        }
    }
    *n_u_out = (int)n_u;
    Qw4IoJob *jobs = (Qw4IoJob *)io_jobs_buf;
    int n_io = (n_u <= 16U) ? issue_expert_loads(e, 0, layer, u_ids_out, n_u, jobs) : 0;
    *n_io_out = n_io;
    for (uint32_t ui = 0; ui < n_u; ui++) {
        int hit = 0;
        const uint8_t *ep = get_expert_ptr(e, 0, layer, u_ids_out[ui], &hit);
        u_eoffs_out[ui] = ep ? (uint64_t)(ep - e->exp_cache.pool) : 0ULL;
        u_io_pend_out[ui] = 0;
        int32_t lidx = (int32_t)((size_t)layer * e->exp_cache.num_experts + (size_t)u_ids_out[ui]);
        for (int j = 0; j < n_io; j++) {
            if (jobs[j].lidx == lidx) { u_io_pend_out[ui] = 1; break; }
        }
    }
    return 0;
}

void qw4_host_wait_moe_m2(Qw4Engine *e, int layer, const int32_t *u_ids, int n_u,
                          void *io_jobs_buf, int n_io, const int *u_io_pend,
                          uint64_t *u_eoffs_out) {
    if (n_io <= 0) return;
    Qw4IoJob *jobs = (Qw4IoJob *)io_jobs_buf;
    wait_expert_loads(e, jobs, n_io);
    for (int ui = 0; ui < n_u; ui++) {
        if (!u_io_pend[ui]) continue;
        if (e->exp_cache.lookup[(size_t)layer * e->exp_cache.num_experts + (size_t)u_ids[ui]] < 0) {
            int hit = 0;
            const uint8_t *ep = get_expert_ptr(e, 0, layer, u_ids[ui], &hit);
            u_eoffs_out[ui] = ep ? (uint64_t)(ep - e->exp_cache.pool) : 0ULL;
        }
    }
}

void qw4_host_save_engram_ple_snap(Qw4Engine *e, int snap_idx) {
    if (!e->has_engram) return;
    const size_t hcH = (size_t)e->hdr.hc_count * e->hdr.hidden_size;
    memcpy(e->mtp_engram_backup[snap_idx], e->engram.prev_tok, sizeof(e->engram.prev_tok));
    if (e->mtp_ple_backup && e->ple_conv_hist_len > 0) {
        memcpy(e->mtp_ple_backup + (size_t)snap_idx * e->ple_conv_hist_len * hcH,
               e->ple_conv_hist, e->ple_conv_hist_len * hcH * sizeof(float));
    }
}

int qw4_engine_step_ex(Qw4Engine *e, int32_t token_id, int compute_logits) {
    if (e->cur_pos >= e->max_ctx) return -1;
#ifdef QW4_WITH_METAL
    if (e->metal_active) return qw4_metal_step_ex(e, token_id, compute_logits);
#endif
    const uint32_t H = e->hdr.hidden_size;
    const uint32_t hc = e->hdr.hc_count;
    const uint32_t rdim = (uint32_t)((float)e->hdr.head_dim * e->hdr.partial_rotary_factor);
    uint32_t pos = e->cur_pos;

    float *embed = (float *)alloca((size_t)H * sizeof(float));
    if (fetch_token_embedding(e, token_id, embed) != 0) return -1;
    for (uint32_t c = 0; c < hc; c++) {
        memcpy(e->hyper + (size_t)c * H, embed, (size_t)H * sizeof(float));
    }

    if (rdim > 0) compute_rope_sincos(pos, rdim, e->hdr.rope_theta, e->cos_row, e->sin_row);

    float *inj = (float *)alloca((size_t)hc * sizeof(float));
    for (uint32_t l = 0; l < e->hdr.num_hidden_layers; l++) {
        if ((int32_t)l == e->hdr.ple_layer_idx && e->has_engram) {
            if (run_ple_layer(e, (int)l, token_id, e->hyper) != 0) return -1;
        }

        run_gated_residual(e, 0, (int)l, "attn_hyper_connection", e->hyper, e->hyper_norm, e->x_mixed, inj, 1);
        if (e->hdr.layer_types[l] == QW4_LAYER_LINEAR_ATTN) {
            run_deltanet_layer(e, (int)l, e->x_mixed, e->block_out);
        } else {
            run_qsa_attention_layer(e, 0, (int)l, e->x_mixed, e->block_out, pos);
        }
        for (uint32_t c = 0; c < hc; c++) {
            qw4_vec_add_scaled(e->hyper + (size_t)c * H, e->block_out, inj[c], H);
        }

        run_gated_residual(e, 0, (int)l, "mlp_hyper_connection", e->hyper, e->hyper_norm, e->x_mixed, inj, 1);
        run_moe_layer(e, 0, (int)l, e->x_mixed, e->moe_out);
        for (uint32_t c = 0; c < hc; c++) {
            qw4_vec_add_scaled(e->hyper + (size_t)c * H, e->moe_out, inj[c], H);
        }
    }

    if (e->mtp_last_hyper) memcpy(e->mtp_last_hyper, e->hyper, (size_t)hc * H * sizeof(float));
    run_gated_residual(e, -1, 0, "", e->hyper, e->hyper_norm, e->x_mixed, NULL, 0);
    memcpy(e->mtp_last_hidden, e->x_mixed, (size_t)H * sizeof(float));

    if (compute_logits) {
        const Qw4TensorRef *lm = e->ref_lm_head;
        qw4_prof_set_cat(3);
        qw4_matvec(lm->ptr, lm->meta.dtype, e->hdr.vocab_size, H, e->x_mixed, e->logits);
        qw4_prof_set_cat(0);
    }
    e->cur_pos++;
    return 0;
}

int qw4_engine_step(Qw4Engine *e, int32_t token_id) {
    return qw4_engine_step_ex(e, token_id, 1);
}

static int ensure_mtp_batch_buffers(Qw4Engine *e) {
    if (e->sc_mtp_logits && e->sc_batch_logits && (e->metal_active || e->mtp_dn_backup)) return 0;
    size_t H = e->hdr.hidden_size;
    size_t hcH = (size_t)e->hdr.hc_count * H;
    size_t V = e->hdr.vocab_size;
    uint32_t L = e->hdr.num_hidden_layers;
    const char *dn_env = getenv("QW4_DRAFT_N");
    size_t max_snaps = (dn_env && atoi(dn_env) > 1) ? 2ULL : 1ULL;
    if (!e->sc_mtp_logits) e->sc_mtp_logits = (float *)calloc(V, sizeof(float));
    if (!e->mtp_last_hyper_batch) e->mtp_last_hyper_batch = (float *)calloc(3ULL * hcH, sizeof(float));
    if (!e->sc_batch_logits) e->sc_batch_logits = (float *)calloc(3ULL * V, sizeof(float));
    if (!e->metal_active) {
        if (!e->sc_batch_hyper) e->sc_batch_hyper = (float *)calloc(3ULL * hcH, sizeof(float));
        if (!e->sc_batch_norm) e->sc_batch_norm = (float *)calloc(3ULL * hcH, sizeof(float));
        if (!e->sc_batch_mix) e->sc_batch_mix = (float *)calloc(3ULL * H, sizeof(float));
        if (!e->sc_batch_out) e->sc_batch_out = (float *)calloc(3ULL * H, sizeof(float));
        if (!e->sc_batch_moe) e->sc_batch_moe = (float *)calloc(3ULL * H, sizeof(float));
        if (!e->sc_batch_par) e->sc_batch_par = (float *)calloc(3ULL * 32ULL * H, sizeof(float));
        if (!e->mtp_dn_backup && e->total_dn_elems > 0) {
            e->mtp_dn_backup = (float *)calloc(max_snaps * e->total_dn_elems, sizeof(float));
        }
        if (!e->mtp_dn_conv_backup && e->total_dn_conv_elems > 0) {
            e->mtp_dn_conv_backup = (float *)calloc(max_snaps * e->total_dn_conv_elems, sizeof(float));
        }
    }
    if (!e->mtp_ple_backup && e->ple_conv_hist_len > 0) {
        e->mtp_ple_backup = (float *)calloc(max_snaps * e->ple_conv_hist_len * hcH, sizeof(float));
    }
    if (!e->mtp_qsa_backup) {
        size_t qcnt = (size_t)L + 1ULL;
        e->mtp_qsa_count = qcnt;
        e->mtp_qsa_snaps = max_snaps;
        Qw4QsaSnap *sn = (Qw4QsaSnap *)calloc(max_snaps * qcnt, sizeof(Qw4QsaSnap));
        e->mtp_qsa_backup = sn;
        uint32_t cr = e->hdr.indexer_compress_ratio ? e->hdr.indexer_compress_ratio : 4U;
        uint32_t ik_len = e->hdr.indexer_kv_heads * e->hdr.indexer_head_dim;
        uint32_t rdim = (uint32_t)((float)e->hdr.head_dim * e->hdr.partial_rotary_factor);
        for (size_t s = 0; s < max_snaps; s++) {
            for (size_t q = 0; q < qcnt; q++) {
                if (q < L && e->hdr.layer_types[q] != QW4_LAYER_FULL_ATTN) continue;
                Qw4QsaSnap *p = &sn[s * qcnt + q];
                p->tail_k   = (float *)calloc((size_t)cr * ik_len, sizeof(float));
                p->tail_cos = (float *)calloc((size_t)cr * (rdim ? rdim : 1U), sizeof(float));
                p->tail_sin = (float *)calloc((size_t)cr * (rdim ? rdim : 1U), sizeof(float));
            }
        }
    }
    if (!e->sc_mtp_logits || !e->sc_batch_logits || !e->mtp_qsa_backup ||
        (!e->metal_active && (!e->sc_batch_hyper || !e->sc_batch_par ||
                              (e->total_dn_elems > 0 && !e->mtp_dn_backup)))) {
        return -1;
    }
    return 0;
}

static void qsa_snap_save(const Qw4Engine *e, int snap_idx, uint32_t slot, const Qw4LayerState *st) {
    Qw4QsaSnap *sn = &((Qw4QsaSnap *)e->mtp_qsa_backup)[(size_t)snap_idx * e->mtp_qsa_count + slot];
    sn->n_comp_groups = st->n_comp_groups;
    sn->tail_len = st->tail_len;
    if (st->tail_len > 0) {
        uint32_t ik_len = e->hdr.indexer_kv_heads * e->hdr.indexer_head_dim;
        uint32_t rdim = (uint32_t)((float)e->hdr.head_dim * e->hdr.partial_rotary_factor);
        memcpy(sn->tail_k,   st->idx_tail_k,   (size_t)st->tail_len * ik_len * sizeof(float));
        if (rdim > 0) {
            memcpy(sn->tail_cos, st->idx_tail_cos, (size_t)st->tail_len * rdim * sizeof(float));
            memcpy(sn->tail_sin, st->idx_tail_sin, (size_t)st->tail_len * rdim * sizeof(float));
        }
    }
}

void qw4_host_qsa_snap_save(const Qw4Engine *e, int snap_idx, uint32_t slot, int is_mtp) {
    const Qw4LayerState *st = is_mtp ? &e->mtp_state : &e->layer_states[slot];
    qsa_snap_save(e, snap_idx, slot, st);
}

static void qsa_snap_restore(const Qw4Engine *e, int snap_idx, uint32_t slot, Qw4LayerState *st) {
    const Qw4QsaSnap *sn = &((const Qw4QsaSnap *)e->mtp_qsa_backup)[(size_t)snap_idx * e->mtp_qsa_count + slot];
    st->n_comp_groups = sn->n_comp_groups;
    st->tail_len = sn->tail_len;
    if (sn->tail_len > 0) {
        uint32_t ik_len = e->hdr.indexer_kv_heads * e->hdr.indexer_head_dim;
        uint32_t rdim = (uint32_t)((float)e->hdr.head_dim * e->hdr.partial_rotary_factor);
        memcpy(st->idx_tail_k,   sn->tail_k,   (size_t)sn->tail_len * ik_len * sizeof(float));
        if (rdim > 0) {
            memcpy(st->idx_tail_cos, sn->tail_cos, (size_t)sn->tail_len * rdim * sizeof(float));
            memcpy(st->idx_tail_sin, sn->tail_sin, (size_t)sn->tail_len * rdim * sizeof(float));
        }
    }
}

static void run_gated_residual_batch(const Qw4Engine *e, int is_mtp, int layer, const char *prefix,
                                     const float * const hypers[3], float * const norms[3],
                                     float * const mixes[3], float * const injs[3],
                                     int use_combine, int M) {
    if (M <= 1) {
        run_gated_residual(e, is_mtp, layer, prefix, hypers[0], norms[0], mixes[0], injs ? injs[0] : NULL, use_combine);
        return;
    }
    const uint32_t H = e->hdr.hidden_size;
    const uint32_t hc = e->hdr.hc_count;
    const uint32_t hcH = hc * H;
    const uint32_t lr = e->hdr.hc_lowrank;

    const Qw4TensorRef *t_norm = NULL, *t_down = NULL, *t_up = NULL, *t_inj = NULL;
    if (is_mtp < 0) {
        t_norm = e->ref_hc_norm;
        t_down = e->ref_hc_down;
        t_up   = e->ref_hc_up;
    } else {
        int is_mlp = (prefix && prefix[0] == 'm');
        t_norm = get_lref(e, is_mtp, layer, is_mlp ? LR_MLP_HC_NORM : LR_ATTN_HC_NORM);
        t_down = get_lref(e, is_mtp, layer, is_mlp ? LR_MLP_HC_DOWN : LR_ATTN_HC_DOWN);
        t_up   = get_lref(e, is_mtp, layer, is_mlp ? LR_MLP_HC_UP   : LR_ATTN_HC_UP);
        if (use_combine) t_inj = get_lref(e, is_mtp, layer, is_mlp ? LR_MLP_HC_INJ : LR_ATTN_HC_INJ);
    }

    qw4_prof_set_cat(5);
    Qw4QuantX qxs[3];
    float low_buf[3][512];
    float *lows[3];
    float *ups[3];
    for (int m = 0; m < M; m++) {
        qw4_rmsnorm_1pw(hypers[m], t_norm->ptr, t_norm->meta.dtype, hcH, H, e->hdr.rms_norm_eps, norms[m]);
        qw4_quantize_x_g64(norms[m], hcH, &qxs[m]);
        lows[m] = low_buf[m];
        ups[m] = (float *)alloca((size_t)hcH * sizeof(float));
    }
    qw4_matvec_batch(t_down->ptr, t_down->meta.dtype, lr, hcH, (const float * const *)norms, qxs, M, lows, 0);
    for (int m = 0; m < M; m++) {
        for (uint32_t r = 0; r < lr; r++) lows[m][r] = qw4_siluf(lows[m][r] / (float)hc);
    }
    qw4_matvec_batch(t_up->ptr, t_up->meta.dtype, hcH, lr, (const float * const *)lows, NULL, M, ups, 0);

    float inv_hc = 1.0f / (float)hc;
    for (int m = 0; m < M; m++) {
        qw4_sigmoid_vec(ups[m], hcH);
        memset(mixes[m], 0, (size_t)H * sizeof(float));
        for (uint32_t c = 0; c < hc; c++) {
            const float *w_c = ups[m] + (size_t)c * H;
            const float *h_c = norms[m] + (size_t)c * H;
            size_t i = 0;
#if defined(__ARM_NEON) || defined(__aarch64__)
            float32x4_t vinv = vdupq_n_f32(inv_hc);
            for (; i + 4 <= H; i += 4) {
                float32x4_t mv = vmulq_f32(vmulq_f32(vld1q_f32(w_c + i), vld1q_f32(h_c + i)), vinv);
                vst1q_f32(mixes[m] + i, vaddq_f32(vld1q_f32(mixes[m] + i), mv));
            }
#endif
            for (; i < H; i++) mixes[m][i] += w_c[i] * h_c[i] * inv_hc;
        }
    }
    if (use_combine && t_inj && injs) {
        qw4_matvec_batch(t_inj->ptr, t_inj->meta.dtype, hc, hcH, (const float * const *)norms, NULL, M, injs, 0);
        for (int m = 0; m < M; m++) {
            for (uint32_t c = 0; c < hc; c++) injs[m][c] = 2.0f * qw4_sigmoidf(injs[m][c] * inv_hc);
        }
    }
    qw4_prof_set_cat(0);
}

typedef struct {
    float *qkv[3], *z[3], *a[3], *b[3], *core_o[3];
    float *alog, *dtbias;
    float *dn_state;
    float *dn_bak[2];
    const Qw4TensorRef *w_norm;
    uint32_t nvh, rep, dk, dv;
    size_t kdim;
    float q_scale, rms_eps;
    int M;
    atomic_uint next_vh;
} DnBatchCtx;

static void dn_head_worker_batch(void *vctx, int tid, int nt) {
    (void)tid; (void)nt;
    DnBatchCtx *c = (DnBatchCtx *)vctx;
    for (;;) {
        uint32_t vh = atomic_fetch_add_explicit(&c->next_vh, 1U, memory_order_relaxed);
        if (vh >= c->nvh) break;
        uint32_t kh = vh / c->rep;
        size_t head_elems = (size_t)c->dk * c->dv;
        float *S = c->dn_state + (size_t)vh * head_elems;

        for (int m = 0; m < c->M; m++) {
            const float *Q  = c->qkv[m];
            const float *Ke = c->qkv[m] + c->kdim;
            const float *V  = c->qkv[m] + 2ULL * c->kdim;
            float qh[256], khv[256];
            memcpy(qh,  Q  + kh * c->dk, c->dk * sizeof(float));
            memcpy(khv, Ke + kh * c->dk, c->dk * sizeof(float));
            qw4_l2norm_vec(qh, c->dk, 1e-6f);
            qw4_l2norm_vec(khv, c->dk, 1e-6f);
            for (uint32_t i = 0; i < c->dk; i++) qh[i] *= c->q_scale;

            const float *vhp = V + vh * c->dv;
            float beta = qw4_sigmoidf(c->b[m][vh]);
            float g_dec = -expf(c->alog[vh]) * qw4_softplusf(c->a[m][vh] + c->dtbias[vh]);
            float decay = expf(g_dec);

            float kv_mem[256] = {0};
#if defined(__ARM_NEON) || defined(__aarch64__)
            if ((c->dv & 3U) == 0U) {
                for (uint32_t k = 0; k < c->dk; k++) {
                    float32x4_t vk = vdupq_n_f32(khv[k] * decay);
                    const float *Sk = S + (size_t)k * c->dv;
                    for (uint32_t v = 0; v < c->dv; v += 4) {
                        vst1q_f32(kv_mem + v, vfmaq_f32(vld1q_f32(kv_mem + v), vld1q_f32(Sk + v), vk));
                    }
                }
            } else
#endif
            {
                for (uint32_t k = 0; k < c->dk; k++) {
                    float kd = khv[k] * decay;
                    const float *Sk = S + (size_t)k * c->dv;
                    for (uint32_t v = 0; v < c->dv; v++) {
                        kv_mem[v] += Sk[v] * kd;
                    }
                }
            }
            float delta[256];
            for (uint32_t v = 0; v < c->dv; v++) delta[v] = (vhp[v] - kv_mem[v]) * beta;

            float *yo = c->core_o[m] + vh * c->dv;
            memset(yo, 0, c->dv * sizeof(float));
#if defined(__ARM_NEON) || defined(__aarch64__)
            if ((c->dv & 3U) == 0U) {
                float32x4_t vdec = vdupq_n_f32(decay);
                for (uint32_t k = 0; k < c->dk; k++) {
                    float32x4_t vk = vdupq_n_f32(khv[k]);
                    float32x4_t vq = vdupq_n_f32(qh[k]);
                    float *Sk = S + (size_t)k * c->dv;
                    for (uint32_t v = 0; v < c->dv; v += 4) {
                        float32x4_t sv = vfmaq_f32(vmulq_f32(vld1q_f32(Sk + v), vdec), vk, vld1q_f32(delta + v));
                        vst1q_f32(Sk + v, sv);
                        vst1q_f32(yo + v, vfmaq_f32(vld1q_f32(yo + v), sv, vq));
                    }
                }
            } else
#endif
            {
                for (uint32_t k = 0; k < c->dk; k++) {
                    float kk = khv[k], qk = qh[k];
                    float *Sk = S + (size_t)k * c->dv;
                    for (uint32_t v = 0; v < c->dv; v++) {
                        float nv = Sk[v] * decay + kk * delta[v];
                        Sk[v] = nv;
                        yo[v] += nv * qk;
                    }
                }
            }
            qw4_rmsnorm_gated(yo, c->w_norm->ptr, c->w_norm->meta.dtype, c->z[m] + vh * c->dv, c->dv, c->rms_eps, yo);
            if (m < c->M - 1 && c->dn_bak[m]) {
                memcpy(c->dn_bak[m] + (size_t)vh * head_elems, S, head_elems * sizeof(float));
            }
        }
    }
}

static void run_deltanet_layer_batch(Qw4Engine *e, int layer, size_t dn_off, size_t conv_off,
                                     const float * const x_ins[3], float * const outs[3], int M) {
    const uint32_t H = e->hdr.hidden_size;
    const uint32_t nkh = e->hdr.linear_num_key_heads;
    const uint32_t nvh = e->hdr.linear_num_value_heads;
    const uint32_t dk  = e->hdr.linear_key_head_dim;
    const uint32_t dv  = e->hdr.linear_value_head_dim;
    const uint32_t kdim = nkh * dk;
    const uint32_t vdim = nvh * dv;
    const uint32_t conv_dim = kdim * 2U + vdim;
    const uint32_t K = e->hdr.linear_conv_kernel_dim;
    Qw4LayerState *st = &e->layer_states[layer];

    size_t per_m = 2ULL * conv_dim + 2ULL * vdim + 2ULL * nvh;
    size_t need_floats = (size_t)M * per_m + (size_t)conv_dim * K + 2ULL * nvh;
    if (e->sc_dn_cap < need_floats) {
        free(e->sc_dn);
        e->sc_dn = (float *)malloc(need_floats * sizeof(float));
        e->sc_dn_cap = e->sc_dn ? need_floats : 0;
    }
    float *raw_qkvs[3], *qkvs[3], *zs[3], *as[3], *bs[3], *core_os[3];
    float *base = e->sc_dn;
    for (int m = 0; m < M; m++) {
        raw_qkvs[m] = base;                  base += conv_dim;
        qkvs[m]     = base;                  base += conv_dim;
        zs[m]       = base;                  base += vdim;
        core_os[m]  = base;                  base += vdim;
        as[m]       = base;                  base += nvh;
        bs[m]       = base;                  base += nvh;
    }
    float *cw     = base; base += (size_t)conv_dim * K;
    float *alog   = base; base += nvh;
    float *dtbias = base;

    const Qw4TensorRef *w_qkv  = get_lref(e, 0, layer, LR_LIN_QKV);
    const Qw4TensorRef *w_z    = get_lref(e, 0, layer, LR_LIN_Z);
    const Qw4TensorRef *w_a    = get_lref(e, 0, layer, LR_LIN_A);
    const Qw4TensorRef *w_b    = get_lref(e, 0, layer, LR_LIN_B);
    const Qw4TensorRef *w_conv = get_lref(e, 0, layer, LR_LIN_CONV);
    const Qw4TensorRef *w_alog = get_lref(e, 0, layer, LR_LIN_ALOG);
    const Qw4TensorRef *w_dt   = get_lref(e, 0, layer, LR_LIN_DT);
    const Qw4TensorRef *w_norm = get_lref(e, 0, layer, LR_LIN_NORM);
    const Qw4TensorRef *w_out  = get_lref(e, 0, layer, LR_LIN_OUT);

    qw4_prof_set_cat(4);
    Qw4QuantX qxs[3];
    for (int m = 0; m < M; m++) qw4_quantize_x_g64(x_ins[m], H, &qxs[m]);
    qw4_matvec_batch(w_qkv->ptr, w_qkv->meta.dtype, conv_dim, H, x_ins, qxs, M, raw_qkvs, 0);
    qw4_matvec_batch(w_z->ptr,   w_z->meta.dtype,   vdim,     H, x_ins, qxs, M, zs,       0);
    qw4_matvec_batch(w_a->ptr,   w_a->meta.dtype,   nvh,      H, x_ins, qxs, M, as,       0);
    qw4_matvec_batch(w_b->ptr,   w_b->meta.dtype,   nvh,      H, x_ins, qxs, M, bs,       0);
    qw4_dequant_row(w_conv->ptr, w_conv->meta.dtype, conv_dim * K, cw);
    qw4_dequant_row(w_alog->ptr, w_alog->meta.dtype, nvh, alog);
    qw4_dequant_row(w_dt->ptr,   w_dt->meta.dtype,   nvh, dtbias);

    uint32_t hist_k = (K > 1U) ? (K - 1U) : 0U;
    for (int m = 0; m < M; m++) {
        for (uint32_t ch = 0; ch < conv_dim; ch++) {
            float acc = cw[ch * K + (K - 1U)] * raw_qkvs[m][ch];
            for (uint32_t k = 0; k < hist_k; k++) {
                acc += cw[ch * K + k] * st->dn_conv_state[k * conv_dim + ch];
            }
            qkvs[m][ch] = acc;
        }
        qw4_silu_vec(qkvs[m], conv_dim);
        if (hist_k > 1U) {
            memmove(st->dn_conv_state, st->dn_conv_state + conv_dim,
                    (hist_k - 1U) * conv_dim * sizeof(float));
        }
        if (hist_k > 0U) {
            memcpy(st->dn_conv_state + (hist_k - 1U) * conv_dim, raw_qkvs[m], conv_dim * sizeof(float));
            if (m < M - 1 && e->mtp_dn_conv_backup) {
                memcpy(e->mtp_dn_conv_backup + (size_t)m * e->total_dn_conv_elems + conv_off,
                       st->dn_conv_state, hist_k * conv_dim * sizeof(float));
            }
        }
    }

    qw4_prof_set_cat(0);
    uint64_t pt_dn = qw4_prof_enabled() ? qw4_now_ns() : 0;
    DnBatchCtx dctx;
    memset(&dctx, 0, sizeof(dctx));
    for (int m = 0; m < M; m++) {
        dctx.qkv[m] = qkvs[m]; dctx.z[m] = zs[m]; dctx.a[m] = as[m]; dctx.b[m] = bs[m];
        dctx.core_o[m] = core_os[m];
    }
    for (int m = 0; m < M - 1 && m < 2; m++) {
        dctx.dn_bak[m] = e->mtp_dn_backup ? (e->mtp_dn_backup + (size_t)m * e->total_dn_elems + dn_off) : NULL;
    }
    dctx.alog = alog; dctx.dtbias = dtbias; dctx.dn_state = st->dn_state;
    dctx.w_norm = w_norm; dctx.nvh = nvh; dctx.rep = nvh / nkh; dctx.dk = dk; dctx.dv = dv;
    dctx.kdim = kdim; dctx.q_scale = 1.0f / sqrtf((float)dk); dctx.rms_eps = e->hdr.rms_norm_eps;
    dctx.M = M;
    qw4_parallel_for(dn_head_worker_batch, &dctx);
    if (pt_dn) qw4_prof_add_cat(6, qw4_now_ns() - pt_dn, (uint64_t)nvh * dk * dv * sizeof(float));

    qw4_prof_set_cat(4);
    qw4_matvec_batch(w_out->ptr, w_out->meta.dtype, H, vdim, (const float * const *)core_os, NULL, M, outs, 0);
    qw4_prof_set_cat(0);
}

static void run_qsa_attention_layer_batch(Qw4Engine *e, int layer, const float * const x_ins[3],
                                          float * const outs[3], uint32_t pos0, int M) {
    const uint32_t H = e->hdr.hidden_size;
    const uint32_t nh = e->hdr.num_attention_heads;
    const uint32_t nkv = e->hdr.num_key_value_heads;
    const uint32_t hd = e->hdr.head_dim;
    const uint32_t rdim = (uint32_t)((float)hd * e->hdr.partial_rotary_factor);
    const uint32_t inh = e->hdr.indexer_n_heads;
    const uint32_t ikvh = e->hdr.indexer_kv_heads;
    const uint32_t ihd = e->hdr.indexer_head_dim;
    const uint32_t cr = e->hdr.indexer_compress_ratio ? e->hdr.indexer_compress_ratio : 4U;
    Qw4LayerState *st = &e->layer_states[layer];

    const Qw4TensorRef *w_q   = get_lref(e, 0, layer, LR_ATTN_Q);
    const Qw4TensorRef *w_k   = get_lref(e, 0, layer, LR_ATTN_K);
    const Qw4TensorRef *w_v   = get_lref(e, 0, layer, LR_ATTN_V);
    const Qw4TensorRef *w_o   = get_lref(e, 0, layer, LR_ATTN_O);
    const Qw4TensorRef *w_qn  = get_lref(e, 0, layer, LR_ATTN_QN);
    const Qw4TensorRef *w_kn  = get_lref(e, 0, layer, LR_ATTN_KN);
    const Qw4TensorRef *w_iqk = get_lref(e, 0, layer, LR_ATTN_IQK);
    const Qw4TensorRef *w_iqn = get_lref(e, 0, layer, LR_ATTN_IQN);
    const Qw4TensorRef *w_ikn = get_lref(e, 0, layer, LR_ATTN_IKN);

    uint32_t iq_len = inh * ihd;
    uint32_t ik_len = ikvh * ihd;
    size_t per_m = (size_t)nh * hd * 5ULL + (size_t)nkv * hd * 2ULL + iq_len + ik_len;
    size_t need_qsa = (size_t)M * per_m + ik_len;
    if (e->sc_qsa_cap < need_qsa) {
        free(e->sc_qsa);
        e->sc_qsa = (float *)malloc(need_qsa * sizeof(float));
        e->sc_qsa_cap = e->sc_qsa ? need_qsa : 0;
    }
    float *qgs[3], *qs[3], *gs[3], *attn_outs[3], *ks[3], *vs[3], *iqks[3];
    float *base = e->sc_qsa;
    for (int m = 0; m < M; m++) {
        qgs[m]       = base; base += (size_t)nh * hd * 2ULL;
        qs[m]        = base; base += (size_t)nh * hd;
        gs[m]        = base; base += (size_t)nh * hd;
        attn_outs[m] = base; base += (size_t)nh * hd;
        ks[m]        = base; base += (size_t)nkv * hd;
        vs[m]        = base; base += (size_t)nkv * hd;
        iqks[m]      = base; base += iq_len + ik_len;
        memset(attn_outs[m], 0, (size_t)nh * hd * sizeof(float));
    }
    float *k_mean = base;

    qw4_prof_set_cat(4);
    Qw4QuantX qxs[3];
    for (int m = 0; m < M; m++) qw4_quantize_x_g64(x_ins[m], H, &qxs[m]);
    qw4_matvec_batch(w_q->ptr,   w_q->meta.dtype,   (size_t)nh * hd * 2U, H, x_ins, qxs, M, qgs,  0);
    qw4_matvec_batch(w_k->ptr,   w_k->meta.dtype,   (size_t)nkv * hd,     H, x_ins, qxs, M, ks,   0);
    qw4_matvec_batch(w_v->ptr,   w_v->meta.dtype,   (size_t)nkv * hd,     H, x_ins, qxs, M, vs,   0);
    qw4_matvec_batch(w_iqk->ptr, w_iqk->meta.dtype, iq_len + ik_len,      H, x_ins, qxs, M, iqks, 0);

    float cos_b[3][256], sin_b[3][256];
    uint32_t kv_dt = (e->hdr.routed_quant_type == QW4_TYPE_FP16) ? QW4_TYPE_F32 : QW4_TYPE_Q4_G64;
    uint32_t max_groups = (e->max_ctx / cr) + 2U;
    uint32_t group_budget = e->hdr.indexer_budget / cr;
    typedef struct { float score; uint32_t gid; } GScore;
    size_t kv_stride = (size_t)nkv * hd;
    float attn_scale = 1.0f / sqrtf((float)hd);
    uint32_t n_rep = nh / nkv;

    for (int m = 0; m < M; m++) {
        uint32_t pos = pos0 + (uint32_t)m;
        if (rdim > 0) compute_rope_sincos(pos, rdim, e->hdr.rope_theta, cos_b[m], sin_b[m]);

        for (uint32_t h = 0; h < nh; h++) {
            memcpy(qs[m] + (size_t)h * hd, qgs[m] + (size_t)h * 2U * hd,      hd * sizeof(float));
            memcpy(gs[m] + (size_t)h * hd, qgs[m] + (size_t)h * 2U * hd + hd, hd * sizeof(float));
            qw4_rmsnorm_1pw(qs[m] + (size_t)h * hd, w_qn->ptr, w_qn->meta.dtype, hd, hd, e->hdr.rms_norm_eps, qs[m] + (size_t)h * hd);
            apply_partial_rope(qs[m] + (size_t)h * hd, hd, rdim, cos_b[m], sin_b[m]);
        }
        for (uint32_t kh = 0; kh < nkv; kh++) {
            qw4_rmsnorm_1pw(ks[m] + (size_t)kh * hd, w_kn->ptr, w_kn->meta.dtype, hd, hd, e->hdr.rms_norm_eps, ks[m] + (size_t)kh * hd);
            apply_partial_rope(ks[m] + (size_t)kh * hd, hd, rdim, cos_b[m], sin_b[m]);
        }
        uint32_t slot = pos % e->max_ctx;
        if (kv_dt == QW4_TYPE_F32) {
            memcpy(st->k_cache_q4 + (size_t)slot * st->kv_row_bytes, ks[m], kv_stride * sizeof(float));
            memcpy(st->v_cache_q4 + (size_t)slot * st->kv_row_bytes, vs[m], kv_stride * sizeof(float));
        } else {
            qw4_quant_q4_g64(ks[m], kv_stride, st->k_cache_q4 + (size_t)slot * st->kv_row_bytes);
            qw4_quant_q4_g64(vs[m], kv_stride, st->v_cache_q4 + (size_t)slot * st->kv_row_bytes);
        }

        float *iq = iqks[m];
        float *ik = iqks[m] + iq_len;
        for (uint32_t h = 0; h < inh; h++) {
            qw4_rmsnorm_1pw(iq + (size_t)h * ihd, w_iqn->ptr, w_iqn->meta.dtype, ihd, ihd, e->hdr.rms_norm_eps, iq + (size_t)h * ihd);
            apply_partial_rope(iq + (size_t)h * ihd, ihd, rdim, cos_b[m], sin_b[m]);
        }
        memcpy(st->idx_tail_k + (size_t)st->tail_len * ik_len, ik, ik_len * sizeof(float));
        if (rdim > 0) {
            memcpy(st->idx_tail_cos + (size_t)st->tail_len * rdim, cos_b[m], rdim * sizeof(float));
            memcpy(st->idx_tail_sin + (size_t)st->tail_len * rdim, sin_b[m], rdim * sizeof(float));
        }
        st->tail_len++;
        if (st->tail_len == cr) {
            if (st->n_comp_groups < max_groups) {
                memset(k_mean, 0, ik_len * sizeof(float));
                for (uint32_t t = 0; t < cr; t++) {
                    const float *src = st->idx_tail_k + (size_t)t * ik_len;
                    for (uint32_t i = 0; i < ik_len; i++) k_mean[i] += src[i] / (float)cr;
                }
                float *k_comp = st->idx_k_comp + (size_t)st->n_comp_groups * ik_len;
                qw4_rmsnorm_1pw(k_mean, w_ikn->ptr, w_ikn->meta.dtype, ik_len, ihd, e->hdr.rms_norm_eps, k_comp);
                apply_partial_rope(k_comp, ihd, rdim, st->idx_tail_cos, st->idx_tail_sin);
                st->n_comp_groups++;
            }
            st->tail_len = 0;
        }
        if (m < M - 1) qsa_snap_save(e, m, (uint32_t)layer, st);

        uint32_t kv_len = pos + 1U;
        if (kv_len > e->max_ctx) kv_len = e->max_ctx;
        uint32_t sel_cap = kv_len + cr;
        if (e->sc_sel_cap < sel_cap) {
            free(e->sc_scores); free(e->sc_sel_pos); free(e->sc_gscore);
            e->sc_scores  = (float *)malloc((size_t)sel_cap * sizeof(float));
            e->sc_sel_pos = (uint32_t *)malloc((size_t)sel_cap * sizeof(uint32_t));
            e->sc_gscore  = malloc((size_t)max_groups * sizeof(GScore));
            e->sc_sel_cap = sel_cap;
        }
        uint32_t *sel_pos = e->sc_sel_pos;
        float *scores = e->sc_scores;
        uint32_t n_sel = 0;
        if (st->n_comp_groups <= group_budget || e->hdr.indexer_budget == 0) {
            for (uint32_t t = 0; t < kv_len && n_sel < sel_cap; t++) sel_pos[n_sel++] = t;
        } else {
            uint32_t ng = st->n_comp_groups;
            GScore *gs_arr = (GScore *)e->sc_gscore;
            float idx_scale = 1.0f / sqrtf((float)ihd);
            for (uint32_t gid = 0; gid < ng; gid++) {
                const float *ck = st->idx_k_comp + (size_t)gid * ik_len;
                float sum_relu = 0.0f;
                for (uint32_t h = 0; h < inh; h++) {
                    const float *qh = iq + (size_t)h * ihd;
                    float d = 0.0f;
                    for (uint32_t i = 0; i < ihd; i++) d += qh[i] * ck[i];
                    if (d > 0.0f) sum_relu += d;
                }
                gs_arr[gid].score = sum_relu * idx_scale;
                gs_arr[gid].gid = gid;
            }
            for (uint32_t i = 0; i < group_budget; i++) {
                uint32_t best = i;
                for (uint32_t j = i + 1; j < ng; j++) if (gs_arr[j].score > gs_arr[best].score) best = j;
                if (best != i) { GScore tmp = gs_arr[i]; gs_arr[i] = gs_arr[best]; gs_arr[best] = tmp; }
                for (uint32_t o = 0; o < cr; o++) {
                    uint32_t p = gs_arr[i].gid * cr + o;
                    if (p < kv_len && n_sel < sel_cap) sel_pos[n_sel++] = p;
                }
            }
            for (uint32_t p = ng * cr; p < kv_len && n_sel < sel_cap; p++) sel_pos[n_sel++] = p;
        }

        size_t need_kv = (size_t)(n_sel > 0 ? n_sel : 1U) * kv_stride;
        if (e->sc_kv_cap < need_kv) {
            free(e->sc_kv_k); free(e->sc_kv_v);
            e->sc_kv_k = (float *)malloc(need_kv * sizeof(float));
            e->sc_kv_v = (float *)malloc(need_kv * sizeof(float));
            e->sc_kv_cap = (e->sc_kv_k && e->sc_kv_v) ? need_kv : 0;
        }
        uint64_t pt_qsa = qw4_prof_enabled() ? qw4_now_ns() : 0;
        if (n_sel >= 16U) {
            QsaDqCtx dqctx = { st, kv_dt, e->max_ctx, kv_stride, sel_pos, n_sel, e->sc_kv_k, e->sc_kv_v, 0 };
            qw4_parallel_for(qsa_dq_worker, &dqctx);
        } else {
            for (uint32_t si = 0; si < n_sel; si++) {
                uint32_t p = sel_pos[si] % e->max_ctx;
                qw4_dequant_row(st->k_cache_q4 + (size_t)p * st->kv_row_bytes, kv_dt, kv_stride, e->sc_kv_k + (size_t)si * kv_stride);
                qw4_dequant_row(st->v_cache_q4 + (size_t)p * st->kv_row_bytes, kv_dt, kv_stride, e->sc_kv_v + (size_t)si * kv_stride);
            }
        }
        if (n_sel > 0 && nh >= 4U && (size_t)n_sel * 16ULL <= 65536ULL) {
            float *scores_pool = (float *)malloc((size_t)n_sel * 16ULL * sizeof(float));
            if (scores_pool) {
                QsaHeadCtx hctx = { qs[m], e->sc_kv_k, e->sc_kv_v, sel_pos, attn_outs[m], scores_pool,
                                    nh, n_rep, hd, n_sel, kv_stride, attn_scale, 0 };
                qw4_parallel_for(qsa_head_worker, &hctx);
                free(scores_pool);
            } else {
                for (uint32_t h = 0; h < nh; h++) {
                    uint32_t kh = h / n_rep;
                    const float *qh = qs[m] + (size_t)h * hd;
                    float mx = -1e30f;
                    for (uint32_t si = 0; si < n_sel; si++) {
                        const float *kk = e->sc_kv_k + (size_t)si * kv_stride + (size_t)kh * hd;
                        float d = 0.0f;
                        for (uint32_t i = 0; i < hd; i++) d += qh[i] * kk[i];
                        float sc = d * attn_scale;
                        scores[si] = sc;
                        if (sc > mx) mx = sc;
                    }
                    double expsum = 0.0;
                    for (uint32_t si = 0; si < n_sel; si++) {
                        scores[si] = expf(scores[si] - mx);
                        expsum += (double)scores[si];
                    }
                    float inv_sum = 1.0f / (float)expsum;
                    float *ah = attn_outs[m] + (size_t)h * hd;
                    for (uint32_t si = 0; si < n_sel; si++) {
                        float prob = scores[si] * inv_sum;
                        const float *vv = e->sc_kv_v + (size_t)si * kv_stride + (size_t)kh * hd;
                        for (uint32_t i = 0; i < hd; i++) ah[i] += prob * vv[i];
                    }
                }
            }
        } else {
            for (uint32_t h = 0; h < nh; h++) {
                uint32_t kh = h / n_rep;
                const float *qh = qs[m] + (size_t)h * hd;
                float mx = -1e30f;
                for (uint32_t si = 0; si < n_sel; si++) {
                    const float *kk = e->sc_kv_k + (size_t)si * kv_stride + (size_t)kh * hd;
                    float d = 0.0f;
                    for (uint32_t i = 0; i < hd; i++) d += qh[i] * kk[i];
                    float sc = d * attn_scale;
                    scores[si] = sc;
                    if (sc > mx) mx = sc;
                }
                double expsum = 0.0;
                for (uint32_t si = 0; si < n_sel; si++) {
                    scores[si] = expf(scores[si] - mx);
                    expsum += (double)scores[si];
                }
                float inv_sum = 1.0f / (float)expsum;
                float *ah = attn_outs[m] + (size_t)h * hd;
                for (uint32_t si = 0; si < n_sel; si++) {
                    float prob = scores[si] * inv_sum;
                    const float *vv = e->sc_kv_v + (size_t)si * kv_stride + (size_t)kh * hd;
                    for (uint32_t i = 0; i < hd; i++) ah[i] += prob * vv[i];
                }
            }
        }
        qw4_sigmoid_vec(gs[m], (size_t)nh * hd);
        for (size_t i = 0; i < (size_t)nh * hd; i++) attn_outs[m][i] *= gs[m][i];
        if (pt_qsa) qw4_prof_add_cat(6, qw4_now_ns() - pt_qsa, (uint64_t)n_sel * kv_stride * 2ULL);
    }

    qw4_matvec_batch(w_o->ptr, w_o->meta.dtype, H, (size_t)nh * hd, (const float * const *)attn_outs, NULL, M, outs, 0);
    qw4_prof_set_cat(0);
}

typedef struct {
    const uint8_t  *uptrs[32];
    uint32_t        umasks[32];
    float           uweights[32][3];
    const int      *io_pend;
    int             want_pend;
    uint32_t        n_unique;
    uint32_t        H;
    uint32_t        mi;
    uint32_t        qtype;
    uint64_t        gu_bytes;
    int             M;
    const float    * const *x_ins;
    const Qw4QuantX *qxs;
    float          *out_par; /* [M * nt * H] */
    atomic_uint     next_u;
} MoeBatchCtx;

static void moe_batch_worker(void *vctx, int tid, int nt) {
    (void)tid; (void)nt;
    MoeBatchCtx *c = (MoeBatchCtx *)vctx;
    size_t H = c->H;
    size_t mi = c->mi;
    float *egs[3], *ehs[3];
    for (int m = 0; m < c->M; m++) {
        egs[m] = (float *)alloca(mi * 2ULL * sizeof(float));
        ehs[m] = (float *)alloca(mi * sizeof(float));
    }
    for (;;) {
        uint32_t u = atomic_fetch_add_explicit(&c->next_u, 1U, memory_order_relaxed);
        if (u >= c->n_unique) break;
        if (c->io_pend && c->io_pend[u] != c->want_pend) continue;
        const uint8_t *ep = c->uptrs[u];
        if (!ep) continue;
        const uint8_t *gate_up = ep;
        const uint8_t *down    = ep + c->gu_bytes;

        uint32_t mask = c->umasks[u];
        int mc = 0;
        const float *act_x[3];
        const Qw4QuantX *act_qx_ptrs[3];
        float *gu_o[3], *eh_i[3], *dn_o[3];
        for (int m = 0; m < c->M; m++) {
            if (mask & (1U << m)) {
                act_x[mc]       = c->x_ins[m];
                act_qx_ptrs[mc] = &c->qxs[m];
                gu_o[mc]        = egs[mc];
                eh_i[mc]        = ehs[mc];
                dn_o[mc]        = c->out_par + ((size_t)m * 32ULL + (size_t)u) * H;
                mc++;
            }
        }
        if (mc == 0) continue;
        qw4_matvec_batch_range_ptrs_st(gate_up, c->qtype, 2ULL * mi, H, act_x, act_qx_ptrs, mc, gu_o, 0);
        for (int k = 0; k < mc; k++) qw4_silu_mul_vec(gu_o[k], gu_o[k] + mi, eh_i[k], mi);
        qw4_matvec_batch_range_ptrs_st(down, c->qtype, H, mi, (const float * const *)eh_i, NULL, mc, dn_o, 0);
    }
}

static void run_moe_layer_batch(Qw4Engine *e, int layer, const float * const x_ins[3],
                                float * const outs[3], int M) {
    const uint32_t H = e->hdr.hidden_size;
    const uint32_t E = e->hdr.num_experts;
    const uint32_t topk = e->hdr.num_experts_per_tok;
    const uint32_t mi = e->hdr.moe_intermediate_size;
    const uint32_t si = e->hdr.shared_expert_intermediate_size;

    const Qw4TensorRef *w_gate  = get_lref(e, 0, layer, LR_MLP_GATE);
    const Qw4TensorRef *w_sgate = get_lref(e, 0, layer, LR_MLP_SGATE);
    const Qw4TensorRef *w_sup   = get_lref(e, 0, layer, LR_MLP_SUP);
    const Qw4TensorRef *w_sdn   = get_lref(e, 0, layer, LR_MLP_SDN);
    const Qw4TensorRef *w_shg   = get_lref(e, 0, layer, LR_MLP_SHG);

    Qw4QuantX qxs[3];
    float *r_probs[3], *sgs[3], *sus[3], *sh_logits[3];
    float sh_buf[3];
    for (int m = 0; m < M; m++) {
        qw4_quantize_x_g64(x_ins[m], H, &qxs[m]);
        r_probs[m] = (float *)alloca((size_t)E * sizeof(float));
        sgs[m]     = (float *)alloca((size_t)si * sizeof(float));
        sus[m]     = (float *)alloca((size_t)si * sizeof(float));
        sh_logits[m] = &sh_buf[m];
    }
    qw4_matvec_batch(w_gate->ptr, w_gate->meta.dtype, E, H, x_ins, qxs, M, r_probs, 0);

    int32_t u_ids[32];
    uint32_t u_masks[32];
    float u_weights[32][3];
    uint32_t m_uidx[3][16];
    float m_topw[3][16];
    uint32_t n_u = 0;
    int *used = (int *)alloca((size_t)E * sizeof(int));

    for (int m = 0; m < M; m++) {
        qw4_softmax(r_probs[m], E);
        memset(used, 0, (size_t)E * sizeof(int));
        int32_t top_ids[16];
        float top_w[16], wsum = 0.0f;
        for (uint32_t k = 0; k < topk; k++) {
            int best = -1;
            for (uint32_t ei = 0; ei < E; ei++) {
                if (!used[ei] && (best < 0 || r_probs[m][ei] > r_probs[m][best])) best = (int)ei;
            }
            used[best] = 1;
            top_ids[k] = best;
            top_w[k] = r_probs[m][best];
            wsum += top_w[k];
        }
        if ((e->hdr.flags & 4U) && wsum > 0.0f) {
            for (uint32_t k = 0; k < topk; k++) top_w[k] /= wsum;
        }
        for (uint32_t k = 0; k < topk; k++) {
            uint32_t found = n_u;
            for (uint32_t ui = 0; ui < n_u; ui++) {
                if (u_ids[ui] == top_ids[k]) { found = ui; break; }
            }
            if (found == n_u && n_u < 32U) {
                u_ids[n_u] = top_ids[k];
                u_masks[n_u] = 0;
                u_weights[n_u][0] = u_weights[n_u][1] = u_weights[n_u][2] = 0.0f;
                n_u++;
            }
            m_uidx[m][k] = found;
            m_topw[m][k] = top_w[k];
            if (found < 32U) {
                u_masks[found] |= (1U << m);
                u_weights[found][m] += top_w[k];
            }
        }
    }

    Qw4IoJob io_jobs[32];
    int n_io = (n_u <= 32U) ? issue_expert_loads(e, 0, layer, u_ids, n_u, io_jobs) : 0;

    qw4_prof_set_cat(1);
    qw4_matvec_batch(w_sgate->ptr, w_sgate->meta.dtype, si, H, x_ins, qxs, M, sgs, 0);
    qw4_matvec_batch(w_sup->ptr,   w_sup->meta.dtype,   si, H, x_ins, qxs, M, sus, 0);
    for (int m = 0; m < M; m++) qw4_silu_mul_vec(sgs[m], sus[m], sgs[m], si);
    qw4_matvec_batch(w_sdn->ptr, w_sdn->meta.dtype, H, si, (const float * const *)sgs, NULL, M, outs, 0);
    qw4_prof_set_cat(0);

    qw4_matvec_batch(w_shg->ptr, w_shg->meta.dtype, 1, H, x_ins, NULL, M, sh_logits, 0);
    for (int m = 0; m < M; m++) {
        float sc = qw4_sigmoidf(sh_buf[m]);
        for (uint32_t i = 0; i < H; i++) outs[m][i] *= sc;
    }

    MoeBatchCtx mctx;
    memset(&mctx, 0, sizeof(mctx));
    int io_pend[32];
    for (uint32_t ui = 0; ui < n_u; ui++) {
        int hit = 0;
        mctx.uptrs[ui] = get_expert_ptr(e, 0, layer, u_ids[ui], &hit);
        mctx.umasks[ui] = u_masks[ui];
        for (int m = 0; m < 3; m++) mctx.uweights[ui][m] = u_weights[ui][m];
        io_pend[ui] = 0;
        int32_t lidx = (int32_t)((size_t)layer * e->exp_cache.num_experts + (size_t)u_ids[ui]);
        for (int j = 0; j < n_io; j++) {
            if (io_jobs[j].lidx == lidx) { io_pend[ui] = 1; break; }
        }
    }

    mctx.io_pend = n_io > 0 ? io_pend : NULL;
    mctx.want_pend = 0;
    mctx.n_unique = n_u;
    mctx.H = H;
    mctx.mi = mi;
    mctx.qtype = e->hdr.routed_quant_type;
    mctx.gu_bytes = e->hdr.expert_gate_up_bytes;
    mctx.M = M;
    mctx.x_ins = x_ins;
    mctx.qxs = qxs;
    mctx.out_par = e->sc_batch_par;
    uint64_t pt_mb0 = qw4_prof_enabled() ? qw4_now_ns() : 0;
    qw4_parallel_for(moe_batch_worker, &mctx);
    uint64_t mb_ns = pt_mb0 ? (qw4_now_ns() - pt_mb0) : 0;

    if (n_io > 0) {
        wait_expert_loads(e, io_jobs, n_io);
        uint64_t pt_mb1 = qw4_prof_enabled() ? qw4_now_ns() : 0;
        for (uint32_t ui = 0; ui < n_u; ui++) {
            if (!io_pend[ui]) continue;
            if (e->exp_cache.lookup[(size_t)layer * e->exp_cache.num_experts + (size_t)u_ids[ui]] < 0) {
                int hit = 0;
                mctx.uptrs[ui] = get_expert_ptr(e, 0, layer, u_ids[ui], &hit);
            }
        }
        mctx.want_pend = 1;
        atomic_store_explicit(&mctx.next_u, 0U, memory_order_relaxed);
        qw4_parallel_for(moe_batch_worker, &mctx);
        if (pt_mb1) mb_ns += qw4_now_ns() - pt_mb1;
    }
    if (qw4_prof_enabled()) qw4_prof_add_cat(2, mb_ns, (uint64_t)n_u * e->hdr.expert_stride_bytes);

    for (int m = 0; m < M; m++) {
        for (uint32_t k = 0; k < topk && k < 16U; k++) {
            uint32_t ui = m_uidx[m][k];
            if (ui < n_u && mctx.uptrs[ui]) {
                qw4_vec_add_scaled(outs[m], e->sc_batch_par + ((size_t)m * 32ULL + (size_t)ui) * H,
                                   m_topw[m][k], H);
            }
        }
    }
}

static int qw4_engine_step_batch(Qw4Engine *e, const int32_t *tokens, int M, float *logits_out) {
    if (M < 1 || M > 3 || e->cur_pos + (uint32_t)M > e->max_ctx) return -1;
    if (M == 1) {
        int rc = qw4_engine_step_ex(e, tokens[0], 1);
        if (rc == 0 && logits_out != e->logits) {
            memcpy(logits_out, e->logits, (size_t)e->hdr.vocab_size * sizeof(float));
        }
        return rc;
    }
#ifdef QW4_WITH_METAL
    if (e->metal_active && M == 2) {
        return qw4_metal_step_batch(e, tokens, M, logits_out);
    }
#endif

    const uint32_t H = e->hdr.hidden_size;
    const uint32_t hc = e->hdr.hc_count;
    const uint32_t hcH = hc * H;
    const uint32_t V = e->hdr.vocab_size;
    uint32_t pos0 = e->cur_pos;

    float *hypers[3], *norms[3], *mixes[3], *outs[3], *moes[3], *lpts[3], *injs[3];
    float inj_buf[3][16];
    float *emb = (float *)alloca((size_t)H * sizeof(float));
    for (int m = 0; m < M; m++) {
        hypers[m] = e->sc_batch_hyper + (size_t)m * hcH;
        norms[m]  = e->sc_batch_norm  + (size_t)m * hcH;
        mixes[m]  = e->sc_batch_mix   + (size_t)m * H;
        outs[m]   = e->sc_batch_out   + (size_t)m * H;
        moes[m]   = e->sc_batch_moe   + (size_t)m * H;
        lpts[m]   = logits_out        + (size_t)m * V;
        injs[m]   = inj_buf[m];
        if (fetch_token_embedding(e, tokens[m], emb) != 0) return -1;
        for (uint32_t c = 0; c < hc; c++) memcpy(hypers[m] + (size_t)c * H, emb, (size_t)H * sizeof(float));
    }

    size_t dn_off = 0, conv_off = 0;
    size_t conv_dim = (size_t)e->hdr.linear_num_key_heads * e->hdr.linear_key_head_dim * 2ULL +
                      (size_t)e->hdr.linear_num_value_heads * e->hdr.linear_value_head_dim;
    size_t klen = (e->hdr.linear_conv_kernel_dim > 1U) ? (e->hdr.linear_conv_kernel_dim - 1U) : 0U;

    for (uint32_t l = 0; l < e->hdr.num_hidden_layers; l++) {
        if ((int32_t)l == e->hdr.ple_layer_idx && e->has_engram) {
            for (int m = 0; m < M; m++) {
                if (run_ple_layer(e, (int)l, tokens[m], hypers[m]) != 0) return -1;
                if (m < M - 1) {
                    memcpy(e->mtp_engram_backup[m], e->engram.prev_tok, sizeof(e->engram.prev_tok));
                    if (e->mtp_ple_backup && e->ple_conv_hist_len > 0) {
                        memcpy(e->mtp_ple_backup + (size_t)m * e->ple_conv_hist_len * hcH,
                               e->ple_conv_hist, e->ple_conv_hist_len * hcH * sizeof(float));
                    }
                }
            }
        }

        run_gated_residual_batch(e, 0, (int)l, "attn_hyper_connection", (const float * const *)hypers, norms, mixes, injs, 1, M);
        if (e->hdr.layer_types[l] == QW4_LAYER_LINEAR_ATTN) {
            run_deltanet_layer_batch(e, (int)l, dn_off, conv_off, (const float * const *)mixes, outs, M);
            dn_off += e->layer_states[l].dn_state_elems;
            conv_off += klen * conv_dim;
        } else {
            run_qsa_attention_layer_batch(e, (int)l, (const float * const *)mixes, outs, pos0, M);
        }
        for (int m = 0; m < M; m++) {
            for (uint32_t c = 0; c < hc; c++) {
                qw4_vec_add_scaled(hypers[m] + (size_t)c * H, outs[m], injs[m][c], H);
            }
        }

        run_gated_residual_batch(e, 0, (int)l, "mlp_hyper_connection", (const float * const *)hypers, norms, mixes, injs, 1, M);
        run_moe_layer_batch(e, (int)l, (const float * const *)mixes, moes, M);
        for (int m = 0; m < M; m++) {
            for (uint32_t c = 0; c < hc; c++) {
                qw4_vec_add_scaled(hypers[m] + (size_t)c * H, moes[m], injs[m][c], H);
            }
        }
    }

    for (int m = 0; m < M; m++) {
        memcpy(e->mtp_last_hyper_batch + (size_t)m * hcH, hypers[m], (size_t)hcH * sizeof(float));
    }
    run_gated_residual_batch(e, -1, 0, "", (const float * const *)hypers, norms, mixes, NULL, 0, M);

    const Qw4TensorRef *lm = e->ref_lm_head;
    qw4_prof_set_cat(3);
    qw4_matvec_batch(lm->ptr, lm->meta.dtype, V, H, (const float * const *)mixes, NULL, M, lpts, 0);
    qw4_prof_set_cat(0);

    e->cur_pos = pos0 + (uint32_t)M;
    return 0;
}

static void restore_spec_snapshot(Qw4Engine *e, int snap_idx, uint32_t pos0, int restore_mtp_qsa) {
    const uint32_t H = e->hdr.hidden_size;
    const uint32_t hcH = e->hdr.hc_count * H;
    e->cur_pos = pos0 + (uint32_t)(snap_idx + 1);
    if (e->has_engram) {
        memcpy(e->engram.prev_tok, e->mtp_engram_backup[snap_idx], sizeof(e->engram.prev_tok));
        if (e->mtp_ple_backup && e->ple_conv_hist_len > 0) {
            memcpy(e->ple_conv_hist, e->mtp_ple_backup + (size_t)snap_idx * e->ple_conv_hist_len * hcH,
                   e->ple_conv_hist_len * hcH * sizeof(float));
        }
    }
#ifdef QW4_WITH_METAL
    if (e->metal_active) {
        qw4_metal_restore_dn_snap(e);
        for (uint32_t l = 0; l < e->hdr.num_hidden_layers; l++) {
            if (e->hdr.layer_types[l] != QW4_LAYER_LINEAR_ATTN) {
                qsa_snap_restore(e, snap_idx, l, &e->layer_states[l]);
            }
        }
        if (restore_mtp_qsa && e->hdr.mtp_enabled) {
            qsa_snap_restore(e, 0, e->hdr.num_hidden_layers, &e->mtp_state);
        }
        return;
    }
#endif
    size_t dn_off = 0, conv_off = 0;
    size_t conv_dim = (size_t)e->hdr.linear_num_key_heads * e->hdr.linear_key_head_dim * 2ULL +
                      (size_t)e->hdr.linear_num_value_heads * e->hdr.linear_value_head_dim;
    size_t klen = (e->hdr.linear_conv_kernel_dim > 1U) ? (e->hdr.linear_conv_kernel_dim - 1U) : 0U;
    for (uint32_t l = 0; l < e->hdr.num_hidden_layers; l++) {
        Qw4LayerState *st = &e->layer_states[l];
        if (e->hdr.layer_types[l] == QW4_LAYER_LINEAR_ATTN) {
            if (e->mtp_dn_backup && st->dn_state_elems > 0) {
                memcpy(st->dn_state, e->mtp_dn_backup + (size_t)snap_idx * e->total_dn_elems + dn_off,
                       st->dn_state_elems * sizeof(float));
            }
            if (e->mtp_dn_conv_backup && klen > 0) {
                memcpy(st->dn_conv_state, e->mtp_dn_conv_backup + (size_t)snap_idx * e->total_dn_conv_elems + conv_off,
                       klen * conv_dim * sizeof(float));
            }
            dn_off += st->dn_state_elems;
            conv_off += klen * conv_dim;
        } else {
            qsa_snap_restore(e, snap_idx, l, st);
        }
    }
    if (restore_mtp_qsa && e->hdr.mtp_enabled) {
        qsa_snap_restore(e, 0, e->hdr.num_hidden_layers, &e->mtp_state);
    }
}

static int32_t mtp_draft_next_ex(Qw4Engine *e, int32_t next_tok, const float *trunk_hidden,
                                 const float *trunk_hyper, uint32_t mtp_pos,
                                 int compute_logits, float *out_m_hyper) {
    if (!e->enable_mtp) return -1;
#ifdef QW4_WITH_METAL
    if (e->metal_active) {
        return qw4_metal_mtp_draft(e, next_tok, trunk_hidden, trunk_hyper, mtp_pos, compute_logits, out_m_hyper);
    }
#endif
    const Qw4TensorRef *pn_emb = e->ref_mtp_pre_emb;
    const Qw4TensorRef *pn_hid = e->ref_mtp_pre_hid;
    const Qw4TensorRef *fc_emb = e->ref_mtp_fc_emb;
    const Qw4TensorRef *fc_hid = e->ref_mtp_fc_hid;
    if (!pn_emb || !pn_hid || !fc_emb || !fc_hid) return -1;

    const uint32_t H = e->hdr.hidden_size;
    const uint32_t hc = e->hdr.hc_count;
    const uint32_t hcH = hc * H;
    if (pn_emb->meta.dims[0] != H) return -1;
    int is_hc_hid = (pn_hid->meta.dims[0] == hcH && trunk_hyper != NULL);
    if (!is_hc_hid && pn_hid->meta.dims[0] != H) return -1;
    const uint32_t rdim = (uint32_t)((float)e->hdr.head_dim * e->hdr.partial_rotary_factor);

    float *emb = (float *)alloca((size_t)H * sizeof(float));
    float *en  = (float *)alloca((size_t)H * sizeof(float));
    float *hn  = (float *)alloca((size_t)hcH * sizeof(float));
    if (fetch_token_embedding(e, next_tok, emb) != 0) return -1;
    qw4_rmsnorm_1pw(emb, pn_emb->ptr, pn_emb->meta.dtype, H, H, e->hdr.rms_norm_eps, en);
    if (is_hc_hid) {
        qw4_rmsnorm_1pw(trunk_hyper, pn_hid->ptr, pn_hid->meta.dtype, hcH, H, e->hdr.rms_norm_eps, hn);
    } else {
        qw4_rmsnorm_1pw(trunk_hidden, pn_hid->ptr, pn_hid->meta.dtype, H, H, e->hdr.rms_norm_eps, hn);
    }

    float *m_hyper = (float *)alloca((size_t)hcH * sizeof(float));
    float *m_norm  = (float *)alloca((size_t)hcH * sizeof(float));
    float *m_mix   = (float *)alloca((size_t)H * sizeof(float));
    float *m_out   = (float *)alloca((size_t)H * sizeof(float));
    float *m_inj   = (float *)alloca((size_t)hc * sizeof(float));

    uint32_t fc_rows = fc_emb->meta.dims[0];
    if (fc_rows == H) {
        qw4_matvec(fc_emb->ptr, fc_emb->meta.dtype, H, H, en, m_mix);
        if (is_hc_hid) {
            const float *h_xs[4];
            float *h_outs[4];
            for (uint32_t c = 0; c < hc && c < 4U; c++) {
                h_xs[c]   = hn + (size_t)c * H;
                h_outs[c] = m_hyper + (size_t)c * H;
            }
            qw4_matvec_batch(fc_hid->ptr, fc_hid->meta.dtype, H, H, h_xs, NULL, (int)(hc < 4U ? hc : 4U), h_outs, 0);
            for (uint32_t c = 0; c < hc; c++) {
                float *dst = m_hyper + (size_t)c * H;
                for (uint32_t i = 0; i < H; i++) dst[i] += m_mix[i];
            }
        } else {
            qw4_matvec_add(fc_hid->ptr, fc_hid->meta.dtype, H, H, hn, m_mix);
            for (uint32_t c = 0; c < hc; c++) memcpy(m_hyper + (size_t)c * H, m_mix, (size_t)H * sizeof(float));
        }
    } else {
        qw4_matvec(fc_emb->ptr, fc_emb->meta.dtype, hcH, H, en, m_hyper);
        qw4_matvec_add(fc_hid->ptr, fc_hid->meta.dtype, hcH, H, hn, m_hyper);
    }

    if (rdim > 0) compute_rope_sincos(mtp_pos, rdim, e->hdr.rope_theta, e->cos_row, e->sin_row);
    run_gated_residual(e, 1, 0, "attn_hyper_connection", m_hyper, m_norm, m_mix, m_inj, 1);
    run_qsa_attention_layer(e, 1, 0, m_mix, m_out, mtp_pos);
    for (uint32_t c = 0; c < hc; c++) {
        for (uint32_t i = 0; i < H; i++) m_hyper[(size_t)c * H + i] += m_out[i] * m_inj[c];
    }

    run_gated_residual(e, 1, 0, "mlp_hyper_connection", m_hyper, m_norm, m_mix, m_inj, 1);
    run_moe_layer(e, 1, 0, m_mix, m_out);
    for (uint32_t c = 0; c < hc; c++) {
        for (uint32_t i = 0; i < H; i++) m_hyper[(size_t)c * H + i] += m_out[i] * m_inj[c];
    }

    if (out_m_hyper) memcpy(out_m_hyper, m_hyper, (size_t)hcH * sizeof(float));
    if (!compute_logits) return 0;

    const Qw4TensorRef *mn = e->ref_mtp_hc_norm;
    const Qw4TensorRef *md = e->ref_mtp_hc_down;
    const Qw4TensorRef *mu = e->ref_mtp_hc_up;
    const uint32_t lr = e->hdr.hc_lowrank;
    qw4_rmsnorm_1pw(m_hyper, mn->ptr, mn->meta.dtype, hcH, H, e->hdr.rms_norm_eps, m_norm);
    float *low = (float *)alloca((size_t)lr * sizeof(float));
    float *up  = (float *)alloca((size_t)hcH * sizeof(float));
    qw4_matvec(md->ptr, md->meta.dtype, lr, hcH, m_norm, low);
    for (uint32_t r = 0; r < lr; r++) low[r] = qw4_siluf(low[r] / (float)hc);
    qw4_matvec(mu->ptr, mu->meta.dtype, hcH, lr, low, up);
    qw4_sigmoid_vec(up, hcH);
    memset(m_mix, 0, (size_t)H * sizeof(float));
    float inv_hc = 1.0f / (float)hc;
    for (uint32_t c = 0; c < hc; c++) {
        for (uint32_t i = 0; i < H; i++) m_mix[i] += up[(size_t)c * H + i] * m_norm[(size_t)c * H + i] * inv_hc;
    }

    float *d_logits = e->sc_mtp_logits ? e->sc_mtp_logits : (float *)malloc((size_t)e->hdr.vocab_size * sizeof(float));
    const Qw4TensorRef *lm = e->ref_lm_head;
    qw4_matvec(lm->ptr, lm->meta.dtype, e->hdr.vocab_size, H, m_mix, d_logits);
    int32_t best = 0;
    for (uint32_t v = 1; v < e->hdr.vocab_size; v++) {
        if (d_logits[v] > d_logits[best]) best = (int32_t)v;
    }
    if (d_logits != e->sc_mtp_logits) free(d_logits);
    return best;
}

static int32_t sample_logits(const float *logits, uint32_t vocab_size, float temperature, int top_k) {
    if (temperature <= 0.0f || top_k <= 1) {
        int32_t best = 0;
        for (uint32_t i = 1; i < vocab_size; i++) {
            if (logits[i] > logits[best]) best = (int32_t)i;
        }
        return best;
    }
    typedef struct { float p; int32_t id; } Cand;
    int k = (top_k > 64) ? 64 : top_k;
    if ((uint32_t)k > vocab_size) k = (int)vocab_size;
    Cand cands[64];
    for (int i = 0; i < k; i++) { cands[i].p = -1e30f; cands[i].id = 0; }
    for (uint32_t i = 0; i < vocab_size; i++) {
        float val = logits[i] / temperature;
        if (val > cands[k - 1].p) {
            int pos = k - 1;
            while (pos > 0 && val > cands[pos - 1].p) {
                cands[pos] = cands[pos - 1];
                pos--;
            }
            cands[pos].p = val;
            cands[pos].id = (int32_t)i;
        }
    }
    float mx = cands[0].p;
    double sum = 0.0;
    for (int i = 0; i < k; i++) { cands[i].p = expf(cands[i].p - mx); sum += cands[i].p; }
    float r = ((float)rand() / (float)RAND_MAX) * (float)sum;
    float acc = 0.0f;
    for (int i = 0; i < k; i++) {
        acc += cands[i].p;
        if (acc >= r) return cands[i].id;
    }
    return cands[k - 1].id;
}

static int32_t apply_rep_and_sample(float *logits, uint32_t vocab_size, const int32_t *recent,
                                    int n_recent, float temperature, int top_k) {
    int rlim = (n_recent < 64) ? n_recent : 64;
    for (int ri = 0; ri < rlim; ri++) {
        int32_t rt = recent[ri];
        int dup = 0;
        for (int rj = 0; rj < ri; rj++) {
            if (recent[rj] == rt) { dup = 1; break; }
        }
        if (!dup && (uint32_t)rt < vocab_size) {
            int cnt = 1;
            for (int rj = ri + 1; rj < rlim; rj++) {
                if (recent[rj] == rt) cnt++;
            }
            float pen = powf(1.12f, (float)cnt);
            float v = logits[rt];
            logits[rt] = (v > 0.0f) ? (v / pen) : (v * pen);
        }
    }
    return sample_logits(logits, vocab_size, temperature, top_k);
}

static int emit_decoded_token(Qw4Engine *e, int32_t tok, int32_t *recent, int *n_recent,
                              int *in_thought, int *generated, Qw4TokenCallback cb, void *user_ctx, int *stop_flag) {
    if (tok == e->hdr.eos_token_id || (e->tok.im_end_id >= 0 && tok == e->tok.im_end_id)) {
        *stop_flag = 1;
        return 0;
    }
    recent[(*n_recent) % 64] = tok;
    (*n_recent)++;
    if (e->tok.think_close_id >= 0 && tok == e->tok.think_close_id) {
        *in_thought = 0;
    } else {
        char piece[256];
        qw4_tok_decode(&e->tok, tok, piece, sizeof(piece));
        if (cb && cb(tok, piece, *in_thought, user_ctx) != 0) {
            *stop_flag = 1;
            (*generated)++;
            return 0;
        }
    }
    (*generated)++;
    return 1;
}

int qw4_engine_generate(Qw4Engine *e, const int32_t *prompt_ids, int n_prompt,
                        int max_new_tokens, float temperature, int top_k,
                        Qw4TokenCallback cb, void *user_ctx) {
    if (n_prompt <= 0) return 0;
    if (e->enable_mtp) {
        if (ensure_mtp_batch_buffers(e) != 0) e->enable_mtp = 0;
    }

    uint64_t t_pre0 = qw4_now_ns();
    for (int i = 0; i < n_prompt; i++) {
        if (e->enable_mtp && i > 0) {
            mtp_draft_next_ex(e, prompt_ids[i], e->mtp_last_hidden, e->mtp_last_hyper, (uint32_t)i, 0, NULL);
        }
        if (qw4_engine_step_ex(e, prompt_ids[i], (i == n_prompt - 1)) != 0) return -1;
    }
    uint64_t t_pre1 = qw4_now_ns();
    double pre_s = (double)(t_pre1 - t_pre0) / 1e9;
    e->last_read_tps = pre_s > 0.0 ? (double)n_prompt / pre_s : 0.0;

    int32_t recent[64];
    int n_recent = 0;
    int32_t cur_tok = sample_logits(e->logits, e->hdr.vocab_size, temperature, top_k);
    int generated = 0;
    int in_thought = (e->tok.think_open_id >= 0 && prompt_ids[n_prompt - 1] == e->tok.think_open_id) ? 1 : 0;
    uint64_t zero_miss_ns = 0;
    int zero_miss_toks = 0;
    qw4_prof_reset();
    uint64_t t_gen0 = qw4_now_ns();

    int draft_n_cfg = 1;
    const char *dn_env = getenv("QW4_DRAFT_N");
    if (dn_env && atoi(dn_env) > 0) draft_n_cfg = atoi(dn_env);
    if (draft_n_cfg > 2) draft_n_cfg = 2;

    const size_t H = e->hdr.hidden_size;
    const size_t hcH = (size_t)e->hdr.hc_count * H;
    const size_t V = e->hdr.vocab_size;

    while (generated < max_new_tokens) {
        int stop = 0;
        if (!emit_decoded_token(e, cur_tok, recent, &n_recent, &in_thought, &generated, cb, user_ctx, &stop)) break;
        if (generated >= max_new_tokens) break;

        uint64_t misses_before = e->exp_cache.misses;
        uint64_t ts0 = qw4_now_ns();

        int rem_tok = max_new_tokens - generated;
        uint32_t rem_ctx = (e->max_ctx > e->cur_pos) ? (e->max_ctx - e->cur_pos) : 0U;
        int can_spec = (e->enable_mtp && rem_tok > 1 && rem_ctx > 1U && e->mtp_qsa_backup != NULL);

        if (can_spec) {
            int dn = draft_n_cfg;
            if (dn > rem_tok - 1) dn = rem_tok - 1;
            if ((uint32_t)(dn + 1) > rem_ctx) dn = (int)rem_ctx - 1;

            int32_t spec_toks[3];
            spec_toks[0] = cur_tok;
            int actual_dn = 0;
            float *d_hyper = (float *)alloca((size_t)hcH * sizeof(float));

            if (dn == 2 && e->hdr.mtp_enabled) {
                qsa_snap_save(e, 0, e->hdr.num_hidden_layers, &e->mtp_state);
            }
            int32_t d1 = mtp_draft_next_ex(e, cur_tok, e->mtp_last_hidden, e->mtp_last_hyper,
                                           e->cur_pos, 1, (dn == 2) ? d_hyper : NULL);
            if (d1 >= 0) {
                spec_toks[1] = d1;
                actual_dn = 1;
                if (dn == 2 && d1 != e->hdr.eos_token_id && (e->tok.im_end_id < 0 || d1 != e->tok.im_end_id)) {
                    int32_t d2 = mtp_draft_next_ex(e, d1, NULL, d_hyper, e->cur_pos + 1U, 1, NULL);
                    if (d2 >= 0) {
                        spec_toks[2] = d2;
                        actual_dn = 2;
                    }
                }
            }

            if (actual_dn >= 1) {
                uint32_t pos0 = e->cur_pos;
                int M = actual_dn + 1;
                if (qw4_engine_step_batch(e, spec_toks, M, e->sc_batch_logits) != 0) break;

                int32_t v0 = apply_rep_and_sample(e->sc_batch_logits, (uint32_t)V, recent, n_recent, temperature, top_k);
                e->mtp_drafted++;
                int step_emitted = 1;
                if (v0 != spec_toks[1]) {
                    /* Rejected draft 1: rollback to post-token-0 */
                    restore_spec_snapshot(e, 0, pos0, (actual_dn == 2));
                    memcpy(e->mtp_last_hyper, e->mtp_last_hyper_batch, (size_t)hcH * sizeof(float));
                    cur_tok = v0;
                } else {
                    /* Accepted draft 1! Emit draft 1 (advance mtp_state if M==2 since MTP hasn't processed d1 yet) */
                    e->mtp_accepted++;
                    step_emitted = 2;
                    int stop2 = 0;
                    if (!emit_decoded_token(e, spec_toks[1], recent, &n_recent, &in_thought, &generated, cb, user_ctx, &stop2)) break;

                    if (actual_dn == 1 || generated >= max_new_tokens) {
                        if (actual_dn == 1) {
                            mtp_draft_next_ex(e, spec_toks[1], NULL, e->mtp_last_hyper_batch, pos0 + 1U, 0, NULL);
                            int32_t v1 = apply_rep_and_sample(e->sc_batch_logits + V, (uint32_t)V, recent, n_recent, temperature, top_k);
                            memcpy(e->mtp_last_hyper, e->mtp_last_hyper_batch + hcH, (size_t)hcH * sizeof(float));
                            cur_tok = v1;
                        } else {
                            restore_spec_snapshot(e, 1, pos0, 0);
                            break;
                        }
                    } else {
                        /* M == 3 and draft 1 accepted: verify draft 2 */
                        int32_t v1 = apply_rep_and_sample(e->sc_batch_logits + V, (uint32_t)V, recent, n_recent, temperature, top_k);
                        e->mtp_drafted++;
                        if (v1 != spec_toks[2]) {
                            restore_spec_snapshot(e, 1, pos0, 0);
                            memcpy(e->mtp_last_hyper, e->mtp_last_hyper_batch + hcH, (size_t)hcH * sizeof(float));
                            cur_tok = v1;
                        } else {
                            e->mtp_accepted++;
                            step_emitted = 3;
                            int stop3 = 0;
                            if (!emit_decoded_token(e, spec_toks[2], recent, &n_recent, &in_thought, &generated, cb, user_ctx, &stop3)) break;
                            mtp_draft_next_ex(e, spec_toks[2], NULL, e->mtp_last_hyper_batch + hcH, pos0 + 2U, 0, NULL);
                            int32_t v2 = apply_rep_and_sample(e->sc_batch_logits + 2ULL * V, (uint32_t)V, recent, n_recent, temperature, top_k);
                            memcpy(e->mtp_last_hyper, e->mtp_last_hyper_batch + 2ULL * hcH, (size_t)hcH * sizeof(float));
                            cur_tok = v2;
                        }
                    }
                }
                uint64_t ts1 = qw4_now_ns();
                if (e->exp_cache.misses == misses_before) {
                    zero_miss_ns += (ts1 - ts0);
                    zero_miss_toks += step_emitted;
                }
                continue;
            }
        }

        if (qw4_engine_step(e, cur_tok) != 0) break;
        cur_tok = apply_rep_and_sample(e->logits, (uint32_t)V, recent, n_recent, temperature, top_k);

        uint64_t ts1 = qw4_now_ns();
        if (e->exp_cache.misses == misses_before) {
            zero_miss_ns += (ts1 - ts0);
            zero_miss_toks++;
        }
    }

    uint64_t t_gen1 = qw4_now_ns();
    double gen_s = (double)(t_gen1 - t_gen0) / 1e9;
    e->last_write_tps = gen_s > 0.0 ? (double)generated / gen_s : 0.0;
    e->zero_miss_tps = zero_miss_ns > 0 ? (double)zero_miss_toks / ((double)zero_miss_ns / 1e9) : e->last_write_tps;
    e->mtp_accept_pct = e->mtp_drafted > 0 ? 100.0 * (double)e->mtp_accepted / (double)e->mtp_drafted : 0.0;
    e->rss_mb = qw4_get_rss_mb();
    qw4_prof_dump(generated);
    return generated;
}
