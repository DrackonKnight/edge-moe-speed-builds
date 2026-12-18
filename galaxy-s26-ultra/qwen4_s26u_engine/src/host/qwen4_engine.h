#ifndef QWEN4_ENGINE_H
#define QWEN4_ENGINE_H

#include "qwen4_format.h"
#include "engram_ufs.h"
#include "tokenizer_qwen4.h"
#include <stdint.h>
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef enum {
    QW4_BACKEND_CPU         = 0,
    QW4_BACKEND_HEXAGON_V81 = 1,
    QW4_BACKEND_METAL       = 2,
} Qw4BackendMode;

typedef struct {
    Qw4TensorEntry meta;
    uint8_t       *ptr;
} Qw4TensorRef;

/* Bounded zero-copy LRU cache for routed MoE experts */
typedef struct {
    int32_t  layer;
    int32_t  expert;
    uint64_t slot_offset;
    uint64_t lru_tick;
    int      valid;
} Qw4ExpertSlot;

typedef struct {
    uint8_t       *pool;         /* rpcmem (Android) or aligned alloc (CPU) */
    int            pool_fd;      /* DMA-BUF fd if allocated via rpcmem */
    size_t         pool_bytes;
    size_t         slot_bytes;
    uint32_t       n_slots;
    Qw4ExpertSlot *slots;
    int32_t       *lookup;       /* [num_layers * num_experts] -> slot_idx or -1 */
    uint32_t       num_layers;
    uint32_t       num_experts;
    uint64_t       tick;
    uint64_t       hits;
    uint64_t       misses;
    int            all_resident; /* 1 when n_slots >= num_layers * num_experts */
} Qw4ExpertCache;

/* Per-layer runtime state (DeltaNet + QSA KV + PLE conv) */
typedef struct {
    /* Gated DeltaNet */
    float   *dn_conv_state;  /* [(conv_k-1) * conv_dim] */
    float   *dn_state;       /* [num_v_heads * k_dim * v_dim] FP32 */
    uint16_t *dn_state_f16;  /* [num_v_heads * k_dim * v_dim] IEEE FP16 (CPU fast path) */
    size_t   dn_state_elems;
    int      dn_pooled;      /* 1 when backed by engine's contiguous dn pool */

    /* Sparse Attention (QSA) INT4 KV cache + Indexer compressed keys */
    uint8_t *k_cache_q4;     /* [max_ctx * kv_heads * row_bytes_q4] */
    uint8_t *v_cache_q4;
    size_t   kv_row_bytes;
    float   *idx_k_comp;     /* [max_groups * idx_kv_heads * idx_head_dim] FP32 compressed groups */
    float   *idx_tail_k;     /* [compress_ratio * idx_head_dim] */
    float   *idx_tail_cos;   /* [compress_ratio * rotary_dim] */
    float   *idx_tail_sin;   /* [compress_ratio * rotary_dim] */
    uint32_t n_comp_groups;
    uint32_t tail_len;
} Qw4LayerState;

typedef struct {
    Qw4ModelHeader  hdr;
    Qw4BackendMode  backend;
    int             has_engram;
    int             enable_mtp;
    uint32_t        max_ctx;

    /* Resident weights (read-only mmap on host, or aligned alloc fallback) */
    uint8_t        *resident_buf;
    int             resident_fd;
    int             resident_mmap_fd;
    uint8_t        *resident_mmap_base;
    size_t          resident_mmap_len;
    Qw4TensorRef   *tensors;
    uint32_t        n_tensors;

    /* Direct UFS readers for main model file (cold experts + optional embed_tokens) & engram */
    Qw4DirectReader model_direct;
    Qw4EngramStore  engram;
    Qw4ExpertCache  exp_cache;
    Qw4Tokenizer    tok;

    /* Optional Hexagon v81 CDSP handle */
    uint64_t        dsp_handle;
    int             dsp_active;
    int             dsp_vtcm_mb;

    /* Runtime state across layers + PLE */
    Qw4LayerState  *layer_states;
    Qw4LayerState   mtp_state;
    float          *ple_conv_hist; /* [(ple_conv_k-1)*ngram_size * (hc_count*hidden)] */
    size_t          ple_conv_hist_len;
    float          *cos_row;
    float          *sin_row;
    uint32_t        cur_pos;

    /* Scratch buffers */
    float          *hyper;
    float          *hyper_norm;
    float          *x_mixed;
    float          *block_out;
    float          *moe_out;
    float          *logits;
    float          *mtp_last_hidden;

    /* Optional 1-step/2-step rollback buffers for exact batched MTP verification */
    float          *mtp_dn_backup;       /* [2 * total_dn_elems] for M<=3 */
    float          *mtp_dn_conv_backup;  /* [2 * total_dn_conv_elems] */
    size_t          total_dn_elems;
    size_t          total_dn_conv_elems;
    float          *mtp_ple_backup;      /* [2 * ple_conv_hist_len * hcH] */
    int64_t         mtp_engram_backup[2][8];
    void           *mtp_qsa_backup;      /* [mtp_qsa_snaps * mtp_qsa_count] QsaSnap structs */
    size_t          mtp_qsa_count;
    size_t          mtp_qsa_snaps;
    float          *sc_mtp_logits;       /* [vocab_size] */
    float          *mtp_last_hyper_batch;/* [3 * hcH] */
    float          *sc_batch_logits;     /* [3 * vocab_size] */
    float          *sc_batch_hyper;      /* [3 * hcH] */
    float          *sc_batch_norm;       /* [3 * hcH] */
    float          *sc_batch_mix;        /* [3 * H] */
    float          *sc_batch_out;        /* [3 * H] */
    float          *sc_batch_moe;        /* [3 * H] */
    float          *sc_batch_par;        /* [3 * 8 * H] */

    /* Reusable scratch buffers (zero per-layer calloc/free during decode) */
    float          *sc_dn;
    size_t          sc_dn_cap;
    float          *sc_qsa;
    size_t          sc_qsa_cap;
    float          *sc_ple;
    size_t          sc_ple_cap;
    float          *sc_kv_k;
    float          *sc_kv_v;
    size_t          sc_kv_cap;
    float          *sc_scores;
    uint32_t       *sc_sel_pos;
    void           *sc_gscore;
    uint32_t        sc_sel_cap;

    /* Optional Metal 4 GPU context (macOS) */
    void           *metal_ctx;
    int             metal_active;
    float          *dn_state_pool;
    uint16_t       *dn_state_f16_pool;
    int             dn_state_is_f16;
    size_t          dn_state_pool_bytes;
    float          *dn_conv_pool;
    size_t          dn_conv_pool_bytes;
    size_t          dn_state_offs[QW4_MAX_LAYERS];
    size_t          dn_conv_offs[QW4_MAX_LAYERS];
    size_t          exp_pool_alloc_bytes;

    /* Live telemetry */
    double          last_read_tps;
    double          last_write_tps;
    double          zero_miss_tps;
    double          mtp_accept_pct;
    double          rss_mb;
    uint64_t        mtp_drafted;
    uint64_t        mtp_accepted;

    /* Pre-resolved tensor pointers & parallel MoE scratch (populated at init) */
    const Qw4TensorRef *ref_embed;
    const Qw4TensorRef *ref_lm_head;
    const Qw4TensorRef *ref_hc_norm;
    const Qw4TensorRef *ref_hc_down;
    const Qw4TensorRef *ref_hc_up;
    const Qw4TensorRef *ref_mtp_pre_emb;
    const Qw4TensorRef *ref_mtp_pre_hid;
    const Qw4TensorRef *ref_mtp_fc_emb;
    const Qw4TensorRef *ref_mtp_fc_hid;
    const Qw4TensorRef *ref_mtp_hc_norm;
    const Qw4TensorRef *ref_mtp_hc_down;
    const Qw4TensorRef *ref_mtp_hc_up;
    const Qw4TensorRef *ref_layer_ptrs[QW4_MAX_LAYERS + 1][32];
    float          *sc_moe_par;
    float          *mtp_last_hyper;
} Qw4Engine;

typedef int (*Qw4TokenCallback)(int32_t token_id, const char *piece, int is_thought, void *user_ctx);

int  qw4_engine_init(Qw4Engine *e, const char *model_path, const char *engram_path,
                     const char *tok_path, Qw4BackendMode backend, size_t expert_cache_mb,
                     uint32_t max_ctx, int enable_mtp);
void qw4_engine_free(Qw4Engine *e);
void qw4_engine_reset(Qw4Engine *e);

/* Single-token forward pass -> optionally fills e->logits[vocab_size] */
int  qw4_engine_step_ex(Qw4Engine *e, int32_t token_id, int compute_logits);
int  qw4_engine_step(Qw4Engine *e, int32_t token_id);

/* Generate response for token prompt with optional MTP-1 drafting + streaming callback */
int  qw4_engine_generate(Qw4Engine *e, const int32_t *prompt_ids, int n_prompt,
                         int max_new_tokens, float temperature, int top_k,
                         Qw4TokenCallback cb, void *user_ctx);

double qw4_get_rss_mb(void);

/* Host helper hooks shared with Metal GPU backend */
int  qw4_host_fetch_embedding(Qw4Engine *e, int32_t token_id, float *dst);
int  qw4_host_run_ple(Qw4Engine *e, int layer, int32_t token_id, float *hyper);
void qw4_host_qsa_finish(Qw4Engine *e, int is_mtp, int layer,
                         const float *qg, float *k, float *v, float *iqk,
                         float *attn_out, uint32_t pos);
int  qw4_host_prepare_moe(Qw4Engine *e, int is_mtp, int layer, const int32_t *top_ids,
                          void *io_jobs_buf, int *n_io_out,
                          uint64_t *eoffs_out, int *io_pend_out);
void qw4_host_wait_moe(Qw4Engine *e, int is_mtp, int layer, const int32_t *top_ids,
                       void *io_jobs_buf, int n_io, const int *io_pend,
                       uint64_t *eoffs_out);
int  qw4_host_prepare_moe_m2(Qw4Engine *e, int layer,
                             const int32_t *top_ids0, const float *top_w0,
                             const int32_t *top_ids1, const float *top_w1,
                             void *io_jobs_buf, int *n_io_out,
                             int32_t *u_ids_out, uint64_t *u_eoffs_out,
                             uint32_t *u_masks_out, float *u_w0_out, float *u_w1_out,
                             int *u_io_pend_out, int *n_u_out);
void qw4_host_wait_moe_m2(Qw4Engine *e, int layer, const int32_t *u_ids, int n_u,
                          void *io_jobs_buf, int n_io, const int *u_io_pend,
                          uint64_t *u_eoffs_out);
void qw4_host_save_engram_ple_snap(Qw4Engine *e, int snap_idx);
void qw4_host_qsa_snap_save(const Qw4Engine *e, int snap_idx, uint32_t slot, int is_mtp);
void qw4_host_compute_rope_sincos(uint32_t pos, uint32_t rotary_dim, float theta, float *cos_out, float *sin_out);

#ifdef __cplusplus
}
#endif

#endif /* QWEN4_ENGINE_H */
