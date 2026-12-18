#ifndef QWEN4_FORMAT_H
#define QWEN4_FORMAT_H

#include <stdint.h>
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

#define QW4_MAGIC        "QW4S26U\0"
#define QW4_ENG_MAGIC    "QW4ENG4\0"
#define QW4_FORMAT_VER   1U
#define QW4_MAX_LAYERS   64
#define QW4_MAX_NGRAM_HD 32

typedef enum {
    QW4_TYPE_FP16    = 0, /* 2 bytes / elem */
    QW4_TYPE_Q4_G64  = 1, /* 36 bytes / 64 elems: fp16 d, fp16 m, 32B nibbles */
    QW4_TYPE_Q4_G128 = 2, /* 68 bytes / 128 elems: fp16 d, fp16 m, 64B nibbles */
    QW4_TYPE_Q2_G128 = 3, /* 36 bytes / 128 elems: fp16 d, fp16 m, 32B 2-bit codes */
    QW4_TYPE_Q1_G64  = 4, /* 10 bytes / 64 elems: fp16 d, 8B sign bits (+/- d) */
    QW4_TYPE_F32     = 5, /* 4 bytes / elem */
    QW4_TYPE_Q3_G64  = 6, /* 28 bytes / 64 elems: fp16 d, fp16 m, 16B lo2, 8B hi1 */
    QW4_TYPE_Q3_G128 = 7, /* 52 bytes / 128 elems: fp16 d, fp16 m, 2x(16B lo2 + 8B hi1) */
} Qw4DType;

typedef enum {
    QW4_LAYER_LINEAR_ATTN = 0,
    QW4_LAYER_FULL_ATTN   = 1,
} Qw4LayerType;

#pragma pack(push, 1)
typedef struct {
    uint16_t d;
    uint16_t m;
    uint8_t  qs[32];
} Qw4BlockQ4_G64;

typedef struct {
    uint16_t d;
    uint16_t m;
    uint8_t  qs[64];
} Qw4BlockQ4_G128;

typedef struct {
    uint16_t d;
    uint16_t m;
    uint8_t  qs[32];
} Qw4BlockQ2_G128;

typedef struct {
    uint16_t d;
    uint8_t  bits[8];
} Qw4BlockQ1_G64;

typedef struct {
    uint16_t d;
    uint16_t m;
    uint8_t  lo2[16];
    uint8_t  hi1[8];
} Qw4BlockQ3_G64;

typedef struct {
    uint16_t d;
    uint16_t m;
    uint8_t  lo2_0[16];
    uint8_t  hi1_0[8];
    uint8_t  lo2_1[16];
    uint8_t  hi1_1[8];
} Qw4BlockQ3_G128;

typedef struct {
    uint8_t  magic[8];          /* "QW4S26U\0" */
    uint32_t version;
    uint32_t flags;             /* bit0 = has_mtp, bit1 = embed_odirect, bit2 = norm_topk_prob */

    /* Core dimensions (verified against Qwen/Qwen4-35B-A3B config.json) */
    uint32_t vocab_size;
    uint32_t hidden_size;
    uint32_t num_hidden_layers;
    uint32_t full_attention_interval;
    uint32_t num_attention_heads;
    uint32_t num_key_value_heads;
    uint32_t head_dim;
    float    partial_rotary_factor;
    float    rope_theta;

    /* Hyper-connections (mHC) */
    uint32_t hc_count;
    uint32_t hc_lowrank;

    /* MoE */
    uint32_t num_experts;
    uint32_t num_experts_per_tok;
    uint32_t moe_intermediate_size;
    uint32_t shared_expert_intermediate_size;

    /* Gated DeltaNet */
    uint32_t linear_num_key_heads;
    uint32_t linear_num_value_heads;
    uint32_t linear_key_head_dim;
    uint32_t linear_value_head_dim;
    uint32_t linear_conv_kernel_dim;

    /* Qwen Sparse Attention (QSA) indexer */
    uint32_t indexer_n_heads;
    uint32_t indexer_kv_heads;
    uint32_t indexer_head_dim;
    uint32_t indexer_compress_ratio;
    uint32_t indexer_budget;

    /* PLE / Engram */
    int32_t  ple_layer_idx;     /* 0-based layer index (1 for ple_layer_ids=[2]), -1 if none */
    uint32_t ple_embed_dim;
    uint32_t ple_conv_kernel_size;
    uint32_t ngram_size;
    uint32_t heads_per_ngram;

    float    rms_norm_eps;
    uint32_t routed_quant_type; /* Qw4DType for routed experts */
    uint32_t mtp_enabled;
    int32_t  bos_token_id;
    int32_t  eos_token_id;

    uint8_t  layer_types[QW4_MAX_LAYERS]; /* Qw4LayerType per layer */

    /* File layout (all regions aligned to 4096 bytes) */
    uint32_t n_tensors;
    uint64_t tensor_table_offset;
    uint64_t resident_offset;
    uint64_t resident_size;
    uint64_t embed_offset;
    uint64_t embed_size;
    uint64_t routed_offset;
    uint64_t routed_size;
    uint64_t expert_gate_up_bytes; /* per single expert quantized gate_up_proj bytes */
    uint64_t expert_down_bytes;    /* per single expert quantized down_proj bytes */
    uint64_t expert_stride_bytes;  /* aligned stride per [layer][expert] */
} Qw4ModelHeader;

typedef struct {
    char     name[96];
    uint32_t dtype;     /* Qw4DType */
    uint32_t ndim;
    uint32_t dims[4];
    uint64_t offset;    /* relative to resident_offset (or embed_offset if name=="embed_tokens") */
    uint64_t nbytes;
} Qw4TensorEntry;

typedef struct {
    uint8_t  magic[8]; /* "QW4ENG4\0" */
    uint32_t version;
    uint32_t dtype;    /* Qw4DType (QW4_TYPE_Q4_G128, QW4_TYPE_Q4_G64, or QW4_TYPE_FP16) */
    uint32_t ngram_size;
    uint32_t heads_per_ngram;
    uint32_t ngram_heads;
    uint32_t head_dim;
    uint32_t row_bytes;      /* bytes per single embedding row */
    int32_t  eos_token_id;
    uint64_t total_rows;
    uint64_t table_offset;   /* 4096-aligned offset of flat [total_rows * row_bytes] */
    int64_t  layer_multipliers[8];
    uint64_t head_vocab_sizes[QW4_MAX_NGRAM_HD];
    uint64_t head_offsets[QW4_MAX_NGRAM_HD];
} Qw4EngramHeader;
#pragma pack(pop)

static inline size_t qw4_row_bytes(uint32_t dtype, size_t cols) {
    switch ((Qw4DType)dtype) {
        case QW4_TYPE_FP16:    return cols * 2ULL;
        case QW4_TYPE_Q4_G64:  return ((cols + 63ULL) / 64ULL) * sizeof(Qw4BlockQ4_G64);
        case QW4_TYPE_Q4_G128: return ((cols + 127ULL) / 128ULL) * sizeof(Qw4BlockQ4_G128);
        case QW4_TYPE_Q2_G128: return ((cols + 127ULL) / 128ULL) * sizeof(Qw4BlockQ2_G128);
        case QW4_TYPE_Q1_G64:  return ((cols + 63ULL) / 64ULL) * sizeof(Qw4BlockQ1_G64);
        case QW4_TYPE_F32:     return cols * 4ULL;
        case QW4_TYPE_Q3_G64:  return ((cols + 63ULL) / 64ULL) * sizeof(Qw4BlockQ3_G64);
        case QW4_TYPE_Q3_G128: return ((cols + 127ULL) / 128ULL) * sizeof(Qw4BlockQ3_G128);
        default:               return 0;
    }
}

#ifdef __cplusplus
}
#endif

#endif /* QWEN4_FORMAT_H */
