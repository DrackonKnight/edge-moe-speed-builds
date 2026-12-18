#ifndef QWEN4_MATH_H
#define QWEN4_MATH_H

#include "qwen4_format.h"
#include <stdint.h>
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Exact IEEE-754 binary16 <-> float conversion */
float qw4_fp16_to_fp32(uint16_t h);
uint16_t qw4_fp32_to_fp16(float f);

void qw4_dequant_row(const void *src, uint32_t dtype, size_t cols, float *dst);
float qw4_dot_row(const void *row_w, uint32_t dtype, size_t cols, const float *x);

/* out[r] = dot(W[r, :], x) for r in 0..rows-1 */
void qw4_matvec(const void *W, uint32_t dtype, size_t rows, size_t cols, const float *x, float *out);
void qw4_matvec_add(const void *W, uint32_t dtype, size_t rows, size_t cols, const float *x, float *out);

typedef struct {
    int8_t  xq[16384];
    float   xsc[256];
    float   xsum[256];
    size_t  cols;
    int     valid;
} Qw4QuantX;

void qw4_quantize_x_g64(const float *x, size_t cols, Qw4QuantX *qx);
void qw4_quantize_x_g64_buf(const float *x, size_t cols, int8_t *xq, float *xsc, float *xsum);
void qw4_matvec_preq(const void *W, uint32_t dtype, size_t rows, size_t cols,
                     const float *x, const Qw4QuantX *qx, float *out, int add_mode);
void qw4_matvec_range_st(const void *W, uint32_t dtype, size_t rows, size_t cols,
                         const float *x, const Qw4QuantX *qx, float *out, int add_mode);

typedef struct {
    const void *W;
    uint32_t    dtype;
    size_t      rows;
    float      *out;
    int         add_mode;
} Qw4MatvecTask;

typedef struct {
    const void   *W;
    uint32_t      dtype;
    size_t        rows;
    size_t        cols;
    const float  *x;
    const int8_t *xq;
    const float  *xsc;
    const float  *xsum;
    float        *out;
    int           add_mode;
} Qw4MatvecTaskX;

void qw4_matvec_multi(const Qw4MatvecTask *tasks, int n_tasks, size_t cols,
                      const float *x, const Qw4QuantX *pre_qx);
void qw4_matvec_multi_x(const Qw4MatvecTaskX *tasks, int n_tasks);

/* Batched matvec (M in 1..4): reads W ONCE across M vectors (X[m*cols], Out[m*rows]) */
void qw4_matvec_batch(const void *W, uint32_t dtype, size_t rows, size_t cols,
                      const float * const *xs, const Qw4QuantX *qxs, int M,
                      float * const *outs, int add_mode);
void qw4_matvec_batch_range_st(const void *W, uint32_t dtype, size_t rows, size_t cols,
                               const float * const *xs, const Qw4QuantX *qxs, int M,
                               float * const *outs, int add_mode);
void qw4_matvec_batch_range_ptrs_st(const void *W, uint32_t dtype, size_t rows, size_t cols,
                                    const float * const *xs, const Qw4QuantX * const *qx_ptrs, int M,
                                    float * const *outs, int add_mode);

typedef void (*Qw4ParFn)(void *ctx, int tid, int n_threads);
void qw4_parallel_for(Qw4ParFn fn, void *ctx);
int  qw4_num_threads(void);

/* Qwen4 normalization: out = (x / sqrt(mean(x^2)+eps)) * (1 + w) (w may be FP16 or F32) */
void qw4_rmsnorm_1pw(const float *x, const void *w, uint32_t w_dtype, size_t total_len, size_t group_size, float eps, float *out);

/* Gated DeltaNet RMSNorm: out = (x / sqrt(mean(x^2)+eps)) * w * silu(gate) */
void qw4_rmsnorm_gated(const float *x, const void *w, uint32_t w_dtype, const float *gate, size_t len, float eps, float *out);

/* Plain RMSNorm (used in QSA Indexer q_layernorm/k_layernorm — check exact weight convention):
 * Note: Qwen4MoeTextRMSNorm always uses (1.0 + weight). Keeping alias here for clarity. */

void qw4_silu_vec(float *x, size_t n);
void qw4_sigmoid_vec(float *x, size_t n);
void qw4_silu_mul_vec(const float *g, const float *u, float *out, size_t n);
void qw4_softmax(float *x, size_t n);
void qw4_l2norm_vec(float *x, size_t n, float eps);

static inline float qw4_sigmoid(float x) {
    if (x >= 0.0f) {
        float e = 0.0f;
        /* declared via math.h in .c, inline helper avoids header pollution */
        (void)e;
    }
    return 0.0f;
}
float qw4_sigmoidf(float x);
float qw4_siluf(float x);
float qw4_softplusf(float x);

/* Quantize/dequantize helpers for INT4 KV cache */
void qw4_quant_q4_g64(const float *src, size_t cols, void *dst);
void qw4_quant_q4_g128(const float *src, size_t cols, void *dst);
void qw4_quant_q2_g128(const float *src, size_t cols, void *dst);
void qw4_quant_q3_g64(const float *src, size_t cols, void *dst);
void qw4_quant_q3_g128(const float *src, size_t cols, void *dst);
void qw4_quant_q1_g64(const float *src, size_t cols, void *dst);
void qw4_quant_fp16(const float *src, size_t cols, void *dst);

/* Lightweight runtime profiler (active when QW4_PROF=1) */
int  qw4_prof_enabled(void);
void qw4_prof_set_cat(int cat); /* 0=other, 1=shared_exp, 2=routed_exp, 3=lm_head, 4=attn_dn, 5=hc_mix, 6=dn_qsa_op, 7=norm_misc */
void qw4_prof_add_cat(int cat, uint64_t ns, uint64_t bytes);
void qw4_prof_add_io(uint64_t wait_ns, uint64_t bytes, uint64_t async_jobs);
void qw4_prof_reset(void);
void qw4_prof_dump(int tokens);

#ifdef __cplusplus
}
#endif

#endif /* QWEN4_MATH_H */
