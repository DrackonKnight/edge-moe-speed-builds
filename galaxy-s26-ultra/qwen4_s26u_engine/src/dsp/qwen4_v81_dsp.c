#include "qwen4_npu.h"
#include "HAP_compute_res.h"
#include "HAP_mem.h"
#include "HAP_farf.h"
#include "HAP_power.h"
#include "AEEStdErr.h"
#include <hexagon_types.h>
#include <hvx_hexagon_protos.h>
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#define QW4_DSP_TYPE_FP16    0U
#define QW4_DSP_TYPE_Q2_G128 3U
#define QW4_DSP_TYPE_Q1_G64  4U

static uint32_t g_vtcm_ctx = 0;
static uint8_t *g_vtcm_ptr = NULL;
static uint32_t g_vtcm_bytes = 0;
static int32_t  g_vtcm_mb = 0;

static int32_t  g_resident_fd = -1;
static uint8_t *g_resident_ddr = NULL;
static int32_t  g_exp_fd = -1;
static uint8_t *g_exp_ddr = NULL;
static void    *g_pwr_ctx = NULL;

static uint64_t g_q1_lut[256];
static uint32_t g_q2_lut[256];
static int      g_luts_init = 0;

static void init_hvx_luts(void) {
    if (g_luts_init) return;
    for (int b = 0; b < 256; b++) {
        uint64_t v1 = 0;
        for (int i = 0; i < 8; i++) {
            uint8_t s = (uint8_t)(((b >> i) & 1) ? 1 : -1);
            v1 |= ((uint64_t)s) << (i * 8);
        }
        g_q1_lut[b] = v1;

        uint32_t v2 = 0;
        for (int i = 0; i < 4; i++) {
            uint8_t q = (uint8_t)((b >> (i * 2)) & 3);
            v2 |= ((uint32_t)q) << (i * 8);
        }
        g_q2_lut[b] = v2;
    }
    g_luts_init = 1;
}

static inline float dsp_fp16_to_fp32(uint16_t h) {
    uint32_t sign = ((uint32_t)h & 0x8000U) << 16;
    uint32_t exp  = (h >> 10) & 0x1FU;
    uint32_t frac = h & 0x03FFU;
    uint32_t out;
    if (exp == 0) {
        if (frac == 0) {
            out = sign;
        } else {
            exp = 127 - 14;
            while ((frac & 0x0400U) == 0) { frac <<= 1; exp--; }
            frac &= 0x03FFU;
            out = sign | (exp << 23) | (frac << 13);
        }
    } else if (exp == 31) {
        out = sign | 0x7F800000U | (frac << 13);
    } else {
        out = sign | ((exp + (127 - 15)) << 23) | (frac << 13);
    }
    float f;
    memcpy(&f, &out, 4);
    return f;
}

static inline uint16_t dsp_fp32_to_fp16(float f) {
    uint32_t bits;
    memcpy(&bits, &f, 4);
    uint32_t sign = (bits >> 16) & 0x8000U;
    int32_t  exp  = (int32_t)((bits >> 23) & 0xFFU) - 127 + 15;
    uint32_t frac = bits & 0x7FFFFFU;
    if ((bits & 0x7FFFFFFFU) == 0) return (uint16_t)sign;
    if (exp <= 0) return (uint16_t)sign;
    if (exp >= 31) return (uint16_t)(sign | 0x7C00U);
    return (uint16_t)(sign | ((uint32_t)exp << 10) | (frac >> 13));
}

static inline float dsp_siluf(float x) {
    if (x >= 0.0f) return x / (1.0f + expf(-x));
    float ex = expf(x);
    return x * ex / (1.0f + ex);
}

static void quantize_f32_to_i8(const float *x, uint32_t n, int8_t *xq, float *scale_out) {
    float mx = 0.0f;
    for (uint32_t i = 0; i < n; i++) {
        float a = fabsf(x[i]);
        if (a > mx) mx = a;
    }
    float sc = (mx > 1e-12f) ? (mx / 127.0f) : 1.0f;
    float inv = (mx > 1e-12f) ? (127.0f / mx) : 0.0f;
    for (uint32_t i = 0; i < n; i++) {
        int32_t q = (int32_t)lrintf(x[i] * inv);
        if (q < -127) q = -127;
        if (q > 127) q = 127;
        xq[i] = (int8_t)q;
    }
    *scale_out = sc;
}

static inline int32_t hsum_hvx_i32(HVX_Vector v) {
    int32_t __attribute__((aligned(128))) lanes[32];
    *(HVX_Vector *)lanes = v;
    int32_t s = 0;
    for (int i = 0; i < 32; i++) s += lanes[i];
    return s;
}

/* HVX-128B INT2 group-128 row dot product (36B/128 weights) */
static float hvx_dot_q2_g128(const uint8_t *row_w, uint32_t cols, const float *x_f32, const int8_t *x_q8,
                             float x_scale, const float *x_grp128_sums, int8_t *vtcm_scratch128) {
    uint32_t nb = (cols + 127U) / 128U;
    float total = 0.0f;
    uint32_t *dst32 = (uint32_t *)vtcm_scratch128;
    for (uint32_t bi = 0; bi < nb; bi++) {
        const uint8_t *blk = row_w + bi * 36U;
        uint16_t dm[2];
        memcpy(dm, blk, 4);
        float d = dsp_fp16_to_fp32(dm[0]);
        float m = dsp_fp16_to_fp32(dm[1]);
        const uint8_t *qs = blk + 4;
        uint32_t base = bi * 128U;
        uint32_t rem = cols - base;
        uint32_t n = rem < 128U ? rem : 128U;

        for (uint32_t k = 0; k < 32U; k++) {
            dst32[k] = g_q2_lut[qs[k]];
        }
        if (__builtin_expect(n < 128U, 0)) {
            memset(vtcm_scratch128 + n, 0, 128U - n);
        }
        HVX_Vector vw = *(const HVX_Vector *)vtcm_scratch128;
        HVX_Vector vx = *(const HVX_Vector *)(x_q8 + base);
        HVX_Vector vacc = Q6_Vw_vrmpy_VbVb(vw, vx);
        int32_t qdot = hsum_hvx_i32(vacc);
        (void)x_f32;
        total += m * x_grp128_sums[bi] + d * ((float)qdot * x_scale);
    }
    return total;
}

/* HVX-128B INT1 group-64 row dot product (10B/64 weights -> 128 weights per HVX vector pass) */
static float hvx_dot_q1_g64(const uint8_t *row_w, uint32_t cols, const int8_t *x_q8,
                            float x_scale, int8_t *vtcm_scratch128) {
    uint32_t nb = (cols + 63U) / 64U;
    float total = 0.0f;
    uint64_t *dst64 = (uint64_t *)vtcm_scratch128;
    uint32_t bi = 0;
    for (; bi + 1U < nb && (bi + 2U) * 64U <= cols; bi += 2U) {
        const uint8_t *blk0 = row_w + (size_t)bi * 10U;
        const uint8_t *blk1 = blk0 + 10U;
        uint16_t d0h = 0, d1h = 0;
        memcpy(&d0h, blk0, 2);
        memcpy(&d1h, blk1, 2);
        const uint8_t *bits0 = blk0 + 2;
        const uint8_t *bits1 = blk1 + 2;

        for (int k = 0; k < 8; k++) dst64[k]     = g_q1_lut[bits0[k]];
        for (int k = 0; k < 8; k++) dst64[8 + k] = g_q1_lut[bits1[k]];

        HVX_Vector vw = *(const HVX_Vector *)vtcm_scratch128;
        HVX_Vector vx = *(const HVX_Vector *)(x_q8 + bi * 64U);
        HVX_Vector vacc = Q6_Vw_vrmpy_VbVb(vw, vx);
        int32_t __attribute__((aligned(128))) lanes[32];
        *(HVX_Vector *)lanes = vacc;
        int32_t qdot0 = 0, qdot1 = 0;
        for (int i = 0; i < 16; i++) qdot0 += lanes[i];
        for (int i = 16; i < 32; i++) qdot1 += lanes[i];
        total += (dsp_fp16_to_fp32(d0h) * (float)qdot0 + dsp_fp16_to_fp32(d1h) * (float)qdot1) * x_scale;
    }
    for (; bi < nb; bi++) {
        const uint8_t *blk = row_w + (size_t)bi * 10U;
        uint16_t d_h = 0;
        memcpy(&d_h, blk, 2);
        float d = dsp_fp16_to_fp32(d_h);
        const uint8_t *bits = blk + 2;
        uint32_t base = bi * 64U;
        uint32_t rem = cols - base;
        uint32_t n = rem < 64U ? rem : 64U;

        for (int k = 0; k < 8; k++) dst64[k] = g_q1_lut[bits[k]];
        if (n < 128U) memset(vtcm_scratch128 + n, 0, 128U - n);

        int8_t *vx_pad = vtcm_scratch128 + 128;
        memcpy(vx_pad, x_q8 + base, n);
        if (n < 128U) memset(vx_pad + n, 0, 128U - n);

        HVX_Vector vw = *(const HVX_Vector *)vtcm_scratch128;
        HVX_Vector vx = *(const HVX_Vector *)vx_pad;
        HVX_Vector vacc = Q6_Vw_vrmpy_VbVb(vw, vx);
        int32_t qdot = hsum_hvx_i32(vacc);
        total += d * ((float)qdot * x_scale);
    }
    return total;
}

AEEResult qwen4_npu_open(const char *uri, remote_handle64 *h) {
    (void)uri;
    *h = (remote_handle64)0x51573431ULL;
    return AEE_SUCCESS;
}

AEEResult qwen4_npu_close(remote_handle64 h) {
    (void)h;
    return AEE_SUCCESS;
}

AEEResult qwen4_npu_init(
    remote_handle64 h,
    int32 resident_fd,
    uint64 resident_size,
    int32 expert_cache_fd,
    uint64 expert_cache_size,
    const uint8 *config_hdr,
    int config_hdrLen,
    int32 *vtcm_acquired_mb
) {
    (void)h;
    (void)resident_size;
    (void)expert_cache_size;
    (void)config_hdr;
    (void)config_hdrLen;

    g_vtcm_ctx = 0;
    g_vtcm_ptr = NULL;
    g_vtcm_bytes = 0;
    g_vtcm_mb = 0;
    init_hvx_luts();

    g_pwr_ctx = (void *)&g_vtcm_ctx;
    {
        HAP_power_request_t req;
        memset(&req, 0, sizeof(req));
        req.type = HAP_power_set_apptype;
        req.apptype = HAP_POWER_COMPUTE_CLIENT_CLASS;
        (void)HAP_power_set(g_pwr_ctx, &req);

        memset(&req, 0, sizeof(req));
        req.type = HAP_power_set_HVX;
        req.hvx.power_up = 1;
        (void)HAP_power_set(g_pwr_ctx, &req);

        memset(&req, 0, sizeof(req));
        req.type = HAP_power_set_DCVS_v3;
        req.dcvs_v3.set_dcvs_enable = 1;
        req.dcvs_v3.dcvs_enable = 1;
        req.dcvs_v3.dcvs_option = HAP_DCVS_V2_PERFORMANCE_MODE;
        req.dcvs_v3.set_latency = 1;
        req.dcvs_v3.latency = 100;
        req.dcvs_v3.set_core_params = 1;
        req.dcvs_v3.core_params.target_corner = HAP_DCVS_VCORNER_TURBO_PLUS;
        req.dcvs_v3.core_params.min_corner = HAP_DCVS_VCORNER_TURBO;
        req.dcvs_v3.core_params.max_corner = HAP_DCVS_VCORNER_TURBO_PLUS;
        req.dcvs_v3.set_bus_params = 1;
        req.dcvs_v3.bus_params.target_corner = HAP_DCVS_VCORNER_TURBO_PLUS;
        req.dcvs_v3.bus_params.min_corner = HAP_DCVS_VCORNER_TURBO;
        req.dcvs_v3.bus_params.max_corner = HAP_DCVS_VCORNER_TURBO_PLUS;
        req.dcvs_v3.set_sleep_disable = 1;
        req.dcvs_v3.sleep_disable = 1;
        (void)HAP_power_set(g_pwr_ctx, &req);
    }

    static const int try_mb[] = {8, 4, 2};
    for (int i = 0; i < 3; i++) {
        compute_res_attr_t attr;
        HAP_compute_res_attr_init(&attr);
        HAP_compute_res_attr_set_serialize(&attr, 1);
        HAP_compute_res_attr_set_vtcm_param(&attr, (unsigned int)(try_mb[i] * 1024 * 1024), 1);
        uint32_t ctx = HAP_compute_res_acquire(&attr, 1000000);
        if (ctx) {
            void *p = HAP_compute_res_attr_get_vtcm_ptr(&attr);
            if (p) {
                g_vtcm_ctx = ctx;
                g_vtcm_ptr = (uint8_t *)p;
                g_vtcm_bytes = (uint32_t)(try_mb[i] * 1024U * 1024U);
                g_vtcm_mb = try_mb[i];
                break;
            }
            HAP_compute_res_release(ctx);
        }
    }
    *vtcm_acquired_mb = g_vtcm_mb;

    uint64 paddr = 0;
    if (resident_fd >= 0) {
        if (HAP_mmap_get((int)resident_fd, (void **)&g_resident_ddr, &paddr) == 0) {
            g_resident_fd = (int32_t)resident_fd;
        }
    }
    if (expert_cache_fd >= 0) {
        if (HAP_mmap_get((int)expert_cache_fd, (void **)&g_exp_ddr, &paddr) == 0) {
            g_exp_fd = (int32_t)expert_cache_fd;
        }
    }
    return (g_vtcm_ptr && g_exp_ddr) ? AEE_SUCCESS : AEE_EFAILED;
}

AEEResult qwen4_npu_run_moe_experts(
    remote_handle64 h,
    const uint64 *expert_cache_offsets,
    int expert_cache_offsetsLen,
    const float *expert_weights,
    int expert_weightsLen,
    uint32 routed_dtype,
    uint32 hidden_size,
    uint32 moe_inter_size,
    const uint16 *x_in_f16,
    int x_in_f16Len,
    uint16 *out_f16,
    int out_f16Len
) {
    (void)h;
    if (!g_vtcm_ptr || !g_exp_ddr ||
        expert_cache_offsetsLen != expert_weightsLen ||
        (uint32)x_in_f16Len < hidden_size || (uint32)out_f16Len < hidden_size) {
        return AEE_EBADPARM;
    }

    size_t row_bytes_in = (routed_dtype == QW4_DSP_TYPE_Q2_G128)
                          ? (((hidden_size + 127U) / 128U) * 36U)
                          : (routed_dtype == QW4_DSP_TYPE_Q1_G64)
                            ? (((hidden_size + 63U) / 64U) * 10U)
                            : (hidden_size * 2U);
    size_t row_bytes_mi = (routed_dtype == QW4_DSP_TYPE_Q2_G128)
                          ? (((moe_inter_size + 127U) / 128U) * 36U)
                          : (routed_dtype == QW4_DSP_TYPE_Q1_G64)
                            ? (((moe_inter_size + 63U) / 64U) * 10U)
                            : (moe_inter_size * 2U);
    size_t gu_bytes = (size_t)(2U * moe_inter_size) * row_bytes_in;
    size_t dn_bytes = (size_t)hidden_size * row_bytes_mi;
    size_t expert_bytes = gu_bytes + dn_bytes;

    /* VTCM layout:
     *   [0 .. slot_stride * 2): double-buffered ping/pong experts
     *   tail (top 512 KB of VTCM): aligned activations, q8 buffers, SwiGLU intermediate, FP32 accum */
    size_t scratch_base = (g_vtcm_bytes >= 2 * 1024 * 1024U) ? (g_vtcm_bytes - 512U * 1024U) : 0U;
    int can_double_buf = (expert_bytes * 2U <= scratch_base);

    uint8_t *scratch = g_vtcm_ptr + scratch_base;
    int8_t  *hvx_tmp = (int8_t *)scratch; /* >= 256 bytes, 128-byte aligned */
    float   *x_f32   = (float *)(scratch + 1024);
    int8_t  *x_q8    = (int8_t *)(scratch + 16384);
    float   *x_gsums = (float *)(scratch + 20480);
    float   *inter   = (float *)(scratch + 24576);
    int8_t  *inter_q = (int8_t *)(scratch + 40960);
    float   *i_gsums = (float *)(scratch + 45056);
    float   *accum   = (float *)(scratch + 49152);

    for (uint32 i = 0; i < hidden_size; i++) x_f32[i] = dsp_fp16_to_fp32(x_in_f16[i]);
    uint32 x_pad = (hidden_size + 127U) & ~127U;
    if (x_pad > hidden_size) memset(x_f32 + hidden_size, 0, (x_pad - hidden_size) * sizeof(float));

    float x_scale = 1.0f;
    quantize_f32_to_i8(x_f32, x_pad, x_q8, &x_scale);
    uint32 n_g128_in = (hidden_size + 127U) / 128U;
    for (uint32 g = 0; g < n_g128_in; g++) {
        float s = 0.0f;
        uint32 end = (g + 1U) * 128U;
        if (end > hidden_size) end = hidden_size;
        for (uint32 i = g * 128U; i < end; i++) s += x_f32[i];
        x_gsums[g] = s;
    }

    memset(accum, 0, hidden_size * sizeof(float));

    uint8_t *slot[2] = { g_vtcm_ptr, g_vtcm_ptr + expert_bytes };
    if (can_double_buf && expert_cache_offsetsLen > 0) {
        memcpy(slot[0], g_exp_ddr + expert_cache_offsets[0], expert_bytes);
    }

    for (int ei = 0; ei < expert_cache_offsetsLen; ei++) {
        const uint8_t *ep = can_double_buf
                            ? slot[ei & 1]
                            : (g_exp_ddr + expert_cache_offsets[ei]);
        if (can_double_buf && ei + 1 < expert_cache_offsetsLen) {
            const uint8_t *nxt = g_exp_ddr + expert_cache_offsets[ei + 1];
            memcpy(slot[(ei & 1) ^ 1], nxt, expert_bytes);
        }

        const uint8_t *w_gate = ep;
        const uint8_t *w_up   = ep + (size_t)moe_inter_size * row_bytes_in;
        const uint8_t *w_down = ep + gu_bytes;

        for (uint32 r = 0; r < moe_inter_size; r++) {
            float gv = 0.0f, uv = 0.0f;
            if (routed_dtype == QW4_DSP_TYPE_Q2_G128) {
                gv = hvx_dot_q2_g128(w_gate + (size_t)r * row_bytes_in, hidden_size, x_f32, x_q8, x_scale, x_gsums, hvx_tmp);
                uv = hvx_dot_q2_g128(w_up   + (size_t)r * row_bytes_in, hidden_size, x_f32, x_q8, x_scale, x_gsums, hvx_tmp);
            } else if (routed_dtype == QW4_DSP_TYPE_Q1_G64) {
                gv = hvx_dot_q1_g64(w_gate + (size_t)r * row_bytes_in, hidden_size, x_q8, x_scale, hvx_tmp);
                uv = hvx_dot_q1_g64(w_up   + (size_t)r * row_bytes_in, hidden_size, x_q8, x_scale, hvx_tmp);
            } else {
                const uint16_t *gh = (const uint16_t *)(w_gate + (size_t)r * row_bytes_in);
                const uint16_t *uh = (const uint16_t *)(w_up   + (size_t)r * row_bytes_in);
                for (uint32 c = 0; c < hidden_size; c++) {
                    gv += dsp_fp16_to_fp32(gh[c]) * x_f32[c];
                    uv += dsp_fp16_to_fp32(uh[c]) * x_f32[c];
                }
            }
            inter[r] = dsp_siluf(gv) * uv;
        }

        uint32 mi_pad = (moe_inter_size + 127U) & ~127U;
        if (mi_pad > moe_inter_size) memset(inter + moe_inter_size, 0, (mi_pad - moe_inter_size) * sizeof(float));
        float i_scale = 1.0f;
        quantize_f32_to_i8(inter, mi_pad, inter_q, &i_scale);
        uint32 n_g128_mi = (moe_inter_size + 127U) / 128U;
        for (uint32 g = 0; g < n_g128_mi; g++) {
            float s = 0.0f;
            uint32 end = (g + 1U) * 128U;
            if (end > moe_inter_size) end = moe_inter_size;
            for (uint32 i = g * 128U; i < end; i++) s += inter[i];
            i_gsums[g] = s;
        }

        float w_sc = expert_weights[ei];
        for (uint32 r = 0; r < hidden_size; r++) {
            float dv = 0.0f;
            if (routed_dtype == QW4_DSP_TYPE_Q2_G128) {
                dv = hvx_dot_q2_g128(w_down + (size_t)r * row_bytes_mi, moe_inter_size, inter, inter_q, i_scale, i_gsums, hvx_tmp);
            } else if (routed_dtype == QW4_DSP_TYPE_Q1_G64) {
                dv = hvx_dot_q1_g64(w_down + (size_t)r * row_bytes_mi, moe_inter_size, inter_q, i_scale, hvx_tmp);
            } else {
                const uint16_t *dh = (const uint16_t *)(w_down + (size_t)r * row_bytes_mi);
                for (uint32 c = 0; c < moe_inter_size; c++) {
                    dv += dsp_fp16_to_fp32(dh[c]) * inter[c];
                }
            }
            accum[r] += w_sc * dv;
        }
    }

    for (uint32 i = 0; i < hidden_size; i++) {
        out_f16[i] = dsp_fp32_to_fp16(accum[i]);
    }
    return AEE_SUCCESS;
}

AEEResult qwen4_npu_run_deltanet_step(
    remote_handle64 h,
    uint32 num_k_heads,
    uint32 num_v_heads,
    uint32 head_dim,
    int32 state_fd,
    uint64 state_byte_offset,
    const float *q_vec, int q_vecLen,
    const float *k_vec, int k_vecLen,
    const float *v_vec, int v_vecLen,
    const float *decay_vec, int decay_vecLen,
    const float *beta_vec, int beta_vecLen,
    float *core_out, int core_outLen
) {
    (void)h;
    (void)q_vecLen;
    (void)k_vecLen;
    (void)v_vecLen;
    (void)decay_vecLen;
    (void)beta_vecLen;
    (void)core_outLen;

    void *base_ptr = NULL;
    uint64 paddr = 0;
    if (HAP_mmap_get((int)state_fd, &base_ptr, &paddr) != 0 || !base_ptr) {
        return AEE_ENOSUCHMAP;
    }

    float *S_all = (float *)((uint8_t *)base_ptr + state_byte_offset);
    uint32 rep = num_v_heads / num_k_heads;
    float *S_vtcm = (float *)g_vtcm_ptr;
    size_t head_bytes = (size_t)head_dim * head_dim * sizeof(float);

    for (uint32 vh = 0; vh < num_v_heads; vh++) {
        uint32 kh = vh / rep;
        const float *qh = q_vec + kh * head_dim;
        const float *khv = k_vec + kh * head_dim;
        const float *vhp = v_vec + vh * head_dim;
        float decay = decay_vec[vh];
        float beta  = beta_vec[vh];

        float *S_ddr = S_all + (size_t)vh * head_dim * head_dim;
        float *S = (S_vtcm && head_bytes <= g_vtcm_bytes) ? S_vtcm : S_ddr;
        if (S != S_ddr) memcpy(S, S_ddr, head_bytes);

        float kv_mem[256] = {0};
        for (uint32 k = 0; k < head_dim; k++) {
            float *Sk = S + (size_t)k * head_dim;
            float kk = khv[k];
            for (uint32 v = 0; v < head_dim; v++) {
                float decayed = Sk[v] * decay;
                Sk[v] = decayed;
                kv_mem[v] += decayed * kk;
            }
        }

        float delta[256];
        for (uint32 v = 0; v < head_dim; v++) delta[v] = (vhp[v] - kv_mem[v]) * beta;

        float *yo = core_out + vh * head_dim;
        memset(yo, 0, head_dim * sizeof(float));
        for (uint32 k = 0; k < head_dim; k++) {
            float *Sk = S + (size_t)k * head_dim;
            float kk = khv[k];
            float qk = qh[k];
            for (uint32 v = 0; v < head_dim; v++) {
                float nv = Sk[v] + kk * delta[v];
                Sk[v] = nv;
                yo[v] += nv * qk;
            }
        }
        if (S != S_ddr) memcpy(S_ddr, S, head_bytes);
    }

    HAP_mmap_put((int)state_fd);
    return AEE_SUCCESS;
}

AEEResult qwen4_npu_deinit(remote_handle64 h) {
    (void)h;
    if (g_pwr_ctx) {
        HAP_power_request_t req;
        memset(&req, 0, sizeof(req));
        req.type = HAP_power_set_DCVS_v3;
        req.dcvs_v3.set_sleep_disable = 1;
        req.dcvs_v3.sleep_disable = 0;
        req.dcvs_v3.set_dcvs_enable = 1;
        req.dcvs_v3.dcvs_enable = 1;
        req.dcvs_v3.dcvs_option = HAP_DCVS_V2_ADJUST_UP_DOWN;
        (void)HAP_power_set(g_pwr_ctx, &req);

        memset(&req, 0, sizeof(req));
        req.type = HAP_power_set_HVX;
        req.hvx.power_up = 0;
        (void)HAP_power_set(g_pwr_ctx, &req);
        g_pwr_ctx = NULL;
    }
    if (g_exp_fd >= 0) { HAP_mmap_put((int)g_exp_fd); g_exp_fd = -1; g_exp_ddr = NULL; }
    if (g_resident_fd >= 0) { HAP_mmap_put((int)g_resident_fd); g_resident_fd = -1; g_resident_ddr = NULL; }
    if (g_vtcm_ctx) { HAP_compute_res_release(g_vtcm_ctx); g_vtcm_ctx = 0; g_vtcm_ptr = NULL; }
    return AEE_SUCCESS;
}
