#define _GNU_SOURCE
#include "qwen4_math.h"
#include <math.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>
#if defined(__ARM_NEON) || defined(__aarch64__)
#include <arm_neon.h>
#endif

static int g_prof_on = -1;
static int g_prof_cat = 0;
static uint64_t g_prof_cat_ns[8];
static uint64_t g_prof_cat_bytes[8];
static uint64_t g_prof_cat_calls[8];
static uint64_t g_prof_io_wait_ns = 0;
static uint64_t g_prof_io_bytes = 0;
static uint64_t g_prof_io_jobs = 0;

static inline uint64_t prof_now_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

int qw4_prof_enabled(void) {
    if (g_prof_on < 0) {
        const char *p = getenv("QW4_PROF");
        g_prof_on = (p && atoi(p) > 0) ? 1 : 0;
    }
    return g_prof_on;
}

void qw4_prof_set_cat(int cat) {
    g_prof_cat = (cat >= 0 && cat < 8) ? cat : 0;
}

void qw4_prof_add_cat(int cat, uint64_t ns, uint64_t bytes) {
    if (!qw4_prof_enabled()) return;
    int c = (cat >= 0 && cat < 8) ? cat : 0;
    g_prof_cat_ns[c] += ns;
    g_prof_cat_bytes[c] += bytes;
    g_prof_cat_calls[c]++;
}

void qw4_prof_add_io(uint64_t wait_ns, uint64_t bytes, uint64_t async_jobs) {
    if (!qw4_prof_enabled()) return;
    g_prof_io_wait_ns += wait_ns;
    g_prof_io_bytes += bytes;
    g_prof_io_jobs += async_jobs;
}

void qw4_prof_reset(void) {
    memset(g_prof_cat_ns, 0, sizeof(g_prof_cat_ns));
    memset(g_prof_cat_bytes, 0, sizeof(g_prof_cat_bytes));
    memset(g_prof_cat_calls, 0, sizeof(g_prof_cat_calls));
    g_prof_io_wait_ns = 0;
    g_prof_io_bytes = 0;
    g_prof_io_jobs = 0;
}

void qw4_prof_dump(int tokens) {
    if (!qw4_prof_enabled() || tokens <= 0) return;
    static const char *names[8] = {"other", "shared_exp", "routed_exp", "lm_head", "attn_dn", "hc_mix", "dn_qsa_op", "norm_misc"};
    uint64_t tot_ns = 0;
    for (int i = 0; i < 8; i++) tot_ns += g_prof_cat_ns[i];
    fprintf(stderr, "\n[PROF] (%d tokens, total accounted=%.2f ms/tok, io_wait=%.2f ms/tok, io=%.1f MB @ %llu jobs)\n",
            tokens, (double)tot_ns / (1e6 * tokens),
            (double)g_prof_io_wait_ns / (1e6 * tokens),
            (double)g_prof_io_bytes / 1e6,
            (unsigned long long)g_prof_io_jobs);
    for (int i = 0; i < 8; i++) {
        if (g_prof_cat_calls[i] == 0) continue;
        double ms_tok = (double)g_prof_cat_ns[i] / (1e6 * tokens);
        double gb_s = (g_prof_cat_ns[i] > 0) ? ((double)g_prof_cat_bytes[i] / (double)g_prof_cat_ns[i]) : 0.0;
        fprintf(stderr, "  %-10s: %6.2f ms/tok | %6.1f MB/tok | %5.2f GB/s | %llu calls\n",
                names[i], ms_tok, (double)g_prof_cat_bytes[i] / (1e6 * tokens), gb_s,
                (unsigned long long)g_prof_cat_calls[i]);
    }
}

static inline float qw4_h2f_fast(const void *p) {
#if defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC)
    __fp16 h;
    memcpy(&h, p, 2);
    return (float)h;
#else
    uint16_t h;
    memcpy(&h, p, 2);
    return qw4_fp16_to_fp32(h);
#endif
}

static int8_t g_cpu_q1_lut[256][8];
static pthread_once_t g_q1_lut_once = PTHREAD_ONCE_INIT;
static atomic_int g_q1_lut_ready = 0;

static void init_cpu_q1_lut(void) {
    for (int b = 0; b < 256; b++) {
        for (int i = 0; i < 8; i++) {
            g_cpu_q1_lut[b][i] = ((b >> i) & 1) ? (int8_t)1 : (int8_t)-1;
        }
    }
    atomic_store_explicit(&g_q1_lut_ready, 1, memory_order_release);
}

float qw4_fp16_to_fp32(uint16_t h) {
    uint32_t sign = ((uint32_t)h & 0x8000U) << 16;
    uint32_t exp  = (h >> 10) & 0x1FU;
    uint32_t frac = h & 0x03FFU;
    uint32_t out;
    if (exp == 0) {
        if (frac == 0) {
            out = sign;
        } else {
            exp = 127 - 14;
            while ((frac & 0x0400U) == 0) {
                frac <<= 1;
                exp--;
            }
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

uint16_t qw4_fp32_to_fp16(float f) {
    uint32_t bits;
    memcpy(&bits, &f, 4);
    uint32_t sign = (bits >> 16) & 0x8000U;
    int32_t  exp  = (int32_t)((bits >> 23) & 0xFFU) - 127 + 15;
    uint32_t frac = bits & 0x7FFFFFU;

    if ((bits & 0x7FFFFFFFU) == 0) return (uint16_t)sign;
    if (((bits >> 23) & 0xFFU) == 0xFFU) {
        if (frac != 0) return (uint16_t)(sign | 0x7E00U | (frac >> 13));
        return (uint16_t)(sign | 0x7C00U);
    }
    if (exp <= 0) {
        if (exp < -10) return (uint16_t)sign;
        frac = (frac | 0x800000U) >> (1 - exp);
        uint32_t r = (frac + 0x1000U) >> 13;
        return (uint16_t)(sign | r);
    }
    if (exp >= 31) return (uint16_t)(sign | 0x7C00U);
    /* Round to nearest even */
    uint32_t round_bit = 0x1000U;
    if ((frac & 0x1FFFU) == round_bit && ((frac >> 13) & 1U) == 0) {
        round_bit = 0;
    }
    uint32_t m = (frac + round_bit) >> 13;
    if (m >= 0x400U) {
        m = 0;
        exp++;
        if (exp >= 31) return (uint16_t)(sign | 0x7C00U);
    }
    return (uint16_t)(sign | ((uint32_t)exp << 10) | (m & 0x3FFU));
}

float qw4_sigmoidf(float x) {
    if (x >= 0.0f) {
        float e = expf(-x);
        return 1.0f / (1.0f + e);
    } else {
        float e = expf(x);
        return e / (1.0f + e);
    }
}

float qw4_siluf(float x) {
    return x * qw4_sigmoidf(x);
}

float qw4_softplusf(float x) {
    if (x > 20.0f) return x;
    return log1pf(expf(x));
}

void qw4_dequant_row(const void *src, uint32_t dtype, size_t cols, float *dst) {
    switch ((Qw4DType)dtype) {
        case QW4_TYPE_F32: {
            memcpy(dst, src, cols * sizeof(float));
            break;
        }
        case QW4_TYPE_FP16: {
            const uint16_t *h = (const uint16_t *)src;
            size_t i = 0;
#if defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC)
            for (; i + 8 <= cols; i += 8) {
                float16x8_t hw = vreinterpretq_f16_u16(vld1q_u16(h + i));
                vst1q_f32(dst + i,     vcvt_f32_f16(vget_low_f16(hw)));
                vst1q_f32(dst + i + 4, vcvt_high_f32_f16(hw));
            }
#endif
            for (; i < cols; i++) dst[i] = qw4_fp16_to_fp32(h[i]);
            break;
        }
        case QW4_TYPE_Q4_G64: {
            const Qw4BlockQ4_G64 *b = (const Qw4BlockQ4_G64 *)src;
            size_t nb = (cols + 63ULL) / 64ULL;
            for (size_t bi = 0; bi < nb; bi++) {
                float d = qw4_fp16_to_fp32(b[bi].d);
                float m = qw4_fp16_to_fp32(b[bi].m);
                size_t base = bi * 64ULL;
                size_t rem = cols - base;
                size_t n = rem < 64ULL ? rem : 64ULL;
                for (size_t i = 0; i < n; i++) {
                    uint8_t byte = b[bi].qs[i >> 1];
                    uint8_t q = (i & 1ULL) ? (byte >> 4) : (byte & 0xFU);
                    dst[base + i] = m + d * (float)q;
                }
            }
            break;
        }
        case QW4_TYPE_Q4_G128: {
            const Qw4BlockQ4_G128 *b = (const Qw4BlockQ4_G128 *)src;
            size_t nb = (cols + 127ULL) / 128ULL;
            for (size_t bi = 0; bi < nb; bi++) {
                float d = qw4_fp16_to_fp32(b[bi].d);
                float m = qw4_fp16_to_fp32(b[bi].m);
                size_t base = bi * 128ULL;
                size_t rem = cols - base;
                size_t n = rem < 128ULL ? rem : 128ULL;
                for (size_t i = 0; i < n; i++) {
                    uint8_t byte = b[bi].qs[i >> 1];
                    uint8_t q = (i & 1ULL) ? (byte >> 4) : (byte & 0xFU);
                    dst[base + i] = m + d * (float)q;
                }
            }
            break;
        }
        case QW4_TYPE_Q2_G128: {
            const Qw4BlockQ2_G128 *b = (const Qw4BlockQ2_G128 *)src;
            size_t nb = (cols + 127ULL) / 128ULL;
            for (size_t bi = 0; bi < nb; bi++) {
                float d = qw4_fp16_to_fp32(b[bi].d);
                float m = qw4_fp16_to_fp32(b[bi].m);
                size_t base = bi * 128ULL;
                size_t rem = cols - base;
                size_t n = rem < 128ULL ? rem : 128ULL;
                for (size_t i = 0; i < n; i++) {
                    uint8_t byte = b[bi].qs[i >> 2];
                    uint8_t q = (byte >> ((i & 3ULL) * 2ULL)) & 0x3U;
                    dst[base + i] = m + d * (float)q;
                }
            }
            break;
        }
        case QW4_TYPE_Q1_G64: {
            const Qw4BlockQ1_G64 *b = (const Qw4BlockQ1_G64 *)src;
            size_t nb = (cols + 63ULL) / 64ULL;
            for (size_t bi = 0; bi < nb; bi++) {
                float d = qw4_fp16_to_fp32(b[bi].d);
                size_t base = bi * 64ULL;
                size_t rem = cols - base;
                size_t n = rem < 64ULL ? rem : 64ULL;
                for (size_t i = 0; i < n; i++) {
                    uint8_t bit = (b[bi].bits[i >> 3] >> (i & 7ULL)) & 1U;
                    dst[base + i] = bit ? d : -d;
                }
            }
            break;
        }
        case QW4_TYPE_Q3_G64: {
            const Qw4BlockQ3_G64 *b = (const Qw4BlockQ3_G64 *)src;
            size_t nb = (cols + 63ULL) / 64ULL;
            for (size_t bi = 0; bi < nb; bi++) {
                float d = qw4_fp16_to_fp32(b[bi].d);
                float m = qw4_fp16_to_fp32(b[bi].m);
                size_t base = bi * 64ULL;
                size_t rem = cols - base;
                size_t n = rem < 64ULL ? rem : 64ULL;
                for (size_t j = 0; j < n; j++) {
                    size_t s = (j >= 32ULL) ? 1ULL : 0ULL;
                    size_t r = j & 31ULL;
                    size_t k = r >> 1;
                    size_t o = r & 1ULL;
                    size_t slot = s * 2ULL + o;
                    uint8_t q2 = (b[bi].lo2[k] >> (slot * 2ULL)) & 3U;
                    uint8_t q1 = (b[bi].hi1[slot * 2ULL + (k >> 3)] >> (k & 7ULL)) & 1U;
                    dst[base + j] = m + d * (float)(q2 | (uint8_t)(q1 << 2));
                }
            }
            break;
        }
        case QW4_TYPE_Q3_G128: {
            const Qw4BlockQ3_G128 *b = (const Qw4BlockQ3_G128 *)src;
            size_t nb = (cols + 127ULL) / 128ULL;
            for (size_t bi = 0; bi < nb; bi++) {
                float d = qw4_fp16_to_fp32(b[bi].d);
                float m = qw4_fp16_to_fp32(b[bi].m);
                size_t base = bi * 128ULL;
                size_t rem = cols - base;
                size_t n = rem < 128ULL ? rem : 128ULL;
                for (size_t j = 0; j < n; j++) {
                    const uint8_t *lo2 = (j < 64ULL) ? b[bi].lo2_0 : b[bi].lo2_1;
                    const uint8_t *hi1 = (j < 64ULL) ? b[bi].hi1_0 : b[bi].hi1_1;
                    size_t jj = j & 63ULL;
                    size_t s = (jj >= 32ULL) ? 1ULL : 0ULL;
                    size_t r = jj & 31ULL;
                    size_t k = r >> 1;
                    size_t o = r & 1ULL;
                    size_t slot = s * 2ULL + o;
                    uint8_t q2 = (lo2[k] >> (slot * 2ULL)) & 3U;
                    uint8_t q1 = (hi1[slot * 2ULL + (k >> 3)] >> (k & 7ULL)) & 1U;
                    dst[base + j] = m + d * (float)(q2 | (uint8_t)(q1 << 2));
                }
            }
            break;
        }
    }
}

float qw4_dot_row(const void *row_w, uint32_t dtype, size_t cols, const float *x) {
    switch ((Qw4DType)dtype) {
        case QW4_TYPE_F32: {
            const float *w = (const float *)row_w;
            float sum = 0.0f;
#if defined(__ARM_NEON) || defined(__aarch64__)
            float32x4_t vacc = vdupq_n_f32(0.0f);
            size_t i = 0;
            for (; i + 4 <= cols; i += 4) {
                vacc = vfmaq_f32(vacc, vld1q_f32(w + i), vld1q_f32(x + i));
            }
            sum = vaddvq_f32(vacc);
            for (; i < cols; i++) sum += w[i] * x[i];
#else
            for (size_t i = 0; i < cols; i++) sum += w[i] * x[i];
#endif
            return sum;
        }
        case QW4_TYPE_FP16: {
            const uint16_t *h = (const uint16_t *)row_w;
            float sum = 0.0f;
            size_t i = 0;
#if defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC)
            float32x4_t a0 = vdupq_n_f32(0.0f), a1 = a0, a2 = a0, a3 = a0;
            for (; i + 16 <= cols; i += 16) {
                float16x8_t w0 = vreinterpretq_f16_u16(vld1q_u16(h + i));
                float16x8_t w1 = vreinterpretq_f16_u16(vld1q_u16(h + i + 8));
                a0 = vfmaq_f32(a0, vcvt_f32_f16(vget_low_f16(w0)),  vld1q_f32(x + i));
                a1 = vfmaq_f32(a1, vcvt_high_f32_f16(w0),           vld1q_f32(x + i + 4));
                a2 = vfmaq_f32(a2, vcvt_f32_f16(vget_low_f16(w1)),  vld1q_f32(x + i + 8));
                a3 = vfmaq_f32(a3, vcvt_high_f32_f16(w1),           vld1q_f32(x + i + 12));
            }
            for (; i + 4 <= cols; i += 4) {
                float16x4_t hw = vreinterpret_f16_u16(vld1_u16(h + i));
                a0 = vfmaq_f32(a0, vcvt_f32_f16(hw), vld1q_f32(x + i));
            }
            sum = vaddvq_f32(vaddq_f32(vaddq_f32(a0, a1), vaddq_f32(a2, a3)));
#endif
            for (; i < cols; i++) {
                sum += qw4_h2f_fast(h + i) * x[i];
            }
            return sum;
        }
        case QW4_TYPE_Q4_G64: {
            const Qw4BlockQ4_G64 *b = (const Qw4BlockQ4_G64 *)row_w;
            size_t nb = (cols + 63ULL) / 64ULL;
            float total = 0.0f;
            for (size_t bi = 0; bi < nb; bi++) {
                float d = qw4_fp16_to_fp32(b[bi].d);
                float m = qw4_fp16_to_fp32(b[bi].m);
                size_t base = bi * 64ULL;
                size_t rem = cols - base;
                size_t n = rem < 64ULL ? rem : 64ULL;
                float qdot = 0.0f, xsum = 0.0f;
                const float *xp = x + base;
#if defined(__aarch64__)
                    if (n == 64ULL) {
                        uint8x16_t b0 = vld1q_u8(b[bi].qs);
                        uint8x16_t b1 = vld1q_u8(b[bi].qs + 16);
                        uint8x16_t mask = vdupq_n_u8(0x0F);
                        uint8x16_t lo0 = vandq_u8(b0, mask);
                        uint8x16_t hi0 = vshrq_n_u8(b0, 4);
                        uint8x16_t lo1 = vandq_u8(b1, mask);
                        uint8x16_t hi1 = vshrq_n_u8(b1, 4);
                        uint8x16_t qs[4] = {
                            vzip1q_u8(lo0, hi0), vzip2q_u8(lo0, hi0),
                            vzip1q_u8(lo1, hi1), vzip2q_u8(lo1, hi1)
                        };
                        float32x4_t vd0 = vdupq_n_f32(0.0f), vd1 = vdupq_n_f32(0.0f);
                        float32x4_t vs0 = vdupq_n_f32(0.0f), vs1 = vdupq_n_f32(0.0f);
                        for (int c = 0; c < 4; c++) {
                            const float *cp = xp + c * 16;
                            uint16x8_t qlo16 = vmovl_u8(vget_low_u8(qs[c]));
                            uint16x8_t qhi16 = vmovl_u8(vget_high_u8(qs[c]));
                            float32x4_t f0 = vcvtq_f32_u32(vmovl_u16(vget_low_u16(qlo16)));
                            float32x4_t f1 = vcvtq_f32_u32(vmovl_u16(vget_high_u16(qlo16)));
                            float32x4_t f2 = vcvtq_f32_u32(vmovl_u16(vget_low_u16(qhi16)));
                            float32x4_t f3 = vcvtq_f32_u32(vmovl_u16(vget_high_u16(qhi16)));
                            float32x4_t x0 = vld1q_f32(cp);
                            float32x4_t x1 = vld1q_f32(cp + 4);
                            float32x4_t x2 = vld1q_f32(cp + 8);
                            float32x4_t x3 = vld1q_f32(cp + 12);
                            vd0 = vfmaq_f32(vd0, f0, x0);
                            vd1 = vfmaq_f32(vd1, f1, x1);
                            vd0 = vfmaq_f32(vd0, f2, x2);
                            vd1 = vfmaq_f32(vd1, f3, x3);
                            vs0 = vaddq_f32(vs0, vaddq_f32(x0, x2));
                            vs1 = vaddq_f32(vs1, vaddq_f32(x1, x3));
                        }
                        qdot = vaddvq_f32(vaddq_f32(vd0, vd1));
                        xsum = vaddvq_f32(vaddq_f32(vs0, vs1));
                    } else
#endif
                    {
                        for (size_t i = 0; i < n; i += 2) {
                            uint8_t byte = b[bi].qs[i >> 1];
                            float x0 = xp[i];
                            qdot += (float)(byte & 0xFU) * x0;
                            xsum += x0;
                            if (i + 1 < n) {
                                float x1 = xp[i + 1];
                                qdot += (float)(byte >> 4) * x1;
                                xsum += x1;
                            }
                        }
                    }
                    total += m * xsum + d * qdot;
            }
            return total;
        }
        case QW4_TYPE_Q4_G128: {
            const Qw4BlockQ4_G128 *b = (const Qw4BlockQ4_G128 *)row_w;
            size_t nb = (cols + 127ULL) / 128ULL;
            float total = 0.0f;
            for (size_t bi = 0; bi < nb; bi++) {
                float d = qw4_fp16_to_fp32(b[bi].d);
                float m = qw4_fp16_to_fp32(b[bi].m);
                size_t base = bi * 128ULL;
                size_t rem = cols - base;
                size_t n = rem < 128ULL ? rem : 128ULL;
                float qdot = 0.0f, xsum = 0.0f;
                const float *xp = x + base;
                for (size_t i = 0; i < n; i += 2) {
                    uint8_t byte = b[bi].qs[i >> 1];
                    float x0 = xp[i];
                    qdot += (float)(byte & 0xFU) * x0;
                    xsum += x0;
                    if (i + 1 < n) {
                        float x1 = xp[i + 1];
                        qdot += (float)(byte >> 4) * x1;
                        xsum += x1;
                    }
                }
                total += m * xsum + d * qdot;
            }
            return total;
        }
        case QW4_TYPE_Q2_G128: {
            const Qw4BlockQ2_G128 *b = (const Qw4BlockQ2_G128 *)row_w;
            size_t nb = (cols + 127ULL) / 128ULL;
            float total = 0.0f;
            for (size_t bi = 0; bi < nb; bi++) {
                float d = qw4_fp16_to_fp32(b[bi].d);
                float m = qw4_fp16_to_fp32(b[bi].m);
                size_t base = bi * 128ULL;
                size_t rem = cols - base;
                size_t n = rem < 128ULL ? rem : 128ULL;
                float qdot = 0.0f, xsum = 0.0f;
                const float *xp = x + base;
                for (size_t i = 0; i < n; i += 4) {
                    uint8_t byte = b[bi].qs[i >> 2];
                    for (size_t s = 0; s < 4 && (i + s) < n; s++) {
                        float xv = xp[i + s];
                        qdot += (float)((byte >> (s * 2ULL)) & 0x3U) * xv;
                        xsum += xv;
                    }
                }
                total += m * xsum + d * qdot;
            }
            return total;
        }
        case QW4_TYPE_Q1_G64: {
            if (__builtin_expect(!atomic_load_explicit(&g_q1_lut_ready, memory_order_acquire), 0)) {
                pthread_once(&g_q1_lut_once, init_cpu_q1_lut);
            }
            const Qw4BlockQ1_G64 *b = (const Qw4BlockQ1_G64 *)row_w;
            size_t nb = (cols + 63ULL) / 64ULL;
            float total = 0.0f;
            for (size_t bi = 0; bi < nb; bi++) {
                float d = qw4_fp16_to_fp32(b[bi].d);
                size_t base = bi * 64ULL;
                size_t rem = cols - base;
                size_t n = rem < 64ULL ? rem : 64ULL;
                const float *xp = x + base;
                float gsum = 0.0f;
#if defined(__aarch64__)
                if (n == 64ULL) {
                    float32x4_t va = vdupq_n_f32(0.0f);
                    float32x4_t vb = vdupq_n_f32(0.0f);
                    for (int k = 0; k < 8; k++) {
                        int16x8_t s16 = vmovl_s8(vld1_s8(g_cpu_q1_lut[b[bi].bits[k]]));
                        float32x4_t w0 = vcvtq_f32_s32(vmovl_s16(vget_low_s16(s16)));
                        float32x4_t w1 = vcvtq_f32_s32(vmovl_s16(vget_high_s16(s16)));
                        va = vfmaq_f32(va, w0, vld1q_f32(xp + k * 8));
                        vb = vfmaq_f32(vb, w1, vld1q_f32(xp + k * 8 + 4));
                    }
                    gsum = vaddvq_f32(vaddq_f32(va, vb));
                } else
#endif
                {
                    for (size_t i = 0; i < n; i++) {
                        uint8_t bit = (b[bi].bits[i >> 3] >> (i & 7ULL)) & 1U;
                        gsum += bit ? xp[i] : -xp[i];
                    }
                }
                total += d * gsum;
            }
            return total;
        }
        case QW4_TYPE_Q3_G64: {
            const Qw4BlockQ3_G64 *b = (const Qw4BlockQ3_G64 *)row_w;
            size_t nb = (cols + 63ULL) / 64ULL;
            float total = 0.0f;
            for (size_t bi = 0; bi < nb; bi++) {
                float d = qw4_fp16_to_fp32(b[bi].d);
                float m = qw4_fp16_to_fp32(b[bi].m);
                size_t base = bi * 64ULL;
                size_t rem = cols - base;
                size_t n = rem < 64ULL ? rem : 64ULL;
                const float *xp = x + base;
                float qdot = 0.0f, xsum = 0.0f;
                for (size_t j = 0; j < n; j++) {
                    size_t s = (j >= 32ULL) ? 1ULL : 0ULL;
                    size_t r = j & 31ULL;
                    size_t k = r >> 1;
                    size_t o = r & 1ULL;
                    size_t slot = s * 2ULL + o;
                    uint8_t q2 = (b[bi].lo2[k] >> (slot * 2ULL)) & 3U;
                    uint8_t q1 = (b[bi].hi1[slot * 2ULL + (k >> 3)] >> (k & 7ULL)) & 1U;
                    float xv = xp[j];
                    qdot += (float)(q2 | (uint8_t)(q1 << 2)) * xv;
                    xsum += xv;
                }
                total += m * xsum + d * qdot;
            }
            return total;
        }
        case QW4_TYPE_Q3_G128: {
            const Qw4BlockQ3_G128 *b = (const Qw4BlockQ3_G128 *)row_w;
            size_t nb = (cols + 127ULL) / 128ULL;
            float total = 0.0f;
            for (size_t bi = 0; bi < nb; bi++) {
                float d = qw4_fp16_to_fp32(b[bi].d);
                float m = qw4_fp16_to_fp32(b[bi].m);
                size_t base = bi * 128ULL;
                size_t rem = cols - base;
                size_t n = rem < 128ULL ? rem : 128ULL;
                const float *xp = x + base;
                float qdot = 0.0f, xsum = 0.0f;
                for (size_t j = 0; j < n; j++) {
                    const uint8_t *lo2 = (j < 64ULL) ? b[bi].lo2_0 : b[bi].lo2_1;
                    const uint8_t *hi1 = (j < 64ULL) ? b[bi].hi1_0 : b[bi].hi1_1;
                    size_t jj = j & 63ULL;
                    size_t s = (jj >= 32ULL) ? 1ULL : 0ULL;
                    size_t r = jj & 31ULL;
                    size_t k = r >> 1;
                    size_t o = r & 1ULL;
                    size_t slot = s * 2ULL + o;
                    uint8_t q2 = (lo2[k] >> (slot * 2ULL)) & 3U;
                    uint8_t q1 = (hi1[slot * 2ULL + (k >> 3)] >> (k & 7ULL)) & 1U;
                    float xv = xp[j];
                    qdot += (float)(q2 | (uint8_t)(q1 << 2)) * xv;
                    xsum += xv;
                }
                total += m * xsum + d * qdot;
            }
            return total;
        }
    }
    return 0.0f;
}

#if defined(__aarch64__)
static inline void dot_fp16_fast2(const void *row_a, const void *row_b, size_t cols, const float *x,
                                  float *oa, float *ob) {
#if defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC)
    const uint16_t *ha = (const uint16_t *)row_a;
    const uint16_t *hb = (const uint16_t *)row_b;
    float32x4_t a0 = vdupq_n_f32(0.0f), a1 = a0, a2 = a0, a3 = a0;
    float32x4_t b0 = a0, b1 = a0, b2 = a0, b3 = a0;
    size_t i = 0;
    for (; i + 16 <= cols; i += 16) {
        float32x4_t x0 = vld1q_f32(x + i);
        float32x4_t x1 = vld1q_f32(x + i + 4);
        float32x4_t x2 = vld1q_f32(x + i + 8);
        float32x4_t x3 = vld1q_f32(x + i + 12);
        float16x8_t wa0 = vreinterpretq_f16_u16(vld1q_u16(ha + i));
        float16x8_t wa1 = vreinterpretq_f16_u16(vld1q_u16(ha + i + 8));
        float16x8_t wb0 = vreinterpretq_f16_u16(vld1q_u16(hb + i));
        float16x8_t wb1 = vreinterpretq_f16_u16(vld1q_u16(hb + i + 8));
        a0 = vfmaq_f32(a0, vcvt_f32_f16(vget_low_f16(wa0)), x0);
        a1 = vfmaq_f32(a1, vcvt_high_f32_f16(wa0),          x1);
        a2 = vfmaq_f32(a2, vcvt_f32_f16(vget_low_f16(wa1)), x2);
        a3 = vfmaq_f32(a3, vcvt_high_f32_f16(wa1),          x3);
        b0 = vfmaq_f32(b0, vcvt_f32_f16(vget_low_f16(wb0)), x0);
        b1 = vfmaq_f32(b1, vcvt_high_f32_f16(wb0),          x1);
        b2 = vfmaq_f32(b2, vcvt_f32_f16(vget_low_f16(wb1)), x2);
        b3 = vfmaq_f32(b3, vcvt_high_f32_f16(wb1),          x3);
    }
    float sa = vaddvq_f32(vaddq_f32(vaddq_f32(a0, a1), vaddq_f32(a2, a3)));
    float sb = vaddvq_f32(vaddq_f32(vaddq_f32(b0, b1), vaddq_f32(b2, b3)));
    for (; i < cols; i++) {
        float xv = x[i];
        sa += qw4_h2f_fast(ha + i) * xv;
        sb += qw4_h2f_fast(hb + i) * xv;
    }
    *oa = sa;
    *ob = sb;
#else
    *oa = qw4_dot_row(row_a, QW4_TYPE_FP16, cols, x);
    *ob = qw4_dot_row(row_b, QW4_TYPE_FP16, cols, x);
#endif
}
#endif

#if defined(__ARM_FEATURE_DOTPROD)
static void quantize_x_g64_i8(const float *x, size_t nb, int8_t *xq, float *xsc, float *xsum) {
    for (size_t bi = 0; bi < nb; bi++) {
        const float *xp = x + bi * 64ULL;
        float32x4_t vabs0 = vdupq_n_f32(0.0f), vabs1 = vdupq_n_f32(0.0f);
        float32x4_t vsum0 = vdupq_n_f32(0.0f), vsum1 = vdupq_n_f32(0.0f);
        for (int k = 0; k < 64; k += 16) {
            float32x4_t x0 = vld1q_f32(xp + k);
            float32x4_t x1 = vld1q_f32(xp + k + 4);
            float32x4_t x2 = vld1q_f32(xp + k + 8);
            float32x4_t x3 = vld1q_f32(xp + k + 12);
            vabs0 = vmaxq_f32(vabs0, vmaxq_f32(vabsq_f32(x0), vabsq_f32(x1)));
            vabs1 = vmaxq_f32(vabs1, vmaxq_f32(vabsq_f32(x2), vabsq_f32(x3)));
            vsum0 = vaddq_f32(vsum0, vaddq_f32(x0, x1));
            vsum1 = vaddq_f32(vsum1, vaddq_f32(x2, x3));
        }
        float amax = vmaxvq_f32(vmaxq_f32(vabs0, vabs1));
        float sc = (amax > 1e-12f) ? (amax / 127.0f) : 0.0f;
        float inv = (amax > 1e-12f) ? (127.0f / amax) : 0.0f;
        xsc[bi] = sc;
        xsum[bi] = vaddvq_f32(vaddq_f32(vsum0, vsum1));
        float32x4_t vinv = vdupq_n_f32(inv);
        int8_t *qp = xq + bi * 64ULL;
        /* Deinterleaved even/odd layout matches low/high nibbles & 2-vqtbl Q1 without vzip */
        for (int k = 0; k < 64; k += 32) {
            int32x4_t i0 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(xp + k),      vinv));
            int32x4_t i1 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(xp + k + 4),  vinv));
            int32x4_t i2 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(xp + k + 8),  vinv));
            int32x4_t i3 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(xp + k + 12), vinv));
            int32x4_t i4 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(xp + k + 16), vinv));
            int32x4_t i5 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(xp + k + 20), vinv));
            int32x4_t i6 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(xp + k + 24), vinv));
            int32x4_t i7 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(xp + k + 28), vinv));
            int8x16_t qa = vcombine_s8(vqmovn_s16(vcombine_s16(vqmovn_s32(i0), vqmovn_s32(i1))),
                                       vqmovn_s16(vcombine_s16(vqmovn_s32(i2), vqmovn_s32(i3))));
            int8x16_t qb = vcombine_s8(vqmovn_s16(vcombine_s16(vqmovn_s32(i4), vqmovn_s32(i5))),
                                       vqmovn_s16(vcombine_s16(vqmovn_s32(i6), vqmovn_s32(i7))));
            vst1q_s8(qp + k,      vuzp1q_s8(qa, qb));
            vst1q_s8(qp + k + 16, vuzp2q_s8(qa, qb));
        }
    }
}

static inline float dot_q4_g64_sdot(const void *row_w, size_t nb, const int8_t *xq,
                                      const float *xsc, const float *xsum) {
    const uint8_t *b = (const uint8_t *)row_w;
    const uint8x16_t mask = vdupq_n_u8(0x0F);
    float32x4_t accf = vdupq_n_f32(0.0f);
    float msum = 0.0f;
    for (size_t bi = 0; bi < nb; bi++, b += 36) {
        if (bi + 2 < nb) __builtin_prefetch(b + 144, 0, 0);
        float d = qw4_h2f_fast(b);
        float m = qw4_h2f_fast(b + 2);
        uint8x16_t b0 = vld1q_u8(b + 4);
        uint8x16_t b1 = vld1q_u8(b + 20);
        const int8_t *xp = xq + bi * 64ULL;
        int32x4_t acc = vdupq_n_s32(0);
        acc = vdotq_s32(acc, vreinterpretq_s8_u8(vandq_u8(b0, mask)), vld1q_s8(xp));
        acc = vdotq_s32(acc, vreinterpretq_s8_u8(vshrq_n_u8(b0, 4)),  vld1q_s8(xp + 16));
        acc = vdotq_s32(acc, vreinterpretq_s8_u8(vandq_u8(b1, mask)), vld1q_s8(xp + 32));
        acc = vdotq_s32(acc, vreinterpretq_s8_u8(vshrq_n_u8(b1, 4)),  vld1q_s8(xp + 48));
        accf = vfmaq_n_f32(accf, vcvtq_f32_s32(acc), d * xsc[bi]);
        msum += m * xsum[bi];
    }
    return vaddvq_f32(accf) + msum;
}

static inline void dot_q4_g64_fast2(const void *row_a, const void *row_b, size_t nb, const int8_t *xq,
                                    const float *xsc, const float *xsum, float *oa, float *ob) {
    const uint8_t *pa = (const uint8_t *)row_a, *pb = (const uint8_t *)row_b;
    const uint8x16_t mask = vdupq_n_u8(0x0F);
    float32x4_t fa = vdupq_n_f32(0.0f), fb = vdupq_n_f32(0.0f);
    float ma = 0.0f, mb = 0.0f;
    for (size_t bi = 0; bi < nb; bi++, pa += 36, pb += 36) {
        if (bi + 2 < nb) {
            __builtin_prefetch(pa + 144, 0, 0);
            __builtin_prefetch(pb + 144, 0, 0);
        }
        const int8_t *xp = xq + bi * 64ULL;
        int8x16_t x0 = vld1q_s8(xp), x1 = vld1q_s8(xp + 16), x2 = vld1q_s8(xp + 32), x3 = vld1q_s8(xp + 48);
        float s = xsc[bi], xs = xsum[bi];
        {
            uint8x16_t b0 = vld1q_u8(pa + 4), b1 = vld1q_u8(pa + 20);
            int32x4_t acc = vdupq_n_s32(0);
            acc = vdotq_s32(acc, vreinterpretq_s8_u8(vandq_u8(b0, mask)), x0);
            acc = vdotq_s32(acc, vreinterpretq_s8_u8(vshrq_n_u8(b0, 4)),  x1);
            acc = vdotq_s32(acc, vreinterpretq_s8_u8(vandq_u8(b1, mask)), x2);
            acc = vdotq_s32(acc, vreinterpretq_s8_u8(vshrq_n_u8(b1, 4)),  x3);
            fa = vfmaq_n_f32(fa, vcvtq_f32_s32(acc), qw4_h2f_fast(pa) * s);
            ma += qw4_h2f_fast(pa + 2) * xs;
        }
        {
            uint8x16_t b0 = vld1q_u8(pb + 4), b1 = vld1q_u8(pb + 20);
            int32x4_t acc = vdupq_n_s32(0);
            acc = vdotq_s32(acc, vreinterpretq_s8_u8(vandq_u8(b0, mask)), x0);
            acc = vdotq_s32(acc, vreinterpretq_s8_u8(vshrq_n_u8(b0, 4)),  x1);
            acc = vdotq_s32(acc, vreinterpretq_s8_u8(vandq_u8(b1, mask)), x2);
            acc = vdotq_s32(acc, vreinterpretq_s8_u8(vshrq_n_u8(b1, 4)),  x3);
            fb = vfmaq_n_f32(fb, vcvtq_f32_s32(acc), qw4_h2f_fast(pb) * s);
            mb += qw4_h2f_fast(pb + 2) * xs;
        }
    }
    *oa = vaddvq_f32(fa) + ma;
    *ob = vaddvq_f32(fb) + mb;
}

static inline void dot_q4_g64_fast4(const void *r0p, const void *r1p, const void *r2p, const void *r3p,
                                    size_t nb, const int8_t *xq, const float *xsc, const float *xsum,
                                    float out4[4]) {
    const uint8_t *p0 = (const uint8_t *)r0p, *p1 = (const uint8_t *)r1p;
    const uint8_t *p2 = (const uint8_t *)r2p, *p3 = (const uint8_t *)r3p;
    const uint8x16_t mask = vdupq_n_u8(0x0F);
    float32x4_t f0 = vdupq_n_f32(0.0f), f1 = f0, f2 = f0, f3 = f0;
    float m0 = 0.0f, m1 = 0.0f, m2 = 0.0f, m3 = 0.0f;
    for (size_t bi = 0; bi < nb; bi++, p0 += 36, p1 += 36, p2 += 36, p3 += 36) {
        if (bi + 2 < nb) {
            __builtin_prefetch(p0 + 144, 0, 0);
            __builtin_prefetch(p1 + 144, 0, 0);
            __builtin_prefetch(p2 + 144, 0, 0);
            __builtin_prefetch(p3 + 144, 0, 0);
        }
        const int8_t *xp = xq + bi * 64ULL;
        int8x16_t x0 = vld1q_s8(xp), x1 = vld1q_s8(xp + 16), x2 = vld1q_s8(xp + 32), x3 = vld1q_s8(xp + 48);
        float s = xsc[bi], xs = xsum[bi];
        {
            uint8x16_t b0 = vld1q_u8(p0 + 4), b1 = vld1q_u8(p0 + 20);
            int32x4_t a = vdotq_s32(vdotq_s32(vdotq_s32(vdotq_s32(vdupq_n_s32(0),
                vreinterpretq_s8_u8(vandq_u8(b0, mask)), x0),
                vreinterpretq_s8_u8(vshrq_n_u8(b0, 4)),  x1),
                vreinterpretq_s8_u8(vandq_u8(b1, mask)), x2),
                vreinterpretq_s8_u8(vshrq_n_u8(b1, 4)),  x3);
            f0 = vfmaq_n_f32(f0, vcvtq_f32_s32(a), qw4_h2f_fast(p0) * s);
            m0 += qw4_h2f_fast(p0 + 2) * xs;
        }
        {
            uint8x16_t b0 = vld1q_u8(p1 + 4), b1 = vld1q_u8(p1 + 20);
            int32x4_t a = vdotq_s32(vdotq_s32(vdotq_s32(vdotq_s32(vdupq_n_s32(0),
                vreinterpretq_s8_u8(vandq_u8(b0, mask)), x0),
                vreinterpretq_s8_u8(vshrq_n_u8(b0, 4)),  x1),
                vreinterpretq_s8_u8(vandq_u8(b1, mask)), x2),
                vreinterpretq_s8_u8(vshrq_n_u8(b1, 4)),  x3);
            f1 = vfmaq_n_f32(f1, vcvtq_f32_s32(a), qw4_h2f_fast(p1) * s);
            m1 += qw4_h2f_fast(p1 + 2) * xs;
        }
        {
            uint8x16_t b0 = vld1q_u8(p2 + 4), b1 = vld1q_u8(p2 + 20);
            int32x4_t a = vdotq_s32(vdotq_s32(vdotq_s32(vdotq_s32(vdupq_n_s32(0),
                vreinterpretq_s8_u8(vandq_u8(b0, mask)), x0),
                vreinterpretq_s8_u8(vshrq_n_u8(b0, 4)),  x1),
                vreinterpretq_s8_u8(vandq_u8(b1, mask)), x2),
                vreinterpretq_s8_u8(vshrq_n_u8(b1, 4)),  x3);
            f2 = vfmaq_n_f32(f2, vcvtq_f32_s32(a), qw4_h2f_fast(p2) * s);
            m2 += qw4_h2f_fast(p2 + 2) * xs;
        }
        {
            uint8x16_t b0 = vld1q_u8(p3 + 4), b1 = vld1q_u8(p3 + 20);
            int32x4_t a = vdotq_s32(vdotq_s32(vdotq_s32(vdotq_s32(vdupq_n_s32(0),
                vreinterpretq_s8_u8(vandq_u8(b0, mask)), x0),
                vreinterpretq_s8_u8(vshrq_n_u8(b0, 4)),  x1),
                vreinterpretq_s8_u8(vandq_u8(b1, mask)), x2),
                vreinterpretq_s8_u8(vshrq_n_u8(b1, 4)),  x3);
            f3 = vfmaq_n_f32(f3, vcvtq_f32_s32(a), qw4_h2f_fast(p3) * s);
            m3 += qw4_h2f_fast(p3 + 2) * xs;
        }
    }
    out4[0] = vaddvq_f32(f0) + m0;
    out4[1] = vaddvq_f32(f1) + m1;
    out4[2] = vaddvq_f32(f2) + m2;
    out4[3] = vaddvq_f32(f3) + m3;
}

static inline void unpack_q1_64_s8(const uint8_t bits[8], int8x16_t out_w[4]) {
    static const uint8_t idx_lo[16]     = {0,0,0,0, 1,1,1,1, 2,2,2,2, 3,3,3,3};
    static const uint8_t idx_hi[16]     = {4,4,4,4, 5,5,5,5, 6,6,6,6, 7,7,7,7};
    static const uint8_t bmask_even[16] = {1,4,16,64, 1,4,16,64, 1,4,16,64, 1,4,16,64};
    static const uint8_t bmask_odd[16]  = {2,8,32,128, 2,8,32,128, 2,8,32,128, 2,8,32,128};
    uint8x16_t p = vcombine_u8(vld1_u8(bits), vdup_n_u8(0));
    uint8x16_t t0 = vqtbl1q_u8(p, vld1q_u8(idx_lo));
    uint8x16_t t1 = vqtbl1q_u8(p, vld1q_u8(idx_hi));
    uint8x16_t me = vld1q_u8(bmask_even);
    uint8x16_t mo = vld1q_u8(bmask_odd);
    /* vtstq_u8 yields -1 (bit=1) or 0 (bit=0); q = -2*m - 1 => dot = (-2*d*xsc)*dot(m,xq) - d*xsum */
    out_w[0] = vreinterpretq_s8_u8(vtstq_u8(t0, me));
    out_w[1] = vreinterpretq_s8_u8(vtstq_u8(t0, mo));
    out_w[2] = vreinterpretq_s8_u8(vtstq_u8(t1, me));
    out_w[3] = vreinterpretq_s8_u8(vtstq_u8(t1, mo));
}

static inline float dot_q1_g64_sdot(const void *row_w, size_t nb, const int8_t *xq,
                                      const float *xsc, const float *xsum) {
    const Qw4BlockQ1_G64 *b = (const Qw4BlockQ1_G64 *)row_w;
    float32x4_t accf = vdupq_n_f32(0.0f);
    float xacc = 0.0f;
    for (size_t bi = 0; bi < nb; bi++) {
        if (bi + 8 < nb) __builtin_prefetch(&b[bi + 8], 0, 0);
        float d = qw4_h2f_fast(&b[bi].d);
        const int8_t *xp = xq + bi * 64ULL;
        int8x16_t w[4];
        unpack_q1_64_s8(b[bi].bits, w);
        int32x4_t acc = vdupq_n_s32(0);
        acc = vdotq_s32(acc, w[0], vld1q_s8(xp));
        acc = vdotq_s32(acc, w[1], vld1q_s8(xp + 16));
        acc = vdotq_s32(acc, w[2], vld1q_s8(xp + 32));
        acc = vdotq_s32(acc, w[3], vld1q_s8(xp + 48));
        accf = vfmaq_n_f32(accf, vcvtq_f32_s32(acc), (-2.0f * d) * xsc[bi]);
        xacc += d * xsum[bi];
    }
    return vaddvq_f32(accf) - xacc;
}

static inline void dot_q1_g64_fast2(const void *row_a, const void *row_b, size_t nb, const int8_t *xq,
                                    const float *xsc, const float *xsum, float *oa, float *ob) {
    const Qw4BlockQ1_G64 *ba = (const Qw4BlockQ1_G64 *)row_a;
    const Qw4BlockQ1_G64 *bb = (const Qw4BlockQ1_G64 *)row_b;
    float32x4_t fa = vdupq_n_f32(0.0f), fb = vdupq_n_f32(0.0f);
    float xa = 0.0f, xb = 0.0f;
    for (size_t bi = 0; bi < nb; bi++) {
        if (bi + 8 < nb) { __builtin_prefetch(&ba[bi + 8], 0, 0); __builtin_prefetch(&bb[bi + 8], 0, 0); }
        const int8_t *xp = xq + bi * 64ULL;
        int8x16_t x0 = vld1q_s8(xp), x1 = vld1q_s8(xp + 16), x2 = vld1q_s8(xp + 32), x3 = vld1q_s8(xp + 48);
        float s = -2.0f * xsc[bi], xs = xsum[bi];
        int8x16_t wa[4], wb[4];
        unpack_q1_64_s8(ba[bi].bits, wa);
        unpack_q1_64_s8(bb[bi].bits, wb);
        int32x4_t aa = vdotq_s32(vdotq_s32(vdotq_s32(vdotq_s32(vdupq_n_s32(0), wa[0], x0), wa[1], x1), wa[2], x2), wa[3], x3);
        int32x4_t ab = vdotq_s32(vdotq_s32(vdotq_s32(vdotq_s32(vdupq_n_s32(0), wb[0], x0), wb[1], x1), wb[2], x2), wb[3], x3);
        float da = qw4_h2f_fast(&ba[bi].d), db = qw4_h2f_fast(&bb[bi].d);
        fa = vfmaq_n_f32(fa, vcvtq_f32_s32(aa), da * s);
        fb = vfmaq_n_f32(fb, vcvtq_f32_s32(ab), db * s);
        xa += da * xs; xb += db * xs;
    }
    *oa = vaddvq_f32(fa) - xa;
    *ob = vaddvq_f32(fb) - xb;
}

static inline void dot_q1_g64_fast4(const void *r0p, const void *r1p, const void *r2p, const void *r3p,
                                    size_t nb, const int8_t *xq, const float *xsc, const float *xsum, float out4[4]) {
    const Qw4BlockQ1_G64 *b0 = (const Qw4BlockQ1_G64 *)r0p;
    const Qw4BlockQ1_G64 *b1 = (const Qw4BlockQ1_G64 *)r1p;
    const Qw4BlockQ1_G64 *b2 = (const Qw4BlockQ1_G64 *)r2p;
    const Qw4BlockQ1_G64 *b3 = (const Qw4BlockQ1_G64 *)r3p;
    float32x4_t f0 = vdupq_n_f32(0.0f), f1 = f0, f2 = f0, f3 = f0;
    float xsum0 = 0.0f, xsum1 = 0.0f, xsum2 = 0.0f, xsum3 = 0.0f;
    for (size_t bi = 0; bi < nb; bi++) {
        if (bi + 8 < nb) {
            __builtin_prefetch(&b0[bi + 8], 0, 0); __builtin_prefetch(&b1[bi + 8], 0, 0);
            __builtin_prefetch(&b2[bi + 8], 0, 0); __builtin_prefetch(&b3[bi + 8], 0, 0);
        }
        const int8_t *xp = xq + bi * 64ULL;
        int8x16_t x0 = vld1q_s8(xp), x1 = vld1q_s8(xp + 16), x2 = vld1q_s8(xp + 32), x3 = vld1q_s8(xp + 48);
        float s = -2.0f * xsc[bi], xs = xsum[bi];
        int8x16_t w0[4], w1[4], w2[4], w3[4];
        unpack_q1_64_s8(b0[bi].bits, w0);
        unpack_q1_64_s8(b1[bi].bits, w1);
        unpack_q1_64_s8(b2[bi].bits, w2);
        unpack_q1_64_s8(b3[bi].bits, w3);
        int32x4_t a0 = vdotq_s32(vdotq_s32(vdotq_s32(vdotq_s32(vdupq_n_s32(0), w0[0], x0), w0[1], x1), w0[2], x2), w0[3], x3);
        int32x4_t a1 = vdotq_s32(vdotq_s32(vdotq_s32(vdotq_s32(vdupq_n_s32(0), w1[0], x0), w1[1], x1), w1[2], x2), w1[3], x3);
        int32x4_t a2 = vdotq_s32(vdotq_s32(vdotq_s32(vdotq_s32(vdupq_n_s32(0), w2[0], x0), w2[1], x1), w2[2], x2), w2[3], x3);
        int32x4_t a3 = vdotq_s32(vdotq_s32(vdotq_s32(vdotq_s32(vdupq_n_s32(0), w3[0], x0), w3[1], x1), w3[2], x2), w3[3], x3);
        float d0 = qw4_h2f_fast(&b0[bi].d), d1 = qw4_h2f_fast(&b1[bi].d);
        float d2 = qw4_h2f_fast(&b2[bi].d), d3 = qw4_h2f_fast(&b3[bi].d);
        f0 = vfmaq_n_f32(f0, vcvtq_f32_s32(a0), d0 * s);
        f1 = vfmaq_n_f32(f1, vcvtq_f32_s32(a1), d1 * s);
        f2 = vfmaq_n_f32(f2, vcvtq_f32_s32(a2), d2 * s);
        f3 = vfmaq_n_f32(f3, vcvtq_f32_s32(a3), d3 * s);
        xsum0 += d0 * xs; xsum1 += d1 * xs; xsum2 += d2 * xs; xsum3 += d3 * xs;
    }
    out4[0] = vaddvq_f32(f0) - xsum0;
    out4[1] = vaddvq_f32(f1) - xsum1;
    out4[2] = vaddvq_f32(f2) - xsum2;
    out4[3] = vaddvq_f32(f3) - xsum3;
}

static inline void dot_q4_g64_batch(const void *row_w, size_t nb, int M,
                                    const int8_t * const xqs[4], const float * const xscs[4],
                                    const float * const xsums[4], float out_v[4]) {
    const uint8_t *b = (const uint8_t *)row_w;
    const uint8x16_t mask = vdupq_n_u8(0x0F);
    float32x4_t accf[4];
    float msum[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int t = 0; t < M; t++) accf[t] = vdupq_n_f32(0.0f);
    for (size_t bi = 0; bi < nb; bi++, b += 36) {
        float d = qw4_h2f_fast(b);
        float m_val = qw4_h2f_fast(b + 2);
        uint8x16_t b0 = vld1q_u8(b + 4), b1 = vld1q_u8(b + 20);
        int8x16_t q0 = vreinterpretq_s8_u8(vandq_u8(b0, mask));
        int8x16_t q1 = vreinterpretq_s8_u8(vshrq_n_u8(b0, 4));
        int8x16_t q2 = vreinterpretq_s8_u8(vandq_u8(b1, mask));
        int8x16_t q3 = vreinterpretq_s8_u8(vshrq_n_u8(b1, 4));
        size_t boff = bi * 64ULL;
        for (int t = 0; t < M; t++) {
            const int8_t *xp = xqs[t] + boff;
            int32x4_t acc = vdotq_s32(vdotq_s32(vdotq_s32(vdotq_s32(vdupq_n_s32(0), q0, vld1q_s8(xp)),
                                                           q1, vld1q_s8(xp + 16)),
                                                 q2, vld1q_s8(xp + 32)),
                                       q3, vld1q_s8(xp + 48));
            accf[t] = vfmaq_n_f32(accf[t], vcvtq_f32_s32(acc), d * xscs[t][bi]);
            msum[t] += m_val * xsums[t][bi];
        }
    }
    for (int t = 0; t < M; t++) out_v[t] = vaddvq_f32(accf[t]) + msum[t];
}

static inline void dot_q1_g64_batch(const void *row_w, size_t nb, int M,
                                    const int8_t * const xqs[4], const float * const xscs[4],
                                    const float * const xsums[4], float out_v[4]) {
    const Qw4BlockQ1_G64 *b = (const Qw4BlockQ1_G64 *)row_w;
    float32x4_t accf[4];
    float xacc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int t = 0; t < M; t++) accf[t] = vdupq_n_f32(0.0f);
    for (size_t bi = 0; bi < nb; bi++) {
        if (bi + 8 < nb) __builtin_prefetch(&b[bi + 8], 0, 0);
        float d = qw4_h2f_fast(&b[bi].d);
        int8x16_t w[4];
        unpack_q1_64_s8(b[bi].bits, w);
        size_t boff = bi * 64ULL;
        for (int t = 0; t < M; t++) {
            const int8_t *xp = xqs[t] + boff;
            int32x4_t acc = vdotq_s32(vdotq_s32(vdotq_s32(vdotq_s32(vdupq_n_s32(0), w[0], vld1q_s8(xp)),
                                                           w[1], vld1q_s8(xp + 16)),
                                                 w[2], vld1q_s8(xp + 32)),
                                       w[3], vld1q_s8(xp + 48));
            accf[t] = vfmaq_n_f32(accf[t], vcvtq_f32_s32(acc), (-2.0f * d) * xscs[t][bi]);
            xacc[t] += d * xsums[t][bi];
        }
    }
    for (int t = 0; t < M; t++) out_v[t] = vaddvq_f32(accf[t]) - xacc[t];
}
static inline void dot_q4_g64_batch2_fast2(const void *row_a, const void *row_b, size_t nb,
                                           const int8_t * const xqs[4], const float * const xscs[4],
                                           const float * const xsums[4], float out_a[2], float out_b[2]) {
    const uint8_t *pa = (const uint8_t *)row_a, *pb = (const uint8_t *)row_b;
    const uint8x16_t mask = vdupq_n_u8(0x0F);
    float32x4_t fa0 = vdupq_n_f32(0.0f), fa1 = fa0, fb0 = fa0, fb1 = fa0;
    float ma0 = 0.0f, ma1 = 0.0f, mb0 = 0.0f, mb1 = 0.0f;
    for (size_t bi = 0; bi < nb; bi++, pa += 36, pb += 36) {
        if (bi + 2 < nb) {
            __builtin_prefetch(pa + 144, 0, 0);
            __builtin_prefetch(pb + 144, 0, 0);
        }
        size_t boff = bi * 64ULL;
        const int8_t *xp0 = xqs[0] + boff, *xp1 = xqs[1] + boff;
        int8x16_t x00 = vld1q_s8(xp0), x01 = vld1q_s8(xp0 + 16), x02 = vld1q_s8(xp0 + 32), x03 = vld1q_s8(xp0 + 48);
        int8x16_t x10 = vld1q_s8(xp1), x11 = vld1q_s8(xp1 + 16), x12 = vld1q_s8(xp1 + 32), x13 = vld1q_s8(xp1 + 48);
        float s0 = xscs[0][bi], s1 = xscs[1][bi];
        float xs0 = xsums[0][bi], xs1 = xsums[1][bi];
        {
            uint8x16_t b0 = vld1q_u8(pa + 4), b1 = vld1q_u8(pa + 20);
            int8x16_t q0 = vreinterpretq_s8_u8(vandq_u8(b0, mask)), q1 = vreinterpretq_s8_u8(vshrq_n_u8(b0, 4));
            int8x16_t q2 = vreinterpretq_s8_u8(vandq_u8(b1, mask)), q3 = vreinterpretq_s8_u8(vshrq_n_u8(b1, 4));
            float d = qw4_h2f_fast(pa), m_val = qw4_h2f_fast(pa + 2);
            int32x4_t a0 = vdotq_s32(vdotq_s32(vdotq_s32(vdotq_s32(vdupq_n_s32(0), q0, x00), q1, x01), q2, x02), q3, x03);
            int32x4_t a1 = vdotq_s32(vdotq_s32(vdotq_s32(vdotq_s32(vdupq_n_s32(0), q0, x10), q1, x11), q2, x12), q3, x13);
            fa0 = vfmaq_n_f32(fa0, vcvtq_f32_s32(a0), d * s0);
            fa1 = vfmaq_n_f32(fa1, vcvtq_f32_s32(a1), d * s1);
            ma0 += m_val * xs0; ma1 += m_val * xs1;
        }
        {
            uint8x16_t b0 = vld1q_u8(pb + 4), b1 = vld1q_u8(pb + 20);
            int8x16_t q0 = vreinterpretq_s8_u8(vandq_u8(b0, mask)), q1 = vreinterpretq_s8_u8(vshrq_n_u8(b0, 4));
            int8x16_t q2 = vreinterpretq_s8_u8(vandq_u8(b1, mask)), q3 = vreinterpretq_s8_u8(vshrq_n_u8(b1, 4));
            float d = qw4_h2f_fast(pb), m_val = qw4_h2f_fast(pb + 2);
            int32x4_t a0 = vdotq_s32(vdotq_s32(vdotq_s32(vdotq_s32(vdupq_n_s32(0), q0, x00), q1, x01), q2, x02), q3, x03);
            int32x4_t a1 = vdotq_s32(vdotq_s32(vdotq_s32(vdotq_s32(vdupq_n_s32(0), q0, x10), q1, x11), q2, x12), q3, x13);
            fb0 = vfmaq_n_f32(fb0, vcvtq_f32_s32(a0), d * s0);
            fb1 = vfmaq_n_f32(fb1, vcvtq_f32_s32(a1), d * s1);
            mb0 += m_val * xs0; mb1 += m_val * xs1;
        }
    }
    out_a[0] = vaddvq_f32(fa0) + ma0; out_a[1] = vaddvq_f32(fa1) + ma1;
    out_b[0] = vaddvq_f32(fb0) + mb0; out_b[1] = vaddvq_f32(fb1) + mb1;
}

static inline void dot_q1_g64_batch2_fast2(const void *row_a, const void *row_b, size_t nb,
                                           const int8_t * const xqs[4], const float * const xscs[4],
                                           const float * const xsums[4], float out_a[2], float out_b[2]) {
    const Qw4BlockQ1_G64 *ba = (const Qw4BlockQ1_G64 *)row_a;
    const Qw4BlockQ1_G64 *bb = (const Qw4BlockQ1_G64 *)row_b;
    float32x4_t fa0 = vdupq_n_f32(0.0f), fa1 = fa0, fb0 = fa0, fb1 = fa0;
    float xa0 = 0.0f, xa1 = 0.0f, xb0 = 0.0f, xb1 = 0.0f;
    for (size_t bi = 0; bi < nb; bi++) {
        if (bi + 8 < nb) { __builtin_prefetch(&ba[bi + 8], 0, 0); __builtin_prefetch(&bb[bi + 8], 0, 0); }
        size_t boff = bi * 64ULL;
        const int8_t *xp0 = xqs[0] + boff, *xp1 = xqs[1] + boff;
        int8x16_t x00 = vld1q_s8(xp0), x01 = vld1q_s8(xp0 + 16), x02 = vld1q_s8(xp0 + 32), x03 = vld1q_s8(xp0 + 48);
        int8x16_t x10 = vld1q_s8(xp1), x11 = vld1q_s8(xp1 + 16), x12 = vld1q_s8(xp1 + 32), x13 = vld1q_s8(xp1 + 48);
        float s0 = -2.0f * xscs[0][bi], s1 = -2.0f * xscs[1][bi];
        float xs0 = xsums[0][bi], xs1 = xsums[1][bi];
        {
            int8x16_t w[4];
            unpack_q1_64_s8(ba[bi].bits, w);
            float d = qw4_h2f_fast(&ba[bi].d);
            int32x4_t a0 = vdotq_s32(vdotq_s32(vdotq_s32(vdotq_s32(vdupq_n_s32(0), w[0], x00), w[1], x01), w[2], x02), w[3], x03);
            int32x4_t a1 = vdotq_s32(vdotq_s32(vdotq_s32(vdotq_s32(vdupq_n_s32(0), w[0], x10), w[1], x11), w[2], x12), w[3], x13);
            fa0 = vfmaq_n_f32(fa0, vcvtq_f32_s32(a0), d * s0);
            fa1 = vfmaq_n_f32(fa1, vcvtq_f32_s32(a1), d * s1);
            xa0 += d * xs0; xa1 += d * xs1;
        }
        {
            int8x16_t w[4];
            unpack_q1_64_s8(bb[bi].bits, w);
            float d = qw4_h2f_fast(&bb[bi].d);
            int32x4_t a0 = vdotq_s32(vdotq_s32(vdotq_s32(vdotq_s32(vdupq_n_s32(0), w[0], x00), w[1], x01), w[2], x02), w[3], x03);
            int32x4_t a1 = vdotq_s32(vdotq_s32(vdotq_s32(vdotq_s32(vdupq_n_s32(0), w[0], x10), w[1], x11), w[2], x12), w[3], x13);
            fb0 = vfmaq_n_f32(fb0, vcvtq_f32_s32(a0), d * s0);
            fb1 = vfmaq_n_f32(fb1, vcvtq_f32_s32(a1), d * s1);
            xb0 += d * xs0; xb1 += d * xs1;
        }
    }
    out_a[0] = vaddvq_f32(fa0) - xa0; out_a[1] = vaddvq_f32(fa1) - xa1;
    out_b[0] = vaddvq_f32(fb0) - xb0; out_b[1] = vaddvq_f32(fb1) - xb1;
}

static inline int32x4_t q2_half_dot(uint8x16_t b, int8x16_t x0, int8x16_t x1,
                                    int8x16_t x2, int8x16_t x3, uint8x16_t mask3) {
    uint8x16_t c0 = vandq_u8(b, mask3);
    uint8x16_t c1 = vandq_u8(vshrq_n_u8(b, 2), mask3);
    uint8x16_t c2 = vandq_u8(vshrq_n_u8(b, 4), mask3);
    uint8x16_t c3 = vshrq_n_u8(b, 6);
    int8x16_t q0 = vreinterpretq_s8_u8(vzip1q_u8(c0, c2));
    int8x16_t q1 = vreinterpretq_s8_u8(vzip1q_u8(c1, c3));
    int8x16_t q2 = vreinterpretq_s8_u8(vzip2q_u8(c0, c2));
    int8x16_t q3 = vreinterpretq_s8_u8(vzip2q_u8(c1, c3));
    return vdotq_s32(vdotq_s32(vdotq_s32(vdotq_s32(vdupq_n_s32(0), q0, x0), q1, x1), q2, x2), q3, x3);
}

static inline float dot_q2_g128_sdot(const void *row_w, size_t nb128, const int8_t *xq,
                                       const float *xsc, const float *xsum) {
    const uint8_t *b = (const uint8_t *)row_w;
    const uint8x16_t mask3 = vdupq_n_u8(0x03);
    float32x4_t accf = vdupq_n_f32(0.0f);
    float msum = 0.0f;
    for (size_t bi = 0; bi < nb128; bi++, b += 36) {
        if (bi + 2 < nb128) __builtin_prefetch(b + 144, 0, 0);
        float d = qw4_h2f_fast(b), m = qw4_h2f_fast(b + 2);
        const int8_t *xp0 = xq + (bi * 2ULL) * 64ULL;
        const int8_t *xp1 = xp0 + 64ULL;
        int32x4_t a0 = q2_half_dot(vld1q_u8(b + 4),  vld1q_s8(xp0), vld1q_s8(xp0 + 16), vld1q_s8(xp0 + 32), vld1q_s8(xp0 + 48), mask3);
        int32x4_t a1 = q2_half_dot(vld1q_u8(b + 20), vld1q_s8(xp1), vld1q_s8(xp1 + 16), vld1q_s8(xp1 + 32), vld1q_s8(xp1 + 48), mask3);
        accf = vfmaq_n_f32(accf, vcvtq_f32_s32(a0), d * xsc[bi * 2ULL]);
        accf = vfmaq_n_f32(accf, vcvtq_f32_s32(a1), d * xsc[bi * 2ULL + 1ULL]);
        msum += m * (xsum[bi * 2ULL] + xsum[bi * 2ULL + 1ULL]);
    }
    return vaddvq_f32(accf) + msum;
}

static inline void dot_q2_g128_fast2(const void *row_a, const void *row_b, size_t nb128, const int8_t *xq,
                                     const float *xsc, const float *xsum, float *oa, float *ob) {
    const uint8_t *pa = (const uint8_t *)row_a, *pb = (const uint8_t *)row_b;
    const uint8x16_t mask3 = vdupq_n_u8(0x03);
    float32x4_t fa = vdupq_n_f32(0.0f), fb = fa;
    float ma = 0.0f, mb = 0.0f;
    for (size_t bi = 0; bi < nb128; bi++, pa += 36, pb += 36) {
        if (bi + 2 < nb128) { __builtin_prefetch(pa + 144, 0, 0); __builtin_prefetch(pb + 144, 0, 0); }
        const int8_t *xp = xq + (bi * 2ULL) * 64ULL;
        int8x16_t x0 = vld1q_s8(xp), x1 = vld1q_s8(xp + 16), x2 = vld1q_s8(xp + 32), x3 = vld1q_s8(xp + 48);
        int8x16_t x4 = vld1q_s8(xp + 64), x5 = vld1q_s8(xp + 80), x6 = vld1q_s8(xp + 96), x7 = vld1q_s8(xp + 112);
        float s0 = xsc[bi * 2ULL], s1 = xsc[bi * 2ULL + 1ULL];
        float xs = xsum[bi * 2ULL] + xsum[bi * 2ULL + 1ULL];
        float da = qw4_h2f_fast(pa), db = qw4_h2f_fast(pb);
        fa = vfmaq_n_f32(fa, vcvtq_f32_s32(q2_half_dot(vld1q_u8(pa + 4),  x0, x1, x2, x3, mask3)), da * s0);
        fa = vfmaq_n_f32(fa, vcvtq_f32_s32(q2_half_dot(vld1q_u8(pa + 20), x4, x5, x6, x7, mask3)), da * s1);
        ma += qw4_h2f_fast(pa + 2) * xs;
        fb = vfmaq_n_f32(fb, vcvtq_f32_s32(q2_half_dot(vld1q_u8(pb + 4),  x0, x1, x2, x3, mask3)), db * s0);
        fb = vfmaq_n_f32(fb, vcvtq_f32_s32(q2_half_dot(vld1q_u8(pb + 20), x4, x5, x6, x7, mask3)), db * s1);
        mb += qw4_h2f_fast(pb + 2) * xs;
    }
    *oa = vaddvq_f32(fa) + ma;
    *ob = vaddvq_f32(fb) + mb;
}

static inline void dot_q2_g128_fast4(const void *r0p, const void *r1p, const void *r2p, const void *r3p,
                                     size_t nb128, const int8_t *xq, const float *xsc, const float *xsum,
                                     float out4[4]) {
    const uint8_t *p0 = (const uint8_t *)r0p, *p1 = (const uint8_t *)r1p;
    const uint8_t *p2 = (const uint8_t *)r2p, *p3 = (const uint8_t *)r3p;
    const uint8x16_t mask3 = vdupq_n_u8(0x03);
    float32x4_t f0 = vdupq_n_f32(0.0f), f1 = f0, f2 = f0, f3 = f0;
    float m0 = 0.0f, m1 = 0.0f, m2 = 0.0f, m3 = 0.0f;
    for (size_t bi = 0; bi < nb128; bi++, p0 += 36, p1 += 36, p2 += 36, p3 += 36) {
        if (bi + 2 < nb128) {
            __builtin_prefetch(p0 + 144, 0, 0); __builtin_prefetch(p1 + 144, 0, 0);
            __builtin_prefetch(p2 + 144, 0, 0); __builtin_prefetch(p3 + 144, 0, 0);
        }
        const int8_t *xp = xq + (bi * 2ULL) * 64ULL;
        int8x16_t x0 = vld1q_s8(xp),      x1 = vld1q_s8(xp + 16), x2 = vld1q_s8(xp + 32),  x3 = vld1q_s8(xp + 48);
        int8x16_t x4 = vld1q_s8(xp + 64), x5 = vld1q_s8(xp + 80), x6 = vld1q_s8(xp + 96),  x7 = vld1q_s8(xp + 112);
        float s0 = xsc[bi * 2ULL], s1 = xsc[bi * 2ULL + 1ULL];
        float xs = xsum[bi * 2ULL] + xsum[bi * 2ULL + 1ULL];
        const uint8_t *ps[4] = {p0, p1, p2, p3};
        float32x4_t *fs[4] = {&f0, &f1, &f2, &f3};
        float *ms[4] = {&m0, &m1, &m2, &m3};
        for (int r = 0; r < 4; r++) {
            float d = qw4_h2f_fast(ps[r]);
            *fs[r] = vfmaq_n_f32(*fs[r], vcvtq_f32_s32(q2_half_dot(vld1q_u8(ps[r] + 4),  x0, x1, x2, x3, mask3)), d * s0);
            *fs[r] = vfmaq_n_f32(*fs[r], vcvtq_f32_s32(q2_half_dot(vld1q_u8(ps[r] + 20), x4, x5, x6, x7, mask3)), d * s1);
            *ms[r] += qw4_h2f_fast(ps[r] + 2) * xs;
        }
    }
    out4[0] = vaddvq_f32(f0) + m0; out4[1] = vaddvq_f32(f1) + m1;
    out4[2] = vaddvq_f32(f2) + m2; out4[3] = vaddvq_f32(f3) + m3;
}

static inline void dot_q2_g128_batch(const void *row_w, size_t nb128, int M,
                                     const int8_t * const xqs[4], const float * const xscs[4],
                                     const float * const xsums[4], float out_v[4]) {
    const uint8_t *b = (const uint8_t *)row_w;
    const uint8x16_t mask3 = vdupq_n_u8(0x03);
    float32x4_t accf[4];
    float msum[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int t = 0; t < M; t++) accf[t] = vdupq_n_f32(0.0f);
    for (size_t bi = 0; bi < nb128; bi++, b += 36) {
        if (bi + 2 < nb128) __builtin_prefetch(b + 144, 0, 0);
        float d = qw4_h2f_fast(b), m_val = qw4_h2f_fast(b + 2);
        uint8x16_t b0 = vld1q_u8(b + 4), b1 = vld1q_u8(b + 20);
        uint8x16_t c00 = vandq_u8(b0, mask3), c01 = vandq_u8(vshrq_n_u8(b0, 2), mask3);
        uint8x16_t c02 = vandq_u8(vshrq_n_u8(b0, 4), mask3), c03 = vshrq_n_u8(b0, 6);
        int8x16_t q00 = vreinterpretq_s8_u8(vzip1q_u8(c00, c02)), q01 = vreinterpretq_s8_u8(vzip1q_u8(c01, c03));
        int8x16_t q02 = vreinterpretq_s8_u8(vzip2q_u8(c00, c02)), q03 = vreinterpretq_s8_u8(vzip2q_u8(c01, c03));
        uint8x16_t c10 = vandq_u8(b1, mask3), c11 = vandq_u8(vshrq_n_u8(b1, 2), mask3);
        uint8x16_t c12 = vandq_u8(vshrq_n_u8(b1, 4), mask3), c13 = vshrq_n_u8(b1, 6);
        int8x16_t q10 = vreinterpretq_s8_u8(vzip1q_u8(c10, c12)), q11 = vreinterpretq_s8_u8(vzip1q_u8(c11, c13));
        int8x16_t q12 = vreinterpretq_s8_u8(vzip2q_u8(c10, c12)), q13 = vreinterpretq_s8_u8(vzip2q_u8(c11, c13));
        size_t boff = (bi * 2ULL) * 64ULL;
        for (int t = 0; t < M; t++) {
            const int8_t *xp = xqs[t] + boff;
            int32x4_t a0 = vdotq_s32(vdotq_s32(vdotq_s32(vdotq_s32(vdupq_n_s32(0), q00, vld1q_s8(xp)),
                q01, vld1q_s8(xp + 16)), q02, vld1q_s8(xp + 32)), q03, vld1q_s8(xp + 48));
            int32x4_t a1 = vdotq_s32(vdotq_s32(vdotq_s32(vdotq_s32(vdupq_n_s32(0), q10, vld1q_s8(xp + 64)),
                q11, vld1q_s8(xp + 80)), q12, vld1q_s8(xp + 96)), q13, vld1q_s8(xp + 112));
            accf[t] = vfmaq_n_f32(accf[t], vcvtq_f32_s32(a0), d * xscs[t][bi * 2ULL]);
            accf[t] = vfmaq_n_f32(accf[t], vcvtq_f32_s32(a1), d * xscs[t][bi * 2ULL + 1ULL]);
            msum[t] += m_val * (xsums[t][bi * 2ULL] + xsums[t][bi * 2ULL + 1ULL]);
        }
    }
    for (int t = 0; t < M; t++) out_v[t] = vaddvq_f32(accf[t]) + msum[t];
}

static inline void dot_q2_g128_batch2_fast2(const void *row_a, const void *row_b, size_t nb128,
                                            const int8_t * const xqs[4], const float * const xscs[4],
                                            const float * const xsums[4], float out_a[2], float out_b[2]) {
    const uint8_t *pa = (const uint8_t *)row_a, *pb = (const uint8_t *)row_b;
    const uint8x16_t mask3 = vdupq_n_u8(0x03);
    float32x4_t fa0 = vdupq_n_f32(0.0f), fa1 = fa0, fb0 = fa0, fb1 = fa0;
    float ma0 = 0.0f, ma1 = 0.0f, mb0 = 0.0f, mb1 = 0.0f;
    for (size_t bi = 0; bi < nb128; bi++, pa += 36, pb += 36) {
        if (bi + 2 < nb128) { __builtin_prefetch(pa + 144, 0, 0); __builtin_prefetch(pb + 144, 0, 0); }
        size_t boff = (bi * 2ULL) * 64ULL;
        const int8_t *xp0 = xqs[0] + boff, *xp1 = xqs[1] + boff;
        int8x16_t x00 = vld1q_s8(xp0),      x01 = vld1q_s8(xp0 + 16), x02 = vld1q_s8(xp0 + 32), x03 = vld1q_s8(xp0 + 48);
        int8x16_t x04 = vld1q_s8(xp0 + 64), x05 = vld1q_s8(xp0 + 80), x06 = vld1q_s8(xp0 + 96), x07 = vld1q_s8(xp0 + 112);
        int8x16_t x10 = vld1q_s8(xp1),      x11 = vld1q_s8(xp1 + 16), x12 = vld1q_s8(xp1 + 32), x13 = vld1q_s8(xp1 + 48);
        int8x16_t x14 = vld1q_s8(xp1 + 64), x15 = vld1q_s8(xp1 + 80), x16 = vld1q_s8(xp1 + 96), x17 = vld1q_s8(xp1 + 112);
        float s00 = xscs[0][bi * 2ULL], s01 = xscs[0][bi * 2ULL + 1ULL];
        float s10 = xscs[1][bi * 2ULL], s11 = xscs[1][bi * 2ULL + 1ULL];
        float xs0 = xsums[0][bi * 2ULL] + xsums[0][bi * 2ULL + 1ULL];
        float xs1 = xsums[1][bi * 2ULL] + xsums[1][bi * 2ULL + 1ULL];
        const uint8_t *ps[2] = {pa, pb};
        float32x4_t *fs0[2] = {&fa0, &fb0}, *fs1[2] = {&fa1, &fb1};
        float *ms0[2] = {&ma0, &mb0}, *ms1[2] = {&ma1, &mb1};
        for (int r = 0; r < 2; r++) {
            float d = qw4_h2f_fast(ps[r]), m_val = qw4_h2f_fast(ps[r] + 2);
            uint8x16_t b0 = vld1q_u8(ps[r] + 4), b1 = vld1q_u8(ps[r] + 20);
            uint8x16_t c00 = vandq_u8(b0, mask3), c01 = vandq_u8(vshrq_n_u8(b0, 2), mask3);
            uint8x16_t c02 = vandq_u8(vshrq_n_u8(b0, 4), mask3), c03 = vshrq_n_u8(b0, 6);
            int8x16_t q00 = vreinterpretq_s8_u8(vzip1q_u8(c00, c02)), q01 = vreinterpretq_s8_u8(vzip1q_u8(c01, c03));
            int8x16_t q02 = vreinterpretq_s8_u8(vzip2q_u8(c00, c02)), q03 = vreinterpretq_s8_u8(vzip2q_u8(c01, c03));
            uint8x16_t c10 = vandq_u8(b1, mask3), c11 = vandq_u8(vshrq_n_u8(b1, 2), mask3);
            uint8x16_t c12 = vandq_u8(vshrq_n_u8(b1, 4), mask3), c13 = vshrq_n_u8(b1, 6);
            int8x16_t q10 = vreinterpretq_s8_u8(vzip1q_u8(c10, c12)), q11 = vreinterpretq_s8_u8(vzip1q_u8(c11, c13));
            int8x16_t q12 = vreinterpretq_s8_u8(vzip2q_u8(c10, c12)), q13 = vreinterpretq_s8_u8(vzip2q_u8(c11, c13));
            int32x4_t a00 = vdotq_s32(vdotq_s32(vdotq_s32(vdotq_s32(vdupq_n_s32(0), q00, x00), q01, x01), q02, x02), q03, x03);
            int32x4_t a01 = vdotq_s32(vdotq_s32(vdotq_s32(vdotq_s32(vdupq_n_s32(0), q10, x04), q11, x05), q12, x06), q13, x07);
            int32x4_t a10 = vdotq_s32(vdotq_s32(vdotq_s32(vdotq_s32(vdupq_n_s32(0), q00, x10), q01, x11), q02, x12), q03, x13);
            int32x4_t a11 = vdotq_s32(vdotq_s32(vdotq_s32(vdotq_s32(vdupq_n_s32(0), q10, x14), q11, x15), q12, x16), q13, x17);
            *fs0[r] = vfmaq_n_f32(*fs0[r], vcvtq_f32_s32(a00), d * s00);
            *fs0[r] = vfmaq_n_f32(*fs0[r], vcvtq_f32_s32(a01), d * s01);
            *fs1[r] = vfmaq_n_f32(*fs1[r], vcvtq_f32_s32(a10), d * s10);
            *fs1[r] = vfmaq_n_f32(*fs1[r], vcvtq_f32_s32(a11), d * s11);
            *ms0[r] += m_val * xs0;
            *ms1[r] += m_val * xs1;
        }
    }
    out_a[0] = vaddvq_f32(fa0) + ma0; out_a[1] = vaddvq_f32(fa1) + ma1;
    out_b[0] = vaddvq_f32(fb0) + mb0; out_b[1] = vaddvq_f32(fb1) + mb1;
}

static inline int32x4_t q3_64_dot(const uint8_t lo2[16], const uint8_t hi1[8],
                                  int8x16_t x0, int8x16_t x1, int8x16_t x2, int8x16_t x3,
                                  uint8x16_t mask3, uint8x16_t four, uint8x16_t bmask,
                                  uint8x16_t i0, uint8x16_t i1, uint8x16_t i2, uint8x16_t i3) {
    uint8x16_t lo = vld1q_u8(lo2);
    uint8x16_t p  = vcombine_u8(vld1_u8(hi1), vdup_n_u8(0));
    int8x16_t q0 = vreinterpretq_s8_u8(vorrq_u8(vandq_u8(lo, mask3),
        vandq_u8(vtstq_u8(vqtbl1q_u8(p, i0), bmask), four)));
    int8x16_t q1 = vreinterpretq_s8_u8(vorrq_u8(vandq_u8(vshrq_n_u8(lo, 2), mask3),
        vandq_u8(vtstq_u8(vqtbl1q_u8(p, i1), bmask), four)));
    int8x16_t q2 = vreinterpretq_s8_u8(vorrq_u8(vandq_u8(vshrq_n_u8(lo, 4), mask3),
        vandq_u8(vtstq_u8(vqtbl1q_u8(p, i2), bmask), four)));
    int8x16_t q3 = vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(lo, 6),
        vandq_u8(vtstq_u8(vqtbl1q_u8(p, i3), bmask), four)));
    return vdotq_s32(vdotq_s32(vdotq_s32(vdotq_s32(vdupq_n_s32(0), q0, x0), q1, x1), q2, x2), q3, x3);
}

#define QW4_Q3_CONSTS \
    static const uint8_t k_bmask[16] = {1,2,4,8,16,32,64,128, 1,2,4,8,16,32,64,128}; \
    static const uint8_t k_i0[16] = {0,0,0,0,0,0,0,0, 1,1,1,1,1,1,1,1}; \
    static const uint8_t k_i1[16] = {2,2,2,2,2,2,2,2, 3,3,3,3,3,3,3,3}; \
    static const uint8_t k_i2[16] = {4,4,4,4,4,4,4,4, 5,5,5,5,5,5,5,5}; \
    static const uint8_t k_i3[16] = {6,6,6,6,6,6,6,6, 7,7,7,7,7,7,7,7}; \
    const uint8x16_t mask3 = vdupq_n_u8(0x03), four = vdupq_n_u8(0x04); \
    const uint8x16_t bmask = vld1q_u8(k_bmask); \
    const uint8x16_t i0 = vld1q_u8(k_i0), i1 = vld1q_u8(k_i1), i2 = vld1q_u8(k_i2), i3 = vld1q_u8(k_i3)

static inline float dot_q3_g64_sdot(const void *row_w, size_t nb, const int8_t *xq,
                                      const float *xsc, const float *xsum) {
    const Qw4BlockQ3_G64 *b = (const Qw4BlockQ3_G64 *)row_w;
    QW4_Q3_CONSTS;
    float32x4_t accf = vdupq_n_f32(0.0f);
    float msum = 0.0f;
    for (size_t bi = 0; bi < nb; bi++) {
        if (bi + 4 < nb) __builtin_prefetch(&b[bi + 4], 0, 0);
        const int8_t *xp = xq + bi * 64ULL;
        int32x4_t a = q3_64_dot(b[bi].lo2, b[bi].hi1,
            vld1q_s8(xp), vld1q_s8(xp + 16), vld1q_s8(xp + 32), vld1q_s8(xp + 48),
            mask3, four, bmask, i0, i1, i2, i3);
        accf = vfmaq_n_f32(accf, vcvtq_f32_s32(a), qw4_h2f_fast(&b[bi].d) * xsc[bi]);
        msum += qw4_h2f_fast(&b[bi].m) * xsum[bi];
    }
    return vaddvq_f32(accf) + msum;
}

static inline void dot_q3_g64_fast2(const void *row_a, const void *row_b, size_t nb, const int8_t *xq,
                                    const float *xsc, const float *xsum, float *oa, float *ob) {
    const Qw4BlockQ3_G64 *ba = (const Qw4BlockQ3_G64 *)row_a, *bb = (const Qw4BlockQ3_G64 *)row_b;
    QW4_Q3_CONSTS;
    float32x4_t fa = vdupq_n_f32(0.0f), fb = fa;
    float ma = 0.0f, mb = 0.0f;
    for (size_t bi = 0; bi < nb; bi++) {
        if (bi + 4 < nb) { __builtin_prefetch(&ba[bi + 4], 0, 0); __builtin_prefetch(&bb[bi + 4], 0, 0); }
        const int8_t *xp = xq + bi * 64ULL;
        int8x16_t x0 = vld1q_s8(xp), x1 = vld1q_s8(xp + 16), x2 = vld1q_s8(xp + 32), x3 = vld1q_s8(xp + 48);
        float s = xsc[bi], xs = xsum[bi];
        int32x4_t aa = q3_64_dot(ba[bi].lo2, ba[bi].hi1, x0, x1, x2, x3, mask3, four, bmask, i0, i1, i2, i3);
        int32x4_t ab = q3_64_dot(bb[bi].lo2, bb[bi].hi1, x0, x1, x2, x3, mask3, four, bmask, i0, i1, i2, i3);
        fa = vfmaq_n_f32(fa, vcvtq_f32_s32(aa), qw4_h2f_fast(&ba[bi].d) * s);
        fb = vfmaq_n_f32(fb, vcvtq_f32_s32(ab), qw4_h2f_fast(&bb[bi].d) * s);
        ma += qw4_h2f_fast(&ba[bi].m) * xs;
        mb += qw4_h2f_fast(&bb[bi].m) * xs;
    }
    *oa = vaddvq_f32(fa) + ma; *ob = vaddvq_f32(fb) + mb;
}

static inline void dot_q3_g64_fast4(const void *r0p, const void *r1p, const void *r2p, const void *r3p,
                                    size_t nb, const int8_t *xq, const float *xsc, const float *xsum,
                                    float out4[4]) {
    const Qw4BlockQ3_G64 *b0 = (const Qw4BlockQ3_G64 *)r0p, *b1 = (const Qw4BlockQ3_G64 *)r1p;
    const Qw4BlockQ3_G64 *b2 = (const Qw4BlockQ3_G64 *)r2p, *b3 = (const Qw4BlockQ3_G64 *)r3p;
    QW4_Q3_CONSTS;
    float32x4_t f0 = vdupq_n_f32(0.0f), f1 = f0, f2 = f0, f3 = f0;
    float m0 = 0.0f, m1 = 0.0f, m2 = 0.0f, m3 = 0.0f;
    for (size_t bi = 0; bi < nb; bi++) {
        if (bi + 4 < nb) {
            __builtin_prefetch(&b0[bi + 4], 0, 0); __builtin_prefetch(&b1[bi + 4], 0, 0);
            __builtin_prefetch(&b2[bi + 4], 0, 0); __builtin_prefetch(&b3[bi + 4], 0, 0);
        }
        const int8_t *xp = xq + bi * 64ULL;
        int8x16_t x0 = vld1q_s8(xp), x1 = vld1q_s8(xp + 16), x2 = vld1q_s8(xp + 32), x3 = vld1q_s8(xp + 48);
        float s = xsc[bi], xs = xsum[bi];
        int32x4_t a0 = q3_64_dot(b0[bi].lo2, b0[bi].hi1, x0, x1, x2, x3, mask3, four, bmask, i0, i1, i2, i3);
        int32x4_t a1 = q3_64_dot(b1[bi].lo2, b1[bi].hi1, x0, x1, x2, x3, mask3, four, bmask, i0, i1, i2, i3);
        int32x4_t a2 = q3_64_dot(b2[bi].lo2, b2[bi].hi1, x0, x1, x2, x3, mask3, four, bmask, i0, i1, i2, i3);
        int32x4_t a3 = q3_64_dot(b3[bi].lo2, b3[bi].hi1, x0, x1, x2, x3, mask3, four, bmask, i0, i1, i2, i3);
        f0 = vfmaq_n_f32(f0, vcvtq_f32_s32(a0), qw4_h2f_fast(&b0[bi].d) * s); m0 += qw4_h2f_fast(&b0[bi].m) * xs;
        f1 = vfmaq_n_f32(f1, vcvtq_f32_s32(a1), qw4_h2f_fast(&b1[bi].d) * s); m1 += qw4_h2f_fast(&b1[bi].m) * xs;
        f2 = vfmaq_n_f32(f2, vcvtq_f32_s32(a2), qw4_h2f_fast(&b2[bi].d) * s); m2 += qw4_h2f_fast(&b2[bi].m) * xs;
        f3 = vfmaq_n_f32(f3, vcvtq_f32_s32(a3), qw4_h2f_fast(&b3[bi].d) * s); m3 += qw4_h2f_fast(&b3[bi].m) * xs;
    }
    out4[0] = vaddvq_f32(f0) + m0; out4[1] = vaddvq_f32(f1) + m1;
    out4[2] = vaddvq_f32(f2) + m2; out4[3] = vaddvq_f32(f3) + m3;
}

static inline void q3_unpack_64(const uint8_t lo2[16], const uint8_t hi1[8], int8x16_t q[4],
                                uint8x16_t mask3, uint8x16_t four, uint8x16_t bmask,
                                uint8x16_t i0, uint8x16_t i1, uint8x16_t i2, uint8x16_t i3) {
    uint8x16_t lo = vld1q_u8(lo2);
    uint8x16_t p  = vcombine_u8(vld1_u8(hi1), vdup_n_u8(0));
    q[0] = vreinterpretq_s8_u8(vorrq_u8(vandq_u8(lo, mask3), vandq_u8(vtstq_u8(vqtbl1q_u8(p, i0), bmask), four)));
    q[1] = vreinterpretq_s8_u8(vorrq_u8(vandq_u8(vshrq_n_u8(lo, 2), mask3), vandq_u8(vtstq_u8(vqtbl1q_u8(p, i1), bmask), four)));
    q[2] = vreinterpretq_s8_u8(vorrq_u8(vandq_u8(vshrq_n_u8(lo, 4), mask3), vandq_u8(vtstq_u8(vqtbl1q_u8(p, i2), bmask), four)));
    q[3] = vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(lo, 6), vandq_u8(vtstq_u8(vqtbl1q_u8(p, i3), bmask), four)));
}

static inline void dot_q3_g64_batch(const void *row_w, size_t nb, int M,
                                    const int8_t * const xqs[4], const float * const xscs[4],
                                    const float * const xsums[4], float out_v[4]) {
    const Qw4BlockQ3_G64 *b = (const Qw4BlockQ3_G64 *)row_w;
    QW4_Q3_CONSTS;
    float32x4_t accf[4];
    float msum[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int t = 0; t < M; t++) accf[t] = vdupq_n_f32(0.0f);
    for (size_t bi = 0; bi < nb; bi++) {
        if (bi + 4 < nb) __builtin_prefetch(&b[bi + 4], 0, 0);
        float d = qw4_h2f_fast(&b[bi].d), mv = qw4_h2f_fast(&b[bi].m);
        int8x16_t q[4];
        q3_unpack_64(b[bi].lo2, b[bi].hi1, q, mask3, four, bmask, i0, i1, i2, i3);
        size_t boff = bi * 64ULL;
        for (int t = 0; t < M; t++) {
            const int8_t *xp = xqs[t] + boff;
            int32x4_t a = vdotq_s32(vdotq_s32(vdotq_s32(vdotq_s32(vdupq_n_s32(0), q[0], vld1q_s8(xp)),
                q[1], vld1q_s8(xp + 16)), q[2], vld1q_s8(xp + 32)), q[3], vld1q_s8(xp + 48));
            accf[t] = vfmaq_n_f32(accf[t], vcvtq_f32_s32(a), d * xscs[t][bi]);
            msum[t] += mv * xsums[t][bi];
        }
    }
    for (int t = 0; t < M; t++) out_v[t] = vaddvq_f32(accf[t]) + msum[t];
}

static inline void dot_q3_g64_batch2_fast2(const void *row_a, const void *row_b, size_t nb,
                                           const int8_t * const xqs[4], const float * const xscs[4],
                                           const float * const xsums[4], float out_a[2], float out_b[2]) {
    const Qw4BlockQ3_G64 *ba = (const Qw4BlockQ3_G64 *)row_a, *bb = (const Qw4BlockQ3_G64 *)row_b;
    QW4_Q3_CONSTS;
    float32x4_t fa0 = vdupq_n_f32(0.0f), fa1 = fa0, fb0 = fa0, fb1 = fa0;
    float ma0 = 0.0f, ma1 = 0.0f, mb0 = 0.0f, mb1 = 0.0f;
    for (size_t bi = 0; bi < nb; bi++) {
        if (bi + 4 < nb) { __builtin_prefetch(&ba[bi + 4], 0, 0); __builtin_prefetch(&bb[bi + 4], 0, 0); }
        size_t boff = bi * 64ULL;
        const int8_t *xp0 = xqs[0] + boff, *xp1 = xqs[1] + boff;
        int8x16_t x00 = vld1q_s8(xp0), x01 = vld1q_s8(xp0 + 16), x02 = vld1q_s8(xp0 + 32), x03 = vld1q_s8(xp0 + 48);
        int8x16_t x10 = vld1q_s8(xp1), x11 = vld1q_s8(xp1 + 16), x12 = vld1q_s8(xp1 + 32), x13 = vld1q_s8(xp1 + 48);
        float s0 = xscs[0][bi], s1 = xscs[1][bi], xs0 = xsums[0][bi], xs1 = xsums[1][bi];
        const Qw4BlockQ3_G64 *bs[2] = {&ba[bi], &bb[bi]};
        float32x4_t *f0s[2] = {&fa0, &fb0}, *f1s[2] = {&fa1, &fb1};
        float *m0s[2] = {&ma0, &mb0}, *m1s[2] = {&ma1, &mb1};
        for (int r = 0; r < 2; r++) {
            int8x16_t q[4];
            q3_unpack_64(bs[r]->lo2, bs[r]->hi1, q, mask3, four, bmask, i0, i1, i2, i3);
            float d = qw4_h2f_fast(&bs[r]->d), mv = qw4_h2f_fast(&bs[r]->m);
            int32x4_t a0 = vdotq_s32(vdotq_s32(vdotq_s32(vdotq_s32(vdupq_n_s32(0), q[0], x00), q[1], x01), q[2], x02), q[3], x03);
            int32x4_t a1 = vdotq_s32(vdotq_s32(vdotq_s32(vdotq_s32(vdupq_n_s32(0), q[0], x10), q[1], x11), q[2], x12), q[3], x13);
            *f0s[r] = vfmaq_n_f32(*f0s[r], vcvtq_f32_s32(a0), d * s0);
            *f1s[r] = vfmaq_n_f32(*f1s[r], vcvtq_f32_s32(a1), d * s1);
            *m0s[r] += mv * xs0; *m1s[r] += mv * xs1;
        }
    }
    out_a[0] = vaddvq_f32(fa0) + ma0; out_a[1] = vaddvq_f32(fa1) + ma1;
    out_b[0] = vaddvq_f32(fb0) + mb0; out_b[1] = vaddvq_f32(fb1) + mb1;
}

static inline float dot_q3_g128_sdot(const void *row_w, size_t nb128, const int8_t *xq,
                                       const float *xsc, const float *xsum) {
    const Qw4BlockQ3_G128 *b = (const Qw4BlockQ3_G128 *)row_w;
    QW4_Q3_CONSTS;
    float32x4_t accf = vdupq_n_f32(0.0f);
    float msum = 0.0f;
    for (size_t bi = 0; bi < nb128; bi++) {
        if (bi + 3 < nb128) __builtin_prefetch(&b[bi + 3], 0, 0);
        float d = qw4_h2f_fast(&b[bi].d), m = qw4_h2f_fast(&b[bi].m);
        const int8_t *xp0 = xq + (bi * 2ULL) * 64ULL, *xp1 = xp0 + 64ULL;
        int32x4_t a0 = q3_64_dot(b[bi].lo2_0, b[bi].hi1_0,
            vld1q_s8(xp0), vld1q_s8(xp0 + 16), vld1q_s8(xp0 + 32), vld1q_s8(xp0 + 48),
            mask3, four, bmask, i0, i1, i2, i3);
        int32x4_t a1 = q3_64_dot(b[bi].lo2_1, b[bi].hi1_1,
            vld1q_s8(xp1), vld1q_s8(xp1 + 16), vld1q_s8(xp1 + 32), vld1q_s8(xp1 + 48),
            mask3, four, bmask, i0, i1, i2, i3);
        accf = vfmaq_n_f32(accf, vcvtq_f32_s32(a0), d * xsc[bi * 2ULL]);
        accf = vfmaq_n_f32(accf, vcvtq_f32_s32(a1), d * xsc[bi * 2ULL + 1ULL]);
        msum += m * (xsum[bi * 2ULL] + xsum[bi * 2ULL + 1ULL]);
    }
    return vaddvq_f32(accf) + msum;
}

static inline void dot_q3_g128_fast2(const void *row_a, const void *row_b, size_t nb128, const int8_t *xq,
                                     const float *xsc, const float *xsum, float *oa, float *ob) {
    const Qw4BlockQ3_G128 *ba = (const Qw4BlockQ3_G128 *)row_a, *bb = (const Qw4BlockQ3_G128 *)row_b;
    QW4_Q3_CONSTS;
    float32x4_t fa = vdupq_n_f32(0.0f), fb = fa;
    float ma = 0.0f, mb = 0.0f;
    for (size_t bi = 0; bi < nb128; bi++) {
        if (bi + 3 < nb128) { __builtin_prefetch(&ba[bi + 3], 0, 0); __builtin_prefetch(&bb[bi + 3], 0, 0); }
        const int8_t *xp = xq + (bi * 2ULL) * 64ULL;
        int8x16_t x0 = vld1q_s8(xp),      x1 = vld1q_s8(xp + 16), x2 = vld1q_s8(xp + 32), x3 = vld1q_s8(xp + 48);
        int8x16_t x4 = vld1q_s8(xp + 64), x5 = vld1q_s8(xp + 80), x6 = vld1q_s8(xp + 96), x7 = vld1q_s8(xp + 112);
        float s0 = xsc[bi * 2ULL], s1 = xsc[bi * 2ULL + 1ULL];
        float xs = xsum[bi * 2ULL] + xsum[bi * 2ULL + 1ULL];
        float da = qw4_h2f_fast(&ba[bi].d), db = qw4_h2f_fast(&bb[bi].d);
        fa = vfmaq_n_f32(fa, vcvtq_f32_s32(q3_64_dot(ba[bi].lo2_0, ba[bi].hi1_0, x0, x1, x2, x3, mask3, four, bmask, i0, i1, i2, i3)), da * s0);
        fa = vfmaq_n_f32(fa, vcvtq_f32_s32(q3_64_dot(ba[bi].lo2_1, ba[bi].hi1_1, x4, x5, x6, x7, mask3, four, bmask, i0, i1, i2, i3)), da * s1);
        ma += qw4_h2f_fast(&ba[bi].m) * xs;
        fb = vfmaq_n_f32(fb, vcvtq_f32_s32(q3_64_dot(bb[bi].lo2_0, bb[bi].hi1_0, x0, x1, x2, x3, mask3, four, bmask, i0, i1, i2, i3)), db * s0);
        fb = vfmaq_n_f32(fb, vcvtq_f32_s32(q3_64_dot(bb[bi].lo2_1, bb[bi].hi1_1, x4, x5, x6, x7, mask3, four, bmask, i0, i1, i2, i3)), db * s1);
        mb += qw4_h2f_fast(&bb[bi].m) * xs;
    }
    *oa = vaddvq_f32(fa) + ma; *ob = vaddvq_f32(fb) + mb;
}

static inline void dot_q3_g128_fast4(const void *r0p, const void *r1p, const void *r2p, const void *r3p,
                                     size_t nb128, const int8_t *xq, const float *xsc, const float *xsum,
                                     float out4[4]) {
    const Qw4BlockQ3_G128 *b0 = (const Qw4BlockQ3_G128 *)r0p, *b1 = (const Qw4BlockQ3_G128 *)r1p;
    const Qw4BlockQ3_G128 *b2 = (const Qw4BlockQ3_G128 *)r2p, *b3 = (const Qw4BlockQ3_G128 *)r3p;
    QW4_Q3_CONSTS;
    float32x4_t f0 = vdupq_n_f32(0.0f), f1 = f0, f2 = f0, f3 = f0;
    float m0 = 0.0f, m1 = 0.0f, m2 = 0.0f, m3 = 0.0f;
    for (size_t bi = 0; bi < nb128; bi++) {
        if (bi + 3 < nb128) {
            __builtin_prefetch(&b0[bi + 3], 0, 0); __builtin_prefetch(&b1[bi + 3], 0, 0);
            __builtin_prefetch(&b2[bi + 3], 0, 0); __builtin_prefetch(&b3[bi + 3], 0, 0);
        }
        const int8_t *xp = xq + (bi * 2ULL) * 64ULL;
        int8x16_t x0 = vld1q_s8(xp),      x1 = vld1q_s8(xp + 16), x2 = vld1q_s8(xp + 32), x3 = vld1q_s8(xp + 48);
        int8x16_t x4 = vld1q_s8(xp + 64), x5 = vld1q_s8(xp + 80), x6 = vld1q_s8(xp + 96), x7 = vld1q_s8(xp + 112);
        float s0 = xsc[bi * 2ULL], s1 = xsc[bi * 2ULL + 1ULL];
        float xs = xsum[bi * 2ULL] + xsum[bi * 2ULL + 1ULL];
        const Qw4BlockQ3_G128 *bs[4] = {&b0[bi], &b1[bi], &b2[bi], &b3[bi]};
        float32x4_t *fs[4] = {&f0, &f1, &f2, &f3};
        float *ms[4] = {&m0, &m1, &m2, &m3};
        for (int r = 0; r < 4; r++) {
            float d = qw4_h2f_fast(&bs[r]->d);
            *fs[r] = vfmaq_n_f32(*fs[r], vcvtq_f32_s32(q3_64_dot(bs[r]->lo2_0, bs[r]->hi1_0, x0, x1, x2, x3, mask3, four, bmask, i0, i1, i2, i3)), d * s0);
            *fs[r] = vfmaq_n_f32(*fs[r], vcvtq_f32_s32(q3_64_dot(bs[r]->lo2_1, bs[r]->hi1_1, x4, x5, x6, x7, mask3, four, bmask, i0, i1, i2, i3)), d * s1);
            *ms[r] += qw4_h2f_fast(&bs[r]->m) * xs;
        }
    }
    out4[0] = vaddvq_f32(f0) + m0; out4[1] = vaddvq_f32(f1) + m1;
    out4[2] = vaddvq_f32(f2) + m2; out4[3] = vaddvq_f32(f3) + m3;
}

static inline void dot_q3_g128_batch(const void *row_w, size_t nb128, int M,
                                     const int8_t * const xqs[4], const float * const xscs[4],
                                     const float * const xsums[4], float out_v[4]) {
    const Qw4BlockQ3_G128 *b = (const Qw4BlockQ3_G128 *)row_w;
    QW4_Q3_CONSTS;
    float32x4_t accf[4];
    float msum[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int t = 0; t < M; t++) accf[t] = vdupq_n_f32(0.0f);
    for (size_t bi = 0; bi < nb128; bi++) {
        if (bi + 3 < nb128) __builtin_prefetch(&b[bi + 3], 0, 0);
        float d = qw4_h2f_fast(&b[bi].d), mv = qw4_h2f_fast(&b[bi].m);
        int8x16_t q0[4], q1[4];
        q3_unpack_64(b[bi].lo2_0, b[bi].hi1_0, q0, mask3, four, bmask, i0, i1, i2, i3);
        q3_unpack_64(b[bi].lo2_1, b[bi].hi1_1, q1, mask3, four, bmask, i0, i1, i2, i3);
        size_t boff = (bi * 2ULL) * 64ULL;
        for (int t = 0; t < M; t++) {
            const int8_t *xp = xqs[t] + boff;
            int32x4_t a0 = vdotq_s32(vdotq_s32(vdotq_s32(vdotq_s32(vdupq_n_s32(0), q0[0], vld1q_s8(xp)),
                q0[1], vld1q_s8(xp + 16)), q0[2], vld1q_s8(xp + 32)), q0[3], vld1q_s8(xp + 48));
            int32x4_t a1 = vdotq_s32(vdotq_s32(vdotq_s32(vdotq_s32(vdupq_n_s32(0), q1[0], vld1q_s8(xp + 64)),
                q1[1], vld1q_s8(xp + 80)), q1[2], vld1q_s8(xp + 96)), q1[3], vld1q_s8(xp + 112));
            accf[t] = vfmaq_n_f32(accf[t], vcvtq_f32_s32(a0), d * xscs[t][bi * 2ULL]);
            accf[t] = vfmaq_n_f32(accf[t], vcvtq_f32_s32(a1), d * xscs[t][bi * 2ULL + 1ULL]);
            msum[t] += mv * (xsums[t][bi * 2ULL] + xsums[t][bi * 2ULL + 1ULL]);
        }
    }
    for (int t = 0; t < M; t++) out_v[t] = vaddvq_f32(accf[t]) + msum[t];
}

static inline void dot_q3_g128_batch2_fast2(const void *row_a, const void *row_b, size_t nb128,
                                            const int8_t * const xqs[4], const float * const xscs[4],
                                            const float * const xsums[4], float out_a[2], float out_b[2]) {
    const Qw4BlockQ3_G128 *ba = (const Qw4BlockQ3_G128 *)row_a, *bb = (const Qw4BlockQ3_G128 *)row_b;
    QW4_Q3_CONSTS;
    float32x4_t fa0 = vdupq_n_f32(0.0f), fa1 = fa0, fb0 = fa0, fb1 = fa0;
    float ma0 = 0.0f, ma1 = 0.0f, mb0 = 0.0f, mb1 = 0.0f;
    for (size_t bi = 0; bi < nb128; bi++) {
        if (bi + 3 < nb128) { __builtin_prefetch(&ba[bi + 3], 0, 0); __builtin_prefetch(&bb[bi + 3], 0, 0); }
        size_t boff = (bi * 2ULL) * 64ULL;
        const int8_t *xp0 = xqs[0] + boff, *xp1 = xqs[1] + boff;
        int8x16_t x00 = vld1q_s8(xp0),      x01 = vld1q_s8(xp0 + 16), x02 = vld1q_s8(xp0 + 32), x03 = vld1q_s8(xp0 + 48);
        int8x16_t x04 = vld1q_s8(xp0 + 64), x05 = vld1q_s8(xp0 + 80), x06 = vld1q_s8(xp0 + 96), x07 = vld1q_s8(xp0 + 112);
        int8x16_t x10 = vld1q_s8(xp1),      x11 = vld1q_s8(xp1 + 16), x12 = vld1q_s8(xp1 + 32), x13 = vld1q_s8(xp1 + 48);
        int8x16_t x14 = vld1q_s8(xp1 + 64), x15 = vld1q_s8(xp1 + 80), x16 = vld1q_s8(xp1 + 96), x17 = vld1q_s8(xp1 + 112);
        float s00 = xscs[0][bi * 2ULL], s01 = xscs[0][bi * 2ULL + 1ULL];
        float s10 = xscs[1][bi * 2ULL], s11 = xscs[1][bi * 2ULL + 1ULL];
        float xs0 = xsums[0][bi * 2ULL] + xsums[0][bi * 2ULL + 1ULL];
        float xs1 = xsums[1][bi * 2ULL] + xsums[1][bi * 2ULL + 1ULL];
        const Qw4BlockQ3_G128 *bs[2] = {&ba[bi], &bb[bi]};
        float32x4_t *fs0[2] = {&fa0, &fb0}, *fs1[2] = {&fa1, &fb1};
        float *ms0[2] = {&ma0, &mb0}, *ms1[2] = {&ma1, &mb1};
        for (int r = 0; r < 2; r++) {
            float d = qw4_h2f_fast(&bs[r]->d), mv = qw4_h2f_fast(&bs[r]->m);
            int8x16_t q0[4], q1[4];
            q3_unpack_64(bs[r]->lo2_0, bs[r]->hi1_0, q0, mask3, four, bmask, i0, i1, i2, i3);
            q3_unpack_64(bs[r]->lo2_1, bs[r]->hi1_1, q1, mask3, four, bmask, i0, i1, i2, i3);
            int32x4_t a00 = vdotq_s32(vdotq_s32(vdotq_s32(vdotq_s32(vdupq_n_s32(0), q0[0], x00), q0[1], x01), q0[2], x02), q0[3], x03);
            int32x4_t a01 = vdotq_s32(vdotq_s32(vdotq_s32(vdotq_s32(vdupq_n_s32(0), q1[0], x04), q1[1], x05), q1[2], x06), q1[3], x07);
            int32x4_t a10 = vdotq_s32(vdotq_s32(vdotq_s32(vdotq_s32(vdupq_n_s32(0), q0[0], x10), q0[1], x11), q0[2], x12), q0[3], x13);
            int32x4_t a11 = vdotq_s32(vdotq_s32(vdotq_s32(vdotq_s32(vdupq_n_s32(0), q1[0], x14), q1[1], x15), q1[2], x16), q1[3], x17);
            *fs0[r] = vfmaq_n_f32(*fs0[r], vcvtq_f32_s32(a00), d * s00);
            *fs0[r] = vfmaq_n_f32(*fs0[r], vcvtq_f32_s32(a01), d * s01);
            *fs1[r] = vfmaq_n_f32(*fs1[r], vcvtq_f32_s32(a10), d * s10);
            *fs1[r] = vfmaq_n_f32(*fs1[r], vcvtq_f32_s32(a11), d * s11);
            *ms0[r] += mv * xs0; *ms1[r] += mv * xs1;
        }
    }
    out_a[0] = vaddvq_f32(fa0) + ma0; out_a[1] = vaddvq_f32(fa1) + ma1;
    out_b[0] = vaddvq_f32(fb0) + mb0; out_b[1] = vaddvq_f32(fb1) + mb1;
}

static inline float dot_q4_g128_sdot(const void *row_w, size_t nb128, const int8_t *xq,
                                       const float *xsc, const float *xsum) {
    const uint8_t *b = (const uint8_t *)row_w;
    const uint8x16_t mask = vdupq_n_u8(0x0F);
    float32x4_t accf = vdupq_n_f32(0.0f);
    float msum = 0.0f;
    for (size_t bi = 0; bi < nb128; bi++, b += 68) {
        if (bi + 2 < nb128) __builtin_prefetch(b + 136, 0, 0);
        float d = qw4_h2f_fast(b), m = qw4_h2f_fast(b + 2);
        const int8_t *xp0 = xq + (bi * 2ULL) * 64ULL, *xp1 = xp0 + 64ULL;
        uint8x16_t b0 = vld1q_u8(b + 4), b1 = vld1q_u8(b + 20), b2 = vld1q_u8(b + 36), b3 = vld1q_u8(b + 52);
        int32x4_t a0 = vdotq_s32(vdotq_s32(vdotq_s32(vdotq_s32(vdupq_n_s32(0),
            vreinterpretq_s8_u8(vandq_u8(b0, mask)), vld1q_s8(xp0)),
            vreinterpretq_s8_u8(vshrq_n_u8(b0, 4)),  vld1q_s8(xp0 + 16)),
            vreinterpretq_s8_u8(vandq_u8(b1, mask)), vld1q_s8(xp0 + 32)),
            vreinterpretq_s8_u8(vshrq_n_u8(b1, 4)),  vld1q_s8(xp0 + 48));
        int32x4_t a1 = vdotq_s32(vdotq_s32(vdotq_s32(vdotq_s32(vdupq_n_s32(0),
            vreinterpretq_s8_u8(vandq_u8(b2, mask)), vld1q_s8(xp1)),
            vreinterpretq_s8_u8(vshrq_n_u8(b2, 4)),  vld1q_s8(xp1 + 16)),
            vreinterpretq_s8_u8(vandq_u8(b3, mask)), vld1q_s8(xp1 + 32)),
            vreinterpretq_s8_u8(vshrq_n_u8(b3, 4)),  vld1q_s8(xp1 + 48));
        accf = vfmaq_n_f32(accf, vcvtq_f32_s32(a0), d * xsc[bi * 2ULL]);
        accf = vfmaq_n_f32(accf, vcvtq_f32_s32(a1), d * xsc[bi * 2ULL + 1ULL]);
        msum += m * (xsum[bi * 2ULL] + xsum[bi * 2ULL + 1ULL]);
    }
    return vaddvq_f32(accf) + msum;
}

static inline void dot_q4_g128_fast2(const void *row_a, const void *row_b, size_t nb128, const int8_t *xq,
                                     const float *xsc, const float *xsum, float *oa, float *ob) {
    const uint8_t *pa = (const uint8_t *)row_a, *pb = (const uint8_t *)row_b;
    const uint8x16_t mask = vdupq_n_u8(0x0F);
    float32x4_t fa = vdupq_n_f32(0.0f), fb = fa;
    float ma = 0.0f, mb = 0.0f;
    for (size_t bi = 0; bi < nb128; bi++, pa += 68, pb += 68) {
        if (bi + 2 < nb128) { __builtin_prefetch(pa + 136, 0, 0); __builtin_prefetch(pb + 136, 0, 0); }
        const int8_t *xp = xq + (bi * 2ULL) * 64ULL;
        int8x16_t x0 = vld1q_s8(xp),      x1 = vld1q_s8(xp + 16), x2 = vld1q_s8(xp + 32), x3 = vld1q_s8(xp + 48);
        int8x16_t x4 = vld1q_s8(xp + 64), x5 = vld1q_s8(xp + 80), x6 = vld1q_s8(xp + 96), x7 = vld1q_s8(xp + 112);
        float s0 = xsc[bi * 2ULL], s1 = xsc[bi * 2ULL + 1ULL], xs = xsum[bi * 2ULL] + xsum[bi * 2ULL + 1ULL];
        const uint8_t *ps[2] = {pa, pb};
        float32x4_t *fs[2] = {&fa, &fb};
        float *ms[2] = {&ma, &mb};
        for (int r = 0; r < 2; r++) {
            float d = qw4_h2f_fast(ps[r]);
            uint8x16_t b0 = vld1q_u8(ps[r] + 4), b1 = vld1q_u8(ps[r] + 20), b2 = vld1q_u8(ps[r] + 36), b3 = vld1q_u8(ps[r] + 52);
            int32x4_t a0 = vdotq_s32(vdotq_s32(vdotq_s32(vdotq_s32(vdupq_n_s32(0),
                vreinterpretq_s8_u8(vandq_u8(b0, mask)), x0), vreinterpretq_s8_u8(vshrq_n_u8(b0, 4)), x1),
                vreinterpretq_s8_u8(vandq_u8(b1, mask)), x2), vreinterpretq_s8_u8(vshrq_n_u8(b1, 4)), x3);
            int32x4_t a1 = vdotq_s32(vdotq_s32(vdotq_s32(vdotq_s32(vdupq_n_s32(0),
                vreinterpretq_s8_u8(vandq_u8(b2, mask)), x4), vreinterpretq_s8_u8(vshrq_n_u8(b2, 4)), x5),
                vreinterpretq_s8_u8(vandq_u8(b3, mask)), x6), vreinterpretq_s8_u8(vshrq_n_u8(b3, 4)), x7);
            *fs[r] = vfmaq_n_f32(*fs[r], vcvtq_f32_s32(a0), d * s0);
            *fs[r] = vfmaq_n_f32(*fs[r], vcvtq_f32_s32(a1), d * s1);
            *ms[r] += qw4_h2f_fast(ps[r] + 2) * xs;
        }
    }
    *oa = vaddvq_f32(fa) + ma; *ob = vaddvq_f32(fb) + mb;
}

static inline void dot_q4_g128_fast4(const void *r0p, const void *r1p, const void *r2p, const void *r3p,
                                     size_t nb128, const int8_t *xq, const float *xsc, const float *xsum,
                                     float out4[4]) {
    const uint8_t *p0 = (const uint8_t *)r0p, *p1 = (const uint8_t *)r1p;
    const uint8_t *p2 = (const uint8_t *)r2p, *p3 = (const uint8_t *)r3p;
    const uint8x16_t mask = vdupq_n_u8(0x0F);
    float32x4_t f0 = vdupq_n_f32(0.0f), f1 = f0, f2 = f0, f3 = f0;
    float m0 = 0.0f, m1 = 0.0f, m2 = 0.0f, m3 = 0.0f;
    for (size_t bi = 0; bi < nb128; bi++, p0 += 68, p1 += 68, p2 += 68, p3 += 68) {
        if (bi + 2 < nb128) {
            __builtin_prefetch(p0 + 136, 0, 0); __builtin_prefetch(p1 + 136, 0, 0);
            __builtin_prefetch(p2 + 136, 0, 0); __builtin_prefetch(p3 + 136, 0, 0);
        }
        const int8_t *xp = xq + (bi * 2ULL) * 64ULL;
        int8x16_t x0 = vld1q_s8(xp),      x1 = vld1q_s8(xp + 16), x2 = vld1q_s8(xp + 32), x3 = vld1q_s8(xp + 48);
        int8x16_t x4 = vld1q_s8(xp + 64), x5 = vld1q_s8(xp + 80), x6 = vld1q_s8(xp + 96), x7 = vld1q_s8(xp + 112);
        float s0 = xsc[bi * 2ULL], s1 = xsc[bi * 2ULL + 1ULL], xs = xsum[bi * 2ULL] + xsum[bi * 2ULL + 1ULL];
        const uint8_t *ps[4] = {p0, p1, p2, p3};
        float32x4_t *fs[4] = {&f0, &f1, &f2, &f3};
        float *ms[4] = {&m0, &m1, &m2, &m3};
        for (int r = 0; r < 4; r++) {
            float d = qw4_h2f_fast(ps[r]);
            uint8x16_t b0 = vld1q_u8(ps[r] + 4), b1 = vld1q_u8(ps[r] + 20), b2 = vld1q_u8(ps[r] + 36), b3 = vld1q_u8(ps[r] + 52);
            int32x4_t a0 = vdotq_s32(vdotq_s32(vdotq_s32(vdotq_s32(vdupq_n_s32(0),
                vreinterpretq_s8_u8(vandq_u8(b0, mask)), x0), vreinterpretq_s8_u8(vshrq_n_u8(b0, 4)), x1),
                vreinterpretq_s8_u8(vandq_u8(b1, mask)), x2), vreinterpretq_s8_u8(vshrq_n_u8(b1, 4)), x3);
            int32x4_t a1 = vdotq_s32(vdotq_s32(vdotq_s32(vdotq_s32(vdupq_n_s32(0),
                vreinterpretq_s8_u8(vandq_u8(b2, mask)), x4), vreinterpretq_s8_u8(vshrq_n_u8(b2, 4)), x5),
                vreinterpretq_s8_u8(vandq_u8(b3, mask)), x6), vreinterpretq_s8_u8(vshrq_n_u8(b3, 4)), x7);
            *fs[r] = vfmaq_n_f32(*fs[r], vcvtq_f32_s32(a0), d * s0);
            *fs[r] = vfmaq_n_f32(*fs[r], vcvtq_f32_s32(a1), d * s1);
            *ms[r] += qw4_h2f_fast(ps[r] + 2) * xs;
        }
    }
    out4[0] = vaddvq_f32(f0) + m0; out4[1] = vaddvq_f32(f1) + m1;
    out4[2] = vaddvq_f32(f2) + m2; out4[3] = vaddvq_f32(f3) + m3;
}

static inline void dot_q4_g128_batch(const void *row_w, size_t nb128, int M,
                                     const int8_t * const xqs[4], const float * const xscs[4],
                                     const float * const xsums[4], float out_v[4]) {
    const uint8_t *b = (const uint8_t *)row_w;
    const uint8x16_t mask = vdupq_n_u8(0x0F);
    float32x4_t accf[4];
    float msum[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int t = 0; t < M; t++) accf[t] = vdupq_n_f32(0.0f);
    for (size_t bi = 0; bi < nb128; bi++, b += 68) {
        if (bi + 2 < nb128) __builtin_prefetch(b + 136, 0, 0);
        float d = qw4_h2f_fast(b), mv = qw4_h2f_fast(b + 2);
        uint8x16_t b0 = vld1q_u8(b + 4), b1 = vld1q_u8(b + 20), b2 = vld1q_u8(b + 36), b3 = vld1q_u8(b + 52);
        int8x16_t q0 = vreinterpretq_s8_u8(vandq_u8(b0, mask)), q1 = vreinterpretq_s8_u8(vshrq_n_u8(b0, 4));
        int8x16_t q2 = vreinterpretq_s8_u8(vandq_u8(b1, mask)), q3 = vreinterpretq_s8_u8(vshrq_n_u8(b1, 4));
        int8x16_t q4 = vreinterpretq_s8_u8(vandq_u8(b2, mask)), q5 = vreinterpretq_s8_u8(vshrq_n_u8(b2, 4));
        int8x16_t q6 = vreinterpretq_s8_u8(vandq_u8(b3, mask)), q7 = vreinterpretq_s8_u8(vshrq_n_u8(b3, 4));
        size_t boff = (bi * 2ULL) * 64ULL;
        for (int t = 0; t < M; t++) {
            const int8_t *xp = xqs[t] + boff;
            int32x4_t a0 = vdotq_s32(vdotq_s32(vdotq_s32(vdotq_s32(vdupq_n_s32(0), q0, vld1q_s8(xp)),
                q1, vld1q_s8(xp + 16)), q2, vld1q_s8(xp + 32)), q3, vld1q_s8(xp + 48));
            int32x4_t a1 = vdotq_s32(vdotq_s32(vdotq_s32(vdotq_s32(vdupq_n_s32(0), q4, vld1q_s8(xp + 64)),
                q5, vld1q_s8(xp + 80)), q6, vld1q_s8(xp + 96)), q7, vld1q_s8(xp + 112));
            accf[t] = vfmaq_n_f32(accf[t], vcvtq_f32_s32(a0), d * xscs[t][bi * 2ULL]);
            accf[t] = vfmaq_n_f32(accf[t], vcvtq_f32_s32(a1), d * xscs[t][bi * 2ULL + 1ULL]);
            msum[t] += mv * (xsums[t][bi * 2ULL] + xsums[t][bi * 2ULL + 1ULL]);
        }
    }
    for (int t = 0; t < M; t++) out_v[t] = vaddvq_f32(accf[t]) + msum[t];
}

static inline void dot_q4_g128_batch2_fast2(const void *row_a, const void *row_b, size_t nb128,
                                            const int8_t * const xqs[4], const float * const xscs[4],
                                            const float * const xsums[4], float out_a[2], float out_b[2]) {
    const uint8_t *pa = (const uint8_t *)row_a, *pb = (const uint8_t *)row_b;
    const uint8x16_t mask = vdupq_n_u8(0x0F);
    float32x4_t fa0 = vdupq_n_f32(0.0f), fa1 = fa0, fb0 = fa0, fb1 = fa0;
    float ma0 = 0.0f, ma1 = 0.0f, mb0 = 0.0f, mb1 = 0.0f;
    for (size_t bi = 0; bi < nb128; bi++, pa += 68, pb += 68) {
        if (bi + 2 < nb128) { __builtin_prefetch(pa + 136, 0, 0); __builtin_prefetch(pb + 136, 0, 0); }
        size_t boff = (bi * 2ULL) * 64ULL;
        const int8_t *xp0 = xqs[0] + boff, *xp1 = xqs[1] + boff;
        int8x16_t x00 = vld1q_s8(xp0),      x01 = vld1q_s8(xp0 + 16), x02 = vld1q_s8(xp0 + 32), x03 = vld1q_s8(xp0 + 48);
        int8x16_t x04 = vld1q_s8(xp0 + 64), x05 = vld1q_s8(xp0 + 80), x06 = vld1q_s8(xp0 + 96), x07 = vld1q_s8(xp0 + 112);
        int8x16_t x10 = vld1q_s8(xp1),      x11 = vld1q_s8(xp1 + 16), x12 = vld1q_s8(xp1 + 32), x13 = vld1q_s8(xp1 + 48);
        int8x16_t x14 = vld1q_s8(xp1 + 64), x15 = vld1q_s8(xp1 + 80), x16 = vld1q_s8(xp1 + 96), x17 = vld1q_s8(xp1 + 112);
        float s00 = xscs[0][bi * 2ULL], s01 = xscs[0][bi * 2ULL + 1ULL];
        float s10 = xscs[1][bi * 2ULL], s11 = xscs[1][bi * 2ULL + 1ULL];
        float xs0 = xsums[0][bi * 2ULL] + xsums[0][bi * 2ULL + 1ULL];
        float xs1 = xsums[1][bi * 2ULL] + xsums[1][bi * 2ULL + 1ULL];
        const uint8_t *ps[2] = {pa, pb};
        float32x4_t *fs0[2] = {&fa0, &fb0}, *fs1[2] = {&fa1, &fb1};
        float *ms0[2] = {&ma0, &mb0}, *ms1[2] = {&ma1, &mb1};
        for (int r = 0; r < 2; r++) {
            float d = qw4_h2f_fast(ps[r]), mv = qw4_h2f_fast(ps[r] + 2);
            uint8x16_t b0 = vld1q_u8(ps[r] + 4), b1 = vld1q_u8(ps[r] + 20), b2 = vld1q_u8(ps[r] + 36), b3 = vld1q_u8(ps[r] + 52);
            int8x16_t q0 = vreinterpretq_s8_u8(vandq_u8(b0, mask)), q1 = vreinterpretq_s8_u8(vshrq_n_u8(b0, 4));
            int8x16_t q2 = vreinterpretq_s8_u8(vandq_u8(b1, mask)), q3 = vreinterpretq_s8_u8(vshrq_n_u8(b1, 4));
            int8x16_t q4 = vreinterpretq_s8_u8(vandq_u8(b2, mask)), q5 = vreinterpretq_s8_u8(vshrq_n_u8(b2, 4));
            int8x16_t q6 = vreinterpretq_s8_u8(vandq_u8(b3, mask)), q7 = vreinterpretq_s8_u8(vshrq_n_u8(b3, 4));
            int32x4_t a00 = vdotq_s32(vdotq_s32(vdotq_s32(vdotq_s32(vdupq_n_s32(0), q0, x00), q1, x01), q2, x02), q3, x03);
            int32x4_t a01 = vdotq_s32(vdotq_s32(vdotq_s32(vdotq_s32(vdupq_n_s32(0), q4, x04), q5, x05), q6, x06), q7, x07);
            int32x4_t a10 = vdotq_s32(vdotq_s32(vdotq_s32(vdotq_s32(vdupq_n_s32(0), q0, x10), q1, x11), q2, x12), q3, x13);
            int32x4_t a11 = vdotq_s32(vdotq_s32(vdotq_s32(vdotq_s32(vdupq_n_s32(0), q4, x14), q5, x15), q6, x16), q7, x17);
            *fs0[r] = vfmaq_n_f32(*fs0[r], vcvtq_f32_s32(a00), d * s00);
            *fs0[r] = vfmaq_n_f32(*fs0[r], vcvtq_f32_s32(a01), d * s01);
            *fs1[r] = vfmaq_n_f32(*fs1[r], vcvtq_f32_s32(a10), d * s10);
            *fs1[r] = vfmaq_n_f32(*fs1[r], vcvtq_f32_s32(a11), d * s11);
            *ms0[r] += mv * xs0; *ms1[r] += mv * xs1;
        }
    }
    out_a[0] = vaddvq_f32(fa0) + ma0; out_a[1] = vaddvq_f32(fa1) + ma1;
    out_b[0] = vaddvq_f32(fb0) + mb0; out_b[1] = vaddvq_f32(fb1) + mb1;
}

static inline int qw4_dtype_can_sdot(uint32_t dt, size_t cols) {
    if (dt == QW4_TYPE_Q4_G64 || dt == QW4_TYPE_Q1_G64 || dt == QW4_TYPE_Q3_G64) return (cols % 64ULL == 0ULL);
    if (dt == QW4_TYPE_Q4_G128 || dt == QW4_TYPE_Q2_G128 || dt == QW4_TYPE_Q3_G128) return (cols % 128ULL == 0ULL);
    return 0;
}
#endif

#if defined(__aarch64__)
static inline void dot_fp16_batch(const void *row_w, size_t cols, int M,
                                  const float * const xs[4], float out_v[4]) {
#if defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC)
    const uint16_t *h = (const uint16_t *)row_w;
    float32x4_t a0[4], a1[4], a2[4], a3[4];
    for (int t = 0; t < M; t++) {
        a0[t] = vdupq_n_f32(0.0f); a1[t] = a0[t]; a2[t] = a0[t]; a3[t] = a0[t];
    }
    size_t i = 0;
    for (; i + 16 <= cols; i += 16) {
        float16x8_t h0 = vreinterpretq_f16_u16(vld1q_u16(h + i));
        float16x8_t h1 = vreinterpretq_f16_u16(vld1q_u16(h + i + 8));
        float32x4_t w0 = vcvt_f32_f16(vget_low_f16(h0));
        float32x4_t w1 = vcvt_high_f32_f16(h0);
        float32x4_t w2 = vcvt_f32_f16(vget_low_f16(h1));
        float32x4_t w3 = vcvt_high_f32_f16(h1);
        for (int t = 0; t < M; t++) {
            a0[t] = vfmaq_f32(a0[t], w0, vld1q_f32(xs[t] + i));
            a1[t] = vfmaq_f32(a1[t], w1, vld1q_f32(xs[t] + i + 4));
            a2[t] = vfmaq_f32(a2[t], w2, vld1q_f32(xs[t] + i + 8));
            a3[t] = vfmaq_f32(a3[t], w3, vld1q_f32(xs[t] + i + 12));
        }
    }
    for (int t = 0; t < M; t++) {
        out_v[t] = vaddvq_f32(vaddq_f32(vaddq_f32(a0[t], a1[t]), vaddq_f32(a2[t], a3[t])));
    }
    for (; i < cols; i++) {
        float w = qw4_h2f_fast(h + i);
        for (int t = 0; t < M; t++) out_v[t] += w * xs[t][i];
    }
#else
    for (int t = 0; t < M; t++) out_v[t] = qw4_dot_row(row_w, QW4_TYPE_FP16, cols, xs[t]);
#endif
}
#endif

#define QW4_MAX_THREADS 8

typedef struct {
    const uint8_t *W;
    uint32_t dtype;
    size_t rows;
    size_t cols;
    size_t rb;
    size_t chunk_rows;
    const float *x;
    float *out;
    int add_mode;
    int use_sdot;
    const int8_t *xq;
    const float  *xsc;
    const float  *xsum;
    int batch_m;
    const float  *xs[4];
    float        *outs[4];
    const int8_t *xqs[4];
    const float  *xscs[4];
    const float  *xsums[4];
} Qw4MatvecJob;

typedef struct {
    pthread_mutex_t mtx;
    pthread_cond_t  cv_work;
    pthread_cond_t  cv_done;
    pthread_t       threads[QW4_MAX_THREADS];
    int             n_threads;
    _Alignas(64) atomic_uint_fast64_t gen_a;
    _Alignas(64) atomic_size_t   next_row_a;
    _Alignas(64) atomic_int      done_a;
    _Alignas(64) atomic_int      sleepers;
    atomic_int      done_waiting;
    Qw4ParFn        par_fn;
    void           *par_ctx;
    Qw4MatvecJob    job;
} Qw4Pool;

static Qw4Pool g_pool = {
    .mtx = PTHREAD_MUTEX_INITIALIZER,
    .cv_work = PTHREAD_COND_INITIALIZER,
    .cv_done = PTHREAD_COND_INITIALIZER,
};
static pthread_mutex_t g_dispatch_mtx = PTHREAD_MUTEX_INITIALIZER;
static pthread_once_t  g_pool_once = PTHREAD_ONCE_INIT;

static void run_matvec_range(const Qw4MatvecJob *job, size_t r0, size_t r1) {
    if (job->batch_m > 1) {
        int M = job->batch_m;
#if defined(__ARM_FEATURE_DOTPROD)
        if (job->use_sdot) {
            size_t nb = job->cols / 64ULL;
            if (job->dtype == QW4_TYPE_Q4_G64) {
                size_t r = r0;
                if (M == 2) {
                    for (; r + 1 < r1; r += 2) {
                        float oa[2], ob[2];
                        dot_q4_g64_batch2_fast2(job->W + r * job->rb, job->W + (r + 1) * job->rb,
                                                nb, job->xqs, job->xscs, job->xsums, oa, ob);
                        if (job->add_mode) {
                            job->outs[0][r] += oa[0]; job->outs[0][r + 1] += ob[0];
                            job->outs[1][r] += oa[1]; job->outs[1][r + 1] += ob[1];
                        } else {
                            job->outs[0][r] = oa[0]; job->outs[0][r + 1] = ob[0];
                            job->outs[1][r] = oa[1]; job->outs[1][r + 1] = ob[1];
                        }
                    }
                }
                for (; r < r1; r++) {
                    float ov[4];
                    dot_q4_g64_batch(job->W + r * job->rb, nb, M, job->xqs, job->xscs, job->xsums, ov);
                    for (int t = 0; t < M; t++) {
                        if (job->add_mode) job->outs[t][r] += ov[t];
                        else job->outs[t][r] = ov[t];
                    }
                }
                return;
            }
            if (job->dtype == QW4_TYPE_Q1_G64) {
                size_t r = r0;
                if (M == 2) {
                    for (; r + 1 < r1; r += 2) {
                        float oa[2], ob[2];
                        dot_q1_g64_batch2_fast2(job->W + r * job->rb, job->W + (r + 1) * job->rb,
                                                nb, job->xqs, job->xscs, job->xsums, oa, ob);
                        if (job->add_mode) {
                            job->outs[0][r] += oa[0]; job->outs[0][r + 1] += ob[0];
                            job->outs[1][r] += oa[1]; job->outs[1][r + 1] += ob[1];
                        } else {
                            job->outs[0][r] = oa[0]; job->outs[0][r + 1] = ob[0];
                            job->outs[1][r] = oa[1]; job->outs[1][r + 1] = ob[1];
                        }
                    }
                }
                for (; r < r1; r++) {
                    float ov[4];
                    dot_q1_g64_batch(job->W + r * job->rb, nb, M, job->xqs, job->xscs, job->xsums, ov);
                    for (int t = 0; t < M; t++) {
                        if (job->add_mode) job->outs[t][r] += ov[t];
                        else job->outs[t][r] = ov[t];
                    }
                }
                return;
            }
            if (job->dtype == QW4_TYPE_Q3_G64) {
                size_t r = r0;
                if (M == 2) {
                    for (; r + 1 < r1; r += 2) {
                        float oa[2], ob[2];
                        dot_q3_g64_batch2_fast2(job->W + r * job->rb, job->W + (r + 1) * job->rb,
                                                nb, job->xqs, job->xscs, job->xsums, oa, ob);
                        if (job->add_mode) {
                            job->outs[0][r] += oa[0]; job->outs[0][r + 1] += ob[0];
                            job->outs[1][r] += oa[1]; job->outs[1][r + 1] += ob[1];
                        } else {
                            job->outs[0][r] = oa[0]; job->outs[0][r + 1] = ob[0];
                            job->outs[1][r] = oa[1]; job->outs[1][r + 1] = ob[1];
                        }
                    }
                }
                for (; r < r1; r++) {
                    float ov[4];
                    dot_q3_g64_batch(job->W + r * job->rb, nb, M, job->xqs, job->xscs, job->xsums, ov);
                    for (int t = 0; t < M; t++) {
                        if (job->add_mode) job->outs[t][r] += ov[t];
                        else job->outs[t][r] = ov[t];
                    }
                }
                return;
            }
            if (job->dtype == QW4_TYPE_Q3_G128 && (job->cols % 128ULL == 0ULL)) {
                size_t nb128 = job->cols / 128ULL;
                size_t r = r0;
                if (M == 2) {
                    for (; r + 1 < r1; r += 2) {
                        float oa[2], ob[2];
                        dot_q3_g128_batch2_fast2(job->W + r * job->rb, job->W + (r + 1) * job->rb,
                                                 nb128, job->xqs, job->xscs, job->xsums, oa, ob);
                        if (job->add_mode) {
                            job->outs[0][r] += oa[0]; job->outs[0][r + 1] += ob[0];
                            job->outs[1][r] += oa[1]; job->outs[1][r + 1] += ob[1];
                        } else {
                            job->outs[0][r] = oa[0]; job->outs[0][r + 1] = ob[0];
                            job->outs[1][r] = oa[1]; job->outs[1][r + 1] = ob[1];
                        }
                    }
                }
                for (; r < r1; r++) {
                    float ov[4];
                    dot_q3_g128_batch(job->W + r * job->rb, nb128, M, job->xqs, job->xscs, job->xsums, ov);
                    for (int t = 0; t < M; t++) {
                        if (job->add_mode) job->outs[t][r] += ov[t];
                        else job->outs[t][r] = ov[t];
                    }
                }
                return;
            }
            if (job->dtype == QW4_TYPE_Q4_G128 && (job->cols % 128ULL == 0ULL)) {
                size_t nb128 = job->cols / 128ULL;
                size_t r = r0;
                if (M == 2) {
                    for (; r + 1 < r1; r += 2) {
                        float oa[2], ob[2];
                        dot_q4_g128_batch2_fast2(job->W + r * job->rb, job->W + (r + 1) * job->rb,
                                                 nb128, job->xqs, job->xscs, job->xsums, oa, ob);
                        if (job->add_mode) {
                            job->outs[0][r] += oa[0]; job->outs[0][r + 1] += ob[0];
                            job->outs[1][r] += oa[1]; job->outs[1][r + 1] += ob[1];
                        } else {
                            job->outs[0][r] = oa[0]; job->outs[0][r + 1] = ob[0];
                            job->outs[1][r] = oa[1]; job->outs[1][r + 1] = ob[1];
                        }
                    }
                }
                for (; r < r1; r++) {
                    float ov[4];
                    dot_q4_g128_batch(job->W + r * job->rb, nb128, M, job->xqs, job->xscs, job->xsums, ov);
                    for (int t = 0; t < M; t++) {
                        if (job->add_mode) job->outs[t][r] += ov[t];
                        else job->outs[t][r] = ov[t];
                    }
                }
                return;
            }
            if (job->dtype == QW4_TYPE_Q2_G128 && (job->cols % 128ULL == 0ULL)) {
                size_t nb128 = job->cols / 128ULL;
                size_t r = r0;
                if (M == 2) {
                    for (; r + 1 < r1; r += 2) {
                        float oa[2], ob[2];
                        dot_q2_g128_batch2_fast2(job->W + r * job->rb, job->W + (r + 1) * job->rb,
                                                 nb128, job->xqs, job->xscs, job->xsums, oa, ob);
                        if (job->add_mode) {
                            job->outs[0][r] += oa[0]; job->outs[0][r + 1] += ob[0];
                            job->outs[1][r] += oa[1]; job->outs[1][r + 1] += ob[1];
                        } else {
                            job->outs[0][r] = oa[0]; job->outs[0][r + 1] = ob[0];
                            job->outs[1][r] = oa[1]; job->outs[1][r + 1] = ob[1];
                        }
                    }
                }
                for (; r < r1; r++) {
                    float ov[4];
                    dot_q2_g128_batch(job->W + r * job->rb, nb128, M, job->xqs, job->xscs, job->xsums, ov);
                    for (int t = 0; t < M; t++) {
                        if (job->add_mode) job->outs[t][r] += ov[t];
                        else job->outs[t][r] = ov[t];
                    }
                }
                return;
            }
        }
#endif
#if defined(__aarch64__)
        if (job->dtype == QW4_TYPE_FP16) {
            for (size_t r = r0; r < r1; r++) {
                float ov[4];
                dot_fp16_batch(job->W + r * job->rb, job->cols, M, job->xs, ov);
                for (int t = 0; t < M; t++) {
                    if (job->add_mode) job->outs[t][r] += ov[t];
                    else job->outs[t][r] = ov[t];
                }
            }
            return;
        }
#endif
        for (int t = 0; t < M; t++) {
            for (size_t r = r0; r < r1; r++) {
                float v = qw4_dot_row(job->W + r * job->rb, job->dtype, job->cols, job->xs[t]);
                if (job->add_mode) job->outs[t][r] += v;
                else job->outs[t][r] = v;
            }
        }
        return;
    }
#if defined(__ARM_FEATURE_DOTPROD)
    if (job->use_sdot) {
        size_t nb = job->cols / 64ULL;
        if (job->dtype == QW4_TYPE_Q4_G64) {
            size_t r = r0;
            for (; r + 3 < r1; r += 4) {
                float o4[4];
                dot_q4_g64_fast4(job->W + r * job->rb, job->W + (r + 1) * job->rb,
                                 job->W + (r + 2) * job->rb, job->W + (r + 3) * job->rb,
                                 nb, job->xq, job->xsc, job->xsum, o4);
                if (job->add_mode) {
                    job->out[r] += o4[0]; job->out[r + 1] += o4[1];
                    job->out[r + 2] += o4[2]; job->out[r + 3] += o4[3];
                } else {
                    job->out[r] = o4[0]; job->out[r + 1] = o4[1];
                    job->out[r + 2] = o4[2]; job->out[r + 3] = o4[3];
                }
            }
            for (; r + 1 < r1; r += 2) {
                float va, vb;
                dot_q4_g64_fast2(job->W + r * job->rb, job->W + (r + 1) * job->rb, nb,
                                 job->xq, job->xsc, job->xsum, &va, &vb);
                if (job->add_mode) { job->out[r] += va; job->out[r + 1] += vb; }
                else { job->out[r] = va; job->out[r + 1] = vb; }
            }
            for (; r < r1; r++) {
                float v = dot_q4_g64_sdot(job->W + r * job->rb, nb, job->xq, job->xsc, job->xsum);
                if (job->add_mode) job->out[r] += v;
                else job->out[r] = v;
            }
            return;
        }
        if (job->dtype == QW4_TYPE_Q1_G64) {
            size_t r = r0;
            for (; r + 3 < r1; r += 4) {
                float o4[4];
                dot_q1_g64_fast4(job->W + r * job->rb, job->W + (r + 1) * job->rb,
                                 job->W + (r + 2) * job->rb, job->W + (r + 3) * job->rb,
                                 nb, job->xq, job->xsc, job->xsum, o4);
                if (job->add_mode) {
                    job->out[r] += o4[0]; job->out[r + 1] += o4[1];
                    job->out[r + 2] += o4[2]; job->out[r + 3] += o4[3];
                } else {
                    job->out[r] = o4[0]; job->out[r + 1] = o4[1];
                    job->out[r + 2] = o4[2]; job->out[r + 3] = o4[3];
                }
            }
            for (; r + 1 < r1; r += 2) {
                float va, vb;
                dot_q1_g64_fast2(job->W + r * job->rb, job->W + (r + 1) * job->rb, nb,
                                 job->xq, job->xsc, job->xsum, &va, &vb);
                if (job->add_mode) { job->out[r] += va; job->out[r + 1] += vb; }
                else { job->out[r] = va; job->out[r + 1] = vb; }
            }
            for (; r < r1; r++) {
                float v = dot_q1_g64_sdot(job->W + r * job->rb, nb, job->xq, job->xsc, job->xsum);
                if (job->add_mode) job->out[r] += v;
                else job->out[r] = v;
            }
            return;
        }
        if (job->dtype == QW4_TYPE_Q3_G64) {
            size_t r = r0;
            for (; r + 3 < r1; r += 4) {
                float o4[4];
                dot_q3_g64_fast4(job->W + r * job->rb, job->W + (r + 1) * job->rb,
                                 job->W + (r + 2) * job->rb, job->W + (r + 3) * job->rb,
                                 nb, job->xq, job->xsc, job->xsum, o4);
                if (job->add_mode) {
                    job->out[r] += o4[0]; job->out[r + 1] += o4[1];
                    job->out[r + 2] += o4[2]; job->out[r + 3] += o4[3];
                } else {
                    job->out[r] = o4[0]; job->out[r + 1] = o4[1];
                    job->out[r + 2] = o4[2]; job->out[r + 3] = o4[3];
                }
            }
            for (; r + 1 < r1; r += 2) {
                float va, vb;
                dot_q3_g64_fast2(job->W + r * job->rb, job->W + (r + 1) * job->rb, nb,
                                 job->xq, job->xsc, job->xsum, &va, &vb);
                if (job->add_mode) { job->out[r] += va; job->out[r + 1] += vb; }
                else { job->out[r] = va; job->out[r + 1] = vb; }
            }
            for (; r < r1; r++) {
                float v = dot_q3_g64_sdot(job->W + r * job->rb, nb, job->xq, job->xsc, job->xsum);
                if (job->add_mode) job->out[r] += v;
                else job->out[r] = v;
            }
            return;
        }
        if (job->dtype == QW4_TYPE_Q3_G128 && (job->cols % 128ULL == 0ULL)) {
            size_t nb128 = job->cols / 128ULL;
            size_t r = r0;
            for (; r + 3 < r1; r += 4) {
                float o4[4];
                dot_q3_g128_fast4(job->W + r * job->rb, job->W + (r + 1) * job->rb,
                                  job->W + (r + 2) * job->rb, job->W + (r + 3) * job->rb,
                                  nb128, job->xq, job->xsc, job->xsum, o4);
                if (job->add_mode) {
                    job->out[r] += o4[0]; job->out[r + 1] += o4[1];
                    job->out[r + 2] += o4[2]; job->out[r + 3] += o4[3];
                } else {
                    job->out[r] = o4[0]; job->out[r + 1] = o4[1];
                    job->out[r + 2] = o4[2]; job->out[r + 3] = o4[3];
                }
            }
            for (; r + 1 < r1; r += 2) {
                float va, vb;
                dot_q3_g128_fast2(job->W + r * job->rb, job->W + (r + 1) * job->rb, nb128,
                                  job->xq, job->xsc, job->xsum, &va, &vb);
                if (job->add_mode) { job->out[r] += va; job->out[r + 1] += vb; }
                else { job->out[r] = va; job->out[r + 1] = vb; }
            }
            for (; r < r1; r++) {
                float v = dot_q3_g128_sdot(job->W + r * job->rb, nb128, job->xq, job->xsc, job->xsum);
                if (job->add_mode) job->out[r] += v;
                else job->out[r] = v;
            }
            return;
        }
        if (job->dtype == QW4_TYPE_Q4_G128 && (job->cols % 128ULL == 0ULL)) {
            size_t nb128 = job->cols / 128ULL;
            size_t r = r0;
            for (; r + 3 < r1; r += 4) {
                float o4[4];
                dot_q4_g128_fast4(job->W + r * job->rb, job->W + (r + 1) * job->rb,
                                  job->W + (r + 2) * job->rb, job->W + (r + 3) * job->rb,
                                  nb128, job->xq, job->xsc, job->xsum, o4);
                if (job->add_mode) {
                    job->out[r] += o4[0]; job->out[r + 1] += o4[1];
                    job->out[r + 2] += o4[2]; job->out[r + 3] += o4[3];
                } else {
                    job->out[r] = o4[0]; job->out[r + 1] = o4[1];
                    job->out[r + 2] = o4[2]; job->out[r + 3] = o4[3];
                }
            }
            for (; r + 1 < r1; r += 2) {
                float va, vb;
                dot_q4_g128_fast2(job->W + r * job->rb, job->W + (r + 1) * job->rb, nb128,
                                  job->xq, job->xsc, job->xsum, &va, &vb);
                if (job->add_mode) { job->out[r] += va; job->out[r + 1] += vb; }
                else { job->out[r] = va; job->out[r + 1] = vb; }
            }
            for (; r < r1; r++) {
                float v = dot_q4_g128_sdot(job->W + r * job->rb, nb128, job->xq, job->xsc, job->xsum);
                if (job->add_mode) job->out[r] += v;
                else job->out[r] = v;
            }
            return;
        }
        if (job->dtype == QW4_TYPE_Q2_G128 && (job->cols % 128ULL == 0ULL)) {
            size_t nb128 = job->cols / 128ULL;
            size_t r = r0;
            for (; r + 3 < r1; r += 4) {
                float o4[4];
                dot_q2_g128_fast4(job->W + r * job->rb, job->W + (r + 1) * job->rb,
                                  job->W + (r + 2) * job->rb, job->W + (r + 3) * job->rb,
                                  nb128, job->xq, job->xsc, job->xsum, o4);
                if (job->add_mode) {
                    job->out[r] += o4[0]; job->out[r + 1] += o4[1];
                    job->out[r + 2] += o4[2]; job->out[r + 3] += o4[3];
                } else {
                    job->out[r] = o4[0]; job->out[r + 1] = o4[1];
                    job->out[r + 2] = o4[2]; job->out[r + 3] = o4[3];
                }
            }
            for (; r + 1 < r1; r += 2) {
                float va, vb;
                dot_q2_g128_fast2(job->W + r * job->rb, job->W + (r + 1) * job->rb, nb128,
                                  job->xq, job->xsc, job->xsum, &va, &vb);
                if (job->add_mode) { job->out[r] += va; job->out[r + 1] += vb; }
                else { job->out[r] = va; job->out[r + 1] = vb; }
            }
            for (; r < r1; r++) {
                float v = dot_q2_g128_sdot(job->W + r * job->rb, nb128, job->xq, job->xsc, job->xsum);
                if (job->add_mode) job->out[r] += v;
                else job->out[r] = v;
            }
            return;
        }
    }
#endif
#if defined(__aarch64__)
    if (job->dtype == QW4_TYPE_FP16) {
        size_t r = r0;
        for (; r + 1 < r1; r += 2) {
            float va, vb;
            dot_fp16_fast2(job->W + r * job->rb, job->W + (r + 1) * job->rb, job->cols, job->x, &va, &vb);
            if (job->add_mode) { job->out[r] += va; job->out[r + 1] += vb; }
            else { job->out[r] = va; job->out[r + 1] = vb; }
        }
        for (; r < r1; r++) {
            float v = qw4_dot_row(job->W + r * job->rb, QW4_TYPE_FP16, job->cols, job->x);
            if (job->add_mode) job->out[r] += v;
            else job->out[r] = v;
        }
        return;
    }
#endif
    if (job->add_mode) {
        for (size_t r = r0; r < r1; r++) {
            job->out[r] += qw4_dot_row(job->W + r * job->rb, job->dtype, job->cols, job->x);
        }
    } else {
        for (size_t r = r0; r < r1; r++) {
            job->out[r] = qw4_dot_row(job->W + r * job->rb, job->dtype, job->cols, job->x);
        }
    }
}

static void run_matvec_steal(const Qw4MatvecJob *job) {
    size_t chunk = job->chunk_rows;
    size_t rows = job->rows;
    for (;;) {
        size_t r0 = atomic_fetch_add_explicit(&g_pool.next_row_a, chunk, memory_order_relaxed);
        if (r0 >= rows) break;
        size_t r1 = r0 + chunk;
        if (r1 > rows) r1 = rows;
        run_matvec_range(job, r0, r1);
    }
}

static inline void cpu_yield_pause(void) {
#if defined(__aarch64__)
    __asm__ volatile("yield" ::: "memory");
#endif
}

#if defined(__APPLE__) && defined(__aarch64__)
static inline uint64_t qw4_read_cntvct(void) {
    uint64_t t;
    __asm__ volatile("mrs %0, cntvct_el0" : "=r"(t));
    return t;
}
static uint64_t get_spin_ticks(int is_waiter) {
    static int64_t cached = -1;
    if (__builtin_expect(cached < 0, 0)) {
        const char *e = getenv("QW4_SPIN_TICKS");
        cached = (e && atoi(e) >= 0) ? (int64_t)atoi(e) : 960LL; /* ~40 us @ 24 MHz */
    }
    uint64_t base = (uint64_t)cached;
    return is_waiter ? (base * 2ULL) : base;
}
#endif

static inline void wait_for_workers_done(int nt) {
    if (atomic_load_explicit(&g_pool.done_a, memory_order_acquire) >= nt - 1) return;
#if defined(__APPLE__) && defined(__aarch64__)
    uint64_t limit = get_spin_ticks(1);
    if (limit > 0) {
        uint64_t t0 = qw4_read_cntvct();
        uint32_t spun = 0;
        while (atomic_load_explicit(&g_pool.done_a, memory_order_acquire) < nt - 1) {
            cpu_yield_pause();
            if ((++spun & 15U) == 0U && (qw4_read_cntvct() - t0) >= limit) break;
        }
    }
#else
    int spun = 0;
    while (spun < 65536 && atomic_load_explicit(&g_pool.done_a, memory_order_acquire) < nt - 1) {
        cpu_yield_pause();
        spun++;
    }
#endif
    if (atomic_load_explicit(&g_pool.done_a, memory_order_acquire) < nt - 1) {
        pthread_mutex_lock(&g_pool.mtx);
        atomic_store(&g_pool.done_waiting, 1);
        while (atomic_load(&g_pool.done_a) < nt - 1) {
            pthread_cond_wait(&g_pool.cv_done, &g_pool.mtx);
        }
        atomic_store(&g_pool.done_waiting, 0);
        pthread_mutex_unlock(&g_pool.mtx);
    }
}

static void *pool_worker(void *arg) {
    int tid = (int)(intptr_t)arg;
    uint64_t seen_gen = 0;
    for (;;) {
#if defined(__APPLE__) && defined(__aarch64__)
        uint64_t limit = get_spin_ticks(0);
        if (limit > 0) {
            uint64_t t0 = qw4_read_cntvct();
            uint32_t spun = 0;
            while (atomic_load_explicit(&g_pool.gen_a, memory_order_acquire) == seen_gen) {
                cpu_yield_pause();
                if ((++spun & 15U) == 0U && (qw4_read_cntvct() - t0) >= limit) break;
            }
        }
#else
        int spun = 0;
        while (spun < 65536) {
            if (atomic_load_explicit(&g_pool.gen_a, memory_order_acquire) != seen_gen) break;
            cpu_yield_pause();
            spun++;
        }
#endif
        if (atomic_load_explicit(&g_pool.gen_a, memory_order_acquire) == seen_gen) {
            pthread_mutex_lock(&g_pool.mtx);
            atomic_fetch_add(&g_pool.sleepers, 1);
            while (atomic_load(&g_pool.gen_a) == seen_gen) {
                pthread_cond_wait(&g_pool.cv_work, &g_pool.mtx);
            }
            atomic_fetch_sub(&g_pool.sleepers, 1);
            pthread_mutex_unlock(&g_pool.mtx);
        }

        seen_gen = atomic_load_explicit(&g_pool.gen_a, memory_order_acquire);
        Qw4ParFn pfn = g_pool.par_fn;
        void *pctx = g_pool.par_ctx;
        int nt = g_pool.n_threads;
        if (pfn) {
            pfn(pctx, tid, nt);
        } else {
            Qw4MatvecJob job = g_pool.job;
            run_matvec_steal(&job);
        }

        int prev = atomic_fetch_add_explicit(&g_pool.done_a, 1, memory_order_acq_rel);
        if (prev + 1 == nt - 1) {
            if (atomic_load(&g_pool.done_waiting)) {
                pthread_mutex_lock(&g_pool.mtx);
                pthread_cond_signal(&g_pool.cv_done);
                pthread_mutex_unlock(&g_pool.mtx);
            }
        }
    }
    return NULL;
}

static void init_pool(void) {
    pthread_once(&g_q1_lut_once, init_cpu_q1_lut);
    long nc = sysconf(_SC_NPROCESSORS_ONLN);
#if defined(__linux__)
    cpu_set_t cs;
    CPU_ZERO(&cs);
    if (sched_getaffinity(0, sizeof(cs), &cs) == 0) {
        int c = CPU_COUNT(&cs);
        if (c > 0 && c < nc) nc = c;
    }
#endif
    int nt = (nc > 1) ? (int)nc : 1;
    const char *envt = getenv("QW4_THREADS");
    if (envt && atoi(envt) > 0) nt = atoi(envt);
    if (nt > QW4_MAX_THREADS) nt = QW4_MAX_THREADS;
    int created = 1;
    pthread_attr_t attr;
    int has_attr = (pthread_attr_init(&attr) == 0);
    if (has_attr) pthread_attr_setstacksize(&attr, 2 * 1024 * 1024);
    pthread_mutex_lock(&g_pool.mtx);
    for (int t = 1; t < nt; t++) {
        if (pthread_create(&g_pool.threads[t], has_attr ? &attr : NULL, pool_worker, (void *)(intptr_t)t) != 0) {
            break;
        }
        pthread_detach(g_pool.threads[t]);
        created++;
    }
    g_pool.n_threads = created;
    pthread_mutex_unlock(&g_pool.mtx);
    if (has_attr) pthread_attr_destroy(&attr);
}

void qw4_quantize_x_g64(const float *x, size_t cols, Qw4QuantX *qx) {
    uint64_t pt0 = qw4_prof_enabled() ? prof_now_ns() : 0;
    qx->cols = cols;
    qx->valid = 0;
#if defined(__ARM_FEATURE_DOTPROD)
    if ((cols % 64ULL == 0ULL) && cols <= 16384ULL) {
        quantize_x_g64_i8(x, cols / 64ULL, qx->xq, qx->xsc, qx->xsum);
        qx->valid = 1;
    }
#else
    (void)x;
#endif
    if (pt0) qw4_prof_add_cat(7, prof_now_ns() - pt0, cols * sizeof(float));
}

void qw4_quantize_x_g64_buf(const float *x, size_t cols, int8_t *xq, float *xsc, float *xsum) {
#if defined(__ARM_FEATURE_DOTPROD)
    if ((cols % 64ULL == 0ULL) && xq && xsc && xsum) {
        quantize_x_g64_i8(x, cols / 64ULL, xq, xsc, xsum);
    }
#else
    (void)x; (void)cols; (void)xq; (void)xsc; (void)xsum;
#endif
}

static void dispatch_matvec_internal(const void *W, uint32_t dtype, size_t rows, size_t cols,
                                     const float *x, const Qw4QuantX *pre_qx, float *out, int add_mode) {
    uint64_t pt0 = qw4_prof_enabled() ? prof_now_ns() : 0;
    size_t rb = qw4_row_bytes(dtype, cols);
    const uint8_t *p = (const uint8_t *)W;
    pthread_once(&g_pool_once, init_pool);

    int use_sdot = 0;
    int8_t stack_xq[16384];
    float  stack_xsc[256];
    float  stack_xsum[256];
    int8_t *heap_xq = NULL;
    float  *heap_xsc = NULL;
    float  *heap_xsum = NULL;
    const int8_t *xq_ptr = NULL;
    const float  *xsc_ptr = NULL;
    const float  *xsum_ptr = NULL;

#if defined(__ARM_FEATURE_DOTPROD)
    if (qw4_dtype_can_sdot(dtype, cols) && rows >= 32ULL) {
        if (pre_qx && pre_qx->valid && pre_qx->cols == cols) {
            xq_ptr = pre_qx->xq;
            xsc_ptr = pre_qx->xsc;
            xsum_ptr = pre_qx->xsum;
            use_sdot = 1;
        } else {
            size_t nb = cols / 64ULL;
            int8_t *xq_w = (cols <= 16384ULL) ? stack_xq : (heap_xq = (int8_t *)malloc(cols));
            float  *xsc_w = (nb <= 256ULL) ? stack_xsc : (heap_xsc = (float *)malloc(nb * sizeof(float)));
            float  *xsum_w = (nb <= 256ULL) ? stack_xsum : (heap_xsum = (float *)malloc(nb * sizeof(float)));
            if (xq_w && xsc_w && xsum_w) {
                quantize_x_g64_i8(x, nb, xq_w, xsc_w, xsum_w);
                xq_ptr = xq_w;
                xsc_ptr = xsc_w;
                xsum_ptr = xsum_w;
                use_sdot = 1;
            }
        }
    }
#else
    (void)stack_xq; (void)stack_xsc; (void)stack_xsum; (void)pre_qx;
#endif

    if (rows < 64ULL || rows * cols < 131072ULL || g_pool.n_threads <= 1) {
        Qw4MatvecJob single = {
            p, dtype, rows, cols, rb, rows, x, out, add_mode,
            use_sdot, xq_ptr, xsc_ptr, xsum_ptr, 1, {0}, {0}, {0}, {0}, {0}
        };
        run_matvec_range(&single, 0, rows);
        free(heap_xq); free(heap_xsc); free(heap_xsum);
        if (pt0) {
            int cat = g_prof_cat;
            g_prof_cat_ns[cat] += prof_now_ns() - pt0;
            g_prof_cat_bytes[cat] += rows * rb;
            g_prof_cat_calls[cat]++;
        }
        return;
    }

    pthread_mutex_lock(&g_dispatch_mtx);
    int nt = g_pool.n_threads;
    size_t chunk = rows / ((size_t)nt * 8ULL);
    chunk = (chunk + 3ULL) & ~3ULL; /* 4-row multiple for fast4 kernels */
    if (chunk < 8ULL) chunk = 8ULL;
    if (chunk > 64ULL) chunk = 64ULL;
    g_pool.par_fn = NULL;
    g_pool.par_ctx = NULL;
    g_pool.job.batch_m = 1;
    g_pool.job.W = p;
    g_pool.job.dtype = dtype;
    g_pool.job.rows = rows;
    g_pool.job.cols = cols;
    g_pool.job.rb = rb;
    g_pool.job.chunk_rows = chunk;
    g_pool.job.x = x;
    g_pool.job.out = out;
    g_pool.job.add_mode = add_mode;
    g_pool.job.use_sdot = use_sdot;
    g_pool.job.xq = xq_ptr;
    g_pool.job.xsc = xsc_ptr;
    g_pool.job.xsum = xsum_ptr;
    atomic_store_explicit(&g_pool.next_row_a, 0, memory_order_relaxed);
    atomic_store_explicit(&g_pool.done_a, 0, memory_order_release);
    atomic_store(&g_pool.done_waiting, 0);
    atomic_fetch_add(&g_pool.gen_a, 1);
    if (atomic_load(&g_pool.sleepers) > 0) {
        pthread_mutex_lock(&g_pool.mtx);
        pthread_cond_broadcast(&g_pool.cv_work);
        pthread_mutex_unlock(&g_pool.mtx);
    }

    Qw4MatvecJob local_job = g_pool.job;
    run_matvec_steal(&local_job);
    wait_for_workers_done(nt);
    pthread_mutex_unlock(&g_dispatch_mtx);

    free(heap_xq);
    free(heap_xsc);
    free(heap_xsum);
    if (pt0) {
        int cat = g_prof_cat;
        g_prof_cat_ns[cat] += prof_now_ns() - pt0;
        g_prof_cat_bytes[cat] += rows * rb;
        g_prof_cat_calls[cat]++;
    }
}

void qw4_matvec(const void *W, uint32_t dtype, size_t rows, size_t cols, const float *x, float *out) {
    dispatch_matvec_internal(W, dtype, rows, cols, x, NULL, out, 0);
}

void qw4_matvec_add(const void *W, uint32_t dtype, size_t rows, size_t cols, const float *x, float *out) {
    dispatch_matvec_internal(W, dtype, rows, cols, x, NULL, out, 1);
}

void qw4_matvec_preq(const void *W, uint32_t dtype, size_t rows, size_t cols,
                     const float *x, const Qw4QuantX *qx, float *out, int add_mode) {
    dispatch_matvec_internal(W, dtype, rows, cols, x, qx, out, add_mode);
}

void qw4_matvec_range_st(const void *W, uint32_t dtype, size_t rows, size_t cols,
                         const float *x, const Qw4QuantX *pre_qx, float *out, int add_mode) {
    size_t rb = qw4_row_bytes(dtype, cols);
    int use_sdot = 0;
    const int8_t *xq_ptr = NULL;
    const float *xsc_ptr = NULL, *xsum_ptr = NULL;
    int8_t stack_xq[16384];
    float stack_xsc[256], stack_xsum[256];
#if defined(__ARM_FEATURE_DOTPROD)
    if (qw4_dtype_can_sdot(dtype, cols)) {
        if (pre_qx && pre_qx->valid && pre_qx->cols == cols) {
            xq_ptr = pre_qx->xq; xsc_ptr = pre_qx->xsc; xsum_ptr = pre_qx->xsum; use_sdot = 1;
        } else if (cols <= 16384ULL) {
            quantize_x_g64_i8(x, cols / 64ULL, stack_xq, stack_xsc, stack_xsum);
            xq_ptr = stack_xq; xsc_ptr = stack_xsc; xsum_ptr = stack_xsum; use_sdot = 1;
        }
    }
#else
    (void)pre_qx; (void)stack_xq; (void)stack_xsc; (void)stack_xsum;
#endif
    Qw4MatvecJob job = {
        (const uint8_t *)W, dtype, rows, cols, rb, rows, x, out, add_mode,
        use_sdot, xq_ptr, xsc_ptr, xsum_ptr, 1, {0}, {0}, {0}, {0}, {0}
    };
    run_matvec_range(&job, 0, rows);
}

void qw4_matvec_batch_range_ptrs_st(const void *W, uint32_t dtype, size_t rows, size_t cols,
                                    const float * const *xs, const Qw4QuantX * const *qx_ptrs, int M,
                                    float * const *outs, int add_mode) {
    if (M <= 1) {
        qw4_matvec_range_st(W, dtype, rows, cols, xs[0], qx_ptrs ? qx_ptrs[0] : NULL, outs[0], add_mode);
        return;
    }
    if (M > 4) M = 4;
    Qw4MatvecJob job;
    memset(&job, 0, sizeof(job));
    job.W = (const uint8_t *)W;
    job.dtype = dtype;
    job.rows = rows;
    job.cols = cols;
    job.rb = qw4_row_bytes(dtype, cols);
    job.chunk_rows = rows;
    job.add_mode = add_mode;
    job.batch_m = M;
    for (int t = 0; t < M; t++) {
        job.xs[t] = xs[t];
        job.outs[t] = outs[t];
    }
#if defined(__ARM_FEATURE_DOTPROD)
    Qw4QuantX local_qxs[4];
    if (qw4_dtype_can_sdot(dtype, cols) && cols <= 16384ULL) {
        for (int t = 0; t < M; t++) {
            const Qw4QuantX *qp = NULL;
            if (qx_ptrs && qx_ptrs[t] && qx_ptrs[t]->valid && qx_ptrs[t]->cols == cols) {
                qp = qx_ptrs[t];
            } else {
                qw4_quantize_x_g64(xs[t], cols, &local_qxs[t]);
                qp = &local_qxs[t];
            }
            job.xqs[t] = qp->xq;
            job.xscs[t] = qp->xsc;
            job.xsums[t] = qp->xsum;
        }
        job.use_sdot = 1;
    }
#else
    (void)qx_ptrs;
#endif
    run_matvec_range(&job, 0, rows);
}

void qw4_matvec_batch_range_st(const void *W, uint32_t dtype, size_t rows, size_t cols,
                               const float * const *xs, const Qw4QuantX *qxs, int M,
                               float * const *outs, int add_mode) {
    const Qw4QuantX *ptrs[4] = {NULL, NULL, NULL, NULL};
    int lim = (M > 4) ? 4 : M;
    if (qxs) {
        for (int t = 0; t < lim; t++) ptrs[t] = &qxs[t];
    }
    qw4_matvec_batch_range_ptrs_st(W, dtype, rows, cols, xs, qxs ? ptrs : NULL, M, outs, add_mode);
}

void qw4_matvec_batch(const void *W, uint32_t dtype, size_t rows, size_t cols,
                      const float * const *xs, const Qw4QuantX *qxs, int M,
                      float * const *outs, int add_mode) {
    if (M <= 1) {
        dispatch_matvec_internal(W, dtype, rows, cols, xs[0], qxs ? &qxs[0] : NULL, outs[0], add_mode);
        return;
    }
    if (M > 4) M = 4;
    uint64_t pt0 = qw4_prof_enabled() ? prof_now_ns() : 0;
    size_t rb = qw4_row_bytes(dtype, cols);
    pthread_once(&g_pool_once, init_pool);

    Qw4MatvecJob job;
    memset(&job, 0, sizeof(job));
    job.W = (const uint8_t *)W;
    job.dtype = dtype;
    job.rows = rows;
    job.cols = cols;
    job.rb = rb;
    job.add_mode = add_mode;
    job.batch_m = M;
    for (int t = 0; t < M; t++) {
        job.xs[t] = xs[t];
        job.outs[t] = outs[t];
    }

    int8_t *heap_xqs[4] = {NULL, NULL, NULL, NULL};
    float *heap_xscs[4] = {NULL, NULL, NULL, NULL};
    float *heap_xsums[4] = {NULL, NULL, NULL, NULL};
#if defined(__ARM_FEATURE_DOTPROD)
    Qw4QuantX local_qxs[4];
    if (qw4_dtype_can_sdot(dtype, cols) && rows >= 32ULL) {
        size_t nb = cols / 64ULL;
        int ok = 1;
        for (int t = 0; t < M; t++) {
            if (qxs && qxs[t].valid && qxs[t].cols == cols) {
                job.xqs[t] = qxs[t].xq;
                job.xscs[t] = qxs[t].xsc;
                job.xsums[t] = qxs[t].xsum;
            } else if (cols <= 16384ULL) {
                qw4_quantize_x_g64(xs[t], cols, &local_qxs[t]);
                job.xqs[t] = local_qxs[t].xq;
                job.xscs[t] = local_qxs[t].xsc;
                job.xsums[t] = local_qxs[t].xsum;
            } else {
                heap_xqs[t] = (int8_t *)malloc(cols);
                heap_xscs[t] = (float *)malloc(nb * sizeof(float));
                heap_xsums[t] = (float *)malloc(nb * sizeof(float));
                if (!heap_xqs[t] || !heap_xscs[t] || !heap_xsums[t]) { ok = 0; break; }
                quantize_x_g64_i8(xs[t], nb, heap_xqs[t], heap_xscs[t], heap_xsums[t]);
                job.xqs[t] = heap_xqs[t];
                job.xscs[t] = heap_xscs[t];
                job.xsums[t] = heap_xsums[t];
            }
        }
        if (ok) job.use_sdot = 1;
    }
#else
    (void)qxs;
#endif

    if (rows < 64ULL || rows * cols < 131072ULL || g_pool.n_threads <= 1) {
        job.chunk_rows = rows;
        run_matvec_range(&job, 0, rows);
    } else {
        pthread_mutex_lock(&g_dispatch_mtx);
        int nt = g_pool.n_threads;
        size_t chunk = rows / ((size_t)nt * 8ULL);
        chunk = (chunk + 3ULL) & ~3ULL;
        if (chunk < 8ULL) chunk = 8ULL;
        if (chunk > 64ULL) chunk = 64ULL;
        job.chunk_rows = chunk;
        g_pool.par_fn = NULL;
        g_pool.par_ctx = NULL;
        g_pool.job = job;
        atomic_store_explicit(&g_pool.next_row_a, 0, memory_order_relaxed);
        atomic_store_explicit(&g_pool.done_a, 0, memory_order_release);
        atomic_store(&g_pool.done_waiting, 0);
        atomic_fetch_add(&g_pool.gen_a, 1);
        if (atomic_load(&g_pool.sleepers) > 0) {
            pthread_mutex_lock(&g_pool.mtx);
            pthread_cond_broadcast(&g_pool.cv_work);
            pthread_mutex_unlock(&g_pool.mtx);
        }
        run_matvec_steal(&job);
        wait_for_workers_done(nt);
        pthread_mutex_unlock(&g_dispatch_mtx);
    }
    for (int t = 0; t < 4; t++) { free(heap_xqs[t]); free(heap_xscs[t]); free(heap_xsums[t]); }
    if (pt0) {
        int cat = g_prof_cat;
        g_prof_cat_ns[cat] += prof_now_ns() - pt0;
        g_prof_cat_bytes[cat] += rows * rb;
        g_prof_cat_calls[cat]++;
    }
}

int qw4_num_threads(void) {
    pthread_once(&g_pool_once, init_pool);
    return g_pool.n_threads;
}

void qw4_parallel_for(Qw4ParFn fn, void *ctx) {
    pthread_once(&g_pool_once, init_pool);
    int nt = g_pool.n_threads;
    if (nt <= 1) {
        fn(ctx, 0, 1);
        return;
    }
    pthread_mutex_lock(&g_dispatch_mtx);
    g_pool.par_fn = fn;
    g_pool.par_ctx = ctx;
    atomic_store_explicit(&g_pool.done_a, 0, memory_order_release);
    atomic_store(&g_pool.done_waiting, 0);
    atomic_fetch_add(&g_pool.gen_a, 1);
    if (atomic_load(&g_pool.sleepers) > 0) {
        pthread_mutex_lock(&g_pool.mtx);
        pthread_cond_broadcast(&g_pool.cv_work);
        pthread_mutex_unlock(&g_pool.mtx);
    }
    fn(ctx, 0, nt);
    wait_for_workers_done(nt);
    g_pool.par_fn = NULL;
    g_pool.par_ctx = NULL;
    pthread_mutex_unlock(&g_dispatch_mtx);
}

#define QW4_MULTI_MAX_TASKS 32

typedef struct {
    Qw4MatvecJob jobs[QW4_MULTI_MAX_TASKS];
    size_t       row_start[QW4_MULTI_MAX_TASKS];
    int          n_tasks;
    size_t       total_rows;
    size_t       chunk_rows;
    atomic_size_t next_row;
} Qw4MultiCtx;

static void multi_matvec_worker(void *vctx, int tid, int nt) {
    (void)tid; (void)nt;
    Qw4MultiCtx *c = (Qw4MultiCtx *)vctx;
    size_t chunk = c->chunk_rows;
    size_t tot = c->total_rows;
    for (;;) {
        size_t pos = atomic_fetch_add_explicit(&c->next_row, chunk, memory_order_relaxed);
        if (pos >= tot) break;
        size_t end = pos + chunk;
        if (end > tot) end = tot;
        for (int ti = 0; ti < c->n_tasks && pos < end; ti++) {
            size_t t0 = c->row_start[ti];
            size_t t1 = t0 + c->jobs[ti].rows;
            if (pos >= t1) continue;
            size_t r0 = pos - t0;
            size_t r1 = (end < t1 ? end : t1) - t0;
            run_matvec_range(&c->jobs[ti], r0, r1);
            pos = t0 + r1;
        }
    }
}

static void dispatch_multi_ctx(Qw4MultiCtx *mctx, size_t max_cols, uint64_t total_bytes) {
    uint64_t pt0 = qw4_prof_enabled() ? prof_now_ns() : 0;
    if (mctx->total_rows < 64ULL || mctx->total_rows * max_cols < 131072ULL || g_pool.n_threads <= 1) {
        for (int i = 0; i < mctx->n_tasks; i++) {
            run_matvec_range(&mctx->jobs[i], 0, mctx->jobs[i].rows);
        }
    } else {
        int nt = g_pool.n_threads;
        size_t chunk = mctx->total_rows / ((size_t)nt * 8ULL);
        chunk = (chunk + 3ULL) & ~3ULL;
        if (chunk < 16ULL) chunk = 16ULL;
        if (chunk > 64ULL) chunk = 64ULL;
        mctx->chunk_rows = chunk;
        atomic_store_explicit(&mctx->next_row, 0, memory_order_relaxed);
        qw4_parallel_for(multi_matvec_worker, mctx);
    }
    if (pt0) {
        int cat = g_prof_cat;
        g_prof_cat_ns[cat] += prof_now_ns() - pt0;
        g_prof_cat_bytes[cat] += total_bytes;
        g_prof_cat_calls[cat]++;
    }
}

void qw4_matvec_multi(const Qw4MatvecTask *tasks, int n_tasks, size_t cols,
                      const float *x, const Qw4QuantX *pre_qx) {
    if (n_tasks <= 0) return;
    if (n_tasks == 1) {
        dispatch_matvec_internal(tasks[0].W, tasks[0].dtype, tasks[0].rows, cols,
                                 x, pre_qx, tasks[0].out, tasks[0].add_mode);
        return;
    }
    if (n_tasks > QW4_MULTI_MAX_TASKS) {
        for (int i = 0; i < n_tasks; i++) {
            dispatch_matvec_internal(tasks[i].W, tasks[i].dtype, tasks[i].rows, cols,
                                     x, pre_qx, tasks[i].out, tasks[i].add_mode);
        }
        return;
    }

    pthread_once(&g_pool_once, init_pool);

    Qw4MultiCtx mctx;
    memset(&mctx, 0, sizeof(mctx));
    mctx.n_tasks = n_tasks;

    size_t total_rows = 0;
    uint64_t total_bytes = 0;
    int need_sdot = 0;
    for (int i = 0; i < n_tasks; i++) {
        size_t rb = qw4_row_bytes(tasks[i].dtype, cols);
        mctx.row_start[i] = total_rows;
        mctx.jobs[i].W = (const uint8_t *)tasks[i].W;
        mctx.jobs[i].dtype = tasks[i].dtype;
        mctx.jobs[i].rows = tasks[i].rows;
        mctx.jobs[i].cols = cols;
        mctx.jobs[i].rb = rb;
        mctx.jobs[i].chunk_rows = tasks[i].rows;
        mctx.jobs[i].x = x;
        mctx.jobs[i].out = tasks[i].out;
        mctx.jobs[i].add_mode = tasks[i].add_mode;
        mctx.jobs[i].batch_m = 1;
        total_rows += tasks[i].rows;
        total_bytes += (uint64_t)tasks[i].rows * (uint64_t)rb;
        if (qw4_dtype_can_sdot(tasks[i].dtype, cols)) need_sdot = 1;
    }
    mctx.total_rows = total_rows;

    int use_sdot = 0;
    int8_t stack_xq[16384];
    float  stack_xsc[256], stack_xsum[256];
    int8_t *heap_xq = NULL;
    float  *heap_xsc = NULL, *heap_xsum = NULL;
    const int8_t *xq_ptr = NULL;
    const float  *xsc_ptr = NULL, *xsum_ptr = NULL;
#if defined(__ARM_FEATURE_DOTPROD)
    if (need_sdot && (cols % 64ULL == 0ULL) && total_rows >= 32ULL) {
        if (pre_qx && pre_qx->valid && pre_qx->cols == cols) {
            xq_ptr = pre_qx->xq; xsc_ptr = pre_qx->xsc; xsum_ptr = pre_qx->xsum; use_sdot = 1;
        } else {
            size_t nb = cols / 64ULL;
            int8_t *xq_w = (cols <= 16384ULL) ? stack_xq : (heap_xq = (int8_t *)malloc(cols));
            float  *xsc_w = (nb <= 256ULL) ? stack_xsc : (heap_xsc = (float *)malloc(nb * sizeof(float)));
            float  *xsum_w = (nb <= 256ULL) ? stack_xsum : (heap_xsum = (float *)malloc(nb * sizeof(float)));
            if (xq_w && xsc_w && xsum_w) {
                quantize_x_g64_i8(x, nb, xq_w, xsc_w, xsum_w);
                xq_ptr = xq_w; xsc_ptr = xsc_w; xsum_ptr = xsum_w; use_sdot = 1;
            }
        }
    }
#else
    (void)need_sdot; (void)stack_xq; (void)stack_xsc; (void)stack_xsum; (void)pre_qx;
#endif

    for (int i = 0; i < n_tasks; i++) {
        mctx.jobs[i].use_sdot = use_sdot;
        mctx.jobs[i].xq = xq_ptr;
        mctx.jobs[i].xsc = xsc_ptr;
        mctx.jobs[i].xsum = xsum_ptr;
    }

    dispatch_multi_ctx(&mctx, cols, total_bytes);
    free(heap_xq); free(heap_xsc); free(heap_xsum);
}

void qw4_matvec_multi_x(const Qw4MatvecTaskX *tasks, int n_tasks) {
    if (n_tasks <= 0) return;
    if (n_tasks > QW4_MULTI_MAX_TASKS) {
        for (int i = 0; i < n_tasks; i++) {
            dispatch_matvec_internal(tasks[i].W, tasks[i].dtype, tasks[i].rows, tasks[i].cols,
                                     tasks[i].x, NULL, tasks[i].out, tasks[i].add_mode);
        }
        return;
    }

    pthread_once(&g_pool_once, init_pool);

    Qw4MultiCtx mctx;
    memset(&mctx, 0, sizeof(mctx));
    mctx.n_tasks = n_tasks;

    size_t total_rows = 0;
    size_t max_cols = 0;
    uint64_t total_bytes = 0;
    for (int i = 0; i < n_tasks; i++) {
        size_t rb = qw4_row_bytes(tasks[i].dtype, tasks[i].cols);
        int sdot = (qw4_dtype_can_sdot(tasks[i].dtype, tasks[i].cols) &&
                    tasks[i].xq && tasks[i].xsc && tasks[i].xsum);
        mctx.row_start[i] = total_rows;
        mctx.jobs[i].W = (const uint8_t *)tasks[i].W;
        mctx.jobs[i].dtype = tasks[i].dtype;
        mctx.jobs[i].rows = tasks[i].rows;
        mctx.jobs[i].cols = tasks[i].cols;
        mctx.jobs[i].rb = rb;
        mctx.jobs[i].chunk_rows = tasks[i].rows;
        mctx.jobs[i].x = tasks[i].x;
        mctx.jobs[i].out = tasks[i].out;
        mctx.jobs[i].add_mode = tasks[i].add_mode;
        mctx.jobs[i].use_sdot = sdot;
        mctx.jobs[i].xq = tasks[i].xq;
        mctx.jobs[i].xsc = tasks[i].xsc;
        mctx.jobs[i].xsum = tasks[i].xsum;
        mctx.jobs[i].batch_m = 1;
        total_rows += tasks[i].rows;
        total_bytes += (uint64_t)tasks[i].rows * (uint64_t)rb;
        if (tasks[i].cols > max_cols) max_cols = tasks[i].cols;
    }
    mctx.total_rows = total_rows;
    dispatch_multi_ctx(&mctx, max_cols, total_bytes);
}

#if defined(__ARM_NEON) || defined(__aarch64__)
static inline float32x4_t qw4_vexpq_f32(float32x4_t x) {
    /* Range-reduced exp(x) accurate to ~2e-7 on [-87, +87] */
    x = vmaxq_f32(vminq_f32(x, vdupq_n_f32(87.0f)), vdupq_n_f32(-87.0f));
    const float32x4_t log2e = vdupq_n_f32(1.44269504088896341f);
    const float32x4_t ln2_hi = vdupq_n_f32(0.693145751953125f);
    const float32x4_t ln2_lo = vdupq_n_f32(1.42860676533018705e-6f);
    float32x4_t fx = vrndaq_f32(vmulq_f32(x, log2e));
    float32x4_t r = vfmsq_f32(vfmsq_f32(x, fx, ln2_hi), fx, ln2_lo);
    float32x4_t p = vdupq_n_f32(1.9875691500e-4f);
    p = vfmaq_f32(vdupq_n_f32(1.3981999507e-3f), p, r);
    p = vfmaq_f32(vdupq_n_f32(8.3334519073e-3f), p, r);
    p = vfmaq_f32(vdupq_n_f32(4.1665795894e-2f), p, r);
    p = vfmaq_f32(vdupq_n_f32(1.6666665459e-1f), p, r);
    p = vfmaq_f32(vdupq_n_f32(5.0000001201e-1f), p, r);
    float32x4_t r2 = vmulq_f32(r, r);
    float32x4_t y = vfmaq_f32(vaddq_f32(vdupq_n_f32(1.0f), r), p, r2);
    int32x4_t k = vcvtq_s32_f32(fx);
    int32x4_t pow2k = vshlq_n_s32(vaddq_s32(k, vdupq_n_s32(127)), 23);
    return vmulq_f32(y, vreinterpretq_f32_s32(pow2k));
}
#endif

void qw4_rmsnorm_1pw(const float *x, const void *w, uint32_t w_dtype, size_t total_len, size_t group_size, float eps, float *out) {
    uint64_t pt0 = qw4_prof_enabled() ? prof_now_ns() : 0;
    if (group_size == 0) group_size = total_len;
    size_t groups = total_len / group_size;
    for (size_t g = 0; g < groups; g++) {
        size_t off = g * group_size;
        const float *xg = x + off;
        float *og = out + off;
        double ss = 0.0;
        size_t i = 0;
#if defined(__ARM_NEON) || defined(__aarch64__)
        float32x4_t s0 = vdupq_n_f32(0.0f), s1 = s0, s2 = s0, s3 = s0;
        for (; i + 16 <= group_size; i += 16) {
            float32x4_t x0 = vld1q_f32(xg + i);
            float32x4_t x1 = vld1q_f32(xg + i + 4);
            float32x4_t x2 = vld1q_f32(xg + i + 8);
            float32x4_t x3 = vld1q_f32(xg + i + 12);
            s0 = vfmaq_f32(s0, x0, x0);
            s1 = vfmaq_f32(s1, x1, x1);
            s2 = vfmaq_f32(s2, x2, x2);
            s3 = vfmaq_f32(s3, x3, x3);
        }
        for (; i + 4 <= group_size; i += 4) {
            float32x4_t xv = vld1q_f32(xg + i);
            s0 = vfmaq_f32(s0, xv, xv);
        }
        ss = (double)vaddvq_f32(vaddq_f32(vaddq_f32(s0, s1), vaddq_f32(s2, s3)));
#endif
        for (; i < group_size; i++) {
            float v = xg[i];
            ss += (double)v * (double)v;
        }
        float inv = 1.0f / sqrtf((float)(ss / (double)group_size) + eps);
        if (w_dtype == QW4_TYPE_F32) {
            const float *wf = (const float *)w + off;
            size_t j = 0;
#if defined(__ARM_NEON) || defined(__aarch64__)
            float32x4_t vinv = vdupq_n_f32(inv);
            float32x4_t vone = vdupq_n_f32(1.0f);
            for (; j + 4 <= group_size; j += 4) {
                float32x4_t xv = vld1q_f32(xg + j);
                float32x4_t wv = vaddq_f32(vone, vld1q_f32(wf + j));
                vst1q_f32(og + j, vmulq_f32(vmulq_f32(xv, vinv), wv));
            }
#endif
            for (; j < group_size; j++) og[j] = xg[j] * inv * (1.0f + wf[j]);
        } else {
            const uint16_t *wh = (const uint16_t *)w + off;
            size_t j = 0;
#if defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC)
            float32x4_t vinv = vdupq_n_f32(inv);
            float32x4_t vone = vdupq_n_f32(1.0f);
            for (; j + 8 <= group_size; j += 8) {
                float16x8_t hw = vreinterpretq_f16_u16(vld1q_u16(wh + j));
                float32x4_t w0 = vaddq_f32(vone, vcvt_f32_f16(vget_low_f16(hw)));
                float32x4_t w1 = vaddq_f32(vone, vcvt_high_f32_f16(hw));
                vst1q_f32(og + j,     vmulq_f32(vmulq_f32(vld1q_f32(xg + j),     vinv), w0));
                vst1q_f32(og + j + 4, vmulq_f32(vmulq_f32(vld1q_f32(xg + j + 4), vinv), w1));
            }
#endif
            for (; j < group_size; j++) og[j] = xg[j] * inv * (1.0f + qw4_h2f_fast(wh + j));
        }
    }
    if (pt0) qw4_prof_add_cat(7, prof_now_ns() - pt0, total_len * sizeof(float));
}

void qw4_rmsnorm_gated(const float *x, const void *w, uint32_t w_dtype, const float *gate, size_t len, float eps, float *out) {
    double ss = 0.0;
    size_t i = 0;
#if defined(__ARM_NEON) || defined(__aarch64__)
    float32x4_t s0 = vdupq_n_f32(0.0f), s1 = s0;
    for (; i + 8 <= len; i += 8) {
        float32x4_t x0 = vld1q_f32(x + i), x1 = vld1q_f32(x + i + 4);
        s0 = vfmaq_f32(s0, x0, x0);
        s1 = vfmaq_f32(s1, x1, x1);
    }
    ss = (double)vaddvq_f32(vaddq_f32(s0, s1));
#endif
    for (; i < len; i++) ss += (double)x[i] * (double)x[i];
    float inv = 1.0f / sqrtf((float)(ss / (double)len) + eps);
    if (w_dtype == QW4_TYPE_F32) {
        const float *wf = (const float *)w;
        size_t j = 0;
#if defined(__ARM_NEON) || defined(__aarch64__)
        const float32x4_t one = vdupq_n_f32(1.0f);
        const float32x4_t vinv = vdupq_n_f32(inv);
        for (; j + 4 <= len; j += 4) {
            float32x4_t gv = vld1q_f32(gate + j);
            float32x4_t sig = vdivq_f32(one, vaddq_f32(one, qw4_vexpq_f32(vnegq_f32(gv))));
            float32x4_t xv = vmulq_f32(vmulq_f32(vld1q_f32(x + j), vinv), vld1q_f32(wf + j));
            vst1q_f32(out + j, vmulq_f32(xv, sig));
        }
#endif
        for (; j < len; j++) out[j] = x[j] * inv * wf[j] * qw4_sigmoidf(gate[j]);
    } else {
        const uint16_t *wh = (const uint16_t *)w;
        size_t j = 0;
#if defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC)
        const float32x4_t one = vdupq_n_f32(1.0f);
        const float32x4_t vinv = vdupq_n_f32(inv);
        for (; j + 8 <= len; j += 8) {
            float16x8_t hw = vreinterpretq_f16_u16(vld1q_u16(wh + j));
            float32x4_t w0 = vcvt_f32_f16(vget_low_f16(hw));
            float32x4_t w1 = vcvt_high_f32_f16(hw);
            float32x4_t g0 = vld1q_f32(gate + j), g1 = vld1q_f32(gate + j + 4);
            float32x4_t sig0 = vdivq_f32(one, vaddq_f32(one, qw4_vexpq_f32(vnegq_f32(g0))));
            float32x4_t sig1 = vdivq_f32(one, vaddq_f32(one, qw4_vexpq_f32(vnegq_f32(g1))));
            vst1q_f32(out + j,     vmulq_f32(vmulq_f32(vmulq_f32(vld1q_f32(x + j),     vinv), w0), sig0));
            vst1q_f32(out + j + 4, vmulq_f32(vmulq_f32(vmulq_f32(vld1q_f32(x + j + 4), vinv), w1), sig1));
        }
#endif
        for (; j < len; j++) out[j] = x[j] * inv * qw4_h2f_fast(wh + j) * qw4_sigmoidf(gate[j]);
    }
}

void qw4_silu_vec(float *x, size_t n) {
    size_t i = 0;
#if defined(__ARM_NEON) || defined(__aarch64__)
    const float32x4_t one = vdupq_n_f32(1.0f);
    for (; i + 4 <= n; i += 4) {
        float32x4_t vx = vld1q_f32(x + i);
        float32x4_t emx = qw4_vexpq_f32(vnegq_f32(vx));
        vst1q_f32(x + i, vdivq_f32(vx, vaddq_f32(one, emx)));
    }
#endif
    for (; i < n; i++) x[i] = qw4_siluf(x[i]);
}

void qw4_sigmoid_vec(float *x, size_t n) {
    size_t i = 0;
#if defined(__ARM_NEON) || defined(__aarch64__)
    const float32x4_t one = vdupq_n_f32(1.0f);
    for (; i + 4 <= n; i += 4) {
        float32x4_t vx = vld1q_f32(x + i);
        float32x4_t emx = qw4_vexpq_f32(vnegq_f32(vx));
        vst1q_f32(x + i, vdivq_f32(one, vaddq_f32(one, emx)));
    }
#endif
    for (; i < n; i++) x[i] = qw4_sigmoidf(x[i]);
}

void qw4_silu_mul_vec(const float *g, const float *u, float *out, size_t n) {
    size_t i = 0;
#if defined(__ARM_NEON) || defined(__aarch64__)
    const float32x4_t one = vdupq_n_f32(1.0f);
    for (; i + 4 <= n; i += 4) {
        float32x4_t vg = vld1q_f32(g + i);
        float32x4_t vu = vld1q_f32(u + i);
        float32x4_t emg = qw4_vexpq_f32(vnegq_f32(vg));
        vst1q_f32(out + i, vmulq_f32(vdivq_f32(vg, vaddq_f32(one, emg)), vu));
    }
#endif
    for (; i < n; i++) out[i] = qw4_siluf(g[i]) * u[i];
}

void qw4_softmax(float *x, size_t n) {
    float mx = x[0];
    for (size_t i = 1; i < n; i++) {
        if (x[i] > mx) mx = x[i];
    }
    double sum = 0.0;
    for (size_t i = 0; i < n; i++) {
        x[i] = expf(x[i] - mx);
        sum += (double)x[i];
    }
    float inv = 1.0f / (float)sum;
    for (size_t i = 0; i < n; i++) x[i] *= inv;
}

void qw4_l2norm_vec(float *x, size_t n, float eps) {
    double ss = 0.0;
    for (size_t i = 0; i < n; i++) ss += (double)x[i] * (double)x[i];
    float inv = 1.0f / sqrtf((float)ss + eps);
    for (size_t i = 0; i < n; i++) x[i] *= inv;
}

void qw4_quant_fp16(const float *src, size_t cols, void *dst) {
    uint16_t *out = (uint16_t *)dst;
    for (size_t i = 0; i < cols; i++) out[i] = qw4_fp32_to_fp16(src[i]);
}

static void pack_q3_sub64(const float *src, size_t n, float m_exact, float inv_exact,
                          uint8_t lo2[16], uint8_t hi1[8]) {
    uint8_t q[64] = {0};
    for (size_t i = 0; i < n; i++) {
        int qi = (int)lrintf((src[i] - m_exact) * inv_exact);
        if (qi < 0) qi = 0;
        if (qi > 7) qi = 7;
        q[i] = (uint8_t)qi;
    }
    memset(lo2, 0, 16);
    memset(hi1, 0, 8);
    for (size_t k = 0; k < 16; k++) {
        uint8_t q0 = q[2 * k], q1 = q[2 * k + 1];
        uint8_t q2 = q[32 + 2 * k], q3 = q[32 + 2 * k + 1];
        lo2[k] = (uint8_t)((q0 & 3U) | ((q1 & 3U) << 2) | ((q2 & 3U) << 4) | ((q3 & 3U) << 6));
        hi1[0 + (k >> 3)] |= (uint8_t)(((q0 >> 2) & 1U) << (k & 7));
        hi1[2 + (k >> 3)] |= (uint8_t)(((q1 >> 2) & 1U) << (k & 7));
        hi1[4 + (k >> 3)] |= (uint8_t)(((q2 >> 2) & 1U) << (k & 7));
        hi1[6 + (k >> 3)] |= (uint8_t)(((q3 >> 2) & 1U) << (k & 7));
    }
}

static void quant_asym(const float *src, size_t cols, size_t gsize, int bits, void *dst) {
    size_t nb = (cols + gsize - 1ULL) / gsize;
    int qmax_i = (int)((1U << bits) - 1U);
    float qmax = (float)qmax_i;
    uint8_t *out = (uint8_t *)dst;
    size_t blk_bytes = (gsize == 64 && bits == 4)  ? sizeof(Qw4BlockQ4_G64)
                     : (gsize == 128 && bits == 4) ? sizeof(Qw4BlockQ4_G128)
                     : (gsize == 64 && bits == 3)  ? sizeof(Qw4BlockQ3_G64)
                     : (gsize == 128 && bits == 3) ? sizeof(Qw4BlockQ3_G128)
                     : sizeof(Qw4BlockQ2_G128);

    for (size_t bi = 0; bi < nb; bi++) {
        size_t base = bi * gsize;
        size_t rem = cols - base;
        size_t n = rem < gsize ? rem : gsize;
        float vmin = src[base], vmax = src[base];
        for (size_t i = 1; i < n; i++) {
            float v = src[base + i];
            if (v < vmin) vmin = v;
            if (v > vmax) vmax = v;
        }
        float d = (vmax - vmin) / qmax;
        if (bits == 2 || bits == 3) {
            double sum = 0.0, sq_sum = 0.0;
            for (size_t i = 0; i < n; i++) {
                double v = src[base + i];
                sum += v;
                sq_sum += v * v;
            }
            float mu = (float)(sum / (double)n);
            float var = (float)(sq_sum / (double)n) - mu * mu;
            float stdv = (var > 0.0f) ? sqrtf(var) : 0.0f;
            if (stdv > 1e-12f) {
                static const float alphas2[5] = {1.5f, 1.75f, 2.0f, 2.25f, 2.5f};
                static const float alphas3[3] = {2.0f, 2.5f, 3.0f};
                const float *alphas = (bits == 2) ? alphas2 : alphas3;
                int na = (bits == 2) ? 5 : 3;
                double best_err = 1e30;
                float best_d = d, best_m = vmin;
                for (int ai = -1; ai < na; ai++) {
                    float m1 = (ai < 0) ? vmin : (mu - alphas[ai] * stdv);
                    float d1 = (ai < 0) ? d    : ((2.0f * alphas[ai] * stdv) / qmax);
                    for (int it = 0; it < 2; it++) {
                        float inv0 = (d1 > 1e-12f) ? (1.0f / d1) : 0.0f;
                        double sq = 0.0, sq2 = 0.0, sx = 0.0, sqx = 0.0;
                        for (size_t i = 0; i < n; i++) {
                            int q = (int)lrintf((src[base + i] - m1) * inv0);
                            if (q < 0) q = 0;
                            if (q > qmax_i) q = qmax_i;
                            sq += q; sq2 += (double)q * q;
                            sx += src[base + i]; sqx += (double)q * src[base + i];
                        }
                        double det = (double)n * sq2 - sq * sq;
                        if (det > 1e-9) {
                            double cand_d = ((double)n * sqx - sq * sx) / det;
                            if (cand_d >= 0.0) {
                                d1 = (float)cand_d;
                                m1 = (float)((sx - cand_d * sq) / (double)n);
                            }
                        }
                    }
                    float inv_eval = (d1 > 1e-12f) ? (1.0f / d1) : 0.0f;
                    double err = 0.0;
                    for (size_t i = 0; i < n; i++) {
                        int q = (int)lrintf((src[base + i] - m1) * inv_eval);
                        if (q < 0) q = 0;
                        if (q > qmax_i) q = qmax_i;
                        double diff = (double)src[base + i] - ((double)m1 + (double)d1 * q);
                        err += diff * diff;
                    }
                    if (err < best_err) {
                        best_err = err;
                        best_d = d1;
                        best_m = m1;
                    }
                }
                d = best_d;
                vmin = best_m;
            }
        }

        uint8_t *bp = out + bi * blk_bytes;
        uint16_t dm[2] = { qw4_fp32_to_fp16(d), qw4_fp32_to_fp16(vmin) };
        memcpy(bp, dm, 4);

        float d_exact = qw4_fp16_to_fp32(dm[0]);
        float m_exact = qw4_fp16_to_fp32(dm[1]);
        float inv_exact = (d_exact > 1e-12f) ? (1.0f / d_exact) : 0.0f;

        if (bits == 3) {
            if (gsize == 64) {
                Qw4BlockQ3_G64 *b3 = (Qw4BlockQ3_G64 *)bp;
                pack_q3_sub64(src + base, n, m_exact, inv_exact, b3->lo2, b3->hi1);
            } else {
                Qw4BlockQ3_G128 *b3 = (Qw4BlockQ3_G128 *)bp;
                size_t n0 = n < 64ULL ? n : 64ULL;
                pack_q3_sub64(src + base, n0, m_exact, inv_exact, b3->lo2_0, b3->hi1_0);
                if (n > 64ULL) {
                    pack_q3_sub64(src + base + 64ULL, n - 64ULL, m_exact, inv_exact, b3->lo2_1, b3->hi1_1);
                } else {
                    memset(b3->lo2_1, 0, sizeof(b3->lo2_1));
                    memset(b3->hi1_1, 0, sizeof(b3->hi1_1));
                }
            }
        } else if (bits == 4) {
            uint8_t *qs = bp + 4;
            memset(qs, 0, blk_bytes - 4);
            for (size_t i = 0; i < n; i++) {
                int q = (int)lrintf((src[base + i] - m_exact) * inv_exact);
                if (q < 0) q = 0;
                if (q > 15) q = 15;
                if (i & 1ULL) qs[i >> 1] |= (uint8_t)(q << 4);
                else qs[i >> 1] |= (uint8_t)(q & 0xFU);
            }
        } else {
            uint8_t *qs = bp + 4;
            memset(qs, 0, blk_bytes - 4);
            for (size_t i = 0; i < n; i++) {
                int q = (int)lrintf((src[base + i] - m_exact) * inv_exact);
                if (q < 0) q = 0;
                if (q > 3) q = 3;
                qs[i >> 2] |= (uint8_t)(q << ((i & 3ULL) * 2ULL));
            }
        }
    }
}

void qw4_quant_q4_g64(const float *src, size_t cols, void *dst) {
    quant_asym(src, cols, 64, 4, dst);
}

void qw4_quant_q4_g128(const float *src, size_t cols, void *dst) {
    quant_asym(src, cols, 128, 4, dst);
}

void qw4_quant_q2_g128(const float *src, size_t cols, void *dst) {
    quant_asym(src, cols, 128, 2, dst);
}

void qw4_quant_q3_g64(const float *src, size_t cols, void *dst) {
    quant_asym(src, cols, 64, 3, dst);
}

void qw4_quant_q3_g128(const float *src, size_t cols, void *dst) {
    quant_asym(src, cols, 128, 3, dst);
}

void qw4_quant_q1_g64(const float *src, size_t cols, void *dst) {
    Qw4BlockQ1_G64 *b = (Qw4BlockQ1_G64 *)dst;
    size_t nb = (cols + 63ULL) / 64ULL;
    for (size_t bi = 0; bi < nb; bi++) {
        size_t base = bi * 64ULL;
        size_t rem = cols - base;
        size_t n = rem < 64ULL ? rem : 64ULL;
        float abs_sum = 0.0f;
        for (size_t i = 0; i < n; i++) abs_sum += fabsf(src[base + i]);
        float alpha = abs_sum / (float)n;
        b[bi].d = qw4_fp32_to_fp16(alpha);
        memset(b[bi].bits, 0, sizeof(b[bi].bits));
        for (size_t i = 0; i < n; i++) {
            if (src[base + i] >= 0.0f) {
                b[bi].bits[i >> 3] |= (uint8_t)(1U << (i & 7ULL));
            }
        }
    }
}
