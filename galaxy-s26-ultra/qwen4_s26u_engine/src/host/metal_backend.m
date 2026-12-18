#import <Metal/Metal.h>
#import <Foundation/Foundation.h>
#include "metal_backend.h"
#include "qwen4_math.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

enum {
    MLR_ATTN_HC_NORM = 0, MLR_ATTN_HC_DOWN, MLR_ATTN_HC_UP, MLR_ATTN_HC_INJ,
    MLR_MLP_HC_NORM, MLR_MLP_HC_DOWN, MLR_MLP_HC_UP, MLR_MLP_HC_INJ,
    MLR_LIN_QKV, MLR_LIN_Z, MLR_LIN_A, MLR_LIN_B, MLR_LIN_CONV, MLR_LIN_ALOG, MLR_LIN_DT, MLR_LIN_NORM, MLR_LIN_OUT,
    MLR_ATTN_Q, MLR_ATTN_K, MLR_ATTN_V, MLR_ATTN_O, MLR_ATTN_QN, MLR_ATTN_KN, MLR_ATTN_IQK, MLR_ATTN_IQN, MLR_ATTN_IKN,
    MLR_MLP_GATE, MLR_MLP_SGATE, MLR_MLP_SUP, MLR_MLP_SDN, MLR_MLP_SHG
};

typedef struct {
    uint64_t w_off;
    uint32_t rows;
    uint32_t cols;
    uint32_t nb;
    uint32_t add_mode;
} MvParams;

typedef struct {
    uint64_t w_off;
    uint32_t rows;
    uint32_t cols;
    uint32_t nb;
    uint32_t x_stride;
    uint32_t out_stride;
    uint32_t add_mode;
    uint32_t _pad;
} MvM2Params;

typedef struct {
    uint64_t src_off;
    uint64_t dst_off;
    uint32_t count;
    uint32_t _pad;
} CopyParams;

typedef struct {
    uint64_t w_off;
    uint32_t total_len;
    uint32_t group_size;
    uint32_t w_dtype;
    float    eps;
} RmsParams;

typedef struct {
    uint64_t w_conv_off;
    uint64_t conv_state_off;
    uint32_t w_conv_dtype;
    uint32_t conv_dim;
    uint32_t K;
} DnConvParams;

typedef struct {
    uint64_t w_alog_off;
    uint64_t w_dt_off;
    uint64_t w_norm_off;
    uint64_t dn_state_off;
    uint32_t w_alog_dtype;
    uint32_t w_dt_dtype;
    uint32_t w_norm_dtype;
    uint32_t nvh;
    uint32_t rep;
    uint32_t dk;
    uint32_t dv;
    float    q_scale;
    float    rms_eps;
} DnStepParams;

typedef struct {
    uint64_t eoffs[8];
    float    weights[8];
    uint32_t n_items;
    uint32_t H;
    uint32_t mi;
    uint32_t gu_bytes;
    uint32_t nb_h;
    uint32_t nb_mi;
} MoeBatchParams;

typedef struct {
    uint64_t eoffs[16];
    uint32_t masks[16];
    float    w0[16];
    float    w1[16];
    uint32_t n_items;
    uint32_t H;
    uint32_t mi;
    uint32_t gu_bytes;
    uint32_t nb_h;
    uint32_t nb_mi;
    uint32_t x_stride;
    uint32_t out_stride;
} MoeM2Params;

static const char kMetalShadersC[] =
"#include <metal_stdlib>\n"
"using namespace metal;\n"
"\n"
"struct MvParams {\n"
"    ulong w_off;\n"
"    uint rows;\n"
"    uint cols;\n"
"    uint nb;\n"
"    uint add_mode;\n"
"};\n"
"\n"
"struct MvM2Params {\n"
"    ulong w_off;\n"
"    uint rows;\n"
"    uint cols;\n"
"    uint nb;\n"
"    uint x_stride;\n"
"    uint out_stride;\n"
"    uint add_mode;\n"
"    uint _pad;\n"
"};\n"
"\n"
"struct CopyParams {\n"
"    ulong src_off;\n"
"    ulong dst_off;\n"
"    uint count;\n"
"    uint _pad;\n"
"};\n"
"\n"
"struct RmsParams {\n"
"    ulong w_off;\n"
"    uint total_len;\n"
"    uint group_size;\n"
"    uint w_dtype;\n"
"    float eps;\n"
"};\n"
"\n"
"struct DnConvParams {\n"
"    ulong w_conv_off;\n"
"    ulong conv_state_off;\n"
"    uint w_conv_dtype;\n"
"    uint conv_dim;\n"
"    uint K;\n"
"};\n"
"\n"
"struct DnStepParams {\n"
"    ulong w_alog_off;\n"
"    ulong w_dt_off;\n"
"    ulong w_norm_off;\n"
"    ulong dn_state_off;\n"
"    uint w_alog_dtype;\n"
"    uint w_dt_dtype;\n"
"    uint w_norm_dtype;\n"
"    uint nvh;\n"
"    uint rep;\n"
"    uint dk;\n"
"    uint dv;\n"
"    float q_scale;\n"
"    float rms_eps;\n"
"};\n"
"\n"
"struct MoeBatchParams {\n"
"    ulong eoffs[8];\n"
"    float weights[8];\n"
"    uint n_items;\n"
"    uint H;\n"
"    uint mi;\n"
"    uint gu_bytes;\n"
"    uint nb_h;\n"
"    uint nb_mi;\n"
"};\n"
"\n"
"struct MoeM2Params {\n"
"    ulong eoffs[16];\n"
"    uint masks[16];\n"
"    float w0[16];\n"
"    float w1[16];\n"
"    uint n_items;\n"
"    uint H;\n"
"    uint mi;\n"
"    uint gu_bytes;\n"
"    uint nb_h;\n"
"    uint nb_mi;\n"
"    uint x_stride;\n"
"    uint out_stride;\n"
"};\n"
"\n"
"struct B4G64 {\n"
"    half d;\n"
"    half m;\n"
"    uchar qs[32];\n"
"};\n"
"\n"
"struct B1G64 {\n"
"    half d;\n"
"    uchar bits[8];\n"
"};\n"
"\n"
"inline float fast_sigmoid(float x) {\n"
"    return 1.0f / (1.0f + exp(-x));\n"
"}\n"
"\n"
"inline float fast_silu(float x) {\n"
"    return x / (1.0f + exp(-x));\n"
"}\n"
"\n"
"inline float fast_softplus(float x) {\n"
"    return (x > 20.0f) ? x : log(1.0f + exp(x));\n"
"}\n"
"\n"
"inline float read_w_elem(device const uchar *base, ulong off, uint dtype, uint idx) {\n"
"    if (dtype == 5u) {\n"
"        return ((device const float *)(base + off))[idx];\n"
"    }\n"
"    return float(((device const half *)(base + off))[idx]);\n"
"}\n"
"\n"
"kernel void mv_q4_g64(\n"
"    device const uchar *res   [[buffer(0)]],\n"
"    device const float *x     [[buffer(1)]],\n"
"    device float       *out   [[buffer(2)]],\n"
"    constant MvParams  &p     [[buffer(3)]],\n"
"    uint sg   [[simdgroup_index_in_threadgroup]],\n"
"    uint lane [[thread_index_in_simdgroup]],\n"
"    uint tg   [[threadgroup_position_in_grid]])\n"
"{\n"
"    uint r = tg * 4u + sg;\n"
"    if (r >= p.rows) return;\n"
"    device const B4G64 *row = (device const B4G64 *)(res + p.w_off) + (ulong)r * p.nb;\n"
"    float acc = 0.0f;\n"
"    for (uint bi = lane; bi < p.nb; bi += 32u) {\n"
"        float d = float(row[bi].d);\n"
"        float m = float(row[bi].m);\n"
"        device const uchar *qs = row[bi].qs;\n"
"        device const float2 *x2 = (device const float2 *)(x + bi * 64u);\n"
"        float qdot = 0.0f, xsum = 0.0f;\n"
"        for (uint k = 0; k < 32u; k++) {\n"
"            uchar b = qs[k];\n"
"            float2 xv = x2[k];\n"
"            qdot += float(b & 0xFu) * xv.x + float(b >> 4) * xv.y;\n"
"            xsum += xv.x + xv.y;\n"
"        }\n"
"        acc += m * xsum + d * qdot;\n"
"    }\n"
"    acc = simd_sum(acc);\n"
"    if (lane == 0u) {\n"
"        if (p.add_mode) out[r] += acc;\n"
"        else out[r] = acc;\n"
"    }\n"
"}\n"
"\n"
"kernel void mv_q4_g64_nb4(\n"
"    device const uchar *res   [[buffer(0)]],\n"
"    device const float *x     [[buffer(1)]],\n"
"    device float       *out   [[buffer(2)]],\n"
"    constant MvParams  &p     [[buffer(3)]],\n"
"    uint sg   [[simdgroup_index_in_threadgroup]],\n"
"    uint lane [[thread_index_in_simdgroup]],\n"
"    uint tg   [[threadgroup_position_in_grid]])\n"
"{\n"
"    uint r = tg * 32u + sg * 8u + (lane >> 2u);\n"
"    uint bi = lane & 3u;\n"
"    if (r >= p.rows) return;\n"
"    device const B4G64 *blk = (device const B4G64 *)(res + p.w_off) + (ulong)r * 4u + bi;\n"
"    float d = float(blk->d);\n"
"    float m = float(blk->m);\n"
"    device const uchar *qs = blk->qs;\n"
"    device const float2 *x2 = (device const float2 *)(x + bi * 64u);\n"
"    float qdot = 0.0f, xsum = 0.0f;\n"
"    for (uint k = 0; k < 32u; k++) {\n"
"        uchar b = qs[k];\n"
"        float2 xv = x2[k];\n"
"        qdot += float(b & 0xFu) * xv.x + float(b >> 4) * xv.y;\n"
"        xsum += xv.x + xv.y;\n"
"    }\n"
"    float acc = m * xsum + d * qdot;\n"
"    acc += simd_shuffle_xor(acc, 2u);\n"
"    acc += simd_shuffle_xor(acc, 1u);\n"
"    if (bi == 0u) {\n"
"        if (p.add_mode) out[r] += acc;\n"
"        else out[r] = acc;\n"
"    }\n"
"}\n"
"\n"
"kernel void mv_q4_g64_nb8(\n"
"    device const uchar *res   [[buffer(0)]],\n"
"    device const float *x     [[buffer(1)]],\n"
"    device float       *out   [[buffer(2)]],\n"
"    constant MvParams  &p     [[buffer(3)]],\n"
"    uint sg   [[simdgroup_index_in_threadgroup]],\n"
"    uint lane [[thread_index_in_simdgroup]],\n"
"    uint tg   [[threadgroup_position_in_grid]])\n"
"{\n"
"    uint r = tg * 16u + sg * 4u + (lane >> 3u);\n"
"    uint bi = lane & 7u;\n"
"    if (r >= p.rows) return;\n"
"    device const B4G64 *blk = (device const B4G64 *)(res + p.w_off) + (ulong)r * 8u + bi;\n"
"    float d = float(blk->d);\n"
"    float m = float(blk->m);\n"
"    device const uchar *qs = blk->qs;\n"
"    device const float2 *x2 = (device const float2 *)(x + bi * 64u);\n"
"    float qdot = 0.0f, xsum = 0.0f;\n"
"    for (uint k = 0; k < 32u; k++) {\n"
"        uchar b = qs[k];\n"
"        float2 xv = x2[k];\n"
"        qdot += float(b & 0xFu) * xv.x + float(b >> 4) * xv.y;\n"
"        xsum += xv.x + xv.y;\n"
"    }\n"
"    float acc = m * xsum + d * qdot;\n"
"    acc += simd_shuffle_xor(acc, 4u);\n"
"    acc += simd_shuffle_xor(acc, 2u);\n"
"    acc += simd_shuffle_xor(acc, 1u);\n"
"    if (bi == 0u) {\n"
"        if (p.add_mode) out[r] += acc;\n"
"        else out[r] = acc;\n"
"    }\n"
"}\n"
"\n"
"kernel void mv_fp16(\n"
"    device const uchar *res   [[buffer(0)]],\n"
"    device const float *x     [[buffer(1)]],\n"
"    device float       *out   [[buffer(2)]],\n"
"    constant MvParams  &p     [[buffer(3)]],\n"
"    uint sg   [[simdgroup_index_in_threadgroup]],\n"
"    uint lane [[thread_index_in_simdgroup]],\n"
"    uint tg   [[threadgroup_position_in_grid]])\n"
"{\n"
"    uint r = tg * 4u + sg;\n"
"    if (r >= p.rows) return;\n"
"    device const half *row = (device const half *)(res + p.w_off) + (ulong)r * p.cols;\n"
"    float acc = 0.0f;\n"
"    uint cols4 = p.cols & ~3u;\n"
"    for (uint i = lane * 4u; i < cols4; i += 128u) {\n"
"        float4 wv = float4(*(device const half4 *)(row + i));\n"
"        float4 xv = *(device const float4 *)(x + i);\n"
"        acc += dot(wv, xv);\n"
"    }\n"
"    if (lane == 0u) {\n"
"        for (uint i = cols4; i < p.cols; i++) acc += float(row[i]) * x[i];\n"
"    }\n"
"    acc = simd_sum(acc);\n"
"    if (lane == 0u) {\n"
"        if (p.add_mode) out[r] += acc;\n"
"        else out[r] = acc;\n"
"    }\n"
"}\n"
"\n"
"kernel void mv_fp16_tall(\n"
"    device const uchar *res   [[buffer(0)]],\n"
"    device const float *x     [[buffer(1)]],\n"
"    device float       *out   [[buffer(2)]],\n"
"    constant MvParams  &p     [[buffer(3)]],\n"
"    uint tid  [[thread_index_in_threadgroup]],\n"
"    uint sg   [[simdgroup_index_in_threadgroup]],\n"
"    uint lane [[thread_index_in_simdgroup]],\n"
"    uint r    [[threadgroup_position_in_grid]])\n"
"{\n"
"    if (r >= p.rows) return;\n"
"    device const half *row = (device const half *)(res + p.w_off) + (ulong)r * p.cols;\n"
"    float acc = 0.0f;\n"
"    uint cols4 = p.cols & ~3u;\n"
"    for (uint i = tid * 4u; i < cols4; i += 1024u) {\n"
"        float4 wv = float4(*(device const half4 *)(row + i));\n"
"        float4 xv = *(device const float4 *)(x + i);\n"
"        acc += dot(wv, xv);\n"
"    }\n"
"    if (tid == 0u) {\n"
"        for (uint i = cols4; i < p.cols; i++) acc += float(row[i]) * x[i];\n"
"    }\n"
"    acc = simd_sum(acc);\n"
"    threadgroup float sbuf[8];\n"
"    if (lane == 0u) sbuf[sg] = acc;\n"
"    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
"    if (sg == 0u) {\n"
"        float tot = simd_sum(lane < 8u ? sbuf[lane] : 0.0f);\n"
"        if (lane == 0u) {\n"
"            if (p.add_mode) out[r] += tot;\n"
"            else out[r] = tot;\n"
"        }\n"
"    }\n"
"}\n"
"\n"
"kernel void mv_f32(\n"
"    device const uchar *res   [[buffer(0)]],\n"
"    device const float *x     [[buffer(1)]],\n"
"    device float       *out   [[buffer(2)]],\n"
"    constant MvParams  &p     [[buffer(3)]],\n"
"    uint sg   [[simdgroup_index_in_threadgroup]],\n"
"    uint lane [[thread_index_in_simdgroup]],\n"
"    uint tg   [[threadgroup_position_in_grid]])\n"
"{\n"
"    uint r = tg * 4u + sg;\n"
"    if (r >= p.rows) return;\n"
"    device const float *row = (device const float *)(res + p.w_off) + (ulong)r * p.cols;\n"
"    float acc = 0.0f;\n"
"    uint cols4 = p.cols & ~3u;\n"
"    for (uint i = lane * 4u; i < cols4; i += 128u) {\n"
"        acc += dot(*(device const float4 *)(row + i), *(device const float4 *)(x + i));\n"
"    }\n"
"    if (lane == 0u) {\n"
"        for (uint i = cols4; i < p.cols; i++) acc += row[i] * x[i];\n"
"    }\n"
"    acc = simd_sum(acc);\n"
"    if (lane == 0u) {\n"
"        if (p.add_mode) out[r] += acc;\n"
"        else out[r] = acc;\n"
"    }\n"
"}\n"
"\n"
"inline float eval_q1_row(device const B1G64 *row, uint nb, device const float *x, uint lane) {\n"
"    float acc = 0.0f;\n"
"    for (uint bi = lane; bi < nb; bi += 32u) {\n"
"        float d = float(row[bi].d);\n"
"        device const uchar *bits = row[bi].bits;\n"
"        device const float4 *x4 = (device const float4 *)(x + bi * 64u);\n"
"        float s = 0.0f;\n"
"        for (uint b = 0; b < 8u; b++) {\n"
"            uchar m = bits[b];\n"
"            float4 s0 = select(float4(-1.0f), float4(1.0f), bool4(m & 1u, m & 2u, m & 4u, m & 8u));\n"
"            float4 s1 = select(float4(-1.0f), float4(1.0f), bool4(m & 16u, m & 32u, m & 64u, m & 128u));\n"
"            s += dot(s0, x4[b * 2u]) + dot(s1, x4[b * 2u + 1u]);\n"
"        }\n"
"        acc += d * s;\n"
"    }\n"
"    return simd_sum(acc);\n"
"}\n"
"\n"
"kernel void moe_q1_gate_up_batch(\n"
"    device const uchar       *exps  [[buffer(0)]],\n"
"    device const float       *x     [[buffer(1)]],\n"
"    device float             *eg    [[buffer(2)]],\n"
"    constant MoeBatchParams  &p     [[buffer(3)]],\n"
"    uint sg   [[simdgroup_index_in_threadgroup]],\n"
"    uint lane [[thread_index_in_simdgroup]],\n"
"    uint2 tg  [[threadgroup_position_in_grid]])\n"
"{\n"
"    uint k = tg.y;\n"
"    uint r = tg.x * 4u + sg;\n"
"    uint out_rows = 2u * p.mi;\n"
"    if (k >= p.n_items || r >= out_rows) return;\n"
"    device const B1G64 *row = (device const B1G64 *)(exps + p.eoffs[k]) + (ulong)r * p.nb_h;\n"
"    float acc = eval_q1_row(row, p.nb_h, x, lane);\n"
"    if (lane == 0u) eg[k * out_rows + r] = acc;\n"
"}\n"
"\n"
"kernel void moe_swiglu_batch(\n"
"    device const float *eg [[buffer(0)]],\n"
"    device float       *eh [[buffer(1)]],\n"
"    constant uint      &mi [[buffer(2)]],\n"
"    uint2 gid [[thread_position_in_grid]])\n"
"{\n"
"    uint i = gid.x;\n"
"    uint k = gid.y;\n"
"    if (i >= mi) return;\n"
"    uint base = k * 2u * mi;\n"
"    eh[k * mi + i] = fast_silu(eg[base + i]) * eg[base + mi + i];\n"
"}\n"
"\n"
"kernel void moe_q1_down_batch(\n"
"    device const uchar       *exps  [[buffer(0)]],\n"
"    device const float       *eh    [[buffer(1)]],\n"
"    device float             *edn   [[buffer(2)]],\n"
"    constant MoeBatchParams  &p     [[buffer(3)]],\n"
"    uint sg   [[simdgroup_index_in_threadgroup]],\n"
"    uint lane [[thread_index_in_simdgroup]],\n"
"    uint2 tg  [[threadgroup_position_in_grid]])\n"
"{\n"
"    uint k = tg.y;\n"
"    uint r = tg.x * 4u + sg;\n"
"    if (k >= p.n_items || r >= p.H) return;\n"
"    device const B1G64 *row = (device const B1G64 *)(exps + p.eoffs[k] + p.gu_bytes) + (ulong)r * p.nb_mi;\n"
"    float acc = eval_q1_row(row, p.nb_mi, eh + k * p.mi, lane);\n"
"    if (lane == 0u) edn[k * p.H + r] = acc;\n"
"}\n"
"\n"
"kernel void moe_q1_down_batch_nb8(\n"
"    device const uchar       *exps  [[buffer(0)]],\n"
"    device const float       *eh    [[buffer(1)]],\n"
"    device float             *edn   [[buffer(2)]],\n"
"    constant MoeBatchParams  &p     [[buffer(3)]],\n"
"    uint sg   [[simdgroup_index_in_threadgroup]],\n"
"    uint lane [[thread_index_in_simdgroup]],\n"
"    uint2 tg  [[threadgroup_position_in_grid]])\n"
"{\n"
"    uint k = tg.y;\n"
"    uint r = tg.x * 16u + sg * 4u + (lane >> 3u);\n"
"    uint bi = lane & 7u;\n"
"    if (k >= p.n_items || r >= p.H) return;\n"
"    device const B1G64 *blk = (device const B1G64 *)(exps + p.eoffs[k] + p.gu_bytes) + (ulong)r * 8u + bi;\n"
"    float d = float(blk->d);\n"
"    device const uchar *bits = blk->bits;\n"
"    device const float4 *x4 = (device const float4 *)(eh + k * p.mi + bi * 64u);\n"
"    float s = 0.0f;\n"
"    for (uint b = 0; b < 8u; b++) {\n"
"        uchar m = bits[b];\n"
"        float4 s0 = select(float4(-1.0f), float4(1.0f), bool4(m & 1u, m & 2u, m & 4u, m & 8u));\n"
"        float4 s1 = select(float4(-1.0f), float4(1.0f), bool4(m & 16u, m & 32u, m & 64u, m & 128u));\n"
"        s += dot(s0, x4[b * 2u]) + dot(s1, x4[b * 2u + 1u]);\n"
"    }\n"
"    float acc = d * s;\n"
"    acc += simd_shuffle_xor(acc, 4u);\n"
"    acc += simd_shuffle_xor(acc, 2u);\n"
"    acc += simd_shuffle_xor(acc, 1u);\n"
"    if (bi == 0u) edn[k * p.H + r] = acc;\n"
"}\n"
"\n"
"kernel void moe_reduce_weighted(\n"
"    device const float      *edn [[buffer(0)]],\n"
"    device float            *out [[buffer(1)]],\n"
"    constant MoeBatchParams &p   [[buffer(2)]],\n"
"    uint i [[thread_position_in_grid]])\n"
"{\n"
"    if (i >= p.H) return;\n"
"    float sum = out[i];\n"
"    for (uint k = 0; k < p.n_items; k++) {\n"
"        sum += p.weights[k] * edn[k * p.H + i];\n"
"    }\n"
"    out[i] = sum;\n"
"}\n"
"\n"
"kernel void rmsnorm_1pw(\n"
"    device const float *x    [[buffer(0)]],\n"
"    device const uchar *res  [[buffer(1)]],\n"
"    device float       *out  [[buffer(2)]],\n"
"    constant RmsParams &p    [[buffer(3)]],\n"
"    uint tid [[thread_index_in_threadgroup]],\n"
"    uint sg  [[simdgroup_index_in_threadgroup]],\n"
"    uint lane [[thread_index_in_simdgroup]],\n"
"    uint g   [[threadgroup_position_in_grid]])\n"
"{\n"
"    uint gs = p.group_size;\n"
"    uint off = g * gs;\n"
"    if (off >= p.total_len) return;\n"
"    float ss = 0.0f;\n"
"    for (uint i = tid; i < gs; i += 256u) {\n"
"        float v = x[off + i];\n"
"        ss += v * v;\n"
"    }\n"
"    ss = simd_sum(ss);\n"
"    threadgroup float sbuf[8];\n"
"    if (lane == 0u) sbuf[sg] = ss;\n"
"    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
"    if (sg == 0u) {\n"
"        float tot = simd_sum((lane < 8u) ? sbuf[lane] : 0.0f);\n"
"        if (lane == 0u) sbuf[0] = rsqrt(tot / float(gs) + p.eps);\n"
"    }\n"
"    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
"    float inv = sbuf[0];\n"
"    for (uint i = tid; i < gs; i += 256u) {\n"
"        float w = read_w_elem(res, p.w_off, p.w_dtype, off + i);\n"
"        out[off + i] = x[off + i] * inv * (1.0f + w);\n"
"    }\n"
"}\n"
"\n"
"kernel void hc_silu_div(\n"
"    device float   *low    [[buffer(0)]],\n"
"    constant uint  &lr     [[buffer(1)]],\n"
"    constant float &inv_hc [[buffer(2)]],\n"
"    uint i [[thread_position_in_grid]])\n"
"{\n"
"    if (i < lr) low[i] = fast_silu(low[i] * inv_hc);\n"
"}\n"
"\n"
"kernel void hc_sigmoid_combine(\n"
"    device const float *up     [[buffer(0)]],\n"
"    device const float *normed [[buffer(1)]],\n"
"    device float       *mixed  [[buffer(2)]],\n"
"    constant uint      &H      [[buffer(3)]],\n"
"    constant uint      &hc     [[buffer(4)]],\n"
"    uint i [[thread_position_in_grid]])\n"
"{\n"
"    if (i >= H) return;\n"
"    float inv_hc = 1.0f / float(hc);\n"
"    float acc = 0.0f;\n"
"    for (uint c = 0; c < hc; c++) {\n"
"        uint idx = c * H + i;\n"
"        acc += fast_sigmoid(up[idx]) * normed[idx] * inv_hc;\n"
"    }\n"
"    mixed[i] = acc;\n"
"}\n"
"\n"
"kernel void hc_inj_weights_sig(\n"
"    device float  *inj [[buffer(0)]],\n"
"    constant uint &hc  [[buffer(1)]],\n"
"    uint c [[thread_position_in_grid]])\n"
"{\n"
"    if (c < hc) inj[c] = 2.0f * fast_sigmoid(inj[c] / float(hc));\n"
"}\n"
"\n"
"kernel void hc_inj_add(\n"
"    device float       *hyper     [[buffer(0)]],\n"
"    device const float *block_out [[buffer(1)]],\n"
"    device const float *inj       [[buffer(2)]],\n"
"    constant uint      &H         [[buffer(3)]],\n"
"    constant uint      &hc        [[buffer(4)]],\n"
"    uint idx [[thread_position_in_grid]])\n"
"{\n"
"    uint total = hc * H;\n"
"    if (idx >= total) return;\n"
"    uint c = idx / H;\n"
"    uint i = idx - c * H;\n"
"    hyper[idx] += block_out[i] * inj[c];\n"
"}\n"
"\n"
"kernel void deltanet_conv1d_silu(\n"
"    device const float    *raw_qkv   [[buffer(0)]],\n"
"    device const uchar    *res       [[buffer(1)]],\n"
"    device float          *conv_pool [[buffer(2)]],\n"
"    device float          *qkv       [[buffer(3)]],\n"
"    constant DnConvParams &p         [[buffer(4)]],\n"
"    uint ch [[thread_position_in_grid]])\n"
"{\n"
"    if (ch >= p.conv_dim) return;\n"
"    device float *hist = conv_pool + (p.conv_state_off / 4u);\n"
"    uint K = p.K;\n"
"    uint hist_k = (K > 1u) ? (K - 1u) : 0u;\n"
"    float w_last = read_w_elem(res, p.w_conv_off, p.w_conv_dtype, ch * K + (K - 1u));\n"
"    float acc = w_last * raw_qkv[ch];\n"
"    for (uint k = 0; k < hist_k; k++) {\n"
"        float wk = read_w_elem(res, p.w_conv_off, p.w_conv_dtype, ch * K + k);\n"
"        acc += wk * hist[k * p.conv_dim + ch];\n"
"    }\n"
"    qkv[ch] = fast_silu(acc);\n"
"    if (hist_k > 0u) {\n"
"        for (uint k = 0; k + 1u < hist_k; k++) {\n"
"            hist[k * p.conv_dim + ch] = hist[(k + 1u) * p.conv_dim + ch];\n"
"        }\n"
"        hist[(hist_k - 1u) * p.conv_dim + ch] = raw_qkv[ch];\n"
"    }\n"
"}\n"
"\n"
"kernel void deltanet_step_and_norm(\n"
"    device const float    *qkv     [[buffer(0)]],\n"
"    device const float    *z       [[buffer(1)]],\n"
"    device const float    *a       [[buffer(2)]],\n"
"    device const float    *b       [[buffer(3)]],\n"
"    device const uchar    *res     [[buffer(4)]],\n"
"    device float          *dn_pool [[buffer(5)]],\n"
"    device float          *core_o  [[buffer(6)]],\n"
"    constant DnStepParams &p       [[buffer(7)]],\n"
"    uint tid  [[thread_index_in_threadgroup]],\n"
"    uint sg   [[simdgroup_index_in_threadgroup]],\n"
"    uint lane [[thread_index_in_simdgroup]],\n"
"    uint vh   [[threadgroup_position_in_grid]])\n"
"{\n"
"    if (vh >= p.nvh || tid >= p.dv) return;\n"
"    uint v = tid;\n"
"    uint kh = vh / p.rep;\n"
"    uint kdim = (p.nvh / p.rep) * p.dk;\n"
"    device const float *Q  = qkv + kh * p.dk;\n"
"    device const float *Ke = qkv + kdim + kh * p.dk;\n"
"    device const float *V  = qkv + 2u * kdim + vh * p.dv;\n"
"\n"
"    threadgroup float tg_q[256];\n"
"    threadgroup float tg_k[256];\n"
"    threadgroup float sq[8], sk[8];\n"
"\n"
"    float qv = (v < p.dk) ? Q[v] : 0.0f;\n"
"    float kv = (v < p.dk) ? Ke[v] : 0.0f;\n"
"    float q2 = simd_sum(qv * qv);\n"
"    float k2 = simd_sum(kv * kv);\n"
"    if (lane == 0u) { sq[sg] = q2; sk[sg] = k2; }\n"
"    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
"    if (sg == 0u) {\n"
"        uint nsg = (p.dv + 31u) / 32u;\n"
"        float totq = simd_sum(lane < nsg ? sq[lane] : 0.0f);\n"
"        float totk = simd_sum(lane < nsg ? sk[lane] : 0.0f);\n"
"        if (lane == 0u) {\n"
"            sq[0] = rsqrt(totq + 1e-6f) * p.q_scale;\n"
"            sk[0] = rsqrt(totk + 1e-6f);\n"
"        }\n"
"    }\n"
"    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
"    if (v < p.dk) {\n"
"        tg_q[v] = qv * sq[0];\n"
"        tg_k[v] = kv * sk[0];\n"
"    }\n"
"    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
"\n"
"    float alog = read_w_elem(res, p.w_alog_off, p.w_alog_dtype, vh);\n"
"    float dt   = read_w_elem(res, p.w_dt_off,   p.w_dt_dtype,   vh);\n"
"    float beta = fast_sigmoid(b[vh]);\n"
"    float decay = exp(-exp(alog) * fast_softplus(a[vh] + dt));\n"
"\n"
"    device float *S = dn_pool + (p.dn_state_off / 4u) + (ulong)vh * p.dk * p.dv;\n"
"    float km = 0.0f;\n"
"    for (uint k = 0; k < p.dk; k++) {\n"
"        km += (S[k * p.dv + v] * decay) * tg_k[k];\n"
"    }\n"
"    float delta = (V[v] - km) * beta;\n"
"    float yo = 0.0f;\n"
"    for (uint k = 0; k < p.dk; k++) {\n"
"        float nv = S[k * p.dv + v] * decay + tg_k[k] * delta;\n"
"        S[k * p.dv + v] = nv;\n"
"        yo += nv * tg_q[k];\n"
"    }\n"
"\n"
"    float ss = simd_sum(yo * yo);\n"
"    if (lane == 0u) sq[sg] = ss;\n"
"    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
"    if (sg == 0u) {\n"
"        uint nsg = (p.dv + 31u) / 32u;\n"
"        float tot = simd_sum(lane < nsg ? sq[lane] : 0.0f);\n"
"        if (lane == 0u) sq[0] = rsqrt(tot / float(p.dv) + p.rms_eps);\n"
"    }\n"
"    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
"    float w_norm = read_w_elem(res, p.w_norm_off, p.w_norm_dtype, v);\n"
"    core_o[vh * p.dv + v] = yo * sq[0] * w_norm * fast_sigmoid(z[vh * p.dv + v]);\n"
"}\n"
"\n"
"kernel void swiglu_mul(\n"
"    device float       *sg [[buffer(0)]],\n"
"    device const float *su [[buffer(1)]],\n"
"    constant uint      &n  [[buffer(2)]],\n"
"    uint i [[thread_position_in_grid]])\n"
"{\n"
"    if (i < n) sg[i] = fast_silu(sg[i]) * su[i];\n"
"}\n"
"\n"
"kernel void scale_by_sigmoid(\n"
"    device float       *out [[buffer(0)]],\n"
"    device const float *shg [[buffer(1)]],\n"
"    constant uint      &H   [[buffer(2)]],\n"
"    uint i [[thread_position_in_grid]])\n"
"{\n"
"    if (i < H) out[i] *= fast_sigmoid(shg[0]);\n"
"}\n"
"\n"
"kernel void router_softmax_topk(\n"
"    device const float *logits  [[buffer(0)]],\n"
"    device int         *top_ids [[buffer(1)]],\n"
"    device float       *top_w   [[buffer(2)]],\n"
"    constant uint      &E       [[buffer(3)]],\n"
"    constant uint      &topk    [[buffer(4)]],\n"
"    constant uint      &norm_p  [[buffer(5)]],\n"
"    uint tid [[thread_index_in_threadgroup]])\n"
"{\n"
"    threadgroup float vals[256];\n"
"    threadgroup uchar used[256];\n"
"    float mx = -1e30f;\n"
"    for (uint i = tid; i < E; i += 256u) mx = max(mx, logits[i]);\n"
"    vals[tid] = mx;\n"
"    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
"    for (uint s = 128u; s > 0u; s >>= 1u) {\n"
"        if (tid < s) vals[tid] = max(vals[tid], vals[tid + s]);\n"
"        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
"    }\n"
"    float gmax = vals[0];\n"
"    if (tid < E) {\n"
"        vals[tid] = exp(logits[tid] - gmax);\n"
"        used[tid] = 0;\n"
"    } else {\n"
"        vals[tid] = 0.0f;\n"
"    }\n"
"    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
"    if (tid == 0u) {\n"
"        float sum_e = 0.0f;\n"
"        for (uint i = 0; i < E; i++) sum_e += vals[i];\n"
"        float inv_e = 1.0f / sum_e;\n"
"        for (uint i = 0; i < E; i++) vals[i] *= inv_e;\n"
"        float wsum = 0.0f;\n"
"        for (uint k = 0; k < topk; k++) {\n"
"            int best = -1;\n"
"            float bv = -1.0f;\n"
"            for (uint ei = 0; ei < E; ei++) {\n"
"                if (!used[ei] && (best < 0 || vals[ei] > bv)) {\n"
"                    best = int(ei);\n"
"                    bv = vals[ei];\n"
"                }\n"
"            }\n"
"            used[best] = 1;\n"
"            top_ids[k] = best;\n"
"            top_w[k] = bv;\n"
"            wsum += bv;\n"
"        }\n"
"        if (norm_p && wsum > 0.0f) {\n"
"            for (uint k = 0; k < topk; k++) top_w[k] /= wsum;\n"
"        }\n"
"    }\n"
"}\n"
"\n"
"kernel void copy_f32(\n"
"    device const float  *src [[buffer(0)]],\n"
"    device float        *dst [[buffer(1)]],\n"
"    constant CopyParams &p   [[buffer(2)]],\n"
"    uint i [[thread_position_in_grid]])\n"
"{\n"
"    if (i < p.count) dst[p.dst_off + i] = src[p.src_off + i];\n"
"}\n"
"\n"
"kernel void add_vec_broadcast(\n"
"    device float       *hyper [[buffer(0)]],\n"
"    device const float *vec   [[buffer(1)]],\n"
"    constant uint      &H     [[buffer(2)]],\n"
"    constant uint      &hc    [[buffer(3)]],\n"
"    uint idx [[thread_position_in_grid]])\n"
"{\n"
"    uint total = hc * H;\n"
"    if (idx >= total) return;\n"
"    uint c = idx / H;\n"
"    uint i = idx - c * H;\n"
"    hyper[idx] += vec[i];\n"
"}\n"
"\n"
"kernel void mv_q4_g64_m2(\n"
"    device const uchar  *res [[buffer(0)]],\n"
"    device const float  *x   [[buffer(1)]],\n"
"    device float        *out [[buffer(2)]],\n"
"    constant MvM2Params &p   [[buffer(3)]],\n"
"    uint sg   [[simdgroup_index_in_threadgroup]],\n"
"    uint lane [[thread_index_in_simdgroup]],\n"
"    uint tg   [[threadgroup_position_in_grid]])\n"
"{\n"
"    uint r = tg * 4u + sg;\n"
"    if (r >= p.rows) return;\n"
"    device const B4G64 *row = (device const B4G64 *)(res + p.w_off) + (ulong)r * p.nb;\n"
"    device const float *x1 = x + p.x_stride;\n"
"    float acc0 = 0.0f, acc1 = 0.0f;\n"
"    for (uint bi = lane; bi < p.nb; bi += 32u) {\n"
"        float d = float(row[bi].d);\n"
"        float m = float(row[bi].m);\n"
"        device const uchar *qs = row[bi].qs;\n"
"        device const float2 *x2a = (device const float2 *)(x + bi * 64u);\n"
"        device const float2 *x2b = (device const float2 *)(x1 + bi * 64u);\n"
"        float qd0 = 0.0f, xs0 = 0.0f, qd1 = 0.0f, xs1 = 0.0f;\n"
"        for (uint k = 0; k < 32u; k++) {\n"
"            uchar b = qs[k];\n"
"            float lo = float(b & 0xFu), hi = float(b >> 4);\n"
"            float2 va = x2a[k], vb = x2b[k];\n"
"            qd0 += lo * va.x + hi * va.y; xs0 += va.x + va.y;\n"
"            qd1 += lo * vb.x + hi * vb.y; xs1 += vb.x + vb.y;\n"
"        }\n"
"        acc0 += m * xs0 + d * qd0;\n"
"        acc1 += m * xs1 + d * qd1;\n"
"    }\n"
"    acc0 = simd_sum(acc0); acc1 = simd_sum(acc1);\n"
"    if (lane == 0u) {\n"
"        if (p.add_mode) { out[r] += acc0; out[p.out_stride + r] += acc1; }\n"
"        else { out[r] = acc0; out[p.out_stride + r] = acc1; }\n"
"    }\n"
"}\n"
"\n"
"kernel void mv_q4_g64_nb4_m2(\n"
"    device const uchar  *res [[buffer(0)]],\n"
"    device const float  *x   [[buffer(1)]],\n"
"    device float        *out [[buffer(2)]],\n"
"    constant MvM2Params &p   [[buffer(3)]],\n"
"    uint sg   [[simdgroup_index_in_threadgroup]],\n"
"    uint lane [[thread_index_in_simdgroup]],\n"
"    uint tg   [[threadgroup_position_in_grid]])\n"
"{\n"
"    uint r = tg * 32u + sg * 8u + (lane >> 2u);\n"
"    uint bi = lane & 3u;\n"
"    if (r >= p.rows) return;\n"
"    device const B4G64 *blk = (device const B4G64 *)(res + p.w_off) + (ulong)r * 4u + bi;\n"
"    float d = float(blk->d), m = float(blk->m);\n"
"    device const uchar *qs = blk->qs;\n"
"    device const float2 *x2a = (device const float2 *)(x + bi * 64u);\n"
"    device const float2 *x2b = (device const float2 *)(x + p.x_stride + bi * 64u);\n"
"    float qd0 = 0.0f, xs0 = 0.0f, qd1 = 0.0f, xs1 = 0.0f;\n"
"    for (uint k = 0; k < 32u; k++) {\n"
"        uchar b = qs[k];\n"
"        float lo = float(b & 0xFu), hi = float(b >> 4);\n"
"        float2 va = x2a[k], vb = x2b[k];\n"
"        qd0 += lo * va.x + hi * va.y; xs0 += va.x + va.y;\n"
"        qd1 += lo * vb.x + hi * vb.y; xs1 += vb.x + vb.y;\n"
"    }\n"
"    float a0 = m * xs0 + d * qd0;\n"
"    float a1 = m * xs1 + d * qd1;\n"
"    a0 += simd_shuffle_xor(a0, 2u); a0 += simd_shuffle_xor(a0, 1u);\n"
"    a1 += simd_shuffle_xor(a1, 2u); a1 += simd_shuffle_xor(a1, 1u);\n"
"    if (bi == 0u) {\n"
"        if (p.add_mode) { out[r] += a0; out[p.out_stride + r] += a1; }\n"
"        else { out[r] = a0; out[p.out_stride + r] = a1; }\n"
"    }\n"
"}\n"
"\n"
"kernel void mv_q4_g64_nb8_m2(\n"
"    device const uchar  *res [[buffer(0)]],\n"
"    device const float  *x   [[buffer(1)]],\n"
"    device float        *out [[buffer(2)]],\n"
"    constant MvM2Params &p   [[buffer(3)]],\n"
"    uint sg   [[simdgroup_index_in_threadgroup]],\n"
"    uint lane [[thread_index_in_simdgroup]],\n"
"    uint tg   [[threadgroup_position_in_grid]])\n"
"{\n"
"    uint r = tg * 16u + sg * 4u + (lane >> 3u);\n"
"    uint bi = lane & 7u;\n"
"    if (r >= p.rows) return;\n"
"    device const B4G64 *blk = (device const B4G64 *)(res + p.w_off) + (ulong)r * 8u + bi;\n"
"    float d = float(blk->d), m = float(blk->m);\n"
"    device const uchar *qs = blk->qs;\n"
"    device const float2 *x2a = (device const float2 *)(x + bi * 64u);\n"
"    device const float2 *x2b = (device const float2 *)(x + p.x_stride + bi * 64u);\n"
"    float qd0 = 0.0f, xs0 = 0.0f, qd1 = 0.0f, xs1 = 0.0f;\n"
"    for (uint k = 0; k < 32u; k++) {\n"
"        uchar b = qs[k];\n"
"        float lo = float(b & 0xFu), hi = float(b >> 4);\n"
"        float2 va = x2a[k], vb = x2b[k];\n"
"        qd0 += lo * va.x + hi * va.y; xs0 += va.x + va.y;\n"
"        qd1 += lo * vb.x + hi * vb.y; xs1 += vb.x + vb.y;\n"
"    }\n"
"    float a0 = m * xs0 + d * qd0;\n"
"    float a1 = m * xs1 + d * qd1;\n"
"    a0 += simd_shuffle_xor(a0, 4u); a0 += simd_shuffle_xor(a0, 2u); a0 += simd_shuffle_xor(a0, 1u);\n"
"    a1 += simd_shuffle_xor(a1, 4u); a1 += simd_shuffle_xor(a1, 2u); a1 += simd_shuffle_xor(a1, 1u);\n"
"    if (bi == 0u) {\n"
"        if (p.add_mode) { out[r] += a0; out[p.out_stride + r] += a1; }\n"
"        else { out[r] = a0; out[p.out_stride + r] = a1; }\n"
"    }\n"
"}\n"
"\n"
"kernel void mv_fp16_m2(\n"
"    device const uchar  *res [[buffer(0)]],\n"
"    device const float  *x   [[buffer(1)]],\n"
"    device float        *out [[buffer(2)]],\n"
"    constant MvM2Params &p   [[buffer(3)]],\n"
"    uint sg   [[simdgroup_index_in_threadgroup]],\n"
"    uint lane [[thread_index_in_simdgroup]],\n"
"    uint tg   [[threadgroup_position_in_grid]])\n"
"{\n"
"    uint r = tg * 4u + sg;\n"
"    if (r >= p.rows) return;\n"
"    device const half *row = (device const half *)(res + p.w_off) + (ulong)r * p.cols;\n"
"    device const float *x1 = x + p.x_stride;\n"
"    float a0 = 0.0f, a1 = 0.0f;\n"
"    uint cols4 = p.cols & ~3u;\n"
"    for (uint i = lane * 4u; i < cols4; i += 128u) {\n"
"        float4 wv = float4(*(device const half4 *)(row + i));\n"
"        a0 += dot(wv, *(device const float4 *)(x + i));\n"
"        a1 += dot(wv, *(device const float4 *)(x1 + i));\n"
"    }\n"
"    if (lane == 0u) {\n"
"        for (uint i = cols4; i < p.cols; i++) {\n"
"            float w = float(row[i]); a0 += w * x[i]; a1 += w * x1[i];\n"
"        }\n"
"    }\n"
"    a0 = simd_sum(a0); a1 = simd_sum(a1);\n"
"    if (lane == 0u) {\n"
"        if (p.add_mode) { out[r] += a0; out[p.out_stride + r] += a1; }\n"
"        else { out[r] = a0; out[p.out_stride + r] = a1; }\n"
"    }\n"
"}\n"
"\n"
"kernel void mv_fp16_tall_m2(\n"
"    device const uchar  *res [[buffer(0)]],\n"
"    device const float  *x   [[buffer(1)]],\n"
"    device float        *out [[buffer(2)]],\n"
"    constant MvM2Params &p   [[buffer(3)]],\n"
"    uint tid  [[thread_index_in_threadgroup]],\n"
"    uint sg   [[simdgroup_index_in_threadgroup]],\n"
"    uint lane [[thread_index_in_simdgroup]],\n"
"    uint r    [[threadgroup_position_in_grid]])\n"
"{\n"
"    if (r >= p.rows) return;\n"
"    device const half *row = (device const half *)(res + p.w_off) + (ulong)r * p.cols;\n"
"    device const float *x1 = x + p.x_stride;\n"
"    float a0 = 0.0f, a1 = 0.0f;\n"
"    uint cols4 = p.cols & ~3u;\n"
"    for (uint i = tid * 4u; i < cols4; i += 1024u) {\n"
"        float4 wv = float4(*(device const half4 *)(row + i));\n"
"        a0 += dot(wv, *(device const float4 *)(x + i));\n"
"        a1 += dot(wv, *(device const float4 *)(x1 + i));\n"
"    }\n"
"    if (tid == 0u) {\n"
"        for (uint i = cols4; i < p.cols; i++) {\n"
"            float w = float(row[i]); a0 += w * x[i]; a1 += w * x1[i];\n"
"        }\n"
"    }\n"
"    a0 = simd_sum(a0); a1 = simd_sum(a1);\n"
"    threadgroup float s0[8], s1[8];\n"
"    if (lane == 0u) { s0[sg] = a0; s1[sg] = a1; }\n"
"    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
"    if (sg == 0u) {\n"
"        float t0 = simd_sum(lane < 8u ? s0[lane] : 0.0f);\n"
"        float t1 = simd_sum(lane < 8u ? s1[lane] : 0.0f);\n"
"        if (lane == 0u) {\n"
"            if (p.add_mode) { out[r] += t0; out[p.out_stride + r] += t1; }\n"
"            else { out[r] = t0; out[p.out_stride + r] = t1; }\n"
"        }\n"
"    }\n"
"}\n"
"\n"
"kernel void mv_f32_m2(\n"
"    device const uchar  *res [[buffer(0)]],\n"
"    device const float  *x   [[buffer(1)]],\n"
"    device float        *out [[buffer(2)]],\n"
"    constant MvM2Params &p   [[buffer(3)]],\n"
"    uint sg   [[simdgroup_index_in_threadgroup]],\n"
"    uint lane [[thread_index_in_simdgroup]],\n"
"    uint tg   [[threadgroup_position_in_grid]])\n"
"{\n"
"    uint r = tg * 4u + sg;\n"
"    if (r >= p.rows) return;\n"
"    device const float *row = (device const float *)(res + p.w_off) + (ulong)r * p.cols;\n"
"    device const float *x1 = x + p.x_stride;\n"
"    float a0 = 0.0f, a1 = 0.0f;\n"
"    uint cols4 = p.cols & ~3u;\n"
"    for (uint i = lane * 4u; i < cols4; i += 128u) {\n"
"        float4 wv = *(device const float4 *)(row + i);\n"
"        a0 += dot(wv, *(device const float4 *)(x + i));\n"
"        a1 += dot(wv, *(device const float4 *)(x1 + i));\n"
"    }\n"
"    if (lane == 0u) {\n"
"        for (uint i = cols4; i < p.cols; i++) {\n"
"            float w = row[i]; a0 += w * x[i]; a1 += w * x1[i];\n"
"        }\n"
"    }\n"
"    a0 = simd_sum(a0); a1 = simd_sum(a1);\n"
"    if (lane == 0u) {\n"
"        if (p.add_mode) { out[r] += a0; out[p.out_stride + r] += a1; }\n"
"        else { out[r] = a0; out[p.out_stride + r] = a1; }\n"
"    }\n"
"}\n"
"\n"
"kernel void moe_q1_gu_m2(\n"
"    device const uchar    *exps [[buffer(0)]],\n"
"    device const float    *x    [[buffer(1)]],\n"
"    device float          *eg   [[buffer(2)]],\n"
"    constant MoeM2Params  &p    [[buffer(3)]],\n"
"    uint sg   [[simdgroup_index_in_threadgroup]],\n"
"    uint lane [[thread_index_in_simdgroup]],\n"
"    uint2 tg  [[threadgroup_position_in_grid]])\n"
"{\n"
"    uint ui = tg.y;\n"
"    uint r = tg.x * 4u + sg;\n"
"    uint out_rows = 2u * p.mi;\n"
"    if (ui >= p.n_items || r >= out_rows) return;\n"
"    uint mask = p.masks[ui];\n"
"    if (mask == 0u) return;\n"
"    device const B1G64 *row = (device const B1G64 *)(exps + p.eoffs[ui]) + (ulong)r * p.nb_h;\n"
"    if (mask == 3u) {\n"
"        device const float *x1 = x + p.x_stride;\n"
"        float a0 = 0.0f, a1 = 0.0f;\n"
"        for (uint bi = lane; bi < p.nb_h; bi += 32u) {\n"
"            float d = float(row[bi].d);\n"
"            device const uchar *bits = row[bi].bits;\n"
"            device const float4 *x4a = (device const float4 *)(x + bi * 64u);\n"
"            device const float4 *x4b = (device const float4 *)(x1 + bi * 64u);\n"
"            float s0acc = 0.0f, s1acc = 0.0f;\n"
"            for (uint b = 0; b < 8u; b++) {\n"
"                uchar m = bits[b];\n"
"                float4 s0 = select(float4(-1.0f), float4(1.0f), bool4(m & 1u, m & 2u, m & 4u, m & 8u));\n"
"                float4 s1 = select(float4(-1.0f), float4(1.0f), bool4(m & 16u, m & 32u, m & 64u, m & 128u));\n"
"                s0acc += dot(s0, x4a[b * 2u]) + dot(s1, x4a[b * 2u + 1u]);\n"
"                s1acc += dot(s0, x4b[b * 2u]) + dot(s1, x4b[b * 2u + 1u]);\n"
"            }\n"
"            a0 += d * s0acc; a1 += d * s1acc;\n"
"        }\n"
"        a0 = simd_sum(a0); a1 = simd_sum(a1);\n"
"        if (lane == 0u) { eg[(ui * 2u) * out_rows + r] = a0; eg[(ui * 2u + 1u) * out_rows + r] = a1; }\n"
"    } else {\n"
"        uint tok = (mask & 1u) ? 0u : 1u;\n"
"        float acc = eval_q1_row(row, p.nb_h, x + tok * p.x_stride, lane);\n"
"        if (lane == 0u) eg[(ui * 2u + tok) * out_rows + r] = acc;\n"
"    }\n"
"}\n"
"\n"
"kernel void moe_swiglu_m2(\n"
"    device const float   *eg [[buffer(0)]],\n"
"    device float         *eh [[buffer(1)]],\n"
"    constant MoeM2Params &p  [[buffer(2)]],\n"
"    uint2 gid [[thread_position_in_grid]])\n"
"{\n"
"    uint i = gid.x, ui = gid.y;\n"
"    if (ui >= p.n_items || i >= p.mi) return;\n"
"    uint mask = p.masks[ui];\n"
"    if (mask & 1u) {\n"
"        uint b = (ui * 2u) * 2u * p.mi;\n"
"        eh[(ui * 2u) * p.mi + i] = fast_silu(eg[b + i]) * eg[b + p.mi + i];\n"
"    }\n"
"    if (mask & 2u) {\n"
"        uint b = (ui * 2u + 1u) * 2u * p.mi;\n"
"        eh[(ui * 2u + 1u) * p.mi + i] = fast_silu(eg[b + i]) * eg[b + p.mi + i];\n"
"    }\n"
"}\n"
"\n"
"kernel void moe_q1_dn_m2_nb8(\n"
"    device const uchar    *exps [[buffer(0)]],\n"
"    device const float    *eh   [[buffer(1)]],\n"
"    device float          *edn  [[buffer(2)]],\n"
"    constant MoeM2Params  &p    [[buffer(3)]],\n"
"    uint sg   [[simdgroup_index_in_threadgroup]],\n"
"    uint lane [[thread_index_in_simdgroup]],\n"
"    uint2 tg  [[threadgroup_position_in_grid]])\n"
"{\n"
"    uint ui = tg.y;\n"
"    uint r = tg.x * 16u + sg * 4u + (lane >> 3u);\n"
"    uint bi = lane & 7u;\n"
"    if (ui >= p.n_items || r >= p.H) return;\n"
"    uint mask = p.masks[ui];\n"
"    if (mask == 0u) return;\n"
"    device const B1G64 *blk = (device const B1G64 *)(exps + p.eoffs[ui] + p.gu_bytes) + (ulong)r * 8u + bi;\n"
"    float d = float(blk->d);\n"
"    device const uchar *bits = blk->bits;\n"
"    if (mask == 3u) {\n"
"        device const float4 *x4a = (device const float4 *)(eh + (ui * 2u) * p.mi + bi * 64u);\n"
"        device const float4 *x4b = (device const float4 *)(eh + (ui * 2u + 1u) * p.mi + bi * 64u);\n"
"        float s0acc = 0.0f, s1acc = 0.0f;\n"
"        for (uint b = 0; b < 8u; b++) {\n"
"            uchar m = bits[b];\n"
"            float4 s0 = select(float4(-1.0f), float4(1.0f), bool4(m & 1u, m & 2u, m & 4u, m & 8u));\n"
"            float4 s1 = select(float4(-1.0f), float4(1.0f), bool4(m & 16u, m & 32u, m & 64u, m & 128u));\n"
"            s0acc += dot(s0, x4a[b * 2u]) + dot(s1, x4a[b * 2u + 1u]);\n"
"            s1acc += dot(s0, x4b[b * 2u]) + dot(s1, x4b[b * 2u + 1u]);\n"
"        }\n"
"        float a0 = d * s0acc, a1 = d * s1acc;\n"
"        a0 += simd_shuffle_xor(a0, 4u); a0 += simd_shuffle_xor(a0, 2u); a0 += simd_shuffle_xor(a0, 1u);\n"
"        a1 += simd_shuffle_xor(a1, 4u); a1 += simd_shuffle_xor(a1, 2u); a1 += simd_shuffle_xor(a1, 1u);\n"
"        if (bi == 0u) { edn[(ui * 2u) * p.H + r] = a0; edn[(ui * 2u + 1u) * p.H + r] = a1; }\n"
"    } else {\n"
"        uint tok = (mask & 1u) ? 0u : 1u;\n"
"        device const float4 *x4 = (device const float4 *)(eh + (ui * 2u + tok) * p.mi + bi * 64u);\n"
"        float sacc = 0.0f;\n"
"        for (uint b = 0; b < 8u; b++) {\n"
"            uchar m = bits[b];\n"
"            float4 s0 = select(float4(-1.0f), float4(1.0f), bool4(m & 1u, m & 2u, m & 4u, m & 8u));\n"
"            float4 s1 = select(float4(-1.0f), float4(1.0f), bool4(m & 16u, m & 32u, m & 64u, m & 128u));\n"
"            sacc += dot(s0, x4[b * 2u]) + dot(s1, x4[b * 2u + 1u]);\n"
"        }\n"
"        float acc = d * sacc;\n"
"        acc += simd_shuffle_xor(acc, 4u); acc += simd_shuffle_xor(acc, 2u); acc += simd_shuffle_xor(acc, 1u);\n"
"        if (bi == 0u) edn[(ui * 2u + tok) * p.H + r] = acc;\n"
"    }\n"
"}\n"
"\n"
"kernel void moe_q1_dn_m2(\n"
"    device const uchar    *exps [[buffer(0)]],\n"
"    device const float    *eh   [[buffer(1)]],\n"
"    device float          *edn  [[buffer(2)]],\n"
"    constant MoeM2Params  &p    [[buffer(3)]],\n"
"    uint sg   [[simdgroup_index_in_threadgroup]],\n"
"    uint lane [[thread_index_in_simdgroup]],\n"
"    uint2 tg  [[threadgroup_position_in_grid]])\n"
"{\n"
"    uint ui = tg.y;\n"
"    uint r = tg.x * 4u + sg;\n"
"    if (ui >= p.n_items || r >= p.H) return;\n"
"    uint mask = p.masks[ui];\n"
"    if (mask == 0u) return;\n"
"    device const B1G64 *row = (device const B1G64 *)(exps + p.eoffs[ui] + p.gu_bytes) + (ulong)r * p.nb_mi;\n"
"    if (mask & 1u) {\n"
"        float a0 = eval_q1_row(row, p.nb_mi, eh + (ui * 2u) * p.mi, lane);\n"
"        if (lane == 0u) edn[(ui * 2u) * p.H + r] = a0;\n"
"    }\n"
"    if (mask & 2u) {\n"
"        float a1 = eval_q1_row(row, p.nb_mi, eh + (ui * 2u + 1u) * p.mi, lane);\n"
"        if (lane == 0u) edn[(ui * 2u + 1u) * p.H + r] = a1;\n"
"    }\n"
"}\n"
"\n"
"kernel void moe_reduce_m2(\n"
"    device const float   *edn [[buffer(0)]],\n"
"    device float         *out [[buffer(1)]],\n"
"    constant MoeM2Params &p   [[buffer(2)]],\n"
"    uint i [[thread_position_in_grid]])\n"
"{\n"
"    if (i >= p.H) return;\n"
"    float sum0 = out[i], sum1 = out[p.out_stride + i];\n"
"    for (uint ui = 0; ui < p.n_items; ui++) {\n"
"        uint mask = p.masks[ui];\n"
"        if (mask & 1u) sum0 += p.w0[ui] * edn[(ui * 2u) * p.H + i];\n"
"        if (mask & 2u) sum1 += p.w1[ui] * edn[(ui * 2u + 1u) * p.H + i];\n"
"    }\n"
"    out[i] = sum0;\n"
"    out[p.out_stride + i] = sum1;\n"
"}\n";
static NSString *metal_shader_source(void) { return [NSString stringWithUTF8String:kMetalShadersC]; }

@interface Qw4MetalObj : NSObject {
@public
    id<MTLDevice>               dev;
    id<MTLCommandQueue>         queue;
    id                          residency_set;
    id<MTLComputePipelineState> p_mv_q4;
    id<MTLComputePipelineState> p_mv_q4_nb4;
    id<MTLComputePipelineState> p_mv_q4_nb8;
    id<MTLComputePipelineState> p_mv_fp16;
    id<MTLComputePipelineState> p_mv_fp16_tall;
    id<MTLComputePipelineState> p_mv_f32;
    id<MTLComputePipelineState> p_mv_q4_m2;
    id<MTLComputePipelineState> p_mv_q4_nb4_m2;
    id<MTLComputePipelineState> p_mv_q4_nb8_m2;
    id<MTLComputePipelineState> p_mv_fp16_m2;
    id<MTLComputePipelineState> p_mv_fp16_tall_m2;
    id<MTLComputePipelineState> p_mv_f32_m2;
    id<MTLComputePipelineState> p_moe_q1_gu;
    id<MTLComputePipelineState> p_moe_swiglu;
    id<MTLComputePipelineState> p_moe_q1_dn;
    id<MTLComputePipelineState> p_moe_q1_dn_nb8;
    id<MTLComputePipelineState> p_moe_reduce;
    id<MTLComputePipelineState> p_moe_q1_gu_m2;
    id<MTLComputePipelineState> p_moe_swiglu_m2;
    id<MTLComputePipelineState> p_moe_q1_dn_m2;
    id<MTLComputePipelineState> p_moe_q1_dn_nb8_m2;
    id<MTLComputePipelineState> p_moe_reduce_m2;
    id<MTLComputePipelineState> p_rmsnorm;
    id<MTLComputePipelineState> p_hc_silu;
    id<MTLComputePipelineState> p_hc_combine;
    id<MTLComputePipelineState> p_hc_inj_sig;
    id<MTLComputePipelineState> p_hc_inj_add;
    id<MTLComputePipelineState> p_dn_conv;
    id<MTLComputePipelineState> p_dn_step;
    id<MTLComputePipelineState> p_swiglu;
    id<MTLComputePipelineState> p_scale_sig;
    id<MTLComputePipelineState> p_router;
    id<MTLComputePipelineState> p_copy_f32;
    id<MTLComputePipelineState> p_add_bcast;

    id<MTLBuffer> buf_resident;
    uint64_t      res_delta;
    id<MTLBuffer> buf_experts;
    id<MTLBuffer> buf_dn_states;
    id<MTLBuffer> buf_dn_conv;
    id<MTLBuffer> buf_dn_snap;
    id<MTLBuffer> buf_conv_snap;

    uint32_t s_hcH, s_H, s_lr, s_hc, s_conv, s_vdim, s_nvh;
    uint32_t s_qsa_qg, s_qsa_kv, s_qsa_iqk, s_qsa_attn;
    uint32_t s_E, s_topk, s_si, s_1, s_V;

    id<MTLBuffer> buf_hyper;
    id<MTLBuffer> buf_norm;
    id<MTLBuffer> buf_mix;
    id<MTLBuffer> buf_out;
    id<MTLBuffer> buf_moe;
    id<MTLBuffer> buf_hc_low;
    id<MTLBuffer> buf_hc_up;
    id<MTLBuffer> buf_hc_inj;
    id<MTLBuffer> buf_dn_raw_qkv;
    id<MTLBuffer> buf_dn_qkv;
    id<MTLBuffer> buf_dn_z;
    id<MTLBuffer> buf_dn_a;
    id<MTLBuffer> buf_dn_b;
    id<MTLBuffer> buf_dn_core;
    id<MTLBuffer> buf_qsa_qg;
    id<MTLBuffer> buf_qsa_k;
    id<MTLBuffer> buf_qsa_v;
    id<MTLBuffer> buf_qsa_iqk;
    id<MTLBuffer> buf_qsa_attn;
    id<MTLBuffer> buf_moe_rprobs;
    id<MTLBuffer> buf_moe_top_ids;
    id<MTLBuffer> buf_moe_top_w;
    id<MTLBuffer> buf_moe_sg;
    id<MTLBuffer> buf_moe_su;
    id<MTLBuffer> buf_moe_shg;
    id<MTLBuffer> buf_moe_eg;
    id<MTLBuffer> buf_moe_eh;
    id<MTLBuffer> buf_moe_edn;
    id<MTLBuffer> buf_logits;
    id<MTLBuffer> buf_mtp_emb;
    id<MTLBuffer> buf_mtp_en;
}
@end

static inline uint32_t pad64(uint32_t n) { return (n + 63U) & ~63U; }

@implementation Qw4MetalObj
@end

static id<MTLComputePipelineState> mk_pso(id<MTLDevice> dev, id<MTLLibrary> lib, NSString *name) {
    NSError *err = nil;
    id<MTLFunction> fn = [lib newFunctionWithName:name];
    if (!fn) {
        fprintf(stderr, "[metal] Missing kernel %s\n", name.UTF8String);
        return nil;
    }
    id<MTLComputePipelineState> pso = [dev newComputePipelineStateWithFunction:fn error:&err];
    if (!pso) {
        fprintf(stderr, "[metal] PSO error %s: %s\n", name.UTF8String, err.localizedDescription.UTF8String);
    }
    return pso;
}

static inline id<MTLBuffer> mk_shared(id<MTLDevice> dev, size_t bytes) {
    if (bytes < 64) bytes = 64;
    return [dev newBufferWithLength:bytes
                          options:(MTLResourceStorageModeShared | MTLResourceHazardTrackingModeUntracked)];
}

static inline double mtl_now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e3 + (double)ts.tv_nsec * 1e-6;
}

int qw4_metal_init(Qw4Engine *e) {
    if (!e->resident_mmap_base || !e->exp_cache.pool) {
        fprintf(stderr, "[metal] Requires page-aligned mmap & aligned expert cache\n");
        return -1;
    }
    if (e->hdr.routed_quant_type != QW4_TYPE_Q1_G64) {
        fprintf(stderr, "[metal] Routed quant %u falls back to CPU\n", e->hdr.routed_quant_type);
        return -1;
    }
    @autoreleasepool {
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (!dev) return -1;
        NSError *err = nil;
        id<MTLLibrary> lib = [dev newLibraryWithSource:metal_shader_source() options:nil error:&err];
        if (!lib) {
            fprintf(stderr, "[metal] Shader compile failed: %s\n", err.localizedDescription.UTF8String);
            return -1;
        }

        Qw4MetalObj *c = [[Qw4MetalObj alloc] init];
        c->dev = dev;
        c->queue = [dev newCommandQueue];
        if (!c->queue) return -1;

        c->p_mv_q4           = mk_pso(dev, lib, @"mv_q4_g64");
        c->p_mv_q4_nb4       = mk_pso(dev, lib, @"mv_q4_g64_nb4");
        c->p_mv_q4_nb8       = mk_pso(dev, lib, @"mv_q4_g64_nb8");
        c->p_mv_fp16         = mk_pso(dev, lib, @"mv_fp16");
        c->p_mv_fp16_tall    = mk_pso(dev, lib, @"mv_fp16_tall");
        c->p_mv_f32          = mk_pso(dev, lib, @"mv_f32");
        c->p_mv_q4_m2        = mk_pso(dev, lib, @"mv_q4_g64_m2");
        c->p_mv_q4_nb4_m2    = mk_pso(dev, lib, @"mv_q4_g64_nb4_m2");
        c->p_mv_q4_nb8_m2    = mk_pso(dev, lib, @"mv_q4_g64_nb8_m2");
        c->p_mv_fp16_m2      = mk_pso(dev, lib, @"mv_fp16_m2");
        c->p_mv_fp16_tall_m2 = mk_pso(dev, lib, @"mv_fp16_tall_m2");
        c->p_mv_f32_m2       = mk_pso(dev, lib, @"mv_f32_m2");
        c->p_moe_q1_gu       = mk_pso(dev, lib, @"moe_q1_gate_up_batch");
        c->p_moe_swiglu      = mk_pso(dev, lib, @"moe_swiglu_batch");
        c->p_moe_q1_dn       = mk_pso(dev, lib, @"moe_q1_down_batch");
        c->p_moe_q1_dn_nb8   = mk_pso(dev, lib, @"moe_q1_down_batch_nb8");
        c->p_moe_reduce      = mk_pso(dev, lib, @"moe_reduce_weighted");
        c->p_moe_q1_gu_m2    = mk_pso(dev, lib, @"moe_q1_gu_m2");
        c->p_moe_swiglu_m2   = mk_pso(dev, lib, @"moe_swiglu_m2");
        c->p_moe_q1_dn_m2    = mk_pso(dev, lib, @"moe_q1_dn_m2");
        c->p_moe_q1_dn_nb8_m2 = mk_pso(dev, lib, @"moe_q1_dn_m2_nb8");
        c->p_moe_reduce_m2   = mk_pso(dev, lib, @"moe_reduce_m2");
        c->p_rmsnorm         = mk_pso(dev, lib, @"rmsnorm_1pw");
        c->p_hc_silu         = mk_pso(dev, lib, @"hc_silu_div");
        c->p_hc_combine      = mk_pso(dev, lib, @"hc_sigmoid_combine");
        c->p_hc_inj_sig      = mk_pso(dev, lib, @"hc_inj_weights_sig");
        c->p_hc_inj_add      = mk_pso(dev, lib, @"hc_inj_add");
        c->p_dn_conv         = mk_pso(dev, lib, @"deltanet_conv1d_silu");
        c->p_dn_step         = mk_pso(dev, lib, @"deltanet_step_and_norm");
        c->p_swiglu          = mk_pso(dev, lib, @"swiglu_mul");
        c->p_scale_sig       = mk_pso(dev, lib, @"scale_by_sigmoid");
        c->p_router          = mk_pso(dev, lib, @"router_softmax_topk");
        c->p_copy_f32        = mk_pso(dev, lib, @"copy_f32");
        c->p_add_bcast       = mk_pso(dev, lib, @"add_vec_broadcast");

        const MTLResourceOptions untracked_opts =
            MTLResourceStorageModeShared | MTLResourceHazardTrackingModeUntracked;
        /* Pre-fault every page of zero-copy buffers before binding MTLResidencySet */
        volatile uint8_t fault_sink = 0;
        const uint8_t *rp = (const uint8_t *)e->resident_mmap_base;
        for (size_t off = 0; off < e->resident_mmap_len; off += 16384ULL) {
            fault_sink ^= rp[off];
        }
        (void)fault_sink;
        size_t exp_len = e->exp_pool_alloc_bytes ? e->exp_pool_alloc_bytes : e->exp_cache.pool_bytes;
        volatile uint8_t *ep = (volatile uint8_t *)e->exp_cache.pool;
        for (size_t off = 0; off < exp_len; off += 16384ULL) ep[off] ^= 0;
        if (e->dn_state_pool && e->dn_state_pool_bytes > 0) {
            volatile uint8_t *dp = (volatile uint8_t *)e->dn_state_pool;
            for (size_t off = 0; off < e->dn_state_pool_bytes; off += 16384ULL) dp[off] ^= 0;
        }
        if (e->dn_conv_pool && e->dn_conv_pool_bytes > 0) {
            volatile uint8_t *cp = (volatile uint8_t *)e->dn_conv_pool;
            for (size_t off = 0; off < e->dn_conv_pool_bytes; off += 16384ULL) cp[off] ^= 0;
        }
        size_t res_len_aligned = (e->resident_mmap_len + 16383ULL) & ~16383ULL;
        c->buf_resident = [dev newBufferWithBytesNoCopy:e->resident_mmap_base
                                                 length:res_len_aligned
                                                options:untracked_opts
                                            deallocator:nil];
        if (!c->buf_resident) {
            c->buf_resident = [dev newBufferWithBytesNoCopy:e->resident_mmap_base
                                                     length:e->resident_mmap_len
                                                    options:untracked_opts
                                                deallocator:nil];
        }
        c->res_delta = (uint64_t)(e->resident_buf - e->resident_mmap_base);

        c->buf_experts = [dev newBufferWithBytesNoCopy:e->exp_cache.pool
                                                length:exp_len
                                               options:untracked_opts
                                           deallocator:nil];
        if (e->dn_state_pool && e->dn_state_pool_bytes > 0) {
            c->buf_dn_states = [dev newBufferWithBytesNoCopy:e->dn_state_pool
                                                      length:e->dn_state_pool_bytes
                                                     options:untracked_opts
                                                 deallocator:nil];
        }
        if (e->dn_conv_pool && e->dn_conv_pool_bytes > 0) {
            c->buf_dn_conv = [dev newBufferWithBytesNoCopy:e->dn_conv_pool
                                                    length:e->dn_conv_pool_bytes
                                                   options:untracked_opts
                                               deallocator:nil];
        }
        if (!c->buf_resident || !c->buf_experts ||
            !c->p_mv_q4 || !c->p_moe_q1_gu || !c->p_dn_step) {
            fprintf(stderr, "[metal] Failed binding zero-copy buffers or pipelines\n");
            return -1;
        }

        const uint32_t H = e->hdr.hidden_size;
        const uint32_t hcH = e->hdr.hc_count * H;
        const uint32_t lr = e->hdr.hc_lowrank;
        const uint32_t conv_dim = e->hdr.linear_num_key_heads * e->hdr.linear_key_head_dim * 2U +
                                  e->hdr.linear_num_value_heads * e->hdr.linear_value_head_dim;
        const uint32_t vdim = e->hdr.linear_num_value_heads * e->hdr.linear_value_head_dim;
        const uint32_t nvh = e->hdr.linear_num_value_heads;
        const uint32_t nh = e->hdr.num_attention_heads;
        const uint32_t nkv = e->hdr.num_key_value_heads;
        const uint32_t hd = e->hdr.head_dim;
        const uint32_t iqk_len = e->hdr.indexer_n_heads * e->hdr.indexer_head_dim +
                                 e->hdr.indexer_kv_heads * e->hdr.indexer_head_dim;
        const uint32_t topk = e->hdr.num_experts_per_tok;

        c->s_hcH      = pad64(hcH);
        c->s_H        = pad64(H);
        c->s_lr       = pad64(lr);
        c->s_hc       = pad64(e->hdr.hc_count);
        c->s_conv     = pad64(conv_dim);
        c->s_vdim     = pad64(vdim);
        c->s_nvh      = pad64(nvh);
        c->s_qsa_qg   = pad64(nh * hd * 2U);
        c->s_qsa_kv   = pad64(nkv * hd);
        c->s_qsa_iqk  = pad64(iqk_len);
        c->s_qsa_attn = pad64(nh * hd);
        c->s_E        = pad64(e->hdr.num_experts);
        c->s_topk     = pad64(topk);
        c->s_si       = pad64(e->hdr.shared_expert_intermediate_size);
        c->s_1        = 64U;
        c->s_V        = pad64(e->hdr.vocab_size);

        c->buf_hyper       = mk_shared(dev, 2ULL * c->s_hcH * sizeof(float));
        c->buf_norm        = mk_shared(dev, 2ULL * c->s_hcH * sizeof(float));
        c->buf_mix         = mk_shared(dev, 2ULL * c->s_H * sizeof(float));
        c->buf_out         = mk_shared(dev, 2ULL * c->s_H * sizeof(float));
        c->buf_moe         = mk_shared(dev, 2ULL * c->s_H * sizeof(float));
        c->buf_hc_low      = mk_shared(dev, 2ULL * c->s_lr * sizeof(float));
        c->buf_hc_up       = mk_shared(dev, 2ULL * c->s_hcH * sizeof(float));
        c->buf_hc_inj      = mk_shared(dev, 2ULL * c->s_hc * sizeof(float));
        c->buf_dn_raw_qkv  = mk_shared(dev, 2ULL * c->s_conv * sizeof(float));
        c->buf_dn_qkv      = mk_shared(dev, 2ULL * c->s_conv * sizeof(float));
        c->buf_dn_z        = mk_shared(dev, 2ULL * c->s_vdim * sizeof(float));
        c->buf_dn_a        = mk_shared(dev, 2ULL * c->s_nvh * sizeof(float));
        c->buf_dn_b        = mk_shared(dev, 2ULL * c->s_nvh * sizeof(float));
        c->buf_dn_core     = mk_shared(dev, 2ULL * c->s_vdim * sizeof(float));
        c->buf_qsa_qg      = mk_shared(dev, 2ULL * c->s_qsa_qg * sizeof(float));
        c->buf_qsa_k       = mk_shared(dev, 2ULL * c->s_qsa_kv * sizeof(float));
        c->buf_qsa_v       = mk_shared(dev, 2ULL * c->s_qsa_kv * sizeof(float));
        c->buf_qsa_iqk     = mk_shared(dev, 2ULL * c->s_qsa_iqk * sizeof(float));
        c->buf_qsa_attn    = mk_shared(dev, 2ULL * c->s_qsa_attn * sizeof(float));
        c->buf_moe_rprobs  = mk_shared(dev, 2ULL * c->s_E * sizeof(float));
        c->buf_moe_top_ids = mk_shared(dev, 2ULL * c->s_topk * sizeof(int32_t));
        c->buf_moe_top_w   = mk_shared(dev, 2ULL * c->s_topk * sizeof(float));
        c->buf_moe_sg      = mk_shared(dev, 2ULL * c->s_si * sizeof(float));
        c->buf_moe_su      = mk_shared(dev, 2ULL * c->s_si * sizeof(float));
        c->buf_moe_shg     = mk_shared(dev, 2ULL * c->s_1 * sizeof(float));
        c->buf_moe_eg      = mk_shared(dev, 32ULL * e->hdr.moe_intermediate_size * 2U * sizeof(float));
        c->buf_moe_eh      = mk_shared(dev, 32ULL * e->hdr.moe_intermediate_size * sizeof(float));
        c->buf_moe_edn     = mk_shared(dev, 32ULL * H * sizeof(float));
        c->buf_logits      = mk_shared(dev, 2ULL * c->s_V * sizeof(float));
        c->buf_mtp_emb     = mk_shared(dev, (size_t)c->s_H * sizeof(float));
        c->buf_mtp_en      = mk_shared(dev, (size_t)c->s_H * sizeof(float));

        if (e->hdr.mtp_enabled && e->dn_state_pool_bytes > 0) {
            c->buf_dn_snap = mk_shared(dev, e->dn_state_pool_bytes);
            if (c->buf_dn_snap) memset(c->buf_dn_snap.contents, 0, e->dn_state_pool_bytes);
        }
        if (e->hdr.mtp_enabled && e->dn_conv_pool_bytes > 0) {
            c->buf_conv_snap = mk_shared(dev, e->dn_conv_pool_bytes);
            if (c->buf_conv_snap) memset(c->buf_conv_snap.contents, 0, e->dn_conv_pool_bytes);
        }

        if (@available(macOS 15.0, *)) {
            MTLResidencySetDescriptor *rdesc = [[MTLResidencySetDescriptor alloc] init];
            rdesc.initialCapacity = 42;
            NSError *rerr = nil;
            id<MTLResidencySet> rs = [dev newResidencySetWithDescriptor:rdesc error:&rerr];
            if (rs) {
                id<MTLAllocation> allocs[] = {
                    c->buf_resident, c->buf_experts, c->buf_dn_states, c->buf_dn_conv,
                    c->buf_dn_snap, c->buf_conv_snap,
                    c->buf_hyper, c->buf_norm, c->buf_mix, c->buf_out, c->buf_moe,
                    c->buf_hc_low, c->buf_hc_up, c->buf_hc_inj,
                    c->buf_dn_raw_qkv, c->buf_dn_qkv, c->buf_dn_z, c->buf_dn_a, c->buf_dn_b, c->buf_dn_core,
                    c->buf_qsa_qg, c->buf_qsa_k, c->buf_qsa_v, c->buf_qsa_iqk, c->buf_qsa_attn,
                    c->buf_moe_rprobs, c->buf_moe_top_ids, c->buf_moe_top_w,
                    c->buf_moe_sg, c->buf_moe_su, c->buf_moe_shg,
                    c->buf_moe_eg, c->buf_moe_eh, c->buf_moe_edn, c->buf_logits,
                    c->buf_mtp_emb, c->buf_mtp_en
                };
                for (size_t ai = 0; ai < sizeof(allocs) / sizeof(allocs[0]); ai++) {
                    if (allocs[ai]) [rs addAllocation:allocs[ai]];
                }
                [rs commit];
                [rs requestResidency];
                [c->queue addResidencySet:rs];
                c->residency_set = rs;
            }
        }

        e->metal_ctx = (void *)CFBridgingRetain(c);
        e->metal_active = 1;
        fprintf(stderr, "[metal] Active on %s (zero-copy resident=%.1f MB, experts=%.1f MB)\n",
                dev.name.UTF8String, (double)res_len_aligned / 1e6, (double)exp_len / 1e6);
    }
    return 0;
}

void qw4_metal_free(Qw4Engine *e) {
    if (!e->metal_ctx) return;
    @autoreleasepool {
        Qw4MetalObj *c = (__bridge Qw4MetalObj *)e->metal_ctx;
        if (@available(macOS 15.0, *)) {
            if (c->residency_set) {
                id<MTLResidencySet> rs = (id<MTLResidencySet>)c->residency_set;
                [c->queue removeResidencySet:rs];
                [rs endResidency];
                c->residency_set = nil;
            }
        }
        CFBridgingRelease(e->metal_ctx);
    }
    e->metal_ctx = NULL;
    e->metal_active = 0;
}

static inline void enc_matvec_off(id<MTLComputeCommandEncoder> enc, Qw4MetalObj *c,
                                  const Qw4TensorRef *w, id<MTLBuffer> bx, size_t x_off,
                                  id<MTLBuffer> bout, size_t out_off,
                                  uint32_t rows, uint32_t cols, uint32_t add_mode) {
    uint32_t nb = (cols + 63U) / 64U;
    MvParams p = { c->res_delta + w->meta.offset, rows, cols, nb, add_mode };
    id<MTLComputePipelineState> pso = c->p_mv_fp16;
    MTLSize grid = MTLSizeMake((rows + 3U) / 4U, 1, 1);
    MTLSize tpg  = MTLSizeMake(128, 1, 1);
    if (w->meta.dtype == QW4_TYPE_Q4_G64) {
        if (cols == 256U && c->p_mv_q4_nb4) {
            pso = c->p_mv_q4_nb4;
            grid = MTLSizeMake((rows + 31U) / 32U, 1, 1);
        } else if (cols == 512U && c->p_mv_q4_nb8) {
            pso = c->p_mv_q4_nb8;
            grid = MTLSizeMake((rows + 15U) / 16U, 1, 1);
        } else {
            pso = c->p_mv_q4;
        }
    } else if (w->meta.dtype == QW4_TYPE_F32) {
        pso = c->p_mv_f32;
    } else if (rows <= 256U && cols >= 512U && c->p_mv_fp16_tall) {
        pso = c->p_mv_fp16_tall;
        grid = MTLSizeMake(rows, 1, 1);
        tpg  = MTLSizeMake(256, 1, 1);
    }
    [enc setComputePipelineState:pso];
    [enc setBuffer:c->buf_resident offset:0 atIndex:0];
    [enc setBuffer:bx offset:x_off atIndex:1];
    [enc setBuffer:bout offset:out_off atIndex:2];
    [enc setBytes:&p length:sizeof(p) atIndex:3];
    [enc dispatchThreadgroups:grid threadsPerThreadgroup:tpg];
}

static inline void enc_matvec(id<MTLComputeCommandEncoder> enc, Qw4MetalObj *c,
                              const Qw4TensorRef *w, id<MTLBuffer> bx, id<MTLBuffer> bout,
                              uint32_t rows, uint32_t cols, uint32_t add_mode) {
    enc_matvec_off(enc, c, w, bx, 0, bout, 0, rows, cols, add_mode);
}

static inline void enc_matvec_m2(id<MTLComputeCommandEncoder> enc, Qw4MetalObj *c,
                                 const Qw4TensorRef *w, id<MTLBuffer> bx, uint32_t x_stride,
                                 id<MTLBuffer> bout, uint32_t out_stride,
                                 uint32_t rows, uint32_t cols, uint32_t add_mode) {
    uint32_t nb = (cols + 63U) / 64U;
    MvM2Params p = { c->res_delta + w->meta.offset, rows, cols, nb, x_stride, out_stride, add_mode, 0U };
    id<MTLComputePipelineState> pso = c->p_mv_fp16_m2;
    MTLSize grid = MTLSizeMake((rows + 3U) / 4U, 1, 1);
    MTLSize tpg  = MTLSizeMake(128, 1, 1);
    if (w->meta.dtype == QW4_TYPE_Q4_G64) {
        if (cols == 256U && c->p_mv_q4_nb4_m2) {
            pso = c->p_mv_q4_nb4_m2;
            grid = MTLSizeMake((rows + 31U) / 32U, 1, 1);
        } else if (cols == 512U && c->p_mv_q4_nb8_m2) {
            pso = c->p_mv_q4_nb8_m2;
            grid = MTLSizeMake((rows + 15U) / 16U, 1, 1);
        } else {
            pso = c->p_mv_q4_m2;
        }
    } else if (w->meta.dtype == QW4_TYPE_F32) {
        pso = c->p_mv_f32_m2;
    } else if (rows <= 256U && cols >= 512U && c->p_mv_fp16_tall_m2) {
        pso = c->p_mv_fp16_tall_m2;
        grid = MTLSizeMake(rows, 1, 1);
        tpg  = MTLSizeMake(256, 1, 1);
    }
    [enc setComputePipelineState:pso];
    [enc setBuffer:c->buf_resident offset:0 atIndex:0];
    [enc setBuffer:bx offset:0 atIndex:1];
    [enc setBuffer:bout offset:0 atIndex:2];
    [enc setBytes:&p length:sizeof(p) atIndex:3];
    [enc dispatchThreadgroups:grid threadsPerThreadgroup:tpg];
}

static inline void enc_copy_f32(id<MTLComputeCommandEncoder> enc, Qw4MetalObj *c,
                                id<MTLBuffer> src, uint64_t src_off_f,
                                id<MTLBuffer> dst, uint64_t dst_off_f, uint32_t count) {
    if (count == 0) return;
    CopyParams p = { src_off_f, dst_off_f, count, 0U };
    [enc setComputePipelineState:c->p_copy_f32];
    [enc setBuffer:src offset:0 atIndex:0];
    [enc setBuffer:dst offset:0 atIndex:1];
    [enc setBytes:&p length:sizeof(p) atIndex:2];
    [enc dispatchThreads:MTLSizeMake(count, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

static inline void enc_rmsnorm(id<MTLComputeCommandEncoder> enc, Qw4MetalObj *c,
                               const Qw4TensorRef *w, id<MTLBuffer> bx, id<MTLBuffer> bout,
                               uint32_t total_len, uint32_t group_size, float eps) {
    RmsParams p = { c->res_delta + w->meta.offset, total_len, group_size, w->meta.dtype, eps };
    uint32_t groups = total_len / group_size;
    [enc setComputePipelineState:c->p_rmsnorm];
    [enc setBuffer:bx offset:0 atIndex:0];
    [enc setBuffer:c->buf_resident offset:0 atIndex:1];
    [enc setBuffer:bout offset:0 atIndex:2];
    [enc setBytes:&p length:sizeof(p) atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake(groups, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

static void enc_gated_residual_l(id<MTLComputeCommandEncoder> enc, Qw4MetalObj *c, const Qw4Engine *e,
                                 int is_mixer, int is_mtp, int layer, int is_mlp, int use_combine) {
    const uint32_t H = e->hdr.hidden_size;
    const uint32_t hc = e->hdr.hc_count;
    const uint32_t hcH = hc * H;
    const uint32_t lr = e->hdr.hc_lowrank;

    const Qw4TensorRef *t_norm = NULL, *t_down = NULL, *t_up = NULL, *t_inj = NULL;
    if (is_mixer == 1) {
        t_norm = e->ref_hc_norm;
        t_down = e->ref_hc_down;
        t_up   = e->ref_hc_up;
    } else if (is_mixer == 2) {
        t_norm = e->ref_mtp_hc_norm;
        t_down = e->ref_mtp_hc_down;
        t_up   = e->ref_mtp_hc_up;
    } else {
        uint32_t gl = is_mtp ? e->hdr.num_hidden_layers : (uint32_t)layer;
        t_norm = e->ref_layer_ptrs[gl][is_mlp ? MLR_MLP_HC_NORM : MLR_ATTN_HC_NORM];
        t_down = e->ref_layer_ptrs[gl][is_mlp ? MLR_MLP_HC_DOWN : MLR_ATTN_HC_DOWN];
        t_up   = e->ref_layer_ptrs[gl][is_mlp ? MLR_MLP_HC_UP   : MLR_ATTN_HC_UP];
        if (use_combine) t_inj = e->ref_layer_ptrs[gl][is_mlp ? MLR_MLP_HC_INJ : MLR_ATTN_HC_INJ];
    }

    enc_rmsnorm(enc, c, t_norm, c->buf_hyper, c->buf_norm, hcH, H, e->hdr.rms_norm_eps);
    enc_matvec(enc, c, t_down, c->buf_norm, c->buf_hc_low, lr, hcH, 0);

    float inv_hc = 1.0f / (float)hc;
    [enc setComputePipelineState:c->p_hc_silu];
    [enc setBuffer:c->buf_hc_low offset:0 atIndex:0];
    [enc setBytes:&lr length:sizeof(lr) atIndex:1];
    [enc setBytes:&inv_hc length:sizeof(inv_hc) atIndex:2];
    [enc dispatchThreads:MTLSizeMake(lr, 1, 1) threadsPerThreadgroup:MTLSizeMake(lr < 256 ? lr : 256, 1, 1)];

    enc_matvec(enc, c, t_up, c->buf_hc_low, c->buf_hc_up, hcH, lr, 0);

    [enc setComputePipelineState:c->p_hc_combine];
    [enc setBuffer:c->buf_hc_up offset:0 atIndex:0];
    [enc setBuffer:c->buf_norm offset:0 atIndex:1];
    [enc setBuffer:c->buf_mix offset:0 atIndex:2];
    [enc setBytes:&H length:sizeof(H) atIndex:3];
    [enc setBytes:&hc length:sizeof(hc) atIndex:4];
    [enc dispatchThreads:MTLSizeMake(H, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

    if (use_combine && t_inj) {
        enc_matvec(enc, c, t_inj, c->buf_norm, c->buf_hc_inj, hc, hcH, 0);
        [enc setComputePipelineState:c->p_hc_inj_sig];
        [enc setBuffer:c->buf_hc_inj offset:0 atIndex:0];
        [enc setBytes:&hc length:sizeof(hc) atIndex:1];
        [enc dispatchThreads:MTLSizeMake(hc, 1, 1) threadsPerThreadgroup:MTLSizeMake(hc, 1, 1)];
    }
}

static void enc_gated_residual(id<MTLComputeCommandEncoder> enc, Qw4MetalObj *c, const Qw4Engine *e,
                               int is_mixer, int layer, int is_mlp, int use_combine) {
    enc_gated_residual_l(enc, c, e, is_mixer, 0, layer, is_mlp, use_combine);
}

static void enc_gated_residual_m2(id<MTLComputeCommandEncoder> enc, Qw4MetalObj *c, const Qw4Engine *e,
                                  int is_mixer, int layer, int is_mlp, int use_combine) {
    const uint32_t H = e->hdr.hidden_size;
    const uint32_t hc = e->hdr.hc_count;
    const uint32_t hcH = hc * H;
    const uint32_t lr = e->hdr.hc_lowrank;

    const Qw4TensorRef *t_norm = NULL, *t_down = NULL, *t_up = NULL, *t_inj = NULL;
    if (is_mixer) {
        t_norm = e->ref_hc_norm;
        t_down = e->ref_hc_down;
        t_up   = e->ref_hc_up;
    } else {
        t_norm = e->ref_layer_ptrs[layer][is_mlp ? MLR_MLP_HC_NORM : MLR_ATTN_HC_NORM];
        t_down = e->ref_layer_ptrs[layer][is_mlp ? MLR_MLP_HC_DOWN : MLR_ATTN_HC_DOWN];
        t_up   = e->ref_layer_ptrs[layer][is_mlp ? MLR_MLP_HC_UP   : MLR_ATTN_HC_UP];
        if (use_combine) t_inj = e->ref_layer_ptrs[layer][is_mlp ? MLR_MLP_HC_INJ : MLR_ATTN_HC_INJ];
    }

    RmsParams rp = { c->res_delta + t_norm->meta.offset, hcH, H, t_norm->meta.dtype, e->hdr.rms_norm_eps };
    uint32_t groups = hc;
    for (int m = 0; m < 2; m++) {
        [enc setComputePipelineState:c->p_rmsnorm];
        [enc setBuffer:c->buf_hyper offset:(size_t)m * c->s_hcH * 4ULL atIndex:0];
        [enc setBuffer:c->buf_resident offset:0 atIndex:1];
        [enc setBuffer:c->buf_norm offset:(size_t)m * c->s_hcH * 4ULL atIndex:2];
        [enc setBytes:&rp length:sizeof(rp) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(groups, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }

    enc_matvec_m2(enc, c, t_down, c->buf_norm, c->s_hcH, c->buf_hc_low, c->s_lr, lr, hcH, 0);

    float inv_hc = 1.0f / (float)hc;
    for (int m = 0; m < 2; m++) {
        [enc setComputePipelineState:c->p_hc_silu];
        [enc setBuffer:c->buf_hc_low offset:(size_t)m * c->s_lr * 4ULL atIndex:0];
        [enc setBytes:&lr length:sizeof(lr) atIndex:1];
        [enc setBytes:&inv_hc length:sizeof(inv_hc) atIndex:2];
        [enc dispatchThreads:MTLSizeMake(lr, 1, 1) threadsPerThreadgroup:MTLSizeMake(lr < 256 ? lr : 256, 1, 1)];
    }

    enc_matvec_m2(enc, c, t_up, c->buf_hc_low, c->s_lr, c->buf_hc_up, c->s_hcH, hcH, lr, 0);

    for (int m = 0; m < 2; m++) {
        [enc setComputePipelineState:c->p_hc_combine];
        [enc setBuffer:c->buf_hc_up offset:(size_t)m * c->s_hcH * 4ULL atIndex:0];
        [enc setBuffer:c->buf_norm offset:(size_t)m * c->s_hcH * 4ULL atIndex:1];
        [enc setBuffer:c->buf_mix offset:(size_t)m * c->s_H * 4ULL atIndex:2];
        [enc setBytes:&H length:sizeof(H) atIndex:3];
        [enc setBytes:&hc length:sizeof(hc) atIndex:4];
        [enc dispatchThreads:MTLSizeMake(H, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }

    if (use_combine && t_inj) {
        enc_matvec_m2(enc, c, t_inj, c->buf_norm, c->s_hcH, c->buf_hc_inj, c->s_hc, hc, hcH, 0);
        for (int m = 0; m < 2; m++) {
            [enc setComputePipelineState:c->p_hc_inj_sig];
            [enc setBuffer:c->buf_hc_inj offset:(size_t)m * c->s_hc * 4ULL atIndex:0];
            [enc setBytes:&hc length:sizeof(hc) atIndex:1];
            [enc dispatchThreads:MTLSizeMake(hc, 1, 1) threadsPerThreadgroup:MTLSizeMake(hc, 1, 1)];
        }
    }
}

static inline void enc_inj_add(id<MTLComputeCommandEncoder> enc, Qw4MetalObj *c, const Qw4Engine *e,
                               id<MTLBuffer> bout) {
    uint32_t H = e->hdr.hidden_size;
    uint32_t hc = e->hdr.hc_count;
    uint32_t total = hc * H;
    [enc setComputePipelineState:c->p_hc_inj_add];
    [enc setBuffer:c->buf_hyper offset:0 atIndex:0];
    [enc setBuffer:bout offset:0 atIndex:1];
    [enc setBuffer:c->buf_hc_inj offset:0 atIndex:2];
    [enc setBytes:&H length:sizeof(H) atIndex:3];
    [enc setBytes:&hc length:sizeof(hc) atIndex:4];
    [enc dispatchThreads:MTLSizeMake(total, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

static void enc_deltanet(id<MTLComputeCommandEncoder> enc, Qw4MetalObj *c, const Qw4Engine *e, int layer) {
    const uint32_t H = e->hdr.hidden_size;
    const uint32_t nkh = e->hdr.linear_num_key_heads;
    const uint32_t nvh = e->hdr.linear_num_value_heads;
    const uint32_t dk  = e->hdr.linear_key_head_dim;
    const uint32_t dv  = e->hdr.linear_value_head_dim;
    const uint32_t conv_dim = nkh * dk * 2U + nvh * dv;
    const uint32_t vdim = nvh * dv;
    const uint32_t K = e->hdr.linear_conv_kernel_dim;

    const Qw4TensorRef *w_qkv  = e->ref_layer_ptrs[layer][MLR_LIN_QKV];
    const Qw4TensorRef *w_z    = e->ref_layer_ptrs[layer][MLR_LIN_Z];
    const Qw4TensorRef *w_a    = e->ref_layer_ptrs[layer][MLR_LIN_A];
    const Qw4TensorRef *w_b    = e->ref_layer_ptrs[layer][MLR_LIN_B];
    const Qw4TensorRef *w_conv = e->ref_layer_ptrs[layer][MLR_LIN_CONV];
    const Qw4TensorRef *w_alog = e->ref_layer_ptrs[layer][MLR_LIN_ALOG];
    const Qw4TensorRef *w_dt   = e->ref_layer_ptrs[layer][MLR_LIN_DT];
    const Qw4TensorRef *w_norm = e->ref_layer_ptrs[layer][MLR_LIN_NORM];
    const Qw4TensorRef *w_out  = e->ref_layer_ptrs[layer][MLR_LIN_OUT];

    enc_matvec(enc, c, w_qkv, c->buf_mix, c->buf_dn_raw_qkv, conv_dim, H, 0);
    enc_matvec(enc, c, w_z,   c->buf_mix, c->buf_dn_z,       vdim,     H, 0);
    enc_matvec(enc, c, w_a,   c->buf_mix, c->buf_dn_a,       nvh,      H, 0);
    enc_matvec(enc, c, w_b,   c->buf_mix, c->buf_dn_b,       nvh,      H, 0);

    DnConvParams cp = {
        c->res_delta + w_conv->meta.offset,
        (uint64_t)e->dn_conv_offs[layer],
        w_conv->meta.dtype, conv_dim, K
    };
    [enc setComputePipelineState:c->p_dn_conv];
    [enc setBuffer:c->buf_dn_raw_qkv offset:0 atIndex:0];
    [enc setBuffer:c->buf_resident offset:0 atIndex:1];
    [enc setBuffer:c->buf_dn_conv offset:0 atIndex:2];
    [enc setBuffer:c->buf_dn_qkv offset:0 atIndex:3];
    [enc setBytes:&cp length:sizeof(cp) atIndex:4];
    [enc dispatchThreads:MTLSizeMake(conv_dim, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

    DnStepParams sp = {
        c->res_delta + w_alog->meta.offset,
        c->res_delta + w_dt->meta.offset,
        c->res_delta + w_norm->meta.offset,
        (uint64_t)e->dn_state_offs[layer],
        w_alog->meta.dtype, w_dt->meta.dtype, w_norm->meta.dtype,
        nvh, nvh / nkh, dk, dv, 1.0f / sqrtf((float)dk), e->hdr.rms_norm_eps
    };
    [enc setComputePipelineState:c->p_dn_step];
    [enc setBuffer:c->buf_dn_qkv offset:0 atIndex:0];
    [enc setBuffer:c->buf_dn_z offset:0 atIndex:1];
    [enc setBuffer:c->buf_dn_a offset:0 atIndex:2];
    [enc setBuffer:c->buf_dn_b offset:0 atIndex:3];
    [enc setBuffer:c->buf_resident offset:0 atIndex:4];
    [enc setBuffer:c->buf_dn_states offset:0 atIndex:5];
    [enc setBuffer:c->buf_dn_core offset:0 atIndex:6];
    [enc setBytes:&sp length:sizeof(sp) atIndex:7];
    [enc dispatchThreadgroups:MTLSizeMake(nvh, 1, 1) threadsPerThreadgroup:MTLSizeMake(dv, 1, 1)];

    enc_matvec(enc, c, w_out, c->buf_dn_core, c->buf_out, H, vdim, 0);
}

static void enc_deltanet_m2(id<MTLComputeCommandEncoder> enc, Qw4MetalObj *c, const Qw4Engine *e, int layer) {
    const uint32_t H = e->hdr.hidden_size;
    const uint32_t nkh = e->hdr.linear_num_key_heads;
    const uint32_t nvh = e->hdr.linear_num_value_heads;
    const uint32_t dk  = e->hdr.linear_key_head_dim;
    const uint32_t dv  = e->hdr.linear_value_head_dim;
    const uint32_t conv_dim = nkh * dk * 2U + nvh * dv;
    const uint32_t vdim = nvh * dv;
    const uint32_t K = e->hdr.linear_conv_kernel_dim;
    const uint32_t hist_k = (K > 1U) ? (K - 1U) : 0U;

    const Qw4TensorRef *w_qkv  = e->ref_layer_ptrs[layer][MLR_LIN_QKV];
    const Qw4TensorRef *w_z    = e->ref_layer_ptrs[layer][MLR_LIN_Z];
    const Qw4TensorRef *w_a    = e->ref_layer_ptrs[layer][MLR_LIN_A];
    const Qw4TensorRef *w_b    = e->ref_layer_ptrs[layer][MLR_LIN_B];
    const Qw4TensorRef *w_conv = e->ref_layer_ptrs[layer][MLR_LIN_CONV];
    const Qw4TensorRef *w_alog = e->ref_layer_ptrs[layer][MLR_LIN_ALOG];
    const Qw4TensorRef *w_dt   = e->ref_layer_ptrs[layer][MLR_LIN_DT];
    const Qw4TensorRef *w_norm = e->ref_layer_ptrs[layer][MLR_LIN_NORM];
    const Qw4TensorRef *w_out  = e->ref_layer_ptrs[layer][MLR_LIN_OUT];

    enc_matvec_m2(enc, c, w_qkv, c->buf_mix, c->s_H, c->buf_dn_raw_qkv, c->s_conv, conv_dim, H, 0);
    enc_matvec_m2(enc, c, w_z,   c->buf_mix, c->s_H, c->buf_dn_z,       c->s_vdim, vdim,     H, 0);
    enc_matvec_m2(enc, c, w_a,   c->buf_mix, c->s_H, c->buf_dn_a,       c->s_nvh,  nvh,      H, 0);
    enc_matvec_m2(enc, c, w_b,   c->buf_mix, c->s_H, c->buf_dn_b,       c->s_nvh,  nvh,      H, 0);

    DnConvParams cp = {
        c->res_delta + w_conv->meta.offset, (uint64_t)e->dn_conv_offs[layer], w_conv->meta.dtype, conv_dim, K
    };
    DnStepParams sp = {
        c->res_delta + w_alog->meta.offset, c->res_delta + w_dt->meta.offset, c->res_delta + w_norm->meta.offset,
        (uint64_t)e->dn_state_offs[layer], w_alog->meta.dtype, w_dt->meta.dtype, w_norm->meta.dtype,
        nvh, nvh / nkh, dk, dv, 1.0f / sqrtf((float)dk), e->hdr.rms_norm_eps
    };

    /* Token 0 conv + recurrent update */
    [enc setComputePipelineState:c->p_dn_conv];
    [enc setBuffer:c->buf_dn_raw_qkv offset:0 atIndex:0];
    [enc setBuffer:c->buf_resident offset:0 atIndex:1];
    [enc setBuffer:c->buf_dn_conv offset:0 atIndex:2];
    [enc setBuffer:c->buf_dn_qkv offset:0 atIndex:3];
    [enc setBytes:&cp length:sizeof(cp) atIndex:4];
    [enc dispatchThreads:MTLSizeMake(conv_dim, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

    [enc setComputePipelineState:c->p_dn_step];
    [enc setBuffer:c->buf_dn_qkv offset:0 atIndex:0];
    [enc setBuffer:c->buf_dn_z offset:0 atIndex:1];
    [enc setBuffer:c->buf_dn_a offset:0 atIndex:2];
    [enc setBuffer:c->buf_dn_b offset:0 atIndex:3];
    [enc setBuffer:c->buf_resident offset:0 atIndex:4];
    [enc setBuffer:c->buf_dn_states offset:0 atIndex:5];
    [enc setBuffer:c->buf_dn_core offset:0 atIndex:6];
    [enc setBytes:&sp length:sizeof(sp) atIndex:7];
    [enc dispatchThreadgroups:MTLSizeMake(nvh, 1, 1) threadsPerThreadgroup:MTLSizeMake(dv, 1, 1)];

    /* Snapshot post-token-0 DeltaNet state + conv history for speculative rollback */
    if (c->buf_dn_snap && e->dn_state_pool_bytes > 0) {
        uint32_t dn_elems = nvh * dk * dv;
        uint64_t off_f = (uint64_t)e->dn_state_offs[layer] / 4ULL;
        enc_copy_f32(enc, c, c->buf_dn_states, off_f, c->buf_dn_snap, off_f, dn_elems);
    }
    if (c->buf_conv_snap && hist_k > 0) {
        uint32_t conv_elems = hist_k * conv_dim;
        uint64_t off_f = (uint64_t)e->dn_conv_offs[layer] / 4ULL;
        enc_copy_f32(enc, c, c->buf_dn_conv, off_f, c->buf_conv_snap, off_f, conv_elems);
    }

    /* Token 1 conv + recurrent update */
    [enc setComputePipelineState:c->p_dn_conv];
    [enc setBuffer:c->buf_dn_raw_qkv offset:(size_t)c->s_conv * 4ULL atIndex:0];
    [enc setBuffer:c->buf_resident offset:0 atIndex:1];
    [enc setBuffer:c->buf_dn_conv offset:0 atIndex:2];
    [enc setBuffer:c->buf_dn_qkv offset:(size_t)c->s_conv * 4ULL atIndex:3];
    [enc setBytes:&cp length:sizeof(cp) atIndex:4];
    [enc dispatchThreads:MTLSizeMake(conv_dim, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

    [enc setComputePipelineState:c->p_dn_step];
    [enc setBuffer:c->buf_dn_qkv offset:(size_t)c->s_conv * 4ULL atIndex:0];
    [enc setBuffer:c->buf_dn_z offset:(size_t)c->s_vdim * 4ULL atIndex:1];
    [enc setBuffer:c->buf_dn_a offset:(size_t)c->s_nvh * 4ULL atIndex:2];
    [enc setBuffer:c->buf_dn_b offset:(size_t)c->s_nvh * 4ULL atIndex:3];
    [enc setBuffer:c->buf_resident offset:0 atIndex:4];
    [enc setBuffer:c->buf_dn_states offset:0 atIndex:5];
    [enc setBuffer:c->buf_dn_core offset:(size_t)c->s_vdim * 4ULL atIndex:6];
    [enc setBytes:&sp length:sizeof(sp) atIndex:7];
    [enc dispatchThreadgroups:MTLSizeMake(nvh, 1, 1) threadsPerThreadgroup:MTLSizeMake(dv, 1, 1)];

    enc_matvec_m2(enc, c, w_out, c->buf_dn_core, c->s_vdim, c->buf_out, c->s_H, H, vdim, 0);
}

static void enc_moe_q1_batch(id<MTLComputeCommandEncoder> enc, Qw4MetalObj *c, const Qw4Engine *e,
                             const uint64_t *eoffs, const float *weights, uint32_t n_items) {
    if (n_items == 0) return;
    const uint32_t H = e->hdr.hidden_size;
    const uint32_t mi = e->hdr.moe_intermediate_size;
    MoeBatchParams mp;
    memset(&mp, 0, sizeof(mp));
    for (uint32_t k = 0; k < n_items && k < 8U; k++) {
        mp.eoffs[k] = eoffs[k];
        mp.weights[k] = weights[k];
    }
    mp.n_items = n_items;
    mp.H = H;
    mp.mi = mi;
    mp.gu_bytes = (uint32_t)e->hdr.expert_gate_up_bytes;
    mp.nb_h = (H + 63U) / 64U;
    mp.nb_mi = (mi + 63U) / 64U;

    uint32_t gu_tgs = ((2U * mi) + 3U) / 4U;
    [enc setComputePipelineState:c->p_moe_q1_gu];
    [enc setBuffer:c->buf_experts offset:0 atIndex:0];
    [enc setBuffer:c->buf_mix offset:0 atIndex:1];
    [enc setBuffer:c->buf_moe_eg offset:0 atIndex:2];
    [enc setBytes:&mp length:sizeof(mp) atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake(gu_tgs, n_items, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

    [enc setComputePipelineState:c->p_moe_swiglu];
    [enc setBuffer:c->buf_moe_eg offset:0 atIndex:0];
    [enc setBuffer:c->buf_moe_eh offset:0 atIndex:1];
    [enc setBytes:&mi length:sizeof(mi) atIndex:2];
    [enc dispatchThreads:MTLSizeMake(mi, n_items, 1) threadsPerThreadgroup:MTLSizeMake(mi < 256 ? mi : 256, 1, 1)];

    if (mi == 512U && c->p_moe_q1_dn_nb8) {
        uint32_t dn_tgs = (H + 15U) / 16U;
        [enc setComputePipelineState:c->p_moe_q1_dn_nb8];
        [enc setBuffer:c->buf_experts offset:0 atIndex:0];
        [enc setBuffer:c->buf_moe_eh offset:0 atIndex:1];
        [enc setBuffer:c->buf_moe_edn offset:0 atIndex:2];
        [enc setBytes:&mp length:sizeof(mp) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(dn_tgs, n_items, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    } else {
        uint32_t dn_tgs = (H + 3U) / 4U;
        [enc setComputePipelineState:c->p_moe_q1_dn];
        [enc setBuffer:c->buf_experts offset:0 atIndex:0];
        [enc setBuffer:c->buf_moe_eh offset:0 atIndex:1];
        [enc setBuffer:c->buf_moe_edn offset:0 atIndex:2];
        [enc setBytes:&mp length:sizeof(mp) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(dn_tgs, n_items, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    }

    [enc setComputePipelineState:c->p_moe_reduce];
    [enc setBuffer:c->buf_moe_edn offset:0 atIndex:0];
    [enc setBuffer:c->buf_moe offset:0 atIndex:1];
    [enc setBytes:&mp length:sizeof(mp) atIndex:2];
    [enc dispatchThreads:MTLSizeMake(H, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

static void enc_moe_q1_m2(id<MTLComputeCommandEncoder> enc, Qw4MetalObj *c, const Qw4Engine *e,
                          const uint64_t *eoffs, const uint32_t *masks,
                          const float *w0, const float *w1, uint32_t n_items) {
    if (n_items == 0) return;
    const uint32_t H = e->hdr.hidden_size;
    const uint32_t mi = e->hdr.moe_intermediate_size;
    MoeM2Params mp;
    memset(&mp, 0, sizeof(mp));
    for (uint32_t ui = 0; ui < n_items && ui < 16U; ui++) {
        mp.eoffs[ui] = eoffs[ui];
        mp.masks[ui] = masks[ui];
        mp.w0[ui] = w0[ui];
        mp.w1[ui] = w1[ui];
    }
    mp.n_items = n_items;
    mp.H = H;
    mp.mi = mi;
    mp.gu_bytes = (uint32_t)e->hdr.expert_gate_up_bytes;
    mp.nb_h = (H + 63U) / 64U;
    mp.nb_mi = (mi + 63U) / 64U;
    mp.x_stride = c->s_H;
    mp.out_stride = c->s_H;

    uint32_t gu_tgs = ((2U * mi) + 3U) / 4U;
    [enc setComputePipelineState:c->p_moe_q1_gu_m2];
    [enc setBuffer:c->buf_experts offset:0 atIndex:0];
    [enc setBuffer:c->buf_mix offset:0 atIndex:1];
    [enc setBuffer:c->buf_moe_eg offset:0 atIndex:2];
    [enc setBytes:&mp length:sizeof(mp) atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake(gu_tgs, n_items, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

    [enc setComputePipelineState:c->p_moe_swiglu_m2];
    [enc setBuffer:c->buf_moe_eg offset:0 atIndex:0];
    [enc setBuffer:c->buf_moe_eh offset:0 atIndex:1];
    [enc setBytes:&mp length:sizeof(mp) atIndex:2];
    [enc dispatchThreads:MTLSizeMake(mi, n_items, 1) threadsPerThreadgroup:MTLSizeMake(mi < 256 ? mi : 256, 1, 1)];

    if (mi == 512U && c->p_moe_q1_dn_nb8_m2) {
        uint32_t dn_tgs = (H + 15U) / 16U;
        [enc setComputePipelineState:c->p_moe_q1_dn_nb8_m2];
        [enc setBuffer:c->buf_experts offset:0 atIndex:0];
        [enc setBuffer:c->buf_moe_eh offset:0 atIndex:1];
        [enc setBuffer:c->buf_moe_edn offset:0 atIndex:2];
        [enc setBytes:&mp length:sizeof(mp) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(dn_tgs, n_items, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    } else {
        uint32_t dn_tgs = (H + 3U) / 4U;
        [enc setComputePipelineState:c->p_moe_q1_dn_m2];
        [enc setBuffer:c->buf_experts offset:0 atIndex:0];
        [enc setBuffer:c->buf_moe_eh offset:0 atIndex:1];
        [enc setBuffer:c->buf_moe_edn offset:0 atIndex:2];
        [enc setBytes:&mp length:sizeof(mp) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(dn_tgs, n_items, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    }

    [enc setComputePipelineState:c->p_moe_reduce_m2];
    [enc setBuffer:c->buf_moe_edn offset:0 atIndex:0];
    [enc setBuffer:c->buf_moe offset:0 atIndex:1];
    [enc setBytes:&mp length:sizeof(mp) atIndex:2];
    [enc dispatchThreads:MTLSizeMake(H, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

void qw4_metal_restore_dn_snap(Qw4Engine *e) {
    if (!e->metal_ctx) return;
    @autoreleasepool {
        Qw4MetalObj *c = (__bridge Qw4MetalObj *)e->metal_ctx;
        id<MTLCommandBuffer> cb = [c->queue commandBufferWithUnretainedReferences];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        if (c->buf_dn_snap && c->buf_dn_states && e->dn_state_pool_bytes > 0) {
            enc_copy_f32(enc, c, c->buf_dn_snap, 0ULL, c->buf_dn_states, 0ULL,
                         (uint32_t)(e->dn_state_pool_bytes / 4ULL));
        }
        if (c->buf_conv_snap && c->buf_dn_conv && e->dn_conv_pool_bytes > 0) {
            enc_copy_f32(enc, c, c->buf_conv_snap, 0ULL, c->buf_dn_conv, 0ULL,
                         (uint32_t)(e->dn_conv_pool_bytes / 4ULL));
        }
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
    }
}

int qw4_metal_step_ex(Qw4Engine *e, int32_t token_id, int compute_logits) {
    if (!e->metal_ctx || e->cur_pos >= e->max_ctx) return -1;
    static int prof_init = 0, prof_on = 0;
    if (!prof_init) {
        const char *pv = getenv("QW4_PROF");
        prof_on = (pv && atoi(pv) > 0) ? 1 : 0;
        prof_init = 1;
    }
    double t_start = prof_on ? mtl_now_ms() : 0.0;
    double ms_emb_ple = 0.0, ms_attn_dn = 0.0, ms_qsa_host = 0.0, ms_router = 0.0;
    double ms_moe_sh_ready = 0.0, ms_io_wait = 0.0, ms_moe_miss = 0.0, ms_lm = 0.0, ms_gpu = 0.0;
    uint32_t n_cbs = 0;
    @autoreleasepool {
        Qw4MetalObj *c = (__bridge Qw4MetalObj *)e->metal_ctx;
        const uint32_t H = e->hdr.hidden_size;
        const uint32_t hc = e->hdr.hc_count;
        const uint32_t nh = e->hdr.num_attention_heads;
        const uint32_t nkv = e->hdr.num_key_value_heads;
        const uint32_t hd = e->hdr.head_dim;
        const uint32_t rdim = (uint32_t)((float)hd * e->hdr.partial_rotary_factor);
        const uint32_t iqk_len = e->hdr.indexer_n_heads * e->hdr.indexer_head_dim +
                                 e->hdr.indexer_kv_heads * e->hdr.indexer_head_dim;
        const uint32_t E = e->hdr.num_experts;
        const uint32_t topk = e->hdr.num_experts_per_tok;
        const uint32_t si = e->hdr.shared_expert_intermediate_size;
        uint32_t pos = e->cur_pos;

        double tp0 = prof_on ? mtl_now_ms() : 0.0;
        float *emb = (float *)alloca((size_t)H * sizeof(float));
        if (qw4_host_fetch_embedding(e, token_id, emb) != 0) return -1;
        float *hyper_p = (float *)c->buf_hyper.contents;
        for (uint32_t ch = 0; ch < hc; ch++) {
            memcpy(hyper_p + (size_t)ch * H, emb, (size_t)H * sizeof(float));
        }
        if (rdim > 0) {
            qw4_host_compute_rope_sincos(pos, rdim, e->hdr.rope_theta, e->cos_row, e->sin_row);
        }
        if (prof_on) ms_emb_ple += mtl_now_ms() - tp0;

        id<MTLCommandBuffer> cb = [c->queue commandBufferWithUnretainedReferences];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];

        for (uint32_t l = 0; l < e->hdr.num_hidden_layers; l++) {
            double t_l0 = prof_on ? mtl_now_ms() : 0.0;
            if ((int32_t)l == e->hdr.ple_layer_idx && e->has_engram) {
                [enc endEncoding];
                [cb commit];
                n_cbs++;
                [cb waitUntilCompleted];
                if (prof_on) { ms_gpu += (cb.GPUEndTime - cb.GPUStartTime) * 1e3; ms_attn_dn += mtl_now_ms() - t_l0; t_l0 = mtl_now_ms(); }
                if (qw4_host_run_ple(e, (int)l, token_id, hyper_p) != 0) return -1;
                if (prof_on) { ms_emb_ple += mtl_now_ms() - t_l0; t_l0 = mtl_now_ms(); }
                cb = [c->queue commandBufferWithUnretainedReferences];
                enc = [cb computeCommandEncoder];
            }

            enc_gated_residual(enc, c, e, 0, (int)l, 0, 1);
            if (e->hdr.layer_types[l] == QW4_LAYER_LINEAR_ATTN) {
                enc_deltanet(enc, c, e, (int)l);
                enc_inj_add(enc, c, e, c->buf_out);
                if (prof_on) ms_attn_dn += mtl_now_ms() - t_l0;
            } else {
                const Qw4TensorRef *w_q   = e->ref_layer_ptrs[l][MLR_ATTN_Q];
                const Qw4TensorRef *w_k   = e->ref_layer_ptrs[l][MLR_ATTN_K];
                const Qw4TensorRef *w_v   = e->ref_layer_ptrs[l][MLR_ATTN_V];
                const Qw4TensorRef *w_o   = e->ref_layer_ptrs[l][MLR_ATTN_O];
                const Qw4TensorRef *w_iqk = e->ref_layer_ptrs[l][MLR_ATTN_IQK];
                enc_matvec(enc, c, w_q,   c->buf_mix, c->buf_qsa_qg,  nh * hd * 2U, H, 0);
                enc_matvec(enc, c, w_k,   c->buf_mix, c->buf_qsa_k,   nkv * hd,     H, 0);
                enc_matvec(enc, c, w_v,   c->buf_mix, c->buf_qsa_v,   nkv * hd,     H, 0);
                enc_matvec(enc, c, w_iqk, c->buf_mix, c->buf_qsa_iqk, iqk_len,      H, 0);
                [enc endEncoding];
                [cb commit];
                n_cbs++;
                [cb waitUntilCompleted];
                if (prof_on) { ms_gpu += (cb.GPUEndTime - cb.GPUStartTime) * 1e3; ms_attn_dn += mtl_now_ms() - t_l0; t_l0 = mtl_now_ms(); }

                qw4_host_qsa_finish(e, 0, (int)l,
                                    (const float *)c->buf_qsa_qg.contents,
                                    (float *)c->buf_qsa_k.contents,
                                    (float *)c->buf_qsa_v.contents,
                                    (float *)c->buf_qsa_iqk.contents,
                                    (float *)c->buf_qsa_attn.contents,
                                    pos);
                if (prof_on) { ms_qsa_host += mtl_now_ms() - t_l0; t_l0 = mtl_now_ms(); }
                cb = [c->queue commandBufferWithUnretainedReferences];
                enc = [cb computeCommandEncoder];
                enc_matvec(enc, c, w_o, c->buf_qsa_attn, c->buf_out, H, nh * hd, 0);
                enc_inj_add(enc, c, e, c->buf_out);
                if (prof_on) ms_attn_dn += mtl_now_ms() - t_l0;
            }

            /* MLP hyper-connection + router top-k */
            double t_r0 = prof_on ? mtl_now_ms() : 0.0;
            enc_gated_residual(enc, c, e, 0, (int)l, 1, 1);
            const Qw4TensorRef *w_gate  = e->ref_layer_ptrs[l][MLR_MLP_GATE];
            const Qw4TensorRef *w_sgate = e->ref_layer_ptrs[l][MLR_MLP_SGATE];
            const Qw4TensorRef *w_sup   = e->ref_layer_ptrs[l][MLR_MLP_SUP];
            const Qw4TensorRef *w_sdn   = e->ref_layer_ptrs[l][MLR_MLP_SDN];
            const Qw4TensorRef *w_shg   = e->ref_layer_ptrs[l][MLR_MLP_SHG];

            enc_matvec(enc, c, w_gate, c->buf_mix, c->buf_moe_rprobs, E, H, 0);
            uint32_t norm_p = (e->hdr.flags & 4U) ? 1U : 0U;
            [enc setComputePipelineState:c->p_router];
            [enc setBuffer:c->buf_moe_rprobs offset:0 atIndex:0];
            [enc setBuffer:c->buf_moe_top_ids offset:0 atIndex:1];
            [enc setBuffer:c->buf_moe_top_w offset:0 atIndex:2];
            [enc setBytes:&E length:sizeof(E) atIndex:3];
            [enc setBytes:&topk length:sizeof(topk) atIndex:4];
            [enc setBytes:&norm_p length:sizeof(norm_p) atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            [enc endEncoding];
            [cb commit];
            n_cbs++;
            [cb waitUntilCompleted];
            if (prof_on) ms_gpu += (cb.GPUEndTime - cb.GPUStartTime) * 1e3;
            if (prof_on) { ms_router += mtl_now_ms() - t_r0; t_r0 = mtl_now_ms(); }

            const int32_t *top_ids = (const int32_t *)c->buf_moe_top_ids.contents;
            const float   *top_w   = (const float *)c->buf_moe_top_w.contents;
            uint64_t io_jobs_buf[32 * 8];
            int n_io = 0;
            uint64_t eoffs[16] = {0};
            int io_pend[16] = {0};
            qw4_host_prepare_moe(e, 0, (int)l, top_ids, io_jobs_buf, &n_io, eoffs, io_pend);

            cb = [c->queue commandBufferWithUnretainedReferences];
            enc = [cb computeCommandEncoder];

            /* Shared expert overlapped with background SSD preads */
            enc_matvec(enc, c, w_sgate, c->buf_mix, c->buf_moe_sg, si, H, 0);
            enc_matvec(enc, c, w_sup,   c->buf_mix, c->buf_moe_su, si, H, 0);
            [enc setComputePipelineState:c->p_swiglu];
            [enc setBuffer:c->buf_moe_sg offset:0 atIndex:0];
            [enc setBuffer:c->buf_moe_su offset:0 atIndex:1];
            [enc setBytes:&si length:sizeof(si) atIndex:2];
            [enc dispatchThreads:MTLSizeMake(si, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            enc_matvec(enc, c, w_sdn, c->buf_moe_sg, c->buf_moe, H, si, 0);
            enc_matvec(enc, c, w_shg, c->buf_mix, c->buf_moe_shg, 1, H, 0);
            [enc setComputePipelineState:c->p_scale_sig];
            [enc setBuffer:c->buf_moe offset:0 atIndex:0];
            [enc setBuffer:c->buf_moe_shg offset:0 atIndex:1];
            [enc setBytes:&H length:sizeof(H) atIndex:2];
            [enc dispatchThreads:MTLSizeMake(H, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            uint64_t ready_offs[8];
            float ready_w[8];
            uint32_t n_ready = 0;
            for (uint32_t k = 0; k < topk && k < 8U; k++) {
                if (n_io == 0 || !io_pend[k]) {
                    ready_offs[n_ready] = eoffs[k];
                    ready_w[n_ready] = top_w[k];
                    n_ready++;
                }
            }
            enc_moe_q1_batch(enc, c, e, ready_offs, ready_w, n_ready);
            if (prof_on) ms_moe_sh_ready += mtl_now_ms() - t_r0;

            if (n_io > 0) {
                double t_io = prof_on ? mtl_now_ms() : 0.0;
                [enc endEncoding];
                [cb commit];
                n_cbs++;
                qw4_host_wait_moe(e, 0, (int)l, top_ids, io_jobs_buf, n_io, io_pend, eoffs);
                [cb waitUntilCompleted];
                if (prof_on) ms_gpu += (cb.GPUEndTime - cb.GPUStartTime) * 1e3;
                if (prof_on) { ms_io_wait += mtl_now_ms() - t_io; t_io = mtl_now_ms(); }

                uint64_t miss_offs[8];
                float miss_w[8];
                uint32_t n_miss = 0;
                for (uint32_t k = 0; k < topk && k < 8U; k++) {
                    if (io_pend[k]) {
                        miss_offs[n_miss] = eoffs[k];
                        miss_w[n_miss] = top_w[k];
                        n_miss++;
                    }
                }
                cb = [c->queue commandBufferWithUnretainedReferences];
                enc = [cb computeCommandEncoder];
                enc_moe_q1_batch(enc, c, e, miss_offs, miss_w, n_miss);
                if (prof_on) ms_moe_miss += mtl_now_ms() - t_io;
            }
            enc_inj_add(enc, c, e, c->buf_moe);
        }

        double t_lm0 = prof_on ? mtl_now_ms() : 0.0;
        enc_gated_residual(enc, c, e, 1, 0, 0, 0);
        if (compute_logits) {
            const Qw4TensorRef *lm = e->ref_lm_head;
            enc_matvec(enc, c, lm, c->buf_mix, c->buf_logits, e->hdr.vocab_size, H, 0);
        }
        [enc endEncoding];
        [cb commit];
        n_cbs++;
        [cb waitUntilCompleted];
        if (prof_on) { ms_gpu += (cb.GPUEndTime - cb.GPUStartTime) * 1e3; ms_lm = mtl_now_ms() - t_lm0; }

        if (e->mtp_last_hyper) {
            memcpy(e->mtp_last_hyper, c->buf_hyper.contents, (size_t)hc * H * sizeof(float));
        }
        memcpy(e->mtp_last_hidden, c->buf_mix.contents, (size_t)H * sizeof(float));
        if (compute_logits) {
            memcpy(e->logits, c->buf_logits.contents, (size_t)e->hdr.vocab_size * sizeof(float));
        }
        if (prof_on) {
            double tot = mtl_now_ms() - t_start;
            fprintf(stderr, "[MTL_PROF pos=%u cbs=%u gpu=%.2fms] total=%.2fms | emb+ple=%.2f attn_dn=%.2f qsa=%.2f router=%.2f moe_sh_rdy=%.2f io_wait=%.2f moe_miss=%.2f lm=%.2f\n",
                    pos, n_cbs, ms_gpu, tot, ms_emb_ple, ms_attn_dn, ms_qsa_host, ms_router, ms_moe_sh_ready, ms_io_wait, ms_moe_miss, ms_lm);
        }
        e->cur_pos++;
    }
    return 0;
}

int32_t qw4_metal_mtp_draft(Qw4Engine *e, int32_t next_tok, const float *trunk_hidden,
                            const float *trunk_hyper, uint32_t mtp_pos,
                            int compute_logits, float *out_m_hyper) {
    if (!e->metal_ctx || !e->enable_mtp) return -1;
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

    @autoreleasepool {
        Qw4MetalObj *c = (__bridge Qw4MetalObj *)e->metal_ctx;
        const uint32_t nh = e->hdr.num_attention_heads;
        const uint32_t nkv = e->hdr.num_key_value_heads;
        const uint32_t hd = e->hdr.head_dim;
        const uint32_t rdim = (uint32_t)((float)hd * e->hdr.partial_rotary_factor);
        const uint32_t iqk_len = e->hdr.indexer_n_heads * e->hdr.indexer_head_dim +
                                 e->hdr.indexer_kv_heads * e->hdr.indexer_head_dim;
        const uint32_t E = e->hdr.num_experts;
        const uint32_t topk = e->hdr.num_experts_per_tok;
        const uint32_t si = e->hdr.shared_expert_intermediate_size;
        const uint32_t gl = e->hdr.num_hidden_layers;

        if (qw4_host_fetch_embedding(e, next_tok, (float *)c->buf_mtp_emb.contents) != 0) return -1;
        memcpy(c->buf_hyper.contents, is_hc_hid ? trunk_hyper : trunk_hidden,
               (size_t)(is_hc_hid ? hcH : H) * sizeof(float));
        if (rdim > 0) {
            qw4_host_compute_rope_sincos(mtp_pos, rdim, e->hdr.rope_theta, e->cos_row, e->sin_row);
        }

        id<MTLCommandBuffer> cb = [c->queue commandBufferWithUnretainedReferences];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];

        enc_rmsnorm(enc, c, pn_emb, c->buf_mtp_emb, c->buf_mtp_en, H, H, e->hdr.rms_norm_eps);
        enc_rmsnorm(enc, c, pn_hid, c->buf_hyper, c->buf_norm,
                    is_hc_hid ? hcH : H, H, e->hdr.rms_norm_eps);

        uint32_t fc_rows = fc_emb->meta.dims[0];
        if (fc_rows == H) {
            enc_matvec(enc, c, fc_emb, c->buf_mtp_en, c->buf_mix, H, H, 0);
            if (is_hc_hid) {
                for (uint32_t ch = 0; ch < hc; ch++) {
                    size_t off_b = (size_t)ch * H * sizeof(float);
                    enc_matvec_off(enc, c, fc_hid, c->buf_norm, off_b, c->buf_hyper, off_b, H, H, 0);
                }
                [enc setComputePipelineState:c->p_add_bcast];
                [enc setBuffer:c->buf_hyper offset:0 atIndex:0];
                [enc setBuffer:c->buf_mix offset:0 atIndex:1];
                [enc setBytes:&H length:sizeof(H) atIndex:2];
                [enc setBytes:&hc length:sizeof(hc) atIndex:3];
                [enc dispatchThreads:MTLSizeMake(hcH, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            } else {
                enc_matvec(enc, c, fc_hid, c->buf_norm, c->buf_mix, H, H, 1);
                for (uint32_t ch = 0; ch < hc; ch++) {
                    enc_copy_f32(enc, c, c->buf_mix, 0ULL, c->buf_hyper, (uint64_t)ch * H, H);
                }
            }
        } else {
            enc_matvec(enc, c, fc_emb, c->buf_mtp_en, c->buf_hyper, hcH, H, 0);
            enc_matvec(enc, c, fc_hid, c->buf_norm, c->buf_hyper, hcH, H, 1);
        }

        /* MTP Layer 0 QSA Attention */
        enc_gated_residual_l(enc, c, e, 0, 1, 0, 0, 1);
        const Qw4TensorRef *w_q   = e->ref_layer_ptrs[gl][MLR_ATTN_Q];
        const Qw4TensorRef *w_k   = e->ref_layer_ptrs[gl][MLR_ATTN_K];
        const Qw4TensorRef *w_v   = e->ref_layer_ptrs[gl][MLR_ATTN_V];
        const Qw4TensorRef *w_o   = e->ref_layer_ptrs[gl][MLR_ATTN_O];
        const Qw4TensorRef *w_iqk = e->ref_layer_ptrs[gl][MLR_ATTN_IQK];
        enc_matvec(enc, c, w_q,   c->buf_mix, c->buf_qsa_qg,  nh * hd * 2U, H, 0);
        enc_matvec(enc, c, w_k,   c->buf_mix, c->buf_qsa_k,   nkv * hd,     H, 0);
        enc_matvec(enc, c, w_v,   c->buf_mix, c->buf_qsa_v,   nkv * hd,     H, 0);
        enc_matvec(enc, c, w_iqk, c->buf_mix, c->buf_qsa_iqk, iqk_len,      H, 0);
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];

        qw4_host_qsa_finish(e, 1, 0,
                            (const float *)c->buf_qsa_qg.contents,
                            (float *)c->buf_qsa_k.contents,
                            (float *)c->buf_qsa_v.contents,
                            (float *)c->buf_qsa_iqk.contents,
                            (float *)c->buf_qsa_attn.contents,
                            mtp_pos);

        cb = [c->queue commandBufferWithUnretainedReferences];
        enc = [cb computeCommandEncoder];
        enc_matvec(enc, c, w_o, c->buf_qsa_attn, c->buf_out, H, nh * hd, 0);
        enc_inj_add(enc, c, e, c->buf_out);

        /* MTP Layer 0 MoE */
        enc_gated_residual_l(enc, c, e, 0, 1, 0, 1, 1);
        const Qw4TensorRef *w_gate  = e->ref_layer_ptrs[gl][MLR_MLP_GATE];
        const Qw4TensorRef *w_sgate = e->ref_layer_ptrs[gl][MLR_MLP_SGATE];
        const Qw4TensorRef *w_sup   = e->ref_layer_ptrs[gl][MLR_MLP_SUP];
        const Qw4TensorRef *w_sdn   = e->ref_layer_ptrs[gl][MLR_MLP_SDN];
        const Qw4TensorRef *w_shg   = e->ref_layer_ptrs[gl][MLR_MLP_SHG];

        enc_matvec(enc, c, w_gate, c->buf_mix, c->buf_moe_rprobs, E, H, 0);
        uint32_t norm_p = (e->hdr.flags & 4U) ? 1U : 0U;
        [enc setComputePipelineState:c->p_router];
        [enc setBuffer:c->buf_moe_rprobs offset:0 atIndex:0];
        [enc setBuffer:c->buf_moe_top_ids offset:0 atIndex:1];
        [enc setBuffer:c->buf_moe_top_w offset:0 atIndex:2];
        [enc setBytes:&E length:sizeof(E) atIndex:3];
        [enc setBytes:&topk length:sizeof(topk) atIndex:4];
        [enc setBytes:&norm_p length:sizeof(norm_p) atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];

        const int32_t *top_ids = (const int32_t *)c->buf_moe_top_ids.contents;
        const float   *top_w   = (const float *)c->buf_moe_top_w.contents;
        uint64_t io_jobs_buf[32 * 8];
        int n_io = 0;
        uint64_t eoffs[16] = {0};
        int io_pend[16] = {0};
        qw4_host_prepare_moe(e, 1, 0, top_ids, io_jobs_buf, &n_io, eoffs, io_pend);

        cb = [c->queue commandBufferWithUnretainedReferences];
        enc = [cb computeCommandEncoder];

        enc_matvec(enc, c, w_sgate, c->buf_mix, c->buf_moe_sg, si, H, 0);
        enc_matvec(enc, c, w_sup,   c->buf_mix, c->buf_moe_su, si, H, 0);
        [enc setComputePipelineState:c->p_swiglu];
        [enc setBuffer:c->buf_moe_sg offset:0 atIndex:0];
        [enc setBuffer:c->buf_moe_su offset:0 atIndex:1];
        [enc setBytes:&si length:sizeof(si) atIndex:2];
        [enc dispatchThreads:MTLSizeMake(si, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        enc_matvec(enc, c, w_sdn, c->buf_moe_sg, c->buf_moe, H, si, 0);
        enc_matvec(enc, c, w_shg, c->buf_mix, c->buf_moe_shg, 1, H, 0);
        [enc setComputePipelineState:c->p_scale_sig];
        [enc setBuffer:c->buf_moe offset:0 atIndex:0];
        [enc setBuffer:c->buf_moe_shg offset:0 atIndex:1];
        [enc setBytes:&H length:sizeof(H) atIndex:2];
        [enc dispatchThreads:MTLSizeMake(H, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        uint64_t ready_offs[8];
        float ready_w[8];
        uint32_t n_ready = 0;
        for (uint32_t k = 0; k < topk && k < 8U; k++) {
            if (n_io == 0 || !io_pend[k]) {
                ready_offs[n_ready] = eoffs[k];
                ready_w[n_ready] = top_w[k];
                n_ready++;
            }
        }
        enc_moe_q1_batch(enc, c, e, ready_offs, ready_w, n_ready);

        if (n_io > 0) {
            [enc endEncoding];
            [cb commit];
            qw4_host_wait_moe(e, 1, 0, top_ids, io_jobs_buf, n_io, io_pend, eoffs);
            [cb waitUntilCompleted];

            uint64_t miss_offs[8];
            float miss_w[8];
            uint32_t n_miss = 0;
            for (uint32_t k = 0; k < topk && k < 8U; k++) {
                if (io_pend[k]) {
                    miss_offs[n_miss] = eoffs[k];
                    miss_w[n_miss] = top_w[k];
                    n_miss++;
                }
            }
            cb = [c->queue commandBufferWithUnretainedReferences];
            enc = [cb computeCommandEncoder];
            enc_moe_q1_batch(enc, c, e, miss_offs, miss_w, n_miss);
        }
        enc_inj_add(enc, c, e, c->buf_moe);

        if (compute_logits) {
            enc_gated_residual_l(enc, c, e, 2, 1, 0, 0, 0);
            const Qw4TensorRef *lm = e->ref_lm_head;
            enc_matvec(enc, c, lm, c->buf_mix, c->buf_logits, e->hdr.vocab_size, H, 0);
        }
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];

        if (out_m_hyper) {
            memcpy(out_m_hyper, c->buf_hyper.contents, (size_t)hcH * sizeof(float));
        }
        if (!compute_logits) return 0;

        const float *dl = (const float *)c->buf_logits.contents;
        int32_t best = 0;
        for (uint32_t v = 1; v < e->hdr.vocab_size; v++) {
            if (dl[v] > dl[best]) best = (int32_t)v;
        }
        return best;
    }
}

int qw4_metal_step_batch(Qw4Engine *e, const int32_t *tokens, int M, float *logits_out) {
    if (!e->metal_ctx || M != 2 || e->cur_pos + 2U > e->max_ctx) return -1;
    static int prof_init = 0, prof_on = 0;
    if (!prof_init) {
        const char *pv = getenv("QW4_PROF");
        prof_on = (pv && atoi(pv) > 0) ? 1 : 0;
        prof_init = 1;
    }
    double t_start = prof_on ? mtl_now_ms() : 0.0;
    double ms_emb_ple = 0.0, ms_attn_dn = 0.0, ms_qsa_host = 0.0, ms_router = 0.0;
    double ms_moe_sh_rdy = 0.0, ms_io_wait = 0.0, ms_moe_miss = 0.0, ms_lm = 0.0, ms_gpu = 0.0;
    uint32_t n_cbs = 0;

    @autoreleasepool {
        Qw4MetalObj *c = (__bridge Qw4MetalObj *)e->metal_ctx;
        const uint32_t H = e->hdr.hidden_size;
        const uint32_t hc = e->hdr.hc_count;
        const uint32_t hcH = hc * H;
        const uint32_t nh = e->hdr.num_attention_heads;
        const uint32_t nkv = e->hdr.num_key_value_heads;
        const uint32_t hd = e->hdr.head_dim;
        const uint32_t rdim = (uint32_t)((float)hd * e->hdr.partial_rotary_factor);
        const uint32_t iqk_len = e->hdr.indexer_n_heads * e->hdr.indexer_head_dim +
                                 e->hdr.indexer_kv_heads * e->hdr.indexer_head_dim;
        const uint32_t E = e->hdr.num_experts;
        const uint32_t topk = e->hdr.num_experts_per_tok;
        const uint32_t si = e->hdr.shared_expert_intermediate_size;
        const uint32_t V = e->hdr.vocab_size;
        uint32_t pos0 = e->cur_pos;

        double tp0 = prof_on ? mtl_now_ms() : 0.0;
        float *emb = (float *)alloca((size_t)H * sizeof(float));
        float *hyper0 = (float *)c->buf_hyper.contents;
        float *hyper1 = hyper0 + c->s_hcH;
        for (int m = 0; m < 2; m++) {
            if (qw4_host_fetch_embedding(e, tokens[m], emb) != 0) return -1;
            float *hp = (m == 0) ? hyper0 : hyper1;
            for (uint32_t ch = 0; ch < hc; ch++) memcpy(hp + (size_t)ch * H, emb, (size_t)H * sizeof(float));
        }
        if (prof_on) ms_emb_ple += mtl_now_ms() - tp0;

        id<MTLCommandBuffer> cb = [c->queue commandBufferWithUnretainedReferences];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];

        for (uint32_t l = 0; l < e->hdr.num_hidden_layers; l++) {
            double t_l0 = prof_on ? mtl_now_ms() : 0.0;
            if ((int32_t)l == e->hdr.ple_layer_idx && e->has_engram) {
                [enc endEncoding];
                [cb commit];
                n_cbs++;
                [cb waitUntilCompleted];
                if (prof_on) {
                    ms_gpu += (cb.GPUEndTime - cb.GPUStartTime) * 1e3;
                    ms_attn_dn += mtl_now_ms() - t_l0;
                    t_l0 = mtl_now_ms();
                }
                if (qw4_host_run_ple(e, (int)l, tokens[0], hyper0) != 0) return -1;
                qw4_host_save_engram_ple_snap(e, 0);
                if (qw4_host_run_ple(e, (int)l, tokens[1], hyper1) != 0) return -1;
                if (prof_on) { ms_emb_ple += mtl_now_ms() - t_l0; t_l0 = mtl_now_ms(); }
                cb = [c->queue commandBufferWithUnretainedReferences];
                enc = [cb computeCommandEncoder];
            }

            enc_gated_residual_m2(enc, c, e, 0, (int)l, 0, 1);
            if (e->hdr.layer_types[l] == QW4_LAYER_LINEAR_ATTN) {
                enc_deltanet_m2(enc, c, e, (int)l);
                for (int m = 0; m < 2; m++) {
                    uint32_t total = hcH;
                    [enc setComputePipelineState:c->p_hc_inj_add];
                    [enc setBuffer:c->buf_hyper offset:(size_t)m * c->s_hcH * 4ULL atIndex:0];
                    [enc setBuffer:c->buf_out offset:(size_t)m * c->s_H * 4ULL atIndex:1];
                    [enc setBuffer:c->buf_hc_inj offset:(size_t)m * c->s_hc * 4ULL atIndex:2];
                    [enc setBytes:&H length:sizeof(H) atIndex:3];
                    [enc setBytes:&hc length:sizeof(hc) atIndex:4];
                    [enc dispatchThreads:MTLSizeMake(total, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                }
                if (prof_on) ms_attn_dn += mtl_now_ms() - t_l0;
            } else {
                const Qw4TensorRef *w_q   = e->ref_layer_ptrs[l][MLR_ATTN_Q];
                const Qw4TensorRef *w_k   = e->ref_layer_ptrs[l][MLR_ATTN_K];
                const Qw4TensorRef *w_v   = e->ref_layer_ptrs[l][MLR_ATTN_V];
                const Qw4TensorRef *w_o   = e->ref_layer_ptrs[l][MLR_ATTN_O];
                const Qw4TensorRef *w_iqk = e->ref_layer_ptrs[l][MLR_ATTN_IQK];
                enc_matvec_m2(enc, c, w_q,   c->buf_mix, c->s_H, c->buf_qsa_qg,  c->s_qsa_qg,  nh * hd * 2U, H, 0);
                enc_matvec_m2(enc, c, w_k,   c->buf_mix, c->s_H, c->buf_qsa_k,   c->s_qsa_kv,  nkv * hd,     H, 0);
                enc_matvec_m2(enc, c, w_v,   c->buf_mix, c->s_H, c->buf_qsa_v,   c->s_qsa_kv,  nkv * hd,     H, 0);
                enc_matvec_m2(enc, c, w_iqk, c->buf_mix, c->s_H, c->buf_qsa_iqk, c->s_qsa_iqk, iqk_len,      H, 0);
                [enc endEncoding];
                [cb commit];
                n_cbs++;
                [cb waitUntilCompleted];
                if (prof_on) {
                    ms_gpu += (cb.GPUEndTime - cb.GPUStartTime) * 1e3;
                    ms_attn_dn += mtl_now_ms() - t_l0;
                    t_l0 = mtl_now_ms();
                }

                for (int m = 0; m < 2; m++) {
                    uint32_t mpos = pos0 + (uint32_t)m;
                    if (rdim > 0) qw4_host_compute_rope_sincos(mpos, rdim, e->hdr.rope_theta, e->cos_row, e->sin_row);
                    qw4_host_qsa_finish(e, 0, (int)l,
                                        (const float *)c->buf_qsa_qg.contents + (size_t)m * c->s_qsa_qg,
                                        (float *)c->buf_qsa_k.contents + (size_t)m * c->s_qsa_kv,
                                        (float *)c->buf_qsa_v.contents + (size_t)m * c->s_qsa_kv,
                                        (float *)c->buf_qsa_iqk.contents + (size_t)m * c->s_qsa_iqk,
                                        (float *)c->buf_qsa_attn.contents + (size_t)m * c->s_qsa_attn,
                                        mpos);
                    if (m == 0) qw4_host_qsa_snap_save(e, 0, l, 0);
                }
                if (prof_on) { ms_qsa_host += mtl_now_ms() - t_l0; t_l0 = mtl_now_ms(); }
                cb = [c->queue commandBufferWithUnretainedReferences];
                enc = [cb computeCommandEncoder];
                enc_matvec_m2(enc, c, w_o, c->buf_qsa_attn, c->s_qsa_attn, c->buf_out, c->s_H, H, nh * hd, 0);
                for (int m = 0; m < 2; m++) {
                    uint32_t total = hcH;
                    [enc setComputePipelineState:c->p_hc_inj_add];
                    [enc setBuffer:c->buf_hyper offset:(size_t)m * c->s_hcH * 4ULL atIndex:0];
                    [enc setBuffer:c->buf_out offset:(size_t)m * c->s_H * 4ULL atIndex:1];
                    [enc setBuffer:c->buf_hc_inj offset:(size_t)m * c->s_hc * 4ULL atIndex:2];
                    [enc setBytes:&H length:sizeof(H) atIndex:3];
                    [enc setBytes:&hc length:sizeof(hc) atIndex:4];
                    [enc dispatchThreads:MTLSizeMake(total, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                }
                if (prof_on) ms_attn_dn += mtl_now_ms() - t_l0;
            }

            /* MLP hyper-connection + router top-k for M=2 */
            double t_r0 = prof_on ? mtl_now_ms() : 0.0;
            enc_gated_residual_m2(enc, c, e, 0, (int)l, 1, 1);
            const Qw4TensorRef *w_gate  = e->ref_layer_ptrs[l][MLR_MLP_GATE];
            const Qw4TensorRef *w_sgate = e->ref_layer_ptrs[l][MLR_MLP_SGATE];
            const Qw4TensorRef *w_sup   = e->ref_layer_ptrs[l][MLR_MLP_SUP];
            const Qw4TensorRef *w_sdn   = e->ref_layer_ptrs[l][MLR_MLP_SDN];
            const Qw4TensorRef *w_shg   = e->ref_layer_ptrs[l][MLR_MLP_SHG];

            enc_matvec_m2(enc, c, w_gate, c->buf_mix, c->s_H, c->buf_moe_rprobs, c->s_E, E, H, 0);
            uint32_t norm_p = (e->hdr.flags & 4U) ? 1U : 0U;
            for (int m = 0; m < 2; m++) {
                [enc setComputePipelineState:c->p_router];
                [enc setBuffer:c->buf_moe_rprobs offset:(size_t)m * c->s_E * 4ULL atIndex:0];
                [enc setBuffer:c->buf_moe_top_ids offset:(size_t)m * c->s_topk * 4ULL atIndex:1];
                [enc setBuffer:c->buf_moe_top_w offset:(size_t)m * c->s_topk * 4ULL atIndex:2];
                [enc setBytes:&E length:sizeof(E) atIndex:3];
                [enc setBytes:&topk length:sizeof(topk) atIndex:4];
                [enc setBytes:&norm_p length:sizeof(norm_p) atIndex:5];
                [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }
            [enc endEncoding];
            [cb commit];
            n_cbs++;
            [cb waitUntilCompleted];
            if (prof_on) {
                ms_gpu += (cb.GPUEndTime - cb.GPUStartTime) * 1e3;
                ms_router += mtl_now_ms() - t_r0;
                t_r0 = mtl_now_ms();
            }

            const int32_t *top_ids0 = (const int32_t *)c->buf_moe_top_ids.contents;
            const int32_t *top_ids1 = top_ids0 + c->s_topk;
            const float   *top_w0   = (const float *)c->buf_moe_top_w.contents;
            const float   *top_w1   = top_w0 + c->s_topk;
            uint64_t io_jobs_buf[32 * 8];
            int n_io = 0, n_u = 0;
            int32_t u_ids[16] = {0};
            uint64_t u_eoffs[16] = {0};
            uint32_t u_masks[16] = {0};
            float u_w0[16] = {0}, u_w1[16] = {0};
            int u_io_pend[16] = {0};
            qw4_host_prepare_moe_m2(e, (int)l, top_ids0, top_w0, top_ids1, top_w1,
                                    io_jobs_buf, &n_io, u_ids, u_eoffs, u_masks, u_w0, u_w1, u_io_pend, &n_u);

            cb = [c->queue commandBufferWithUnretainedReferences];
            enc = [cb computeCommandEncoder];

            /* Shared expert M=2 */
            enc_matvec_m2(enc, c, w_sgate, c->buf_mix, c->s_H, c->buf_moe_sg, c->s_si, si, H, 0);
            enc_matvec_m2(enc, c, w_sup,   c->buf_mix, c->s_H, c->buf_moe_su, c->s_si, si, H, 0);
            for (int m = 0; m < 2; m++) {
                [enc setComputePipelineState:c->p_swiglu];
                [enc setBuffer:c->buf_moe_sg offset:(size_t)m * c->s_si * 4ULL atIndex:0];
                [enc setBuffer:c->buf_moe_su offset:(size_t)m * c->s_si * 4ULL atIndex:1];
                [enc setBytes:&si length:sizeof(si) atIndex:2];
                [enc dispatchThreads:MTLSizeMake(si, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }
            enc_matvec_m2(enc, c, w_sdn, c->buf_moe_sg, c->s_si, c->buf_moe, c->s_H, H, si, 0);
            enc_matvec_m2(enc, c, w_shg, c->buf_mix, c->s_H, c->buf_moe_shg, c->s_1, 1, H, 0);
            for (int m = 0; m < 2; m++) {
                [enc setComputePipelineState:c->p_scale_sig];
                [enc setBuffer:c->buf_moe offset:(size_t)m * c->s_H * 4ULL atIndex:0];
                [enc setBuffer:c->buf_moe_shg offset:(size_t)m * c->s_1 * 4ULL atIndex:1];
                [enc setBytes:&H length:sizeof(H) atIndex:2];
                [enc dispatchThreads:MTLSizeMake(H, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }

            uint64_t r_offs[16]; uint32_t r_masks[16]; float r_w0[16], r_w1[16];
            uint32_t n_ready = 0;
            for (int ui = 0; ui < n_u; ui++) {
                if (n_io == 0 || !u_io_pend[ui]) {
                    r_offs[n_ready] = u_eoffs[ui];
                    r_masks[n_ready] = u_masks[ui];
                    r_w0[n_ready] = u_w0[ui];
                    r_w1[n_ready] = u_w1[ui];
                    n_ready++;
                }
            }
            enc_moe_q1_m2(enc, c, e, r_offs, r_masks, r_w0, r_w1, n_ready);
            if (prof_on) ms_moe_sh_rdy += mtl_now_ms() - t_r0;

            if (n_io > 0) {
                double t_io = prof_on ? mtl_now_ms() : 0.0;
                [enc endEncoding];
                [cb commit];
                n_cbs++;
                qw4_host_wait_moe_m2(e, (int)l, u_ids, n_u, io_jobs_buf, n_io, u_io_pend, u_eoffs);
                [cb waitUntilCompleted];
                if (prof_on) {
                    ms_gpu += (cb.GPUEndTime - cb.GPUStartTime) * 1e3;
                    ms_io_wait += mtl_now_ms() - t_io;
                    t_io = mtl_now_ms();
                }

                uint64_t m_offs[16]; uint32_t m_masks[16]; float m_w0[16], m_w1[16];
                uint32_t n_miss = 0;
                for (int ui = 0; ui < n_u; ui++) {
                    if (u_io_pend[ui]) {
                        m_offs[n_miss] = u_eoffs[ui];
                        m_masks[n_miss] = u_masks[ui];
                        m_w0[n_miss] = u_w0[ui];
                        m_w1[n_miss] = u_w1[ui];
                        n_miss++;
                    }
                }
                cb = [c->queue commandBufferWithUnretainedReferences];
                enc = [cb computeCommandEncoder];
                enc_moe_q1_m2(enc, c, e, m_offs, m_masks, m_w0, m_w1, n_miss);
                if (prof_on) ms_moe_miss += mtl_now_ms() - t_io;
            }
            for (int m = 0; m < 2; m++) {
                uint32_t total = hcH;
                [enc setComputePipelineState:c->p_hc_inj_add];
                [enc setBuffer:c->buf_hyper offset:(size_t)m * c->s_hcH * 4ULL atIndex:0];
                [enc setBuffer:c->buf_moe offset:(size_t)m * c->s_H * 4ULL atIndex:1];
                [enc setBuffer:c->buf_hc_inj offset:(size_t)m * c->s_hc * 4ULL atIndex:2];
                [enc setBytes:&H length:sizeof(H) atIndex:3];
                [enc setBytes:&hc length:sizeof(hc) atIndex:4];
                [enc dispatchThreads:MTLSizeMake(total, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }
        }

        double t_lm0 = prof_on ? mtl_now_ms() : 0.0;
        enc_gated_residual_m2(enc, c, e, 1, 0, 0, 0);
        const Qw4TensorRef *lm = e->ref_lm_head;
        enc_matvec_m2(enc, c, lm, c->buf_mix, c->s_H, c->buf_logits, c->s_V, V, H, 0);
        [enc endEncoding];
        [cb commit];
        n_cbs++;
        [cb waitUntilCompleted];
        if (prof_on) { ms_gpu += (cb.GPUEndTime - cb.GPUStartTime) * 1e3; ms_lm = mtl_now_ms() - t_lm0; }

        if (e->mtp_last_hyper_batch) {
            memcpy(e->mtp_last_hyper_batch, hyper0, (size_t)hcH * sizeof(float));
            memcpy(e->mtp_last_hyper_batch + hcH, hyper1, (size_t)hcH * sizeof(float));
        }
        const float *lp = (const float *)c->buf_logits.contents;
        memcpy(logits_out, lp, (size_t)V * sizeof(float));
        memcpy(logits_out + V, lp + c->s_V, (size_t)V * sizeof(float));

        if (prof_on) {
            double tot = mtl_now_ms() - t_start;
            fprintf(stderr, "[MTL_M2 pos=%u cbs=%u gpu=%.2fms] total=%.2fms | emb+ple=%.2f attn_dn=%.2f qsa=%.2f router=%.2f moe_sh_rdy=%.2f io_wait=%.2f moe_miss=%.2f lm=%.2f\n",
                    pos0, n_cbs, ms_gpu, tot, ms_emb_ple, ms_attn_dn, ms_qsa_host, ms_router, ms_moe_sh_rdy, ms_io_wait, ms_moe_miss, ms_lm);
        }
        e->cur_pos = pos0 + 2U;
    }
    return 0;
}
