#include "probe_v81.h"
#include "HAP_compute_res.h"
#include "HAP_vtcm_mgr.h"
#include "HAP_mem.h"
#include "HAP_farf.h"
#include "HAP_power.h"
#include "AEEStdErr.h"
#include <hexagon_types.h>
#include <hvx_hexagon_protos.h>
#include <string.h>
#include <stdint.h>

#ifndef __HVX_ARCH__
#define __HVX_ARCH__ 81
#endif

AEEResult probe_v81_open(const char *uri, remote_handle64 *h) {
    (void)uri;
    *h = (remote_handle64)0x51573438ULL;
    return AEE_SUCCESS;
}

AEEResult probe_v81_close(remote_handle64 h) {
    (void)h;
    return AEE_SUCCESS;
}

AEEResult probe_v81_probe_info(
    remote_handle64 h,
    int32 *arch_ver,
    uint32 *vtcm_total_kb,
    uint32 *vtcm_avail_kb,
    int32 *vtcm_acquired_mb
) {
    (void)h;
    *arch_ver = __HVX_ARCH__;
    unsigned int page_size = 0, page_count = 0;
    if (HAP_query_total_VTCM(&page_size, &page_count) == 0) {
        *vtcm_total_kb = (uint32)(((uint64_t)page_size * page_count) / 1024ULL);
    } else {
        *vtcm_total_kb = 0;
    }

    unsigned int avail_blk = 0, max_pg = 0, num_pg = 0;
    if (HAP_query_avail_VTCM(&avail_blk, &max_pg, &num_pg) == 0) {
        *vtcm_avail_kb = (uint32)(avail_blk / 1024U);
    } else {
        *vtcm_avail_kb = 0;
    }

    *vtcm_acquired_mb = 0;
    static const int try_mb[] = {8, 4, 2, 1};
    for (int i = 0; i < 4; i++) {
        compute_res_attr_t attr;
        HAP_compute_res_attr_init(&attr);
        HAP_compute_res_attr_set_serialize(&attr, 1);
        HAP_compute_res_attr_set_vtcm_param(&attr, (unsigned int)(try_mb[i] * 1024 * 1024), 1);
        uint32_t ctx = HAP_compute_res_acquire(&attr, 1000000);
        if (ctx) {
            void *p = HAP_compute_res_attr_get_vtcm_ptr(&attr);
            if (p) {
                memset(p, 0, 128);
                *vtcm_acquired_mb = try_mb[i];
            }
            HAP_compute_res_release(ctx);
            break;
        }
    }
    return AEE_SUCCESS;
}

AEEResult probe_v81_probe_dot_i2(
    remote_handle64 h,
    int32 buf_fd,
    uint32 n_elems,
    const int8 *x_q,
    int x_qLen,
    float x_scale,
    int32 *sum_out
) {
    (void)h;
    (void)x_scale;
    if (!x_q || (uint32)x_qLen < n_elems || (n_elems & 127U) != 0) {
        return AEE_EBADPARM;
    }

    void *vaddr = NULL;
    uint64 paddr = 0;
    int err = HAP_mmap_get((int)buf_fd, &vaddr, &paddr);
    if (err != 0 || !vaddr) {
        return AEE_ENOSUCHMAP;
    }

    /* Acquire small VTCM page for scratch verification & unpack 2-bit codes {0,1,2,3} -> int8 */
    compute_res_attr_t attr;
    HAP_compute_res_attr_init(&attr);
    HAP_compute_res_attr_set_serialize(&attr, 1);
    HAP_compute_res_attr_set_vtcm_param(&attr, 1024U * 1024U, 1);
    uint32_t vtcm_ctx = HAP_compute_res_acquire(&attr, 500000);
    int8_t *w_scratch = vtcm_ctx ? (int8_t *)HAP_compute_res_attr_get_vtcm_ptr(&attr) : NULL;

    const uint8_t *packed = (const uint8_t *)vaddr;
    HVX_Vector vsum = Q6_V_vsplat_R(0);
    const HVX_Vector vmask3 = Q6_V_vsplat_R(0x03030303);

    /* Unpack 128 elements (32 packed bytes) per iteration into 128B HVX vector */
    int8_t __attribute__((aligned(128))) stack_w[128];
    int8_t __attribute__((aligned(128))) stack_x[128];
    int8_t *w_buf = w_scratch ? w_scratch : stack_w;
    int8_t *x_buf = w_scratch ? (w_scratch + 128) : stack_x;

    for (uint32 off = 0; off < n_elems; off += 128U) {
        const uint8_t *p = packed + (off >> 2);
        for (uint32 k = 0; k < 32U; k++) {
            uint8_t b = p[k];
            w_buf[k * 4 + 0] = (int8_t)(b & 0x3U);
            w_buf[k * 4 + 1] = (int8_t)((b >> 2) & 0x3U);
            w_buf[k * 4 + 2] = (int8_t)((b >> 4) & 0x3U);
            w_buf[k * 4 + 3] = (int8_t)((b >> 6) & 0x3U);
        }
        memcpy(x_buf, x_q + off, 128);
        HVX_Vector vw = *(const HVX_Vector *)w_buf;
        HVX_Vector vx = *(const HVX_Vector *)x_buf;
        vw = Q6_V_vand_VV(vw, vmask3);
        vsum = Q6_Vw_vrmpyacc_VwVbVb(vsum, vw, vx);
    }

    int32_t __attribute__((aligned(128))) lanes[32];
    *(HVX_Vector *)lanes = vsum;
    int32_t total = 0;
    for (int i = 0; i < 32; i++) {
        total += lanes[i];
    }
    *sum_out = total;

    if (vtcm_ctx) HAP_compute_res_release(vtcm_ctx);
    HAP_mmap_put((int)buf_fd);
    return AEE_SUCCESS;
}
