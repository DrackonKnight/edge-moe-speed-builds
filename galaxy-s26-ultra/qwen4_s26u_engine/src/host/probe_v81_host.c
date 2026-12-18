#define _GNU_SOURCE
#include "probe_v81.h"
#include "remote.h"
#include "rpcmem.h"
#include "AEEStdErr.h"
#include <errno.h>
#include <fcntl.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/statvfs.h>
#include <time.h>
#include <unistd.h>

static uint64_t now_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

static int cmp_u64(const void *a, const void *b) {
    uint64_t va = *(const uint64_t *)a;
    uint64_t vb = *(const uint64_t *)b;
    return (va > vb) - (va < vb);
}

static void print_sys_info(const char *path) {
    FILE *f = fopen("/proc/meminfo", "r");
    if (f) {
        char line[256];
        while (fgets(line, sizeof(line), f)) {
            if (strncmp(line, "MemTotal:", 9) == 0 ||
                strncmp(line, "MemFree:", 8) == 0 ||
                strncmp(line, "MemAvailable:", 13) == 0 ||
                strncmp(line, "Cached:", 7) == 0) {
                printf("  %s", line);
            }
        }
        fclose(f);
    }
    struct statvfs vfs;
    if (statvfs(path, &vfs) == 0) {
        double free_gb = (double)vfs.f_bavail * (double)vfs.f_frsize / 1e9;
        double total_gb = (double)vfs.f_blocks * (double)vfs.f_frsize / 1e9;
        printf("  Disk(%s): %.2f GB free / %.2f GB total\n", path, free_gb, total_gb);
    }
}

static int bench_odirect(const char *path) {
    const size_t file_mb = 32;
    const size_t file_bytes = file_mb * 1024ULL * 1024ULL;
    const size_t n_blocks = file_bytes / 4096ULL;

    uint8_t *blk = NULL;
    if (posix_memalign((void **)&blk, 4096, 4096) != 0) return -1;
    memset(blk, 0xA5, 4096);

    int wfd = open(path, O_CREAT | O_WRONLY | O_TRUNC, 0644);
    if (wfd < 0) {
        perror("open write odirect bench");
        free(blk);
        return -1;
    }
    for (size_t i = 0; i < n_blocks; i++) {
        blk[0] = (uint8_t)(i & 0xFFU);
        if (write(wfd, blk, 4096) != 4096) {
            close(wfd);
            free(blk);
            return -1;
        }
    }
    fsync(wfd);
    close(wfd);

    int rfd = open(path, O_RDONLY | O_DIRECT);
    if (rfd < 0) {
        printf("[PROBE] O_DIRECT open failed errno=%d (%s)\n", errno, strerror(errno));
        free(blk);
        unlink(path);
        return -1;
    }

    const int n_reads = 256;
    uint64_t lats[256];
    uint64_t rng = 0x123456789ABCDEF0ULL;
    for (int i = 0; i < n_reads; i++) {
        rng ^= rng << 13;
        rng ^= rng >> 7;
        rng ^= rng << 17;
        off_t off = (off_t)((rng % n_blocks) * 4096ULL);
        uint64_t t0 = now_ns();
        ssize_t n = pread(rfd, blk, 4096, off);
        uint64_t t1 = now_ns();
        if (n != 4096) {
            printf("[PROBE] O_DIRECT pread failed n=%zd errno=%d (%s)\n", n, errno, strerror(errno));
            close(rfd);
            free(blk);
            unlink(path);
            return -1;
        }
        lats[i] = t1 - t0;
    }
    qsort(lats, (size_t)n_reads, sizeof(uint64_t), cmp_u64);
    printf("[PROBE] O_DIRECT 4KB random read (%d ops on %zu MB): p50=%.1f us  p95=%.1f us  p99=%.1f us\n",
           n_reads, file_mb,
           (double)lats[n_reads / 2] / 1000.0,
           (double)lats[(n_reads * 95) / 100] / 1000.0,
           (double)lats[(n_reads * 99) / 100] / 1000.0);

    close(rfd);
    free(blk);
    unlink(path);
    return 0;
}

int main(int argc, char **argv) {
    const char *dir = (argc > 1) ? argv[1] : "/data/local/tmp/qwen4";
    printf("=== S26 Ultra Hexagon v81 + UFS O_DIRECT Stage 0 Probe ===\n");
    print_sys_info(dir);

    char bench_path[512];
    snprintf(bench_path, sizeof(bench_path), "%s/odirect_bench.bin", dir);
    bench_odirect(bench_path);

    struct remote_rpc_control_unsigned_module unsign = {0};
    unsign.domain = CDSP_DOMAIN_ID;
    unsign.enable = 1;
    int uerr = remote_session_control(DSPRPC_CONTROL_UNSIGNED_MODULE, &unsign, sizeof(unsign));
    printf("[PROBE] Unsigned PD (CDSP_DOMAIN_ID=%d): ret=0x%08x (%s)\n",
           CDSP_DOMAIN_ID, (unsigned)uerr, uerr == AEE_SUCCESS ? "OK" : "BLOCKED/FAIL");

    char uri[512];
    snprintf(uri, sizeof(uri),
             "file:///libprobe_v81_skel.so?probe_v81_skel_handle_invoke&_modver=1.0&_dom=cdsp");
    remote_handle64 h = 0;
    int oerr = probe_v81_open(uri, &h);
    if (oerr != AEE_SUCCESS) {
        printf("[PROBE] probe_v81_open('%s') FAILED: err=0x%08x\n", uri, (unsigned)oerr);
        return 2;
    }
    printf("[PROBE] probe_v81_open OK (handle=0x%llx)\n", (unsigned long long)h);

    int32_t arch_ver = 0, vtcm_acq_mb = 0;
    uint32_t vtcm_total_kb = 0, vtcm_avail_kb = 0;
    int ierr = probe_v81_probe_info(h, &arch_ver, &vtcm_total_kb, &vtcm_avail_kb, &vtcm_acq_mb);
    printf("[PROBE] probe_info ret=0x%08x: arch=v%d  vtcm_total=%u KB  vtcm_avail=%u KB  vtcm_acquired=%d MB\n",
           (unsigned)ierr, arch_ver, vtcm_total_kb, vtcm_avail_kb, vtcm_acq_mb);

    const uint32_t n_elems = 2048;
    const size_t packed_bytes = n_elems / 4;
    uint8_t *w_dma = (uint8_t *)rpcmem_alloc(RPCMEM_HEAP_ID_SYSTEM, RPCMEM_DEFAULT_FLAGS, (int)packed_bytes);
    if (!w_dma) {
        printf("[PROBE] rpcmem_alloc failed\n");
        probe_v81_close(h);
        return 3;
    }
    int w_fd = rpcmem_to_fd(w_dma);
    int merr = fastrpc_mmap(CDSP_DOMAIN_ID, w_fd, w_dma, 0, packed_bytes, FASTRPC_MAP_FD);
    printf("[PROBE] rpcmem fd=%d fastrpc_mmap ret=0x%08x\n", w_fd, (unsigned)merr);

    int8_t x_q[2048];
    int32_t cpu_sum = 0;
    for (uint32_t i = 0; i < packed_bytes; i++) {
        w_dma[i] = (uint8_t)(((i * 37U) ^ 0x5AU) & 0xFFU);
    }
    for (uint32_t i = 0; i < n_elems; i++) {
        x_q[i] = (int8_t)(((int)(i % 19) - 9));
        uint8_t code = (w_dma[i >> 2] >> ((i & 3U) * 2U)) & 0x3U;
        cpu_sum += (int32_t)code * (int32_t)x_q[i];
    }

    int32_t dsp_sum = 0;
    int derr = probe_v81_probe_dot_i2(h, w_fd, n_elems, x_q, (int)n_elems, 1.0f, &dsp_sum);
    printf("[PROBE] HVX INT2 dot ret=0x%08x: cpu_sum=%d  dsp_sum=%d  match=%s\n",
           (unsigned)derr, cpu_sum, dsp_sum, (cpu_sum == dsp_sum && derr == AEE_SUCCESS) ? "PASS" : "FAIL");

    fastrpc_munmap(CDSP_DOMAIN_ID, w_fd, w_dma, packed_bytes);
    rpcmem_free(w_dma);
    probe_v81_close(h);
    return (derr == AEE_SUCCESS && cpu_sum == dsp_sum) ? 0 : 4;
}
