#define _GNU_SOURCE
#include "engram_ufs.h"
#include "qwen4_math.h"
#include <errno.h>
#include <fcntl.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#define QW4_BLK_ALIGN 4096ULL

int qw4_direct_open(Qw4DirectReader *r, const char *path, size_t max_chunk_bytes) {
    memset(r, 0, sizeof(*r));
    r->fd = -1;
    size_t need = ((max_chunk_bytes + QW4_BLK_ALIGN * 2ULL - 1ULL) & ~(QW4_BLK_ALIGN - 1ULL));
    if (need < QW4_BLK_ALIGN * 2ULL) need = QW4_BLK_ALIGN * 2ULL;

    if (posix_memalign((void **)&r->bounce, (size_t)QW4_BLK_ALIGN, need) != 0) {
        return -1;
    }
    r->bounce_cap = need;

#ifdef __linux__
    r->fd = open(path, O_RDONLY | O_DIRECT);
    if (r->fd >= 0) {
        r->is_odirect = 1;
    } else {
        r->fd = open(path, O_RDONLY);
        r->is_odirect = 0;
    }
#elif defined(__APPLE__)
    r->fd = open(path, O_RDONLY);
    if (r->fd >= 0) {
        if (fcntl(r->fd, F_NOCACHE, 1) == 0) r->is_odirect = 1;
    }
#else
    r->fd = open(path, O_RDONLY);
#endif
    if (r->fd < 0) {
        free(r->bounce);
        r->bounce = NULL;
        return -1;
    }
    return 0;
}

void qw4_direct_close(Qw4DirectReader *r) {
    if (r->fd >= 0) close(r->fd);
    free(r->bounce);
    memset(r, 0, sizeof(*r));
    r->fd = -1;
}

int qw4_direct_pread(Qw4DirectReader *r, uint64_t offset, size_t len, void *dst) {
    if (r->fd < 0 || !dst) return -1;
    if (len == 0) return 0;

    uint8_t *out = (uint8_t *)dst;
    size_t done = 0;
    while (done < len) {
        uint64_t cur_off = offset + done;
        uint64_t aligned_off = cur_off & ~(QW4_BLK_ALIGN - 1ULL);
        size_t intra = (size_t)(cur_off - aligned_off);
        size_t max_payload = r->bounce_cap - intra;
        size_t want = (len - done) < max_payload ? (len - done) : max_payload;
        size_t read_len = ((intra + want + QW4_BLK_ALIGN - 1ULL) & ~(QW4_BLK_ALIGN - 1ULL));
        if (read_len > r->bounce_cap) read_len = r->bounce_cap;

        ssize_t n = pread(r->fd, r->bounce, read_len, (off_t)aligned_off);
        if (n < 0) {
#ifdef __linux__
            if (r->is_odirect && errno == EINVAL) {
                /* Fallback for filesystems rejecting O_DIRECT */
                int flags = fcntl(r->fd, F_GETFL, 0);
                if (flags >= 0) (void)fcntl(r->fd, F_SETFL, flags & ~O_DIRECT);
                r->is_odirect = 0;
                n = pread(r->fd, r->bounce, read_len, (off_t)aligned_off);
            }
#endif
            if (n < 0) return -1;
        }
        if ((size_t)n < intra + want) {
            /* May hit exact EOF when reading aligned tail */
            if ((size_t)n <= intra) return -1;
            want = (size_t)n - intra;
        }
        memcpy(out + done, r->bounce + intra, want);
        done += want;
        r->bytes_read += (uint64_t)read_len;
        r->read_ops++;
    }
    return 0;
}

int qw4_engram_open(Qw4EngramStore *s, const char *path) {
    memset(s, 0, sizeof(*s));
    s->reader.fd = -1;
    if (qw4_direct_open(&s->reader, path, 16384) != 0) return -1;
    if (qw4_direct_pread(&s->reader, 0, sizeof(Qw4EngramHeader), &s->hdr) != 0) {
        qw4_direct_close(&s->reader);
        return -1;
    }
    if (memcmp(s->hdr.magic, QW4_ENG_MAGIC, 8) != 0 || s->hdr.ngram_heads > QW4_MAX_NGRAM_HD) {
        qw4_direct_close(&s->reader);
        return -1;
    }
    qw4_engram_reset(s);
    return 0;
}

void qw4_engram_close(Qw4EngramStore *s) {
    qw4_direct_close(&s->reader);
}

void qw4_engram_reset(Qw4EngramStore *s) {
    for (int i = 0; i < 8; i++) {
        s->prev_tok[i] = (int64_t)s->hdr.eos_token_id;
    }
}

int qw4_engram_step(Qw4EngramStore *s, int32_t token_id, float *emb_out) {
    const uint32_t n_sz = s->hdr.ngram_size;
    const uint32_t h_per = s->hdr.heads_per_ngram;
    const uint32_t ctx_len = (n_sz > 1) ? (n_sz - 1U) : 0U;
    const int64_t eos = (int64_t)s->hdr.eos_token_id;

    /* Match Qwen4MoeTextNGramEmbedding._shift_right_ignore_eos exact semantics:
     * history = [prev_tok[0..ctx_len-1], token_id].
     * For current position `cur`:
     *   shift 0 = token_id
     *   shift k (k>=1) = prev if none of [cur-1 .. cur-k] equal eos, else eos. */
    int64_t shifted[8];
    shifted[0] = (int64_t)token_id;
    int hit_eos = 0;
    for (uint32_t k = 1; k < n_sz && k < 8U; k++) {
        int64_t p = s->prev_tok[ctx_len - k];
        if (p == eos) hit_eos = 1;
        shifted[k] = hit_eos ? eos : p;
    }

    /* Update rolling context for next step */
    if (ctx_len > 0) {
        for (uint32_t i = 0; i + 1 < ctx_len; i++) {
            s->prev_tok[i] = s->prev_tok[i + 1];
        }
        s->prev_tok[ctx_len - 1] = (int64_t)token_id;
    }

    uint8_t row_buf[4096];
    if (s->hdr.row_bytes > sizeof(row_buf)) return -1;

    for (uint32_t ng = 2; ng <= n_sz; ng++) {
        uint32_t start_h = (ng - 2U) * h_per;
        int64_t mixed = shifted[0] * s->hdr.layer_multipliers[0];
        for (uint32_t pos = 1; pos < ng; pos++) {
            mixed ^= (shifted[pos] * s->hdr.layer_multipliers[pos]);
        }
        for (uint32_t hi = 0; hi < h_per; hi++) {
            uint32_t h = start_h + hi;
            uint64_t vs = s->hdr.head_vocab_sizes[h];
            uint64_t off = s->hdr.head_offsets[h];
            /* Python torch.remainder matches Euclidean mod >= 0 for positive vs */
            int64_t rem = mixed % (int64_t)vs;
            if (rem < 0) rem += (int64_t)vs;
            uint64_t row_idx = off + (uint64_t)rem;
            uint64_t file_off = s->hdr.table_offset + row_idx * (uint64_t)s->hdr.row_bytes;
            if (qw4_direct_pread(&s->reader, file_off, s->hdr.row_bytes, row_buf) != 0) {
                return -1;
            }
            qw4_dequant_row(row_buf, s->hdr.dtype, s->hdr.head_dim,
                            emb_out + (size_t)h * (size_t)s->hdr.head_dim);
        }
    }
    return 0;
}
