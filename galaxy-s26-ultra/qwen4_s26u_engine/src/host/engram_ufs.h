#ifndef ENGRAM_UFS_H
#define ENGRAM_UFS_H

#include "qwen4_format.h"
#include <stdint.h>
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    int      fd;
    int      is_odirect;
    uint8_t *bounce;
    size_t   bounce_cap;
    uint64_t bytes_read;
    uint64_t read_ops;
} Qw4DirectReader;

int  qw4_direct_open(Qw4DirectReader *r, const char *path, size_t max_chunk_bytes);
void qw4_direct_close(Qw4DirectReader *r);
int  qw4_direct_pread(Qw4DirectReader *r, uint64_t offset, size_t len, void *dst);

typedef struct {
    Qw4DirectReader reader;
    Qw4EngramHeader hdr;
    int64_t         prev_tok[8]; /* rolling token history before current pos (init to eos_token_id) */
} Qw4EngramStore;

int  qw4_engram_open(Qw4EngramStore *s, const char *path);
void qw4_engram_close(Qw4EngramStore *s);
void qw4_engram_reset(Qw4EngramStore *s);

/* Compute the ngram_heads table indices for `token_id`, advance rolling history,
 * fetch all `ngram_heads` rows straight via O_DIRECT, and dequantize into
 * `emb_out[hdr.ngram_heads * hdr.head_dim]` (i.e. ple_embed_dim). */
int qw4_engram_step(Qw4EngramStore *s, int32_t token_id, float *emb_out);

#ifdef __cplusplus
}
#endif

#endif /* ENGRAM_UFS_H */
