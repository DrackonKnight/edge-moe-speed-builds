#ifndef TOKENIZER_QWEN4_H
#define TOKENIZER_QWEN4_H

#include <stdint.h>
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

#define QW4_TOK_MAGIC "QW4TOK1\0"

typedef struct {
    uint8_t *bytes;
    uint16_t len;
    uint32_t id;
} Qw4VocabEntry;

typedef struct {
    char     *text;
    uint32_t  id;
} Qw4SpecialEntry;

typedef struct {
    uint32_t         vocab_size;
    int32_t          bos_id;
    int32_t          eos_id;
    int32_t          im_start_id;
    int32_t          im_end_id;
    int32_t          think_open_id;
    int32_t          think_close_id;
    int32_t          byte_id[256]; /* fallback single-byte token IDs */
    Qw4VocabEntry   *vocab;
    uint32_t        *hash_keys;   /* open-addressing lookup into vocab index (+1, 0=empty) */
    uint32_t         hash_cap;
    Qw4SpecialEntry *specials;
    uint32_t         n_specials;
    int              loaded;
} Qw4Tokenizer;

int  qw4_tok_load(Qw4Tokenizer *t, const char *path);
void qw4_tok_init_fallback(Qw4Tokenizer *t, uint32_t vocab_size, int32_t bos_id, int32_t eos_id);
void qw4_tok_free(Qw4Tokenizer *t);

/* Encode plain text (or chat prompt with Think toggle). Returns token count or -1. */
int qw4_tok_encode(const Qw4Tokenizer *t, const char *text, int allow_special, int32_t *out_ids, int max_ids);
int qw4_tok_encode_chat(const Qw4Tokenizer *t, const char *system_prompt, const char *user_prompt,
                        int enable_thinking, int32_t *out_ids, int max_ids);

/* Decode single token ID -> UTF-8 string into out_buf (returns bytes written). */
int qw4_tok_decode(const Qw4Tokenizer *t, int32_t token_id, char *out_buf, size_t cap);

#ifdef __cplusplus
}
#endif

#endif /* TOKENIZER_QWEN4_H */
