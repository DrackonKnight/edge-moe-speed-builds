#include "tokenizer_qwen4.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static uint64_t fnv1a_bytes(const uint8_t *p, size_t len) {
    uint64_t h = 14695981039346656037ULL;
    for (size_t i = 0; i < len; i++) {
        h ^= (uint64_t)p[i];
        h *= 1099511628211ULL;
    }
    return h;
}

static void insert_vocab_hash(Qw4Tokenizer *t, uint32_t entry_idx) {
    const Qw4VocabEntry *e = &t->vocab[entry_idx];
    uint64_t mask = (uint64_t)t->hash_cap - 1ULL;
    uint64_t pos = fnv1a_bytes(e->bytes, e->len) & mask;
    while (t->hash_keys[pos] != 0) {
        pos = (pos + 1ULL) & mask;
    }
    t->hash_keys[pos] = entry_idx + 1U;
}

static int32_t lookup_vocab(const Qw4Tokenizer *t, const uint8_t *p, size_t len) {
    if (!t->hash_keys || t->hash_cap == 0 || len == 0 || len > 512) return -1;
    uint64_t mask = (uint64_t)t->hash_cap - 1ULL;
    uint64_t pos = fnv1a_bytes(p, len) & mask;
    while (t->hash_keys[pos] != 0) {
        uint32_t idx = t->hash_keys[pos] - 1U;
        const Qw4VocabEntry *e = &t->vocab[idx];
        if ((size_t)e->len == len && memcmp(e->bytes, p, len) == 0) {
            return (int32_t)e->id;
        }
        pos = (pos + 1ULL) & mask;
    }
    return -1;
}

void qw4_tok_init_fallback(Qw4Tokenizer *t, uint32_t vocab_size, int32_t bos_id, int32_t eos_id) {
    memset(t, 0, sizeof(*t));
    t->vocab_size = vocab_size;
    t->bos_id = bos_id;
    t->eos_id = eos_id;
    t->im_start_id = -1;
    t->im_end_id = eos_id;
    t->think_open_id = -1;
    t->think_close_id = -1;
    for (int i = 0; i < 256; i++) {
        t->byte_id[i] = (i < (int)vocab_size) ? i : (i % (int)vocab_size);
    }
    t->loaded = 1;
}

/* Binary format QW4TOK1:
 *   char magic[8] = "QW4TOK1\0"
 *   uint32_t vocab_size, n_entries, n_specials
 *   int32_t bos_id, eos_id, im_start_id, im_end_id, think_open_id, think_close_id
 *   entries[n_entries]: uint32_t id, uint16_t len, uint8_t bytes[len]
 *   specials[n_specials]: uint32_t id, uint16_t len, uint8_t utf8[len]
 */
int qw4_tok_load(Qw4Tokenizer *t, const char *path) {
    memset(t, 0, sizeof(*t));
    FILE *f = fopen(path, "rb");
    if (!f) return -1;

    uint8_t magic[8];
    if (fread(magic, 1, 8, f) != 8 || memcmp(magic, QW4_TOK_MAGIC, 8) != 0) {
        fclose(f);
        return -1;
    }

    uint32_t hdr_u32[3];
    int32_t  hdr_i32[6];
    if (fread(hdr_u32, sizeof(uint32_t), 3, f) != 3 ||
        fread(hdr_i32, sizeof(int32_t), 6, f) != 6) {
        fclose(f);
        return -1;
    }
    t->vocab_size     = hdr_u32[0];
    uint32_t n_ent    = hdr_u32[1];
    t->n_specials     = hdr_u32[2];
    t->bos_id         = hdr_i32[0];
    t->eos_id         = hdr_i32[1];
    t->im_start_id    = hdr_i32[2];
    t->im_end_id      = hdr_i32[3];
    t->think_open_id  = hdr_i32[4];
    t->think_close_id = hdr_i32[5];

    for (int i = 0; i < 256; i++) t->byte_id[i] = i;

    t->vocab = (Qw4VocabEntry *)calloc(t->vocab_size + 1U, sizeof(Qw4VocabEntry));
    uint32_t cap = 16;
    while (cap < n_ent * 2U) cap <<= 1U;
    t->hash_cap = cap;
    t->hash_keys = (uint32_t *)calloc(cap, sizeof(uint32_t));
    if (!t->vocab || !t->hash_keys) {
        fclose(f);
        qw4_tok_free(t);
        return -1;
    }

    for (uint32_t i = 0; i < n_ent; i++) {
        uint32_t id = 0;
        uint16_t len = 0;
        if (fread(&id, 4, 1, f) != 1 || fread(&len, 2, 1, f) != 1) {
            fclose(f);
            qw4_tok_free(t);
            return -1;
        }
        uint8_t *buf = (uint8_t *)malloc((size_t)len + 1U);
        if (!buf || (len > 0 && fread(buf, 1, len, f) != len)) {
            free(buf);
            fclose(f);
            qw4_tok_free(t);
            return -1;
        }
        buf[len] = 0;
        if (id < t->vocab_size) {
            t->vocab[id].bytes = buf;
            t->vocab[id].len = len;
            t->vocab[id].id = id;
            insert_vocab_hash(t, id);
            if (len == 1) t->byte_id[buf[0]] = (int32_t)id;
        } else {
            free(buf);
        }
    }

    if (t->n_specials > 0) {
        t->specials = (Qw4SpecialEntry *)calloc(t->n_specials, sizeof(Qw4SpecialEntry));
        for (uint32_t i = 0; i < t->n_specials; i++) {
            uint32_t id = 0;
            uint16_t len = 0;
            if (fread(&id, 4, 1, f) != 1 || fread(&len, 2, 1, f) != 1) {
                fclose(f);
                qw4_tok_free(t);
                return -1;
            }
            char *s = (char *)malloc((size_t)len + 1U);
            if (!s || (len > 0 && fread(s, 1, len, f) != len)) {
                free(s);
                fclose(f);
                qw4_tok_free(t);
                return -1;
            }
            s[len] = '\0';
            t->specials[i].id = id;
            t->specials[i].text = s;
        }
    }

    fclose(f);
    t->loaded = 1;
    return 0;
}

void qw4_tok_free(Qw4Tokenizer *t) {
    if (t->vocab) {
        for (uint32_t i = 0; i < t->vocab_size; i++) free(t->vocab[i].bytes);
        free(t->vocab);
    }
    free(t->hash_keys);
    if (t->specials) {
        for (uint32_t i = 0; i < t->n_specials; i++) free(t->specials[i].text);
        free(t->specials);
    }
    memset(t, 0, sizeof(*t));
}

/* Greedy longest-match / BPE rank encoding over byte sequences + special token matching */
static int encode_piece(const Qw4Tokenizer *t, const uint8_t *p, size_t len, int32_t *out, int max_out) {
    int count = 0;
    if (!t->vocab) {
        for (size_t i = 0; i < len && count < max_out; i++) {
            out[count++] = t->byte_id[p[i]];
        }
        return count;
    }

    /* Simple BPE merge over chunk up to 256 bytes: start from bytes and merge lowest rank pair */
    size_t pos = 0;
    while (pos < len && count < max_out) {
        size_t chunk = (len - pos > 128) ? 128 : (len - pos);
        int32_t toks[128];
        size_t nt = chunk;
        for (size_t i = 0; i < nt; i++) toks[i] = t->byte_id[p[pos + i]];

        while (nt >= 2) {
            int32_t best_id = INT32_MAX;
            size_t  best_idx = SIZE_MAX;
            for (size_t i = 0; i + 1 < nt; i++) {
                uint32_t a = (uint32_t)toks[i];
                uint32_t b = (uint32_t)toks[i + 1];
                if (a >= t->vocab_size || b >= t->vocab_size || !t->vocab[a].bytes || !t->vocab[b].bytes) continue;
                size_t la = t->vocab[a].len, lb = t->vocab[b].len;
                if (la + lb > 256) continue;
                uint8_t comb[256];
                memcpy(comb, t->vocab[a].bytes, la);
                memcpy(comb + la, t->vocab[b].bytes, lb);
                int32_t mid = lookup_vocab(t, comb, la + lb);
                if (mid >= 0 && mid < best_id) {
                    best_id = mid;
                    best_idx = i;
                }
            }
            if (best_idx == SIZE_MAX) break;
            toks[best_idx] = best_id;
            for (size_t j = best_idx + 1; j + 1 < nt; j++) toks[j] = toks[j + 1];
            nt--;
        }

        for (size_t i = 0; i < nt && count < max_out; i++) {
            out[count++] = toks[i];
        }
        pos += chunk;
    }
    return count;
}

int qw4_tok_encode(const Qw4Tokenizer *t, const char *text, int allow_special, int32_t *out_ids, int max_ids) {
    if (!text) return 0;
    size_t n = strlen(text);
    int out_n = 0;
    size_t i = 0, piece_start = 0;

    while (i < n && out_n < max_ids) {
        int matched = -1;
        size_t matched_len = 0;
        if (allow_special && t->specials) {
            for (uint32_t s = 0; s < t->n_specials; s++) {
                const char *st = t->specials[s].text;
                size_t slen = strlen(st);
                if (slen > matched_len && i + slen <= n && memcmp(text + i, st, slen) == 0) {
                    matched = (int)t->specials[s].id;
                    matched_len = slen;
                }
            }
        }
        if (matched >= 0) {
            if (i > piece_start) {
                int added = encode_piece(t, (const uint8_t *)(text + piece_start), i - piece_start, out_ids + out_n, max_ids - out_n);
                out_n += added;
            }
            if (out_n < max_ids) out_ids[out_n++] = (int32_t)matched;
            i += matched_len;
            piece_start = i;
        } else {
            i++;
        }
    }
    if (n > piece_start && out_n < max_ids) {
        int added = encode_piece(t, (const uint8_t *)(text + piece_start), n - piece_start, out_ids + out_n, max_ids - out_n);
        out_n += added;
    }
    return out_n;
}

int qw4_tok_encode_chat(const Qw4Tokenizer *t, const char *system_prompt, const char *user_prompt,
                        int enable_thinking, int32_t *out_ids, int max_ids) {
    int n = 0;
    const char *eff = enable_thinking ? "Reasoning effort is set to high." : "Reasoning effort is set to off.";

    /* Mirrors encoding_qwen4.py Qwen4ChatEncoder:
     * <|im_start|>system\nReasoning effort is set to {high|off}.<|im_end|>\n
     * (plus optional user system prompt if distinct)
     * <|im_start|>user\n{user_prompt}<|im_end|>\n
     * <|im_start|>assistant\n<think>[</think>] */
    if (t->im_start_id >= 0 && t->im_end_id >= 0 && t->think_open_id >= 0 && t->think_close_id >= 0) {
        char sysbuf[2048];
        if (system_prompt && system_prompt[0]) {
            snprintf(sysbuf, sizeof(sysbuf), "%s\n\n%s", eff, system_prompt);
        } else {
            snprintf(sysbuf, sizeof(sysbuf), "%s", eff);
        }
        if (n < max_ids) out_ids[n++] = t->im_start_id;
        n += encode_piece(t, (const uint8_t *)"system\n", 7, out_ids + n, max_ids - n);
        n += encode_piece(t, (const uint8_t *)sysbuf, strlen(sysbuf), out_ids + n, max_ids - n);
        if (n < max_ids) out_ids[n++] = t->im_end_id;
        n += encode_piece(t, (const uint8_t *)"\n", 1, out_ids + n, max_ids - n);

        if (n < max_ids) out_ids[n++] = t->im_start_id;
        n += encode_piece(t, (const uint8_t *)"user\n", 5, out_ids + n, max_ids - n);
        if (user_prompt) {
            n += encode_piece(t, (const uint8_t *)user_prompt, strlen(user_prompt), out_ids + n, max_ids - n);
        }
        if (n < max_ids) out_ids[n++] = t->im_end_id;
        n += encode_piece(t, (const uint8_t *)"\n", 1, out_ids + n, max_ids - n);

        if (n < max_ids) out_ids[n++] = t->im_start_id;
        n += encode_piece(t, (const uint8_t *)"assistant\n", 10, out_ids + n, max_ids - n);
        if (n < max_ids) out_ids[n++] = t->think_open_id;
        if (!enable_thinking && n < max_ids) out_ids[n++] = t->think_close_id;
        return n;
    }

    return qw4_tok_encode(t, user_prompt ? user_prompt : "", 0, out_ids, max_ids);
}

int qw4_tok_decode(const Qw4Tokenizer *t, int32_t token_id, char *out_buf, size_t cap) {
    if (cap == 0) return 0;
    out_buf[0] = '\0';
    if (token_id < 0) return 0;
    if (t->specials) {
        for (uint32_t i = 0; i < t->n_specials; i++) {
            if ((int32_t)t->specials[i].id == token_id) {
                size_t l = strlen(t->specials[i].text);
                if (l >= cap) l = cap - 1U;
                memcpy(out_buf, t->specials[i].text, l);
                out_buf[l] = '\0';
                return (int)l;
            }
        }
    }
    if (t->vocab && (uint32_t)token_id < t->vocab_size && t->vocab[token_id].bytes) {
        size_t l = t->vocab[token_id].len;
        if (l >= cap) l = cap - 1U;
        memcpy(out_buf, t->vocab[token_id].bytes, l);
        out_buf[l] = '\0';
        return (int)l;
    }
    if (token_id < 256 && cap >= 2) {
        out_buf[0] = (char)(uint8_t)token_id;
        out_buf[1] = '\0';
        return 1;
    }
    return 0;
}
