#include "qwen4_engine.h"
#include "http_server.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int print_tok(int32_t id, const char *piece, int is_thought, void *ctx) {
    (void)id;
    (void)is_thought;
    (void)ctx;
    fputs(piece, stdout);
    fflush(stdout);
    return 0;
}

static void usage(const char *prog) {
    printf("Usage: %s --model <qwen4.bin> [--engram <engram.bin>] [--tokenizer <tok.qw4>]\n"
           "  [--backend cpu|v81|metal] [--expert-cache-mb 3584] [--max-ctx 2048]\n"
           "  [--mtp] [--no-think] [--serve 127.0.0.1:8080]\n"
           "  [--prompt <text>] [--tokens 1,2,3] [--max-tokens 64] [--verify-logits <out.bin>]\n", prog);
}

int main(int argc, char **argv) {
    const char *model_path = NULL;
    const char *engram_path = NULL;
    const char *tok_path = NULL;
    const char *serve_addr = NULL;
    const char *prompt = NULL;
    const char *tokens_csv = NULL;
    const char *verify_path = NULL;
    Qw4BackendMode backend = QW4_BACKEND_CPU;
    size_t expert_cache_mb = 3584; /* Safe default for 12 GB S26 Ultra alongside 5-6 GB Android OS */
    uint32_t max_ctx = 2048;
    int enable_mtp = -1;
    int think = 1;
    int max_tokens = 64;

    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--model") == 0 && i + 1 < argc) model_path = argv[++i];
        else if (strcmp(argv[i], "--engram") == 0 && i + 1 < argc) engram_path = argv[++i];
        else if (strcmp(argv[i], "--tokenizer") == 0 && i + 1 < argc) tok_path = argv[++i];
        else if (strcmp(argv[i], "--backend") == 0 && i + 1 < argc) {
            const char *b = argv[++i];
            if (strcmp(b, "v81") == 0 || strcmp(b, "npu") == 0) backend = QW4_BACKEND_HEXAGON_V81;
            else if (strcmp(b, "metal") == 0 || strcmp(b, "gpu") == 0) backend = QW4_BACKEND_METAL;
            else backend = QW4_BACKEND_CPU;
        }
        else if (strcmp(argv[i], "--expert-cache-mb") == 0 && i + 1 < argc) expert_cache_mb = (size_t)atol(argv[++i]);
        else if (strcmp(argv[i], "--max-ctx") == 0 && i + 1 < argc) max_ctx = (uint32_t)atoi(argv[++i]);
        else if (strcmp(argv[i], "--mtp") == 0) enable_mtp = 1;
        else if (strcmp(argv[i], "--no-mtp") == 0) enable_mtp = 0;
        else if (strcmp(argv[i], "--no-think") == 0) think = 0;
        else if (strcmp(argv[i], "--serve") == 0 && i + 1 < argc) serve_addr = argv[++i];
        else if (strcmp(argv[i], "--prompt") == 0 && i + 1 < argc) prompt = argv[++i];
        else if (strcmp(argv[i], "--tokens") == 0 && i + 1 < argc) tokens_csv = argv[++i];
        else if (strcmp(argv[i], "--max-tokens") == 0 && i + 1 < argc) max_tokens = atoi(argv[++i]);
        else if (strcmp(argv[i], "--verify-logits") == 0 && i + 1 < argc) verify_path = argv[++i];
        else if (strcmp(argv[i], "--help") == 0) { usage(argv[0]); return 0; }
    }

    if (enable_mtp < 0) enable_mtp = (backend == QW4_BACKEND_METAL) ? 1 : 0;

    if (!model_path) {
        usage(argv[0]);
        return 1;
    }

    Qw4Engine engine;
    if (qw4_engine_init(&engine, model_path, engram_path, tok_path, backend,
                        expert_cache_mb, max_ctx, enable_mtp) != 0) {
        fprintf(stderr, "Engine initialization failed.\n");
        return 2;
    }

    if (verify_path) {
        int32_t ids[512];
        int nid = 0;
        if (tokens_csv) {
            char *dup = strdup(tokens_csv);
            char *tok = strtok(dup, ",");
            while (tok && nid < 512) {
                ids[nid++] = atoi(tok);
                tok = strtok(NULL, ",");
            }
            free(dup);
        } else {
            ids[0] = engine.hdr.bos_token_id;
            nid = 1;
        }
        for (int i = 0; i < nid; i++) {
            if (qw4_engine_step(&engine, ids[i]) != 0) {
                fprintf(stderr, "step failed at %d\n", i);
                qw4_engine_free(&engine);
                return 3;
            }
        }
        FILE *vf = fopen(verify_path, "wb");
        if (!vf) { qw4_engine_free(&engine); return 4; }
        fwrite(engine.logits, sizeof(float), engine.hdr.vocab_size, vf);
        fclose(vf);
        printf("Verified %d steps; wrote %u logits -> %s (cache hits=%llu misses=%llu, rss=%.1f MB)\n",
               nid, engine.hdr.vocab_size, verify_path,
               (unsigned long long)engine.exp_cache.hits,
               (unsigned long long)engine.exp_cache.misses,
               qw4_get_rss_mb());
        qw4_engine_free(&engine);
        return 0;
    }

    if (serve_addr) {
        char host[128] = "127.0.0.1";
        int port = 8080;
        const char *colon = strchr(serve_addr, ':');
        if (colon) {
            size_t hl = (size_t)(colon - serve_addr);
            if (hl >= sizeof(host)) {
                fprintf(stderr, "Invalid --serve host: %s\n", serve_addr);
                qw4_engine_free(&engine);
                return 1;
            }
            if (hl > 0) {
                memcpy(host, serve_addr, hl);
                host[hl] = '\0';
            }
            port = atoi(colon + 1);
        } else {
            int all_digits = serve_addr[0] != '\0';
            for (const char *c = serve_addr; *c; c++) {
                if (*c < '0' || *c > '9') { all_digits = 0; break; }
            }
            if (all_digits) {
                port = atoi(serve_addr);
            } else {
                snprintf(host, sizeof(host), "%s", serve_addr);
            }
        }
        if (port <= 0 || port > 65535) {
            fprintf(stderr, "Invalid --serve port (%d) in '%s'\n", port, serve_addr);
            qw4_engine_free(&engine);
            return 1;
        }
        int rc = qw4_serve_http(&engine, host, port);
        qw4_engine_free(&engine);
        return rc;
    }

    int32_t ids[2048];
    int nid = qw4_tok_encode_chat(&engine.tok, NULL, prompt ? prompt : "Hello", think, ids, 2048);
    if (nid <= 0) { ids[0] = engine.hdr.bos_token_id; nid = 1; }
    qw4_engine_generate(&engine, ids, nid, max_tokens, 0.0f, 1, print_tok, NULL);
    printf("\n\n[STATS] read=%.1f tok/s | write=%.1f tok/s | zero-miss=%.1f tok/s | mtp=%.1f%% | hits=%llu misses=%llu | rss=%.1f MB\n",
           engine.last_read_tps, engine.last_write_tps, engine.zero_miss_tps,
           engine.mtp_accept_pct,
           (unsigned long long)engine.exp_cache.hits,
           (unsigned long long)engine.exp_cache.misses,
           engine.rss_mb);

    qw4_engine_free(&engine);
    return 0;
}
