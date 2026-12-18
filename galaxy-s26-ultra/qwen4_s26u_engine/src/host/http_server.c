#include "http_server.h"
#include "web_ui.h"
#include <arpa/inet.h>
#include <ctype.h>
#include <errno.h>
#include <math.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <pthread.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>
#include <sys/socket.h>
#include <sys/time.h>
#include <time.h>
#include <unistd.h>

#define QW4_MAX_REQ_BYTES 65536
#define QW4_MAX_CONNS     32

static int send_all(int fd, const void *buf, size_t len) {
    const uint8_t *p = (const uint8_t *)buf;
    size_t sent = 0;
#ifdef MSG_NOSIGNAL
    const int flags = MSG_NOSIGNAL;
#else
    const int flags = 0;
#endif
    while (sent < len) {
        ssize_t n = send(fd, p + sent, len - sent, flags);
        if (n < 0) {
            if (errno == EINTR) continue;
            return -1;
        }
        if (n == 0) return -1;
        sent += (size_t)n;
    }
    return 0;
}

static void send_http_reply(int fd, const char *status, const char *ctype, const char *extra_hdr,
                            const void *body, size_t body_len, int send_body) {
    char hdr[512];
    int hlen = snprintf(hdr, sizeof(hdr),
                        "HTTP/1.1 %s\r\nContent-Type: %s\r\nContent-Length: %zu\r\n%sConnection: close\r\n\r\n",
                        status, ctype, body_len, extra_hdr ? extra_hdr : "");
    if (hlen <= 0) return;
    if ((size_t)hlen >= sizeof(hdr)) hlen = (int)sizeof(hdr) - 1;
    if (send_all(fd, hdr, (size_t)hlen) != 0) return;
    if (send_body && body && body_len > 0) {
        (void)send_all(fd, body, body_len);
    }
}

static void json_escape(const char *src, char *dst, size_t cap) {
    size_t j = 0;
    for (size_t i = 0; src[i] && j + 7 < cap; i++) {
        unsigned char c = (unsigned char)src[i];
        if (c == '"' || c == '\\') { dst[j++] = '\\'; dst[j++] = (char)c; }
        else if (c == '\n') { dst[j++] = '\\'; dst[j++] = 'n'; }
        else if (c == '\r') { dst[j++] = '\\'; dst[j++] = 'r'; }
        else if (c == '\t') { dst[j++] = '\\'; dst[j++] = 't'; }
        else if (c == '\b') { dst[j++] = '\\'; dst[j++] = 'b'; }
        else if (c == '\f') { dst[j++] = '\\'; dst[j++] = 'f'; }
        else if (c < 0x20) {
            int wn = snprintf(dst + j, cap - j, "\\u%04x", c);
            if (wn > 0) j += (size_t)wn;
        } else {
            dst[j++] = (char)c;
        }
    }
    dst[j] = '\0';
}

/* Top-level JSON object scanner: finds `key` ONLY at object depth 1 (never inside string values). */
static const char *find_json_key_val(const char *body, const char *key) {
    if (!body || !key) return NULL;
    size_t klen = strlen(key);
    const char *p = body;
    while (*p && isspace((unsigned char)*p)) p++;
    if (*p != '{') return NULL;
    p++;
    int depth = 1;
    int expect_key = 1;
    while (*p && depth > 0) {
        while (*p && isspace((unsigned char)*p)) p++;
        if (!*p) break;
        if (*p == '{' || *p == '[') {
            depth++;
            expect_key = 0;
            p++;
            continue;
        }
        if (*p == '}' || *p == ']') {
            depth--;
            expect_key = 0;
            p++;
            continue;
        }
        if (*p == ',') {
            p++;
            if (depth == 1) expect_key = 1;
            continue;
        }
        if (*p == ':') {
            p++;
            expect_key = 0;
            continue;
        }
        if (*p == '"') {
            const char *s0 = p + 1;
            p++;
            while (*p && *p != '"') {
                if (*p == '\\' && p[1]) p += 2;
                else p++;
            }
            size_t slen = (size_t)(p - s0);
            if (*p == '"') p++;
            if (depth == 1 && expect_key) {
                const char *q = p;
                while (*q && isspace((unsigned char)*q)) q++;
                if (*q == ':') {
                    q++;
                    while (*q && isspace((unsigned char)*q)) q++;
                    if (slen == klen && strncmp(s0, key, klen) == 0) {
                        return q;
                    }
                    p = q;
                    expect_key = 0;
                    continue;
                }
            }
            expect_key = 0;
            continue;
        }
        p++;
    }
    return NULL;
}

static int hex_val(char c) {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return 10 + (c - 'a');
    if (c >= 'A' && c <= 'F') return 10 + (c - 'A');
    return -1;
}

static void append_utf8(uint32_t cp, char *out, size_t *j, size_t cap) {
    if (cp <= 0x7F && *j + 1 < cap) {
        out[(*j)++] = (char)cp;
    } else if (cp <= 0x7FF && *j + 2 < cap) {
        out[(*j)++] = (char)(0xC0 | (cp >> 6));
        out[(*j)++] = (char)(0x80 | (cp & 0x3F));
    } else if (cp <= 0xFFFF && *j + 3 < cap) {
        out[(*j)++] = (char)(0xE0 | (cp >> 12));
        out[(*j)++] = (char)(0x80 | ((cp >> 6) & 0x3F));
        out[(*j)++] = (char)(0x80 | (cp & 0x3F));
    }
}

static void extract_json_str(const char *body, const char *key, char *out, size_t cap) {
    if (cap == 0) return;
    out[0] = '\0';
    const char *p = find_json_key_val(body, key);
    if (!p || *p != '"') return;
    p++;
    size_t j = 0;
    while (*p && *p != '"' && j + 1 < cap) {
        if (*p == '\\' && p[1]) {
            p++;
            if (*p == 'n') out[j++] = '\n';
            else if (*p == 'r') out[j++] = '\r';
            else if (*p == 't') out[j++] = '\t';
            else if (*p == 'b') out[j++] = '\b';
            else if (*p == 'f') out[j++] = '\f';
            else if (*p == 'u' && p[1] && p[2] && p[3] && p[4]) {
                int h0 = hex_val(p[1]), h1 = hex_val(p[2]), h2 = hex_val(p[3]), h3 = hex_val(p[4]);
                if (h0 >= 0 && h1 >= 0 && h2 >= 0 && h3 >= 0) {
                    uint32_t cp = (uint32_t)((h0 << 12) | (h1 << 8) | (h2 << 4) | h3);
                    append_utf8(cp, out, &j, cap);
                    p += 4;
                } else {
                    out[j++] = 'u';
                }
            } else {
                out[j++] = *p;
            }
        } else {
            out[j++] = *p;
        }
        p++;
    }
    out[j] = '\0';
}

static int extract_json_bool(const char *body, const char *key, int def_val) {
    const char *p = find_json_key_val(body, key);
    if (!p) return def_val;
    if (strncmp(p, "true", 4) == 0) return 1;
    if (strncmp(p, "false", 5) == 0) return 0;
    return def_val;
}

static int extract_json_int(const char *body, const char *key, int def_val) {
    const char *p = find_json_key_val(body, key);
    if (!p || (!isdigit((unsigned char)*p) && *p != '-')) return def_val;
    long v = strtol(p, NULL, 10);
    return (v > 0 && v <= 100000L) ? (int)v : def_val;
}

static double safe_finite(double v) {
    return isfinite(v) ? v : 0.0;
}

static size_t utf8_complete_prefix(const uint8_t *s, size_t n) {
    size_t i = 0;
    while (i < n) {
        uint8_t b = s[i];
        size_t need = 1;
        if (b < 0x80) need = 1;
        else if ((b & 0xE0) == 0xC0) need = 2;
        else if ((b & 0xF0) == 0xE0) need = 3;
        else if ((b & 0xF8) == 0xF0) need = 4;
        else { i++; continue; }
        if (i + need > n) break;
        i += need;
    }
    return i;
}

typedef struct {
    int client_fd;
    int disconnected;
    uint8_t utf8_buf[32];
    size_t utf8_len;
} SseCtx;

static int sse_emit_piece(SseCtx *ctx, const char *piece, size_t len, int is_thought) {
    if (ctx->disconnected || len == 0) return ctx->disconnected;
    char tmp[512];
    if (len >= sizeof(tmp)) len = sizeof(tmp) - 1;
    memcpy(tmp, piece, len);
    tmp[len] = '\0';
    char esc[1024];
    json_escape(tmp, esc, sizeof(esc));
    char line[1200];
    int n = snprintf(line, sizeof(line),
                     "data: {\"token\":\"%s\",\"thought\":%s}\n\n",
                     esc, is_thought ? "true" : "false");
    if (n <= 0) return 0;
    if ((size_t)n >= sizeof(line)) n = (int)sizeof(line) - 1;
    if (send_all(ctx->client_fd, line, (size_t)n) != 0) {
        ctx->disconnected = 1;
        return 1;
    }
    return 0;
}

static int sse_token_cb(int32_t token_id, const char *piece, int is_thought, void *user_ctx) {
    (void)token_id;
    SseCtx *ctx = (SseCtx *)user_ctx;
    if (ctx->disconnected) return 1;
    if (!piece || !piece[0]) return 0;

    size_t plen = strlen(piece);
    if (ctx->utf8_len == 0 && utf8_complete_prefix((const uint8_t *)piece, plen) == plen) {
        return sse_emit_piece(ctx, piece, plen, is_thought);
    }

    if (ctx->utf8_len + plen <= sizeof(ctx->utf8_buf)) {
        memcpy(ctx->utf8_buf + ctx->utf8_len, piece, plen);
        ctx->utf8_len += plen;
        size_t valid = utf8_complete_prefix(ctx->utf8_buf, ctx->utf8_len);
        if (valid > 0) {
            int rc = sse_emit_piece(ctx, (const char *)ctx->utf8_buf, valid, is_thought);
            size_t rem = ctx->utf8_len - valid;
            if (rem > 0) memmove(ctx->utf8_buf, ctx->utf8_buf + valid, rem);
            ctx->utf8_len = rem;
            return rc;
        }
        return 0;
    }

    ctx->utf8_len = 0;
    return sse_emit_piece(ctx, piece, plen, is_thought);
}

static const char *quant_label(uint32_t dtype) {
    switch (dtype) {
        case QW4_TYPE_Q1_G64:  return "INT1-G64";
        case QW4_TYPE_Q2_G128: return "INT2-G128";
        case QW4_TYPE_Q3_G64:  return "INT3-G64";
        case QW4_TYPE_Q3_G128: return "INT3-G128";
        case QW4_TYPE_Q4_G64:  return "INT4-G64";
        case QW4_TYPE_FP16:    return "FP16";
        default:               return "MIXED";
    }
}

typedef struct {
    char     quant[24];
    char     backend[24];
    int      vtcm_mb;
    double   engram_gb;
    double   read_tps;
    double   write_tps;
    double   zero_miss_tps;
    double   mtp_accept_pct;
    uint64_t hits;
    uint64_t misses;
    int      busy;
} Qw4StatusSnap;

typedef struct {
    Qw4Engine       *engine;
    pthread_mutex_t  engine_mu;
    pthread_mutex_t  status_mu;
    Qw4StatusSnap    snap;
    pthread_mutex_t  conn_mu;
    int              active_conns;
} Qw4HttpServer;

typedef struct {
    Qw4HttpServer *srv;
    int            cfd;
} ClientTask;

static void update_status_snap(Qw4HttpServer *s, int busy_state) {
    Qw4Engine *e = s->engine;
    pthread_mutex_lock(&s->status_mu);
    snprintf(s->snap.quant, sizeof(s->snap.quant), "%s", quant_label(e->hdr.routed_quant_type));
    snprintf(s->snap.backend, sizeof(s->snap.backend), "%s", e->dsp_active ? "Hexagon v81" : "ARM64 CPU");
    s->snap.vtcm_mb = e->dsp_active ? e->dsp_vtcm_mb : 0;
    s->snap.engram_gb = e->has_engram ? safe_finite((double)e->engram.hdr.total_rows * (double)e->engram.hdr.row_bytes / 1e9) : 0.0;
    s->snap.read_tps = safe_finite(e->last_read_tps);
    s->snap.write_tps = safe_finite(e->last_write_tps);
    s->snap.zero_miss_tps = safe_finite(e->zero_miss_tps);
    s->snap.mtp_accept_pct = safe_finite(e->mtp_accept_pct);
    s->snap.hits = e->exp_cache.hits;
    s->snap.misses = e->exp_cache.misses;
    s->snap.busy = busy_state;
    pthread_mutex_unlock(&s->status_mu);
}

static ssize_t parse_content_length_bounded(const char *hdr_start, const char *hdr_end) {
    const char *p = hdr_start;
    while (p < hdr_end) {
        const char *eol = strstr(p, "\r\n");
        if (!eol || eol > hdr_end) eol = hdr_end;
        if ((size_t)(eol - p) >= 15 && strncasecmp(p, "Content-Length:", 15) == 0) {
            const char *v = p + 15;
            while (v < eol && (*v == ' ' || *v == '\t')) v++;
            if (v >= eol || !isdigit((unsigned char)*v)) return -2;
            long cl = strtol(v, NULL, 10);
            if (cl < 0 || cl > QW4_MAX_REQ_BYTES) return -3;
            return (ssize_t)cl;
        }
        p = (eol < hdr_end) ? (eol + 2) : hdr_end;
    }
    return 0;
}

static void handle_client(Qw4HttpServer *s, int cfd) {
    struct timeval rtv = { 5, 0 };
    struct timeval stv = { 15, 0 };
    setsockopt(cfd, SOL_SOCKET, SO_RCVTIMEO, &rtv, sizeof(rtv));
    setsockopt(cfd, SOL_SOCKET, SO_SNDTIMEO, &stv, sizeof(stv));
    int one = 1;
    setsockopt(cfd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));

    char *req = (char *)malloc(QW4_MAX_REQ_BYTES);
    if (!req) {
        close(cfd);
        return;
    }

    ssize_t n = 0;
    char *hdr_end = NULL;
    ssize_t content_len = 0;
    int bad_req = 0;
    while (n < QW4_MAX_REQ_BYTES - 1) {
        ssize_t r = recv(cfd, req + n, (size_t)(QW4_MAX_REQ_BYTES - 1 - n), 0);
        if (r < 0) {
            if (errno == EINTR) continue;
            break;
        }
        if (r == 0) break;
        n += r;
        req[n] = '\0';
        hdr_end = strstr(req, "\r\n\r\n");
        if (hdr_end) {
            content_len = parse_content_length_bounded(req, hdr_end);
            if (content_len < 0) {
                bad_req = (content_len == -3) ? 413 : 400;
                break;
            }
            ssize_t hdr_bytes = (hdr_end + 4) - req;
            if (hdr_bytes + content_len >= QW4_MAX_REQ_BYTES) {
                bad_req = 413;
                break;
            }
            if (n >= hdr_bytes + content_len) break;
        }
    }

    if (bad_req == 413) {
        const char *msg = "{\"error\":\"Payload too large\"}";
        send_http_reply(cfd, "413 Payload Too Large", "application/json", "Cache-Control: no-store\r\n", msg, strlen(msg), 1);
        free(req);
        close(cfd);
        return;
    }
    if (bad_req == 400 || n <= 0 || !hdr_end) {
        free(req);
        close(cfd);
        return;
    }

    const char *req_end = strstr(req, "\r\n");
    if (!req_end) req_end = hdr_end;
    char method[16] = {0}, raw_target[256] = {0};
    {
        const char *sp1 = memchr(req, ' ', (size_t)(req_end - req));
        if (sp1) {
            size_t ml = (size_t)(sp1 - req);
            if (ml < sizeof(method)) memcpy(method, req, ml);
            const char *t0 = sp1 + 1;
            const char *sp2 = memchr(t0, ' ', (size_t)(req_end - t0));
            size_t tl = sp2 ? (size_t)(sp2 - t0) : (size_t)(req_end - t0);
            if (tl >= sizeof(raw_target)) tl = sizeof(raw_target) - 1;
            memcpy(raw_target, t0, tl);
        }
    }
    char *qmark = strchr(raw_target, '?');
    if (qmark) *qmark = '\0';
    const char *body = hdr_end + 4;
    int is_head = (strcmp(method, "HEAD") == 0);
    int is_get  = (strcmp(method, "GET") == 0 || is_head);

    if (is_get && (strcmp(raw_target, "/") == 0 || strcmp(raw_target, "/index.html") == 0)) {
        send_http_reply(cfd, "200 OK", "text/html; charset=utf-8",
                        "Cache-Control: no-store\r\n", QW4_INDEX_HTML, QW4_INDEX_HTML_LEN, !is_head);
    } else if (is_get && strcmp(raw_target, "/favicon.ico") == 0) {
        send_http_reply(cfd, "204 No Content", "image/x-icon", "Cache-Control: max-age=86400\r\n", NULL, 0, 0);
    } else if (strcmp(method, "OPTIONS") == 0) {
        send_http_reply(cfd, "204 No Content", "text/plain", "Allow: GET, POST, HEAD, OPTIONS\r\n", NULL, 0, 0);
    } else if (is_get && strcmp(raw_target, "/v1/status") == 0) {
        Qw4StatusSnap snap;
        pthread_mutex_lock(&s->status_mu);
        snap = s->snap;
        pthread_mutex_unlock(&s->status_mu);
        double rss_mb = safe_finite(qw4_get_rss_mb());
        char json[512];
        int jlen = snprintf(json, sizeof(json),
                            "{\"quant\":\"%s\",\"backend\":\"%s\",\"vtcm_mb\":%d,\"engram_mb\":%.1f,"
                            "\"read_tps\":%.2f,\"write_tps\":%.2f,\"zero_miss_tps\":%.2f,"
                            "\"mtp_accept_pct\":%.1f,\"rss_mb\":%.1f,\"cache_hits\":%llu,\"cache_misses\":%llu,\"busy\":%s}",
                            snap.quant, snap.backend, snap.vtcm_mb, snap.engram_gb,
                            snap.read_tps, snap.write_tps, snap.zero_miss_tps,
                            snap.mtp_accept_pct, rss_mb,
                            (unsigned long long)snap.hits,
                            (unsigned long long)snap.misses,
                            snap.busy ? "true" : "false");
        if (jlen < 0) jlen = 0;
        if ((size_t)jlen >= sizeof(json)) jlen = (int)sizeof(json) - 1;
        send_http_reply(cfd, "200 OK", "application/json", "Cache-Control: no-store\r\n",
                        json, (size_t)jlen, !is_head);
    } else if (strcmp(method, "POST") == 0 && strcmp(raw_target, "/v1/reset") == 0) {
        if (pthread_mutex_trylock(&s->engine_mu) != 0) {
            const char *busy_js = "{\"error\":\"Engine busy\"}";
            send_http_reply(cfd, "409 Conflict", "application/json", "Cache-Control: no-store\r\n",
                            busy_js, strlen(busy_js), 1);
        } else {
            qw4_engine_reset(s->engine);
            update_status_snap(s, 0);
            pthread_mutex_unlock(&s->engine_mu);
            const char *ok = "{\"ok\":true}";
            send_http_reply(cfd, "200 OK", "application/json", "Cache-Control: no-store\r\n",
                            ok, strlen(ok), 1);
        }
    } else if (strcmp(method, "POST") == 0 && strcmp(raw_target, "/v1/chat") == 0) {
        if (pthread_mutex_trylock(&s->engine_mu) != 0) {
            const char *busy_js = "{\"error\":\"Generation already in progress\"}";
            send_http_reply(cfd, "409 Conflict", "application/json", "Cache-Control: no-store\r\n",
                            busy_js, strlen(busy_js), 1);
        } else {
            Qw4Engine *e = s->engine;
            pthread_mutex_lock(&s->status_mu);
            s->snap.busy = 1;
            pthread_mutex_unlock(&s->status_mu);

            char prompt[4096];
            extract_json_str(body, "prompt", prompt, sizeof(prompt));
            int think = extract_json_bool(body, "think", 1);
            int mtp = extract_json_bool(body, "mtp", 0);
            int max_tok = extract_json_int(body, "max_tokens", 128);
            int ctx_cap = (e->max_ctx > 0) ? (int)e->max_ctx : 2048;
            if (max_tok < 1) max_tok = 1;
            if (max_tok > ctx_cap) max_tok = ctx_cap;
            e->enable_mtp = (mtp && e->hdr.mtp_enabled) ? 1 : 0;

            const char *sse_hdr =
                "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream; charset=utf-8\r\n"
                "Cache-Control: no-cache, no-store\r\nConnection: close\r\n\r\n: ok\n\n";
            if (send_all(cfd, sse_hdr, strlen(sse_hdr)) == 0) {
                qw4_engine_reset(e);
                int32_t ids[2048];
                int nid = qw4_tok_encode_chat(&e->tok, NULL, prompt, think, ids, 2048);
                if (nid <= 0) { ids[0] = e->hdr.bos_token_id; nid = 1; }
                if (nid + max_tok > ctx_cap && ctx_cap > nid) {
                    max_tok = ctx_cap - nid;
                }

                SseCtx sctx = { cfd, 0, {0}, 0 };
                int gen_rc = qw4_engine_generate(e, ids, nid, max_tok, 0.6f, 20, sse_token_cb, &sctx);
                if (!sctx.disconnected) {
                    if (gen_rc < 0) {
                        const char *err_ev = "data: {\"error\":\"generation failed\",\"done\":true}\n\n";
                        (void)send_all(cfd, err_ev, strlen(err_ev));
                    } else {
                        char done_ev[512];
                        int dlen = snprintf(done_ev, sizeof(done_ev),
                                            "data: {\"done\":true,\"stats\":{\"read_tps\":%.2f,\"write_tps\":%.2f,"
                                            "\"zero_miss_tps\":%.2f,\"mtp_accept_pct\":%.1f,\"rss_mb\":%.1f}}\n\n",
                                            safe_finite(e->last_read_tps), safe_finite(e->last_write_tps),
                                            safe_finite(e->zero_miss_tps), safe_finite(e->mtp_accept_pct),
                                            safe_finite(e->rss_mb));
                        if (dlen > 0) {
                            if ((size_t)dlen >= sizeof(done_ev)) dlen = (int)sizeof(done_ev) - 1;
                            (void)send_all(cfd, done_ev, (size_t)dlen);
                        }
                    }
                }
            }
            update_status_snap(s, 0);
            pthread_mutex_unlock(&s->engine_mu);
        }
    } else {
        const char *nf = "{\"error\":\"Not Found\"}";
        send_http_reply(cfd, "404 Not Found", "application/json", "Cache-Control: no-store\r\n",
                        nf, strlen(nf), !is_head);
    }

    free(req);
    close(cfd);
}

static void *client_thread(void *arg) {
    ClientTask *task = (ClientTask *)arg;
    Qw4HttpServer *s = task->srv;
    int cfd = task->cfd;
    free(task);

    handle_client(s, cfd);

    pthread_mutex_lock(&s->conn_mu);
    s->active_conns--;
    pthread_mutex_unlock(&s->conn_mu);
    return NULL;
}

int qw4_serve_http(Qw4Engine *e, const char *bind_host, int port) {
    signal(SIGPIPE, SIG_IGN);
    srand((unsigned)time(NULL));

    int srv = socket(AF_INET, SOCK_STREAM, 0);
    if (srv < 0) {
        perror("socket");
        return -1;
    }
    int yes = 1;
    setsockopt(srv, SOL_SOCKET, SO_REUSEADDR, &yes, sizeof(yes));

    const char *host_str = (bind_host && bind_host[0]) ? bind_host : "127.0.0.1";
    if (strcmp(host_str, "localhost") == 0) host_str = "127.0.0.1";

    struct sockaddr_in addr;
    memset(&addr, 0, sizeof(addr));
    addr.sin_family = AF_INET;
    addr.sin_port = htons((uint16_t)port);
    if (inet_pton(AF_INET, host_str, &addr.sin_addr) != 1) {
        fprintf(stderr, "Invalid bind host: %s\n", host_str);
        close(srv);
        return -1;
    }

    if (bind(srv, (struct sockaddr *)&addr, sizeof(addr)) != 0 || listen(srv, 32) != 0) {
        perror("bind/listen");
        close(srv);
        return -1;
    }

    Qw4HttpServer s;
    memset(&s, 0, sizeof(s));
    s.engine = e;
    pthread_mutex_init(&s.engine_mu, NULL);
    pthread_mutex_init(&s.status_mu, NULL);
    pthread_mutex_init(&s.conn_mu, NULL);
    update_status_snap(&s, 0);

    printf("Serving Qwen4 Web UI at http://%s:%d\n", host_str, port);
    fflush(stdout);

    for (;;) {
        int cfd = accept(srv, NULL, NULL);
        if (cfd < 0) {
            if (errno == EINTR) continue;
            continue;
        }

        pthread_mutex_lock(&s.conn_mu);
        if (s.active_conns >= QW4_MAX_CONNS) {
            pthread_mutex_unlock(&s.conn_mu);
            const char *busy_js = "{\"error\":\"Too many connections\"}";
            send_http_reply(cfd, "503 Service Unavailable", "application/json", "Cache-Control: no-store\r\n",
                            busy_js, strlen(busy_js), 1);
            close(cfd);
            continue;
        }
        s.active_conns++;
        pthread_mutex_unlock(&s.conn_mu);

        ClientTask *task = (ClientTask *)malloc(sizeof(ClientTask));
        if (!task) {
            pthread_mutex_lock(&s.conn_mu);
            s.active_conns--;
            pthread_mutex_unlock(&s.conn_mu);
            close(cfd);
            continue;
        }
        task->srv = &s;
        task->cfd = cfd;
        pthread_t th;
        if (pthread_create(&th, NULL, client_thread, task) == 0) {
            pthread_detach(th);
        } else {
            free(task);
            pthread_mutex_lock(&s.conn_mu);
            s.active_conns--;
            pthread_mutex_unlock(&s.conn_mu);
            close(cfd);
        }
    }
    close(srv);
    return 0;
}
