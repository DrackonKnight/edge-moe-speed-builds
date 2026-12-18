// mobi-serve.cpp - Maintainer 2026-12-12. Persistent localhost OpenAI-style server around the OFFICIAL MobiInfer v0.4.10 MiniCPM47Runtime
// (same calls as mobi_bench.cpp). Loads Qwen4-35B-A3B Q2_K + DFlash2 draft ONCE. Binds 127.0.0.1 only. One generation at a time (mutex).
// usage: mobi-serve MODEL EXPERTS [BUDGET_MB<=6800] [CTX] [PORT]
#include <unistd.h>
#include <sys/time.h>
#include <ctime>
#include <sys/socket.h>
#include <netinet/in.h>
#include <arpa/inet.h>
#include <signal.h>
#include <string>
#include <vector>
#include <utility>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cstdint>
#include <array>
#include <chrono>
#include <mutex>
#include <atomic>
#include <thread>
#include <new>
#include <cctype>
#include <dirent.h>
#define SYM(x) __asm__(x)
extern void rt_ctor(void* self, const std::string& model, const std::string& experts, int budget, int ctx, int imin, int imax, bool elastic) SYM("_ZN16MiniCPM47RuntimeC1ERKNSt6__ndk112basic_stringIcNS0_11char_traitsIcEENS0_9allocatorIcEEEES8_iiiib");
extern bool rt_start(void* self) SYM("_ZN16MiniCPM47Runtime5startEv");
extern void rt_think(void* self, bool on) SYM("_ZN16MiniCPM47Runtime11setThinkingEb");
extern void rt_submit(void* self, const std::string& text, int n) SYM("_ZN16MiniCPM47Runtime6submitERKNSt6__ndk112basic_stringIcNS0_11char_traitsIcEENS0_9allocatorIcEEEEi");
extern std::string rt_next(void* self, bool& done) SYM("_ZN16MiniCPM47Runtime4nextERb");
extern void rt_reset(void* self) SYM("_ZN16MiniCPM47Runtime5resetEv");
extern void rt_cancel(void* self) SYM("_ZN16MiniCPM47Runtime6cancelEv");
extern void rt_setsys(void* self, const std::string& s) SYM("_ZN16MiniCPM47Runtime15setSystemPromptERKNSt6__ndk112basic_stringIcNS0_11char_traitsIcEENS0_9allocatorIcEEEE");  // JHS-229: pushes a real {"system", text} turn (verified in disassembly)
extern bool rt_trunc(const void* self) SYM("_ZNK16MiniCPM47Runtime16contextTruncatedEv");
extern std::array<double,5> rt_perf(const void* self) SYM("_ZNK16MiniCPM47Runtime16performanceStatsEv");
extern "C" int mobiinfer_htp_session_count();

static void force_single_htp(){ // same fix as mobi_bench: SM8850 has one CDSP, JNI would set g_htp_sessions=1
  uint32_t* f = (uint32_t*)(void*)&mobiinfer_htp_session_count; uint32_t a = f[0], l = f[1];
  if ((a & 0x9f000000u) != 0x90000000u || (l & 0xffc00000u) != 0xb9400000u) { fprintf(stderr, "[serve] unexpected htp_session_count code\n"); return; }
  int64_t imm = (int64_t)((((a >> 5) & 0x7ffff) << 2) | ((a >> 29) & 3)); if (imm & (1LL<<20)) imm -= (1LL<<21);
  uintptr_t page = ((uintptr_t)f & ~(uintptr_t)0xfff) + (imm << 12);
  int* g = (int*)(page + ((l >> 10) & 0xfff) * 4); *g = 1;
}
static double now(){ return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

// Phone safety gates (owner's fixed rules, 2026-12-18): stop generation at chip >= 70 C (was 88 C, which let the
// chip reach 92 C before the guard tripped), battery >= 45 C, or battery level < 30%.
static const int HARD_BUDGET_MB = 6800, TEMP_LIMIT_MC = 70000, MEM_MIN_KB = 350000;
static const int BATT_TEMP_LIMIT_DC = 450, BATT_LEVEL_MIN = 30;   // battery temp in tenths of a degree C
alignas(16) static unsigned char g_obj[256];
static std::mutex g_mu;
static std::atomic<bool> g_loaded(false), g_busy(false);
static std::atomic<int> g_conns(0), g_reqs(0);
static int g_budget = HARD_BUDGET_MB, g_ctx = 2048;
// JHS-229 prefix-cache state (guarded by g_mu like the runtime itself)
static const int SYS_CAP = 4096;
static std::string g_sys, g_last_out; static bool g_sys_set = false, g_need_reset = false, g_legacy = false; static int g_kv_tok = 0; static std::atomic<int> g_hits(0), g_misses(0);
static std::string trim_ws(const std::string& x){ size_t a = 0, b = x.size(); while (a < b && isspace((unsigned char)x[a])) a++; while (b > a && isspace((unsigned char)x[b-1])) b--; return x.substr(a, b - a); }
static const char* MODEL_NAME = "qwen4-35b-a3b-q2k-mobiinfer";

static int read_int_file(const char* path){ FILE* f = fopen(path, "r"); int v = -1; if (f) { if (fscanf(f, "%d", &v) != 1) v = -1; fclose(f); } return v; }
static int temp_mc(){ return read_int_file("/sys/class/thermal/thermal_zone0/temp"); }
// Hottest chip zone (cpu*, gpuss*, nsph*, qmx*), in millidegrees C. Falls back to thermal_zone0 if no chip zone is readable.
static int chip_mc(){
  int best = -1; DIR* d = opendir("/sys/class/thermal");
  if (d) { struct dirent* e;
    while ((e = readdir(d))) {
      if (strncmp(e->d_name, "thermal_zone", 12)) continue;
      char p[300], ty[64] = ""; snprintf(p, sizeof p, "/sys/class/thermal/%s/type", e->d_name);
      FILE* f = fopen(p, "r"); if (!f) continue; if (!fgets(ty, sizeof ty, f)) ty[0] = 0; fclose(f);
      if (!strncmp(ty, "cpu", 3) || !strncmp(ty, "gpuss", 5) || !strncmp(ty, "nsph", 4) || !strncmp(ty, "qmx", 3)) {
        snprintf(p, sizeof p, "/sys/class/thermal/%s/temp", e->d_name); int v = read_int_file(p); if (v > best) best = v; } }
    closedir(d); }
  return best >= 0 ? best : temp_mc(); }
// Battery temp (tenths of a degree C) and level (%). -1 = unreadable.
static int batt_temp_dc(){ int v = read_int_file("/sys/class/power_supply/battery/temp"); if (v > 1000) v /= 100; return v; }
static int batt_level(){ return read_int_file("/sys/class/power_supply/battery/capacity"); }
// Returns a cancel reason, or nullptr if all gates pass. An unreadable chip sensor fails closed.
static const char* safety_reason(int chip, int btemp, int blvl){
  if (chip < 0) return "thermal_sensor_unreadable";
  if (chip >= TEMP_LIMIT_MC) return "thermal_guard";
  if (btemp >= BATT_TEMP_LIMIT_DC) return "battery_temp_guard";
  if (blvl >= 0 && blvl < BATT_LEVEL_MIN) return "low_battery_guard";
  return nullptr; }
// NOTE: battery temp/level are enforced when readable. If the app sandbox cannot read them, the chip gate still applies.
static long mem_kb(){ FILE* f = fopen("/proc/meminfo", "r"); char line[256]; long v = -1; if (!f) return -1;
  while (fgets(line, sizeof line, f)) if (!strncmp(line, "MemAvailable:", 13)) { v = atol(line + 13); break; } fclose(f); return v; }

// ---- minimal JSON ----
struct J { char t = 'n'; std::string s; double n = 0; bool b = false; std::vector<J> a; std::vector<std::pair<std::string,J>> o;
  const J* get(const char* k) const { for (auto& p : o) if (p.first == k) return &p.second; return nullptr; } };
static void ws(const std::string& s, size_t& i){ while (i < s.size() && (s[i]==' '||s[i]=='\n'||s[i]=='\t'||s[i]=='\r')) i++; }
static void put_utf8(std::string& out, unsigned c){ if (c < 0x80) out += (char)c; else if (c < 0x800) { out += (char)(0xC0|(c>>6)); out += (char)(0x80|(c&63)); }
  else if (c < 0x10000) { out += (char)(0xE0|(c>>12)); out += (char)(0x80|((c>>6)&63)); out += (char)(0x80|(c&63)); }
  else { out += (char)(0xF0|(c>>18)); out += (char)(0x80|((c>>12)&63)); out += (char)(0x80|((c>>6)&63)); out += (char)(0x80|(c&63)); } }
static bool pstr(const std::string& s, size_t& i, std::string& out){
  if (i >= s.size() || s[i] != '"') return false; i++;
  while (i < s.size()) { char c = s[i++];
    if (c == '"') return true;
    if (c == '\\') { if (i >= s.size()) return false; char e = s[i++];
      switch (e) { case 'n': out += '\n'; break; case 't': out += '\t'; break; case 'r': out += '\r'; break; case 'b': out += '\b'; break; case 'f': out += '\f'; break;
        case 'u': { if (i + 4 > s.size()) return false; unsigned c1 = (unsigned)strtoul(s.substr(i, 4).c_str(), 0, 16); i += 4;
          if (c1 >= 0xD800 && c1 < 0xDC00 && i + 6 <= s.size() && s[i]=='\\' && s[i+1]=='u') { unsigned c2 = (unsigned)strtoul(s.substr(i+2, 4).c_str(), 0, 16); if (c2 >= 0xDC00 && c2 < 0xE000) { c1 = 0x10000 + ((c1-0xD800)<<10) + (c2-0xDC00); i += 6; } }
          put_utf8(out, c1); break; }
        default: out += e; } }
    else out += c; }
  return false; }
static bool pval(const std::string& s, size_t& i, J& v, int depth){
  if (depth > 12) return false; ws(s, i); if (i >= s.size()) return false; char c = s[i];
  if (c == '"') { v.t = 's'; return pstr(s, i, v.s); }
  if (c == '{') { v.t = 'o'; i++; ws(s, i); if (i < s.size() && s[i] == '}') { i++; return true; }
    for (;;) { ws(s, i); std::string k; if (!pstr(s, i, k)) return false; ws(s, i); if (i >= s.size() || s[i] != ':') return false; i++;
      J x; if (!pval(s, i, x, depth+1)) return false; v.o.emplace_back(k, std::move(x)); ws(s, i); if (i >= s.size()) return false;
      if (s[i] == ',') { i++; continue; } if (s[i] == '}') { i++; return true; } return false; } }
  if (c == '[') { v.t = 'a'; i++; ws(s, i); if (i < s.size() && s[i] == ']') { i++; return true; }
    for (;;) { J x; if (!pval(s, i, x, depth+1)) return false; v.a.push_back(std::move(x)); ws(s, i); if (i >= s.size()) return false;
      if (s[i] == ',') { i++; continue; } if (s[i] == ']') { i++; return true; } return false; } }
  if (!s.compare(i, 4, "true")) { v.t = 'b'; v.b = true; i += 4; return true; }
  if (!s.compare(i, 5, "false")) { v.t = 'b'; i += 5; return true; }
  if (!s.compare(i, 4, "null")) { v.t = 'n'; i += 4; return true; }
  char* e = 0; double d = strtod(s.c_str() + i, &e); if (e == s.c_str() + i) return false; v.t = 'd'; v.n = d; i = e - s.c_str(); return true; }
static std::string jesc(const std::string& s){ std::string o; o.reserve(s.size() + 8);
  for (unsigned char c : s) { switch (c) { case '"': o += "\\\""; break; case '\\': o += "\\\\"; break; case '\n': o += "\\n"; break; case '\r': o += "\\r"; break; case '\t': o += "\\t"; break;
    default: if (c < 0x20) { char b[8]; snprintf(b, sizeof b, "\\u%04x", c); o += b; } else o += (char)c; } } return o; }
static std::string content_text(const J* c){ if (!c) return ""; if (c->t == 's') return c->s;
  std::string o; if (c->t == 'a') for (auto& p : c->a) if (p.t == 'o') { const J* t = p.get("text"); if (t && t->t == 's') o += t->s; } return o; }

// ---- HTTP ----
static void send_all(int fd, const std::string& s){ size_t k = 0; while (k < s.size()) { ssize_t n = send(fd, s.data() + k, s.size() - k, MSG_NOSIGNAL); if (n <= 0) return; k += (size_t)n; } }
static void reply(int fd, int code, const std::string& body){
  const char* st = code == 200 ? "OK" : code == 400 ? "Bad Request" : code == 404 ? "Not Found" : code == 413 ? "Payload Too Large" : code == 503 ? "Service Unavailable" : "Error";
  char h[200]; snprintf(h, sizeof h, "HTTP/1.1 %d %s\r\nContent-Type: application/json\r\nContent-Length: %zu\r\nConnection: close\r\n\r\n", code, st, body.size());
  send_all(fd, std::string(h) + body); }
static std::string err_json(const std::string& m){ return "{\"error\":{\"message\":\"" + jesc(m) + "\"}}"; }

static std::string health_json(){
  char b[800]; int t = temp_mc(); long m = mem_kb();
  snprintf(b, sizeof b, "{\"status\":\"%s\",\"loaded\":%s,\"model\":\"%s\",\"budget_mb\":%d,\"ctx\":%d,\"busy\":%s,\"requests\":%d,\"thermal_zone0_c\":%.1f,\"mem_available_mb\":%ld,\"temp_limit_c\":70,\"battery_temp_limit_c\":45,\"battery_level_min\":30,\"mem_min_mb\":350,\"build\":\"jhs229-prefixcache\",\"sys_mode\":\"%s\",\"sys_cap\":%d,\"sys_cache_hits\":%d,\"sys_cache_misses\":%d}",
    g_loaded ? "ok" : "loading", g_loaded ? "true" : "false", MODEL_NAME, g_budget, g_ctx, g_busy ? "true" : "false", (int)g_reqs, t / 1000.0, m / 1024, g_legacy ? "legacy" : "native+continue", SYS_CAP, (int)g_hits, (int)g_misses);
  return b; }

static void chat(int fd, const std::string& body){
  if (!g_loaded) { reply(fd, 503, err_json("model still loading")); return; }
  { const char* sr = safety_reason(chip_mc(), batt_temp_dc(), batt_level());   // 2026-12-18: do not start a generation while a safety gate is tripped
    if (sr) { reply(fd, 503, err_json(std::string("safety gate: ") + sr + " (chip < 70 C, battery < 45 C, battery >= 30% required)")); return; } }
  J root; size_t i = 0; if (!pval(body, i, root, 0) || root.t != 'o') { reply(fd, 400, err_json("bad JSON")); return; }
  const J* msgs = root.get("messages"); if (!msgs || msgs->t != 'a' || msgs->a.empty() || msgs->a.size() > 64) { reply(fd, 400, err_json("messages[] required (1..64)")); return; }
  int maxtok = 256; const J* mt = root.get("max_tokens"); if (mt && mt->t == 'd') maxtok = (int)mt->n; if (maxtok < 1) maxtok = 1; if (maxtok > 512) maxtok = 512;
  std::string sys, last; std::vector<std::pair<std::string,std::string>> hist; int li = -1;
  for (size_t k = 0; k < msgs->a.size(); k++) { const J& m = msgs->a[k]; if (m.t != 'o') continue; const J* r = m.get("role"); if (!r || r->t != 's') continue;
    std::string txt = content_text(m.get("content")); if (r->s == "system") sys += txt + "\n"; else if (r->s == "user" || r->s == "assistant") { hist.emplace_back(r->s, txt); if (r->s == "user") li = (int)hist.size() - 1; } }
  if (li < 0 || hist[li].second.empty()) { reply(fd, 400, err_json("need a non-empty user message")); return; }
  last = hist[li].second; std::string ctxs; const int HMSG = g_legacy ? 4 : 2; const size_t HCH = g_legacy ? 1500 : 900;   // JHS-229 WHY: the full system prompt now takes ~600 tokens; a lean recap on a cache miss leaves room in ctx 2048 for the next turn to be a KV hit
  for (int k = li - 1; k >= 0 && k >= li - HMSG; k--) { std::string line = (hist[k].first == "user" ? "User: " : "Assistant: ") + hist[k].second.substr(0, 600) + "\n"; if (ctxs.size() + line.size() > HCH) break; ctxs = line + ctxs; }
  // JHS-229 2026-12-17 Maintainer: (a) the system prompt is no longer clipped to 800 chars - up to SYS_CAP (4096) chars, cut on a UTF-8 boundary.
  // WHY: Maintainer found the harness sends ~3.7k chars and the old clip silently dropped most of the prompt, tool help and notes.
  // (b) the system prompt goes in through MiniCPM47Runtime::setSystemPrompt (a real system turn), and when the owner's next request continues
  // the SAME conversation (same system text + our last answer echoed back as the last assistant turn), we do NOT reset: the runtime
  // keeps its KV cache, so only the new user message is prefilled. WHY: rt_reset + a full re-prefill of ~600 tokens cost 8-9 s every turn.
  // MOBI_SYS_MODE=legacy restores the old [Instructions:] user-turn path (still without the 800-char clip) as a no-rebuild rollback.
  bool sys_clipped = false; if (sys.size() > (size_t)SYS_CAP) { size_t c = SYS_CAP; while (c > 0 && ((unsigned char)sys[c] & 0xC0) == 0x80) c--; sys.resize(c); sys_clipped = true; }
  while (!sys.empty() && (sys.back() == '\n' || sys.back() == ' ')) sys.pop_back();
  std::string prev_asst; for (int k = li - 1; k >= 0; k--) if (hist[k].first == "assistant") { prev_asst = hist[k].second; break; }
  std::string text, full; if (!ctxs.empty()) full += "Conversation so far:\n" + ctxs + "\nUser now: "; full += last;
  if (g_legacy) { if (!sys.empty()) text += "[Instructions: " + sys + "]\n"; text += full; } else text = full;
  if (text.size() > 6000) { reply(fd, 413, err_json("prompt too long for ctx 2048")); return; }
  std::lock_guard<std::mutex> lk(g_mu); g_busy = true;       // WHY mutex: runtime holds ONE conversation state; two threads would corrupt it
  double s = now(); std::string out; bool done = false; const char* reason = nullptr; int pieces = 0, peakT = chip_mc(); long minM = mem_kb();
  bool cont = false; const char* cache = "legacy"; const char* miss_why = "";
  if (!g_legacy) {
    // continuation test: same system text, our previous answer is the newest assistant turn the owner's harness sent back (exact or its first 300 chars),
    // and the runtime KV still has room (estimated by chars; 2048-token ctx).  Anything else -> clean reset + system turn + full context.
    std::string a1 = trim_ws(prev_asst), a2 = trim_ws(g_last_out);
    bool same_ans = !a1.empty() && !a2.empty() && (a1 == a2 || (a1.size() >= 40 && a2.compare(0, a1.size(), a1) == 0));
    // WHY tokens not chars (red-team sweep 1): the harness adds ~1.3k chars of context per turn, and a char estimate refused real hits.
    // pf[1]+pf[3] = tokens the runtime actually holds; the new turn is estimated at chars/3 (conservative) + the answer budget.
    cont = g_sys_set && sys == g_sys && same_ans && (g_kv_tok + (int)(last.size() / 3) + maxtok + 48) < g_ctx && !g_need_reset;
    miss_why = !g_sys_set ? "first" : (sys != g_sys ? "sys_changed" : (!same_ans ? "answer_mismatch" : (g_need_reset ? "need_reset" : "ctx_full")));
    if (cont) { text = last; cache = "hit"; miss_why = ""; }
    else { rt_reset(g_obj); if (!sys.empty()) rt_setsys(g_obj, sys); g_sys = sys; g_sys_set = true; cache = "miss"; }
  } else rt_reset(g_obj);
  rt_think(g_obj, false); rt_submit(g_obj, text, maxtok);
  while (!done) { std::string p = rt_next(g_obj, done); if (!p.empty()) { out += p; pieces++; }
    if ((pieces & 7) == 0 || done) { int t = chip_mc(); long m = mem_kb(); if (t > peakT) peakT = t; if (m < minM) minM = m;
      const char* sr = safety_reason(t, batt_temp_dc(), batt_level());
      if (!reason && (sr || (m >= 0 && m < MEM_MIN_KB) || now() - s > 300)) { reason = sr ? sr : (now() - s > 300 ? "timeout" : "memory_guard"); rt_cancel(g_obj); } } }
  auto pf = rt_perf(g_obj); double el = now() - s; g_busy = false; g_reqs++;
  bool ctx_trunc = false; try { ctx_trunc = rt_trunc(g_obj); } catch (...) {}
  if (!g_legacy) { g_last_out = out; g_kv_tok = (cont ? g_kv_tok : 0) + (int)pf[1] + (int)pf[3]; g_need_reset = (reason != nullptr) || ctx_trunc; if (cont) g_hits++; else g_misses++; }
  double dtps = pf[2] > 0 ? pf[3] * 1000 / pf[2] : 0, ptps = pf[0] > 0 ? pf[1] * 1000 / pf[0] : 0;
  const char* fr = reason ? reason : (pf[3] >= maxtok ? "length" : "stop");
  char tail[1100]; snprintf(tail, sizeof tail, "\"usage\":{\"prompt_tokens\":%.0f,\"completion_tokens\":%.0f,\"total_tokens\":%.0f},\"tok_per_sec\":%.2f,\"prompt_tok_per_sec\":%.2f,\"elapsed_s\":%.2f,\"temp_c_peak\":%.1f,\"mem_available_mb_min\":%ld,\"prefill_ms\":%.0f,\"decode_ms\":%.0f,\"sys_chars\":%zu,\"sys_clipped\":%s,\"sys_cache\":\"%s\",\"kv_tokens\":%d,\"miss_reason\":\"%s\",\"ctx_truncated\":%s}",
    pf[1], pf[3], pf[1] + pf[3], dtps, ptps, el, peakT / 1000.0, minM / 1024, pf[0], pf[2], sys.size(), sys_clipped ? "true" : "false", cache, g_kv_tok, miss_why, ctx_trunc ? "true" : "false");
  char head[160]; snprintf(head, sizeof head, "{\"id\":\"chatcmpl-s26-%d\",\"object\":\"chat.completion\",\"created\":%ld,\"model\":\"%s\",", (int)g_reqs, (long)time(0), MODEL_NAME);
  reply(fd, 200, std::string(head) + "\"choices\":[{\"index\":0,\"message\":{\"role\":\"assistant\",\"content\":\"" + jesc(out) + "\"},\"finish_reason\":\"" + fr + "\"}]," + tail); }

static void handle(int fd){
  struct timeval tv = {10, 0}; setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof tv);
  std::string buf; char tmp[4096]; size_t hend = std::string::npos;
  while (hend == std::string::npos && buf.size() < 16384) { ssize_t n = recv(fd, tmp, sizeof tmp, 0); if (n <= 0) { close(fd); return; } buf.append(tmp, n); hend = buf.find("\r\n\r\n"); }
  if (hend == std::string::npos) { reply(fd, 400, err_json("bad request")); close(fd); return; }
  std::string head = buf.substr(0, hend), lower = head; for (auto& c : lower) c = (char)tolower((unsigned char)c);
  size_t sp1 = head.find(' '), sp2 = head.find(' ', sp1 + 1); if (sp1 == std::string::npos || sp2 == std::string::npos) { reply(fd, 400, err_json("bad request line")); close(fd); return; }
  std::string method = head.substr(0, sp1), path = head.substr(sp1 + 1, sp2 - sp1 - 1); size_t q = path.find('?'); if (q != std::string::npos) path.resize(q);
  size_t cl = 0; size_t p = lower.find("content-length:"); if (p != std::string::npos) cl = (size_t)atol(lower.c_str() + p + 15);
  if (cl > 65536) { reply(fd, 413, err_json("body too large")); close(fd); return; }
  std::string body = buf.substr(hend + 4);
  while (body.size() < cl) { ssize_t n = recv(fd, tmp, sizeof tmp, 0); if (n <= 0) break; body.append(tmp, n); }
  if (body.size() < cl) { reply(fd, 400, err_json("incomplete body")); close(fd); return; }
  if (method == "GET" && path == "/health") reply(fd, 200, health_json());
  else if (method == "POST" && path == "/v1/chat/completions") chat(fd, body.substr(0, cl));
  else reply(fd, 404, err_json("not found: GET /health, POST /v1/chat/completions"));
  close(fd); }

static void on_sig(int){ _exit(0); }  // same as mobi_bench: _exit avoids a slow/hanging runtime destructor
int main(int argc, char** argv){
  if (argc < 3) { fprintf(stderr, "usage: %s MODEL EXPERTS [BUDGET_MB<=6800] [CTX] [PORT]\n", argv[0]); return 2; }
  if (argc > 3) g_budget = atoi(argv[3]); if (argc > 4) g_ctx = atoi(argv[4]); int port = argc > 5 ? atoi(argv[5]) : 8090;
  if (g_budget > HARD_BUDGET_MB || g_budget < 1000) { fprintf(stderr, "REFUSE budget %d (hard cap %d MB)\n", g_budget, HARD_BUDGET_MB); return 9; }
  if (g_ctx < 256 || g_ctx > 2048) { fprintf(stderr, "REFUSE ctx %d (max 2048)\n", g_ctx); return 9; }
  { const char* m = getenv("MOBI_SYS_MODE"); g_legacy = m && !strcmp(m, "legacy"); }
  fprintf(stderr, "[serve] JHS-229 build: sys cap %d chars, system mode %s\n", SYS_CAP, g_legacy ? "legacy" : "native+continue");
  signal(SIGTERM, on_sig); signal(SIGINT, on_sig); signal(SIGPIPE, SIG_IGN);
  int ls = socket(AF_INET, SOCK_STREAM, 0); int one = 1; setsockopt(ls, SOL_SOCKET, SO_REUSEADDR, &one, sizeof one);
  sockaddr_in a; memset(&a, 0, sizeof a); a.sin_family = AF_INET; a.sin_port = htons(port); a.sin_addr.s_addr = htonl(INADDR_LOOPBACK);  // 127.0.0.1 ONLY
  if (bind(ls, (sockaddr*)&a, sizeof a) || listen(ls, 16)) { perror("bind/listen 127.0.0.1"); return 5; }
  std::thread([ls]{ for (;;) { int fd = accept(ls, 0, 0); if (fd < 0) continue; if (g_conns >= 8) { reply(fd, 503, err_json("too many connections")); close(fd); continue; }
    g_conns++; std::thread([fd]{ handle(fd); g_conns--; }).detach(); } }).detach();
  fprintf(stderr, "[serve] listening 127.0.0.1:%d, loading (budget=%d ctx=%d)\n", port, g_budget, g_ctx);
  memset(g_obj, 0, sizeof g_obj); force_single_htp(); double t0 = now();
  { std::lock_guard<std::mutex> lk(g_mu);
    try { rt_ctor(g_obj, argv[1], argv[2], g_budget, g_ctx, -1, -1, false); } catch (std::exception& e) { fprintf(stderr, "CTOR FAIL %s\n", e.what()); return 3; } catch (...) { fprintf(stderr, "CTOR FAIL\n"); return 3; }
    bool ok = false; try { ok = rt_start(g_obj); } catch (...) { fprintf(stderr, "START threw\n"); return 4; }
    if (!ok) { fprintf(stderr, "START failed\n"); return 4; }
    rt_think(g_obj, false); g_loaded = true; }
  fprintf(stderr, "[serve] loaded in %.2fs - READY\n", now() - t0);
  for (;;) sleep(3600); }
