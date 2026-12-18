"""sprint4_model_b_ab_bench.py - Round 4 Model B (:8097) A/B benchmark. Maintainer 2026-12-17.
Adapted from Model A Round 3 suite sprint3_ab_bench.py in Model A tests folder.
(same 2 warmups + 4 measured turns: code, code, prose, math/motto; temp 0; cache_prompt on), plus a short-prose floor turn,
a 5,000+ token long-context turn and a multi-turn KV cache-hit follow-up (Pass 1).
WHY in Model B's own home: the owner's rule - each member's test harness lives in her/his own home folder.
Usage: python sprint4_model_b_ab_bench.py <label> [--quick]
  default = warm suite + short prose floor; --quick skips the long-context pass (used during the sweep).
Read-only toward the server config: only sends chat requests to 127.0.0.1:8097.
"""
import json, os, statistics, subprocess, sys, time, urllib.request

PORT = 8097
HERE = os.path.dirname(os.path.abspath(__file__))
LABEL = sys.argv[1] if len(sys.argv) > 1 else "baseline"
QUICK = "--quick" in sys.argv
SYSTEM = "You are Model B, a local agent and an IT assistant. Your check phrase is: Done. Answer concisely and directly without long reasoning."

def gpu_stats():
    out = subprocess.check_output(["nvidia-smi", "--query-gpu=memory.used,memory.free,temperature.gpu,utilization.gpu", "--format=csv,noheader,nounits"], text=True).strip().splitlines()[0]
    u, f, t, util = [int(x.strip()) for x in out.split(",")]
    return {"vram_used_mib": u, "vram_free_mib": f, "temp_c": t, "util_pct": util}

def ram_free_mb():
    out = subprocess.check_output(["powershell", "-NoProfile", "-Command", "(Get-CimInstance Win32_OperatingSystem).FreePhysicalMemory"], text=True).strip()
    return round(int(out) / 1024, 1)

def chat(messages, max_tokens=200, temp=0.0, timeout=900):
    body = json.dumps({"messages": messages, "temperature": temp, "max_tokens": max_tokens, "cache_prompt": True, "stream": False}).encode("utf-8")
    req = urllib.request.Request(f"http://127.0.0.1:{PORT}/v1/chat/completions", data=body, headers={"Content-Type": "application/json"})
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        d = json.loads(resp.read().decode("utf-8"))
    dt = time.perf_counter() - t0
    tim = d.get("timings") or {}
    msg = d["choices"][0]["message"]
    content = (msg.get("content") or "").strip()
    dn = tim.get("draft_n") or 0
    da = tim.get("draft_n_accepted") or 0
    return {"wall_s": round(dt, 2), "prompt_n": tim.get("prompt_n"), "cache_n": tim.get("cache_n"),
            "prompt_tps": round(tim.get("prompt_per_second") or 0.0, 2), "pred_n": tim.get("predicted_n") or 0,
            "pred_tps": round(tim.get("predicted_per_second") or 0.0, 2), "draft_n": dn, "draft_acc": da,
            "draft_acc_pct": round(100.0 * da / max(1, dn), 1), "finish": d["choices"][0].get("finish_reason"),
            "content": content, "content_preview": content[:160].replace("\n", " "), "gpu": gpu_stats()}

prompts = [
    ("warmup_1", "Write a short Python function to compute the median of a list of numbers.", 180),
    ("warmup_2", "Write a short Python function to binary search a sorted list of integers.", 180),
    ("code_merge", "Write a clean Python function merge_sorted(a: list[int], b: list[int]) -> list[int] in O(n+m) time.", 200),
    ("code_lru", "Write a concise Python class LRUCache(capacity: int) with get and put in O(1) using OrderedDict.", 200),
    ("prose_moe", "In 3 concise sentences, explain why caching hot MoE experts in GPU VRAM speeds up local token generation.", 180),
    ("math_motto", "State your exact check phrase, then compute 17 * 23 and 144 / 12 with no extra fluff.", 180),
    ("prose_short", "In 2 sentences, describe what a GPU does.", 120),
]

res = {"label": LABEL, "port": PORT, "started": time.strftime("%Y-%m-%d %H:%M:%S"), "gpu_before": gpu_stats(), "ram_free_mb_before": ram_free_mb(), "runs": []}
peak = res["gpu_before"]["vram_used_mib"]; minfree = res["gpu_before"]["vram_free_mib"]
def track(r):
    global peak, minfree
    peak = max(peak, r["gpu"]["vram_used_mib"]); minfree = min(minfree, r["gpu"]["vram_free_mib"])

for name, p, mt in prompts:
    r = chat([{"role": "system", "content": SYSTEM}, {"role": "user", "content": p}], max_tokens=mt)
    r["name"] = name; track(r); res["runs"].append(r)
    print(f"[{LABEL}] {name}: pred_tps={r['pred_tps']} ({r['pred_n']} tok) prompt_tps={r['prompt_tps']} cache_n={r['cache_n']} acc={r['draft_acc_pct']}% vram={r['gpu']['vram_used_mib']} free={r['gpu']['vram_free_mib']} | {r['content_preview'][:80]}", flush=True)

measured = [r for r in res["runs"] if r["name"] in ("code_merge", "code_lru", "prose_moe", "math_motto")]
tps = [r["pred_tps"] for r in measured]
mm = [r for r in res["runs"] if r["name"] == "math_motto"][0]["content"]
res["summary"] = {
    "measured_mean_tps": round(sum(tps) / len(tps), 2),
    "measured_median_tps": round(statistics.median(tps), 2),
    "measured_max_tps": round(max(tps), 2),
    "measured_min_tps": round(min(tps), 2),
    "prose_moe_tps": [r["pred_tps"] for r in res["runs"] if r["name"] == "prose_moe"][0],
    "prose_short_tps": [r["pred_tps"] for r in res["runs"] if r["name"] == "prose_short"][0],
    "mean_draft_acc_pct": round(sum(r["draft_acc_pct"] for r in measured) / len(measured), 1),
    "math_motto_ok": ("Done" in mm) and ("391" in mm) and ("12" in mm),
    "peak_vram_mib": peak, "min_free_vram_mib": minfree, "ram_free_mb_after": ram_free_mb(),
}

if not QUICK:
    # Pass 1 long context: ~5,000+ token document with 3 planted facts, then a follow-up turn that must reuse the cached prefix.
    paras = []
    for i in range(150):
        paras.append(f"Log entry {i}: subsystem {i % 7} reported nominal throughput of {100 + i} units during cycle {i * 3}, and the cooling loop stayed within tolerance.")
    paras.insert(20, "NOTE: the secret maintenance code for bay seven is ORCHID-4471.")
    paras.insert(75, "NOTE: the backup generator was last serviced on March 3rd, 2025 by technician Dana Ruiz.")
    paras.insert(130, "NOTE: the coolant reservoir holds exactly 86 liters when full.")
    doc = "\n".join(paras)
    q1 = doc + "\n\nAnswer these three questions from the log above, one per line: (1) What is the secret maintenance code for bay seven? (2) Who serviced the backup generator and when? (3) How many liters does the coolant reservoir hold when full?"
    msgs = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": q1}]
    L1 = chat(msgs, max_tokens=160, timeout=1500); L1["name"] = "long_ctx_T1"; track(L1)
    print(f"[{LABEL}] long_ctx_T1: prompt_n={L1['prompt_n']} cache_n={L1['cache_n']} prompt_tps={L1['prompt_tps']} pred_tps={L1['pred_tps']} ({L1['pred_n']} tok) wall={L1['wall_s']}s vram={L1['gpu']['vram_used_mib']} free={L1['gpu']['vram_free_mib']} | {L1['content_preview']}", flush=True)
    msgs = msgs + [{"role": "assistant", "content": L1["content"]}, {"role": "user", "content": "Now state the check phrase exactly, compute 23 * 19, and repeat the bay seven maintenance code."}]
    L2 = chat(msgs, max_tokens=120, timeout=1500); L2["name"] = "long_ctx_T2_cachehit"; track(L2)
    print(f"[{LABEL}] long_ctx_T2: prompt_n={L2['prompt_n']} cache_n={L2['cache_n']} prompt_tps={L2['prompt_tps']} pred_tps={L2['pred_tps']} ({L2['pred_n']} tok) wall={L2['wall_s']}s vram={L2['gpu']['vram_used_mib']} free={L2['gpu']['vram_free_mib']} | {L2['content_preview']}", flush=True)
    c1 = L1["content"]; c2 = L2["content"]
    res["long"] = [L1, L2]
    res["summary"].update({
        "long_prompt_tokens": (L1["prompt_n"] or 0) + (L1["cache_n"] or 0),
        "long_T1_recall_ok": ("ORCHID-4471" in c1) and ("Dana Ruiz" in c1) and ("86" in c1),
        "long_T2_cache_n": L2["cache_n"],
        "long_T2_recall_ok": ("ORCHID-4471" in c2) and ("437" in c2) and ("Done" in c2),
        "long_T2_pred_tps": L2["pred_tps"],
        "peak_vram_mib": peak, "min_free_vram_mib": minfree,
    })

print("SUMMARY:", json.dumps(res["summary"]), flush=True)
with open(os.path.join(HERE, f"sprint4_{LABEL}.json"), "w", encoding="utf-8") as fp:
    json.dump(res, fp, indent=2)
