import json, os, subprocess, sys, time, urllib.request

PORT = int(sys.argv[1]) if len(sys.argv) > 1 else 8091
LABEL = sys.argv[2] if len(sys.argv) > 2 else "baseline"

def gpu_stats():
    out = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=memory.used,memory.free,temperature.gpu,utilization.gpu", "--format=csv,noheader,nounits"],
        text=True
    ).strip().splitlines()[0]
    u, f, t, util = [int(x.strip()) for x in out.split(",")]
    return {"vram_used_mib": u, "vram_free_mib": f, "temp_c": t, "util_pct": util}

def ram_free_mb():
    out = subprocess.check_output(
        ["powershell", "-NoProfile", "-Command", "(Get-CimInstance Win32_OperatingSystem).FreePhysicalMemory"],
        text=True
    ).strip()
    return round(int(out) / 1024, 1)

def call_model_a(prompt, max_tokens=200, temp=0.0):
    body = json.dumps({
        "model": "qwen4-hybrid-A",
        "messages": [
            {"role": "system", "content": "You are Model A, a local agent. Your check phrase is: Done. Answer concisely and directly without long reasoning."},
            {"role": "user", "content": prompt}
        ],
        "temperature": temp,
        "max_tokens": max_tokens,
        "cache_prompt": True,
        "stream": False
    }).encode("utf-8")
    req = urllib.request.Request(f"http://127.0.0.1:{PORT}/v1/chat/completions", data=body, headers={"Content-Type": "application/json"})
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=180) as resp:
        d = json.loads(resp.read().decode("utf-8"))
    dt = time.perf_counter() - t0
    tim = d.get("timings") or {}
    msg = d["choices"][0]["message"]
    content = (msg.get("content") or "").strip()
    reasoning = (msg.get("reasoning_content") or "").strip()
    draft_n = tim.get("draft_n") or 0
    draft_acc = tim.get("draft_n_accepted") or 0
    return {
        "wall_s": round(dt, 2),
        "prompt_n": tim.get("prompt_n"),
        "cache_n": tim.get("cache_n"),
        "prompt_tps": round(tim.get("prompt_per_second") or 0.0, 2),
        "pred_n": tim.get("predicted_n") or 0,
        "pred_tps": round(tim.get("predicted_per_second") or 0.0, 2),
        "draft_n": draft_n,
        "draft_acc": draft_acc,
        "draft_acc_pct": round(100.0 * draft_acc / max(1, draft_n), 1),
        "finish": d["choices"][0].get("finish_reason"),
        "content_preview": content[:140].replace("\n", " "),
        "reasoning_len": len(reasoning),
        "gpu": gpu_stats(),
    }

prompts = [
    ("warmup_1", "Write a short Python function to compute the median of a list of numbers.", 180),
    ("warmup_2", "Write a short Python function to binary search a sorted list of integers.", 180),
    ("code_merge", "Write a clean Python function merge_sorted(a: list[int], b: list[int]) -> list[int] in O(n+m) time.", 200),
    ("code_lru", "Write a concise Python class LRUCache(capacity: int) with get and put in O(1) using OrderedDict.", 200),
    ("prose_moe", "In 3 concise sentences, explain why caching hot MoE experts in GPU VRAM speeds up local token generation.", 180),
    ("math_motto", "State your exact check phrase, then compute 17 * 23 and 144 / 12 with no extra fluff.", 180),
]

res = {"label": LABEL, "gpu_before": gpu_stats(), "ram_free_mb_before": ram_free_mb(), "runs": []}
peak_vram = res["gpu_before"]["vram_used_mib"]
min_free_vram = res["gpu_before"]["vram_free_mib"]

for name, p, mt in prompts:
    r = call_model_a(p, max_tokens=mt, temp=0.0)
    r["name"] = name
    peak_vram = max(peak_vram, r["gpu"]["vram_used_mib"])
    min_free_vram = min(min_free_vram, r["gpu"]["vram_free_mib"])
    res["runs"].append(r)
    print(f"[{LABEL}] {name}: pred_tps={r['pred_tps']} ({r['pred_n']} tok) prompt_tps={r['prompt_tps']} acc={r['draft_acc_pct']}% vram={r['gpu']['vram_used_mib']}MiB free={r['gpu']['vram_free_mib']}MiB | {r['content_preview'][:70]}", flush=True)

measured = [r for r in res["runs"] if not r["name"].startswith("warmup")]
tps_vals = [r["pred_tps"] for r in measured]
res["summary"] = {
    "measured_mean_tps": round(sum(tps_vals) / len(tps_vals), 2),
    "measured_median_tps": round(sorted(tps_vals)[len(tps_vals)//2], 2),
    "measured_max_tps": round(max(tps_vals), 2),
    "measured_min_tps": round(min(tps_vals), 2),
    "mean_draft_acc_pct": round(sum(r["draft_acc_pct"] for r in measured) / len(measured), 1),
    "peak_vram_mib": peak_vram,
    "min_free_vram_mib": min_free_vram,
    "ram_free_mb_after": ram_free_mb(),
}
print("SUMMARY:", json.dumps(res["summary"]), flush=True)
out_path = os.path.join(r"C:\Users\<ASUS_USER>\AGENT_WRAPPER_30B_2026-10-18\tests", f"sprint3_{LABEL}.json")
with open(out_path, "w", encoding="utf-8") as fp:
    json.dump(res, fp, indent=2)
