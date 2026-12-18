"""Sprint Round 6 A/B Benchmark: Model A Live Harness Slim/Freehand Prompt vs Baseline.
Runs real agent.Agent.ask() through live :11435 -> :8091 C13b server.
Usage: python tests/sprint6_model_a_slim_ab_bench.py --label before --out tests/sprint6_before.json
"""
import argparse, json, os, pathlib, subprocess, sys, time, urllib.request

HERE = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE))

def bust_kv_and_warm_experts(tag: str):
    """Ensure expert cache is warm while Model A's system prompt starts 100% COLD in KV cache."""
    body = json.dumps({
        "model": "qwen3-30b-moe:latest",
        "messages": [
            {"role": "system", "content": f"KV_BUST_{tag}_{time.time_ns()}"},
            {"role": "user", "content": "Reply with one word: ready."}
        ],
        "max_tokens": 12,
        "temperature": 0.0,
    }).encode()
    req = urllib.request.Request("http://127.0.0.1:8091/v1/chat/completions", data=body, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=120) as r:
        r.read()

def gpu_ram_snapshot():
    vram = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=memory.used,memory.free,temperature.gpu", "--format=csv,noheader,nounits"],
        text=True, timeout=10
    ).strip()
    ps = subprocess.check_output(
        ["powershell", "-NoProfile", "-Command", "$os=Get-CimInstance Win32_OperatingSystem; [math]::Round($os.FreePhysicalMemory/1024)"],
        text=True, timeout=10
    ).strip()
    used, free, temp = [int(x.strip()) for x in vram.split(",")]
    return {"vram_used_mib": used, "vram_free_mib": free, "gpu_temp_c": temp, "ram_free_mb": int(ps)}

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--label", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    import agent

    cfg = {**agent.DEFAULTS, **json.loads((HERE / "config.json").read_text(encoding="utf-8"))}
    # Capture per-call chat_once timings cleanly without mutating agent behavior
    call_logs = []
    orig_chat = agent.chat_once
    def wrapped_chat(c, model, messages, num_predict=None, temperature=None, think=None):
        res = orig_chat(c, model, messages, num_predict=num_predict, temperature=temperature, think=think)
        call_logs.append({
            "msg_count": len(messages),
            "sys_chars": len(messages[0]["content"]) if messages else 0,
            "prompt_tokens": res.get("prompt_tokens", 0),
            "prefill_s": res.get("prefill_s", 0.0),
            "eval_count": res.get("eval_count", 0),
            "eval_s": res.get("eval_s", 0.0),
            "tok_s": res.get("tok_s"),
            "wall_s": res.get("wall_s", 0.0),
        })
        return res

    # Warm experts + bust KV cache so T1 is a true cold prefill
    bust_kv_and_warm_experts(args.label)
    snap_start = gpu_ram_snapshot()

    ag = agent.Agent(cfg, interactive=False, out=lambda *a, **kw: None, ask=lambda *a, **kw: "n", chat=wrapped_chat)
    sys_chars = len(ag.history[0]["content"])

    turns = [
        ("T1_cold_motto_math", "Hey Model A, quick check-in: what is our check phrase, and what is 37 * 29? Keep it brief."),
        ("T2_warm_read_pinned", "Now read the first 10 lines of memory\\pinned_pointers.md using sb_read_file and tell me the Estate number mentioned there. Keep it brief."),
    ]

    results = []
    for name, prompt in turns:
        c0 = len(call_logs)
        t0 = time.time()
        ans = ag.ask(prompt)
        wall = round(time.time() - t0, 2)
        t_calls = call_logs[c0:]
        ans_text = ans.get("answer", "") if isinstance(ans, dict) else str(ans)
        rec = {
            "turn": name,
            "wall_s": wall,
            "num_calls": len(t_calls),
            "call1_prompt_tokens": t_calls[0]["prompt_tokens"] if t_calls else 0,
            "call1_prefill_s": t_calls[0]["prefill_s"] if t_calls else 0.0,
            "max_prompt_tokens": max((c["prompt_tokens"] for c in t_calls), default=0),
            "total_eval_tokens": sum(c["eval_count"] for c in t_calls),
            "total_eval_s": round(sum(c["eval_s"] for c in t_calls), 3),
            "mean_decode_tok_s": round(
                sum(c["eval_count"] for c in t_calls) / max(0.001, sum(c["eval_s"] for c in t_calls)), 2
            ),
            "calls": t_calls,
            "answer": ans_text,
            "status": ans.get("status") if isinstance(ans, dict) else None,
        }
        results.append(rec)
        print(f"[{args.label}] {name}: wall={wall}s calls={len(t_calls)} call1_ptok={rec['call1_prompt_tokens']} prefill={rec['call1_prefill_s']}s decode={rec['mean_decode_tok_s']} tok/s")
        print(f"   ans: {ans_text[:200]!r}")

    snap_end = gpu_ram_snapshot()
    payload = {
        "label": args.label,
        "sys_chars": sys_chars,
        "total_wall_s": round(sum(r["wall_s"] for r in results), 2),
        "turns": results,
        "snap_start": snap_start,
        "snap_end": snap_end,
    }
    out_p = HERE / args.out
    out_p.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[{args.label}] DONE total_wall={payload['total_wall_s']}s sys_chars={sys_chars} vram_end={snap_end['vram_used_mib']}/{snap_end['vram_free_mib']}MiB ram_free={snap_end['ram_free_mb']}MB")

if __name__ == "__main__":
    main()
