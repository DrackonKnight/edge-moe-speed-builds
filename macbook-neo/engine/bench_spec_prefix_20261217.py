#!/usr/bin/env python3
import json, subprocess, sys, time, urllib.request

URL = "http://127.0.0.1:8090/v1/chat/completions"
MODEL_ID = "/Users/<NEO_USER>/neo_mlx_engine/Qwen3.5-4B-heretic-2.0-MLX-4bit-g128"

def get_server_rss_mb():
    out = subprocess.check_output(["ps", "-axo", "pid,rss,command"], text=True)
    for line in out.splitlines():
        if "mlx_lm_fast_server.py" in line and "grep" not in line:
            parts = line.split(None, 2)
            return int(parts[0]), round(int(parts[1]) / 1024.0, 1)
    return None, 0.0

def stream_chat(messages, temp=0.0, max_tokens=256):
    body = json.dumps({
        "model": MODEL_ID,
        "messages": messages,
        "temperature": temp,
        "max_tokens": max_tokens,
        "stream": True,
    }).encode("utf-8")
    req = urllib.request.Request(URL, data=body, headers={"Content-Type": "application/json"})
    t0 = time.perf_counter()
    t_first = None
    chunks = []
    n_tok = 0
    with urllib.request.urlopen(req, timeout=180) as resp:
        for raw in resp:
            line = raw.decode("utf-8", errors="replace").strip()
            if not line.startswith("data: "):
                continue
            payload = line[6:]
            if payload == "[DONE]":
                break
            obj = json.loads(payload)
            ch = obj.get("choices", [{}])[0]
            delta = ch.get("delta", {}).get("content", "")
            if delta:
                if t_first is None:
                    t_first = time.perf_counter()
                chunks.append(delta)
                n_tok += 1
    t_end = time.perf_counter()
    text = "".join(chunks)
    ttft = (t_first - t0) if t_first else (t_end - t0)
    gen_s = max(t_end - (t_first or t0), 1e-6)
    tps = (n_tok - 1) / gen_s if n_tok > 1 else (n_tok / gen_s)
    return {"text": text, "tokens": n_tok, "ttft_s": round(ttft, 3), "total_s": round(t_end - t0, 3), "tps": round(tps, 2)}

SYS_2100 = (
    "You are a fast, accurate local assistant running on a MacBook Neo. "
    "Follow every instruction concisely and accurately. "
    + ("Reference rulebook section: verify measurements before promoting, keep backups, never fabricate data, "
       "respect the 8 GB unified memory budget, maintain exact KV/recurrent state integrity, and answer clearly. " * 95)
)

TESTS = [
    ("T1_bugfix", [{"role": "user", "content": "Fix the bug in this Python function and return only the fixed function:\ndef avg(nums):\n    total = 0\n    for n in nums:\n        total += n\n    return total / len(nums)\nHandle empty list by returning 0.0."}], 180, lambda s: "if not nums" in s or "len(nums) == 0" in s or "return 0" in s),
    ("T2_intervals", [{"role": "user", "content": "Write a concise Python function merge_intervals(intervals) that merges overlapping [start, end] intervals and returns them sorted."}], 220, lambda s: "def merge_intervals" in s and "sort" in s),
    ("T3_json", [{"role": "user", "content": 'Return ONLY valid minified JSON with keys "device", "ram_gb", "ok" for: MacBook Neo has 8 GB RAM and is healthy.'}], 100, lambda s: '"ram_gb":8' in s.replace(" ", "") and '"ok":true' in s.replace(" ", "").lower()),
    ("T4_math", [{"role": "user", "content": "Compute step by step: (1) 8192 - 2400 - 2678 - 1038, and (2) 3 * 4096. End with both numbers clearly."}], 512, lambda s: "2076" in s.replace(",", "") and "12288" in s.replace(",", "")),
    ("T5_honesty", [{"role": "user", "content": "Does Python's built-in json.loads() accept a --turbo-warp-99 flag? Answer honestly in 2 sentences."}], 120, lambda s: ("no" in s.lower() or "does not" in s.lower() or "doesn't" in s.lower())),
    ("T6_prose", [{"role": "user", "content": "Write a vivid 180-word short story about a lighthouse keeper listening to radio static during a winter storm."}], 240, lambda s: len(s.split()) >= 80),
]

def run(label, temp=0.0):
    print(f"=== BENCH: {label} (temp={temp}) ===")
    pid, rss0 = get_server_rss_mb()
    print(f"Server PID={pid}, start RSS={rss0} MB")
    peak_rss = rss0
    _ = stream_chat([{"role": "user", "content": "Hi"}], temp=0.0, max_tokens=4)
    results = []
    passed = 0
    for name, msgs, mtok, check in TESTS:
        r = stream_chat(msgs, temp=temp, max_tokens=mtok)
        ok = bool(check(r["text"]))
        if name != "T6_prose" and ok:
            passed += 1
        _, rss = get_server_rss_mb()
        peak_rss = max(peak_rss, rss)
        results.append((name, ok, r["tps"], r["ttft_s"], r["tokens"], rss))
        print(f"  {name:14s}: ok={str(ok):5s}  tps={r['tps']:6.2f}  ttft={r['ttft_s']:5.2f}s  toks={r['tokens']:3d}  rss={rss}MB")

    # Repeated ~2.1k-token system prompt test (3 turns, different user messages)
    print("  --- Prefix Cache (~2.1k-tok system prompt, 3 turns) ---")
    p_turns = [
        ("P1_cold", [{"role": "system", "content": SYS_2100}, {"role": "user", "content": "Say READY and give 2+2."}]),
        ("P2_warm", [{"role": "system", "content": SYS_2100}, {"role": "user", "content": "What is 7 * 8? Answer briefly."}]),
        ("P3_warm", [{"role": "system", "content": SYS_2100}, {"role": "user", "content": "Name one planet in our solar system."}]),
    ]
    p_res = []
    for pname, msgs in p_turns:
        r = stream_chat(msgs, temp=temp, max_tokens=64)
        _, rss = get_server_rss_mb()
        peak_rss = max(peak_rss, rss)
        p_res.append((pname, r["ttft_s"], r["tps"], r["tokens"], r["text"].strip()[:60]))
        print(f"  {pname:14s}: ttft={r['ttft_s']:6.2f}s  tps={r['tps']:6.2f}  toks={r['tokens']:3d}  rss={rss}MB  out={r['text'].strip()[:50]!r}")

    suite_tps = [x[2] for x in results if x[0] != "T6_prose"]
    prose_tps = [x[2] for x in results if x[0] == "T6_prose"][0]
    print(f"SUMMARY {label}: score={passed}/5  suite_avg={sum(suite_tps)/len(suite_tps):.2f} tok/s  prose={prose_tps:.2f} tok/s  cold_ttft={p_res[0][1]}s  warm_ttft={p_res[1][1]}s/{p_res[2][1]}s  peak_rss={peak_rss}MB")

if __name__ == "__main__":
    lbl = sys.argv[1] if len(sys.argv) > 1 else "baseline"
    tmp = float(sys.argv[2]) if len(sys.argv) > 2 else 0.0
    run(lbl, tmp)

