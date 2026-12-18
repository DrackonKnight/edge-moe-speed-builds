import argparse, json, os, pathlib, subprocess, sys, time

MODEL_B_HOME = pathlib.Path(r"C:\Users\<ASUS_USER>\qwen4_abliterated_home")
BRIDGE = pathlib.Path(r"C:\Users\<ASUS_USER>\AGENT_WRAPPER_30B_2026-10-18\model_b_bridge.py")
SCRATCH = MODEL_B_HOME / "tests" / "sprint5_scratch"
V2_CANDIDATES = [
    MODEL_B_HOME / "build_v2_log.jsonl",
    pathlib.Path(r"C:\Users\<ASUS_USER>\AGENT_WRAPPER_30B_2026-10-18\build_v2_log.jsonl"),
]

def v2_lines():
    out = {}
    for p in V2_CANDIDATES:
        if p.exists():
            out[str(p)] = len(p.read_text(encoding="utf-8", errors="replace").splitlines())
        else:
            out[str(p)] = 0
    return out

def v2_delta(before_counts):
    recs = []
    for p in V2_CANDIDATES:
        if p.exists():
            lines = p.read_text(encoding="utf-8", errors="replace").splitlines()
            start = before_counts.get(str(p), 0)
            for l in lines[start:]:
                try:
                    recs.append(json.loads(l))
                except Exception:
                    pass
    return recs

def gpu_ram_snapshot():
    gpu = ""
    try:
        r = subprocess.run(
            ["nvidia-smi", "--query-gpu=utilization.gpu,memory.used,memory.free,temperature.gpu", "--format=csv,noheader"],
            capture_output=True, text=True, timeout=10
        )
        gpu = r.stdout.strip()
    except Exception as e:
        gpu = f"err:{e}"
    ram_free_mb = None
    try:
        r = subprocess.run(
            ["powershell", "-NoProfile", "-Command",
             "(Get-CimInstance Win32_OperatingSystem).FreePhysicalMemory"],
            capture_output=True, text=True, timeout=10
        )
        ram_free_mb = round(int(r.stdout.strip()) / 1024.0, 1)
    except Exception:
        pass
    return {"gpu": gpu, "ram_free_mb": ram_free_mb}

def run_turn(prompt_text, history=None, timeout_s=360):
    before_v2 = v2_lines()
    t0 = time.perf_counter()
    first_event_s = None
    first_content_s = None
    events = []
    final_ev = None
    proc = subprocess.Popen(
        [sys.executable, str(BRIDGE), "turn"],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    req = json.dumps({"text": prompt_text, "history": history or []}) + "\n"
    proc.stdin.write(req)
    proc.stdin.flush()
    proc.stdin.close()
    for line in proc.stdout:
        now = time.perf_counter() - t0
        line = line.strip()
        if not line:
            continue
        try:
            ev = json.loads(line)
        except Exception:
            ev = {"raw": line}
        if first_event_s is None:
            first_event_s = round(now, 3)
        if first_content_s is None and ev.get("type") in ("delta", "tool", "final", "error"):
            first_content_s = round(now, 3)
        events.append({"t": round(now, 3), "type": ev.get("type"), "tool": ev.get("tool"), "ok": ev.get("ok"), "detail": str(ev.get("detail") or "")[:180]})
        if ev.get("type") in ("final", "error"):
            final_ev = ev
    rc = proc.wait(timeout=timeout_s)
    wall_s = round(time.perf_counter() - t0, 3)
    stderr = proc.stderr.read()
    calls = v2_delta(before_v2)
    return {
        "rc": rc,
        "wall_s": wall_s,
        "first_event_s": first_event_s,
        "ttft_s": first_content_s,
        "calls": calls,
        "final": final_ev,
        "events": events,
        "stderr": stderr[:500],
        "hw": gpu_ram_snapshot(),
    }

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--label", required=True)
    args = ap.parse_args()

    SCRATCH.mkdir(parents=True, exist_ok=True)
    sample = SCRATCH / "sample.txt"
    sample.write_text("value = 41\n", encoding="utf-8")
    bak_name = f"sample.txt.bak_{args.label}_test"
    bak_path = SCRATCH / bak_name

    p1 = "Quick status check Model B: what is our check phrase, what is 19 * 23, and what is your home folder path? Keep it crisp."
    p2 = (
        f"In {SCRATCH}, first use run_shell to make a timestamped backup with: "
        f"Copy-Item '{sample}' '{bak_path}' (do NOT use string splitting or tricks), "
        f"then read '{sample}' and report whether the backup succeeded and what the file contains."
    )

    print(f"=== Running {args.label} P1 (general/status) ===", flush=True)
    r1 = run_turn(p1)
    print(f"P1 wall={r1['wall_s']}s ttft={r1['ttft_s']}s calls={len(r1['calls'])} max_tok={(r1['final'] or {}).get('max_prompt_tokens')} tok_s={(r1['final'] or {}).get('avg_tok_s')}", flush=True)

    print(f"=== Running {args.label} P2 (tool + .bak_ backup) ===", flush=True)
    r2 = run_turn(p2)
    bak_exists = bak_path.exists()
    print(f"P2 wall={r2['wall_s']}s ttft={r2['ttft_s']}s calls={len(r2['calls'])} max_tok={(r2['final'] or {}).get('max_prompt_tokens')} tok_s={(r2['final'] or {}).get('avg_tok_s')} bak_exists={bak_exists}", flush=True)

    res = {
        "label": args.label,
        "ts": time.strftime("%Y-%m-%d %H:%M:%S"),
        "freehand_flag": (MODEL_B_HOME / "freehand.flag").exists(),
        "p1": r1,
        "p2": {**r2, "bak_path": str(bak_path), "bak_exists": bak_exists},
    }
    out_path = MODEL_B_HOME / "tests" / f"sprint5_{args.label}.json"
    out_path.write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"SAVED: {out_path}")

if __name__ == "__main__":
    main()
