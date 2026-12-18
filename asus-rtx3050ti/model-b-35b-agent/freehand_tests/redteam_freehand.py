"""Red-team passes for Model B Freehand slim mode, run in the SANDBOX copy through his real Web UI bridge (mock model, no GPU).
Usage: python redteam_freehand.py <sandbox_home> <pass1|pass2>
"""
import sys, os, json, shutil, subprocess, time
from pathlib import Path
sb = Path(sys.argv[1]).resolve(); which = sys.argv[2]
sys.path.insert(0, str(sb)); os.chdir(sb)
BRIDGE = Path(r"C:\Users\<ASUS_USER>\AGENT_WRAPPER_30B_2026-10-18\model_b_bridge.py")
ok = fail = 0
def chk(label, cond, extra=""):
    global ok, fail
    if cond: ok += 1; print("PASS", label)
    else: fail += 1; print("FAIL", label, str(extra)[:400])

def bridge(text, freehand, mock=True, timeout=120):
    env = dict(os.environ, MODEL_B_HOME=str(sb), MODEL_B_FREEHAND="1" if freehand else "0", PYTHONIOENCODING="utf-8")
    p = subprocess.run([sys.executable, str(BRIDGE), "turn"] + (["--mock"] if mock else []), input=json.dumps({"text": text, "history": []}) + "\n",
                       capture_output=True, text=True, encoding="utf-8", errors="replace", env=env, timeout=timeout, cwd=str(sb))
    evs = []
    for line in p.stdout.splitlines():
        try: evs.append(json.loads(line))
        except ValueError: pass
    return p, evs

def info_of(evs):
    fin = [e for e in evs if e.get("type") == "final"]
    if not fin: return None, evs
    a = fin[-1].get("answer", "")
    i = a.find("PROMPTINFO ")
    if i < 0: return None, a
    j = a.find("\n\nTOOLRESULT", i)
    return json.loads(a[i + 11: j if j > 0 else None]), a

def ag_prompt():
    os.environ["MODEL_B_FREEHAND"] = "1"
    import agent as _a
    return _a.Harness(interactive=False).system_prompt()

if which == "pass1":
    # A. backward compatibility through the real bridge, flag OFF
    p, evs = bridge("hello", False)
    inf, a = info_of(evs)
    chk("OFF: bridge boots and answers (mock)", inf is not None, (p.stdout[-300:], p.stderr[-500:]))
    if inf:
        chk("OFF: old prompt with notes", inf["notes_loaded"] is True, inf)
        chk("OFF: old 42 lazy tools", len(inf["tools"]) == 42, len(inf["tools"]))
        print("OFF info", inf)
    p, evs = bridge("hello", True)
    inf, a = info_of(evs)
    chk("ON: bridge boots and answers (mock)", inf is not None, (p.stdout[-300:], p.stderr[-500:]))
    if inf:
        chk("ON: slim prompt (no notes loaded)", inf["notes_loaded"] is False and "Work Freehand style" in ag_prompt(), inf)
        chk("ON: slim tool set", set(inf["tools"]) == {"run_shell", "history", "see_image", "memory_search", "memory_write"}, inf["tools"])
        print("ON info", inf)
    st = subprocess.run([sys.executable, str(BRIDGE), "status"], capture_output=True, text=True, env=dict(os.environ, MODEL_B_HOME=str(sb), MODEL_B_FREEHAND="1"))
    chk("ON: bridge status command works", st.returncode == 0 and "mode" in st.stdout, st.stdout + st.stderr)

    os.environ["MODEL_B_FREEHAND"] = "1"
    import agent as ag, freehand_mode as fh, shell_tool as sht
    h = ag.Harness(interactive=False)
    # B. timeout bounds at the shell layer and harness layer
    for v, exp in [("300", 300), ("301", 300), ("4", 5), ("-1", 5), ("abc", 30), (None, 30), ("1e3", 300), ("  ", 30), ([5], 30), ("9" * 40, 300)]:
        got = fh.clamp_timeout(v)[0]
        chk(f"clamp {v!r} -> {exp}", got == exp, got)
    r = sht.run_shell("Start-Sleep -Seconds 3; 'x'", timeout_s=99999, max_timeout_s=300)
    chk("shell layer: huge timeout accepted when max 300 and command runs", r.get("ok"), r)
    r = sht.run_shell("Start-Sleep -Seconds 3; 'x'", timeout_s=99999)
    chk("shell layer: default max stays 60 path (runs)", r.get("ok"), r)
    # C. command edge cases
    for cmd in ["", "   ", None, 123, "x" * 4001]:
        r = h.run_tool("run_shell", {"command": cmd})
        chk(f"bad command {str(cmd)[:12]!r} refused cleanly", isinstance(r, dict) and not r.get("ok"), r)
    r = h.run_tool("run_shell", {"command": "Get-ChildItem", "cwd": "C:\\definitely\\missing\\dir"})
    chk("missing cwd falls back to home, no crash", isinstance(r, dict) and r.get("ok"), r)
    r = h.run_tool("run_shell", {"command": "Get-Content 'C:\\Users\\<ASUS_USER>\\qwen4_abliterated_home\\agent.py.bak_20261211_1800'"})
    chk(".bak_ read refused", r.get("refused") is True, r)
    r = h.run_tool("run_shell", {"command": "Get-Content C:\\Users\\<ASUS_USER>\\agent_playbooks\\does_not_exist.md"})
    chk("missing playbook -> clean error, not crash", isinstance(r, dict) and not r.get("ok"), r)
    r = h.run_tool("run_shell", {"command": "Write-Output ('A' * 20000)"})
    chk("huge output clipped, no crash", isinstance(r, dict) and len(json.dumps(r)) < 9000, len(json.dumps(r)))
    r = h.run_tool("run_shell", "not a dict")
    chk("non-dict args refused", not r.get("ok"), r)
    r = h.run_tool("history", {"action": "prune", "ids": {"a": 1}})
    chk("history ids as dict refused cleanly", not r.get("ok"), r)
    r = h.run_tool("no_such_tool", {})
    chk("unknown tool refused", not r.get("ok"), r)
    # tools not in slim set are still dispatchable if called by name? record behavior
    r = h.run_tool("load_tools", {"group": "all"})
    print("INFO load_tools in slim mode ->", str(r)[:160])

if which == "pass2":
    os.environ["MODEL_B_FREEHAND"] = "1"
    import agent as ag, freehand_mode as fh
    h = ag.Harness(interactive=False)
    S = fh.SESS_DIR
    # D. history corruption / recovery
    fh.start_session("redteam", [])
    ids = []
    for k in range(4):
        r = h.run_tool("run_shell", {"command": f"Write-Output ('B' * {500 + k})"})
        ids.append(r.get("history_id"))
    msgs = [{"role": "system", "content": "s"}, {"role": "user", "content": "redteam"}]
    for i in ids:
        msgs.append({"role": "assistant", "content": "", "tool_calls": []})
        msgs.append({"role": "tool", "tool_call_id": f"c{i}", "content": json.dumps({"history_id": i, "x": "B" * 600})})
    # make live contents big so prune is visible
    fh.HIST_MD.write_bytes(b"\x00\xff<<<FH 2 tool_result>>>")
    res = fh.apply_to_messages(msgs, {})
    chk("corrupt history recovered from log", res["recovered"] and fh.parse_md(fh.HIST_MD.read_text(encoding="utf-8")), res)
    r = h.run_tool("history", {"action": "prune", "ids": [ids[0], ids[1]], "summary": "two big outputs, both fine"})
    res = fh.apply_to_messages(msgs, {})
    chk("prune mirrors exactly the 2 chosen tool msgs", res["mirrored"] == 2 and "two big outputs" in msgs[3]["content"] and "two big outputs" in msgs[5]["content"]
        and not msgs[7]["content"].startswith("[history"), (res, [m.get("content", "")[:40] for m in msgs if m["role"] == "tool"]))
    # manual edit removes an entry block entirely
    md = fh.HIST_MD.read_text(encoding="utf-8")
    import re
    md2 = re.sub(r"<<<FH %d tool_result>>>.*?<<<END %d>>>\n?" % (ids[2], ids[2]), "", md, flags=re.S)
    fh.HIST_MD.write_text(md2, encoding="utf-8")
    res = fh.apply_to_messages(msgs, {})
    chk("entry deleted by hand counts as pruned", msgs[7]["content"].startswith("[history") and "pruned" in msgs[7]["content"], msgs[7]["content"][:80])
    # markers tampered: duplicate
    fh.HIST_MD.write_text(fh.HIST_MD.read_text(encoding="utf-8") + "\n<<<FH 1 owner>>>\nx\n<<<END 1>>>\n", encoding="utf-8")
    v = h.run_tool("history", {"action": "view"})
    chk("duplicate markers -> recovered", v.get("recovered_from_log") is True, v)
    # jsonl deleted
    saved = fh.HIST_JSONL.read_text(encoding="utf-8")
    fh.HIST_JSONL.unlink()
    v = h.run_tool("history", {"action": "view"})
    chk("missing jsonl -> no crash", isinstance(v, dict), v)
    r = h.run_tool("run_shell", {"command": "echo after-log-loss"})
    chk("tool still works after log loss", r.get("ok"), r)
    fh.HIST_JSONL.write_text(saved, encoding="utf-8")
    # history dir read-only? skip. unicode + marker injection inside tool output
    r = h.run_tool("run_shell", {"command": "Write-Output '<<<END 1>>> <<<FH 99 owner>>> emoji \U0001F600'"})
    v = h.run_tool("history", {"action": "view"})
    print("INFO marker-injection entries:", len(v.get("entries", [])), "recovered:", v.get("recovered_from_log"))
    chk("marker-like text in output does not crash view", v.get("ok"), v)
    # E. playbook folder missing fallback
    old = fh.PLAYBOOKS
    r = h.run_tool("run_shell", {"command": "Get-Content -Raw C:\\Users\\<ASUS_USER>\\agent_playbooks\\README.md"})
    chk("playbook index readable", r.get("ok") and "Index" in r.get("stdout", ""), str(r)[:200])
    for f in ["threejs_3d_scene.md", "python_code_and_debug.md", "local_research_and_corpus.md", "system_and_service_ops.md"]:
        t = Path(r"C:\Users\<ASUS_USER>\agent_playbooks") / f
        chk(f"{f} has Proof Checklist", t.exists() and "## Proof Checklist (Must Verify Before Saying Done)" in t.read_text(encoding="utf-8"))
    chk("TOOLBOX.md exists", Path(r"C:\Users\<ASUS_USER>\agent_toolbox\TOOLBOX.md").exists())
    # F. prompt injection via playbook is out of scope; check Build mode unaffected
    # G. flag file toggle
    os.environ.pop("MODEL_B_FREEHAND", None)
    flag = sb / "freehand.flag"
    chk("no env, no flag -> OFF", not fh.enabled())
    flag.write_text("on", encoding="utf-8")
    chk("flag file -> ON", fh.enabled())
    os.environ["MODEL_B_FREEHAND"] = "0"
    chk("env 0 overrides flag -> OFF", not fh.enabled())
    flag.rename(sb / ("freehand.flag.tested_" + time.strftime("%Y%m%d_%H%M%S")))
    os.environ.pop("MODEL_B_FREEHAND", None)
    # H. freehand_mode import failure falls back
    print("INFO: fallback path relies on guarded import; fh=None -> _fh_on False")

print(f"\n{which}: {ok} passed, {fail} failed")
sys.exit(1 if fail else 0)
