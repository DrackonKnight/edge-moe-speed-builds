"""Integration test of the patched harness in the SANDBOX copy (no model calls). Usage: python test_integration.py <sandbox_home>"""
import sys, os, json, importlib.util
from pathlib import Path
sb = Path(sys.argv[1]).resolve()
sys.path.insert(0, str(sb)); os.chdir(sb)
os.environ.pop("MODEL_B_FREEHAND", None)
import agent as a
import freehand_mode as fh
fh.SESS_DIR = sb / "freehand_sessions"; fh.HIST_MD = fh.SESS_DIR / "session_history.md"; fh.HIST_JSONL = fh.SESS_DIR / "session_history.jsonl"
ok = fail = 0
def chk(label, cond, extra=""):
    global ok, fail
    if cond: ok += 1; print("PASS", label)
    else: fail += 1; print("FAIL", label, extra)

h = a.Harness(interactive=False)
off_prompt = h.system_prompt(); off_tools = h.active_tools()
chk("OFF: old prompt still loads notes", "ALWAYS-LOADED" in off_prompt)
chk("OFF: old lazy tool list (42)", len(off_tools) == 42, len(off_tools))
r = h.run_tool("run_shell", {"command": "Start-Sleep -Seconds 2; 'hi'", "timeout_s": 120})
chk("OFF: shell cap still 60 and command works", r.get("ok") and "timeout_s_used" not in r, r)
r = h.run_tool("history", {"action": "view"})
chk("OFF: history tool unknown", not r.get("ok"), r)

os.environ["MODEL_B_FREEHAND"] = "1"
on_prompt = h.system_prompt(); on_tools = h.active_tools()
names = [t["function"]["name"] for t in on_tools]
print("slim tools:", names)
chk("ON: slim prompt", "Work Freehand style" in on_prompt and "ALWAYS-LOADED" not in on_prompt)
chk("ON: slim tools", set(names) == {"run_shell", "history", "see_image", "memory_search", "memory_write"}, names)
chk("ON: recall skipped", h.recall("reference notes") == "")
print("OFF prompt chars", len(off_prompt), "ON prompt chars", len(on_prompt))
print("OFF tools json chars", len(json.dumps(off_tools)), "ON tools json chars", len(json.dumps(on_tools)))

fh.start_session("test task", [])
r = h.run_tool("run_shell", {"command": "Get-Content -Raw C:\\Users\\<ASUS_USER>\\agent_playbooks\\README.md", "timeout_s": 20})
chk("ON: read playbook index via shell", r.get("ok") and "Agent Playbooks" in r.get("stdout", ""), str(r)[:300])
chk("ON: result carries history_id", isinstance(r.get("history_id"), int), r.get("history_id"))
r = h.run_tool("run_shell", {"command": "python C:\\Users\\<ASUS_USER>\\local_master_corpus\\corpus_search.py \"standing rules bak\" --limit 2", "timeout_s": 60})
chk("ON: corpus search via shell", r.get("ok") and "hits" in r.get("stdout", ""), str(r)[:300])
big_id = r.get("history_id")
import time
t0 = time.time()
r = h.run_tool("run_shell", {"command": "Start-Sleep -Seconds 7; 'slept'", "timeout_s": 3})
chk("ON: timeout_s 3 clamped to 5, sleep 7 times out", (not r.get("ok")) and "timed out after 5s" in json.dumps(r) and time.time() - t0 < 6.8, (r, round(time.time()-t0, 1)))
t0 = time.time()
r = h.run_tool("run_shell", {"command": "Start-Sleep -Seconds 7; 'slept'", "timeout_s": 15})
chk("ON: timeout_s 15 lets a 7 s command finish (old cap irrelevant, proves chosen timeout)", r.get("ok") and "slept" in r.get("stdout", "") and r.get("timeout_s_used") == 15, r)
r = h.run_tool("run_shell", {"command": "Remove-Item C:\\Users\\<ASUS_USER>\\qwen4_abliterated_home\\README.md"})
chk("ON: delete still refused", r.get("refused") is True, r)
r = h.run_tool("run_shell", {"command": "Get-Content agent.py.bak_20261211_1800"})
chk("ON: .bak_ path still refused", r.get("refused") is True, r)
r = h.run_tool("run_shell", {"command": "Stop-Process -Name notepad"})
chk("ON: kill still refused", r.get("refused") is True, r)
r = h.run_tool("history", {"action": "view"})
chk("ON: history view", r.get("ok") and len(r["entries"]) >= 6, r)

# simulate live messages and prune
msgs = [{"role": "system", "content": on_prompt}, {"role": "user", "content": "test task"}]
print(json.dumps(r["entries"])[:800])
print(f"{ok} passed, {fail} failed")
