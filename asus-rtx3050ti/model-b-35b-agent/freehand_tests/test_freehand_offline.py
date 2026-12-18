"""Offline unit tests for freehand_mode (no model, no GPU). Run: python tests/test_freehand_offline.py"""
import sys, os, json, tempfile, shutil
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import freehand_mode as fh

ok = fail = 0
def chk(label, cond):
    global ok, fail
    if cond: ok += 1; print("PASS", label)
    else: fail += 1; print("FAIL", label)

# isolate session dir in temp
tmp = Path(tempfile.mkdtemp(prefix="fh_test_"))
fh.SESS_DIR = tmp; fh.HIST_MD = tmp / "session_history.md"; fh.HIST_JSONL = tmp / "session_history.jsonl"

# timeouts
for v, exp in [(None,30),(30,30),(5,5),(300,300),(1,5),(0,5),(-9,5),(301,300),(99999,300),("120",120),("abc",30),(True,30),(2.5,5),("1e9",300),(float("nan"),30),([],30)]:
    got = fh.clamp_timeout(v)[0]
    chk(f"timeout {v!r} -> {exp}", got == exp)

# history lifecycle
fh.start_session("Fix the cube", [{"role":"user","content":"hi"},{"role":"assistant","content":"hello the owner"}])
v = fh.history_tool({"action":"view"})
chk("start has 3 entries", len(v["entries"]) == 3)
i1 = fh.record("tool_result", "X" * 3000)
i2 = fh.record("tool_result", "Y" * 2000)
v = fh.history_tool({"action":"view"})
chk("records appended", len(v["entries"]) == 5 and v["total_chars"] > 5000)

msgs = [{"role":"tool","tool_call_id":"a","content":"X"*3000},{"role":"tool","tool_call_id":"b","content":"Y"*2000}]
idmap = {"a": i1, "b": i2}
r = fh.history_tool({"action":"prune","ids":[i1],"summary":"cube scene rendered clean"})
chk("prune ok", r.get("ok") and r["pruned"] == [i1])
fh.apply_to_messages(msgs, idmap)
chk("prune mirrored into live tool msg", "cube scene rendered clean" in msgs[0]["content"] and len(msgs[0]["content"]) < 100)
chk("other tool msg untouched", msgs[1]["content"] == "Y"*2000)

# manual file edit: replace entry i2 text
md = fh.HIST_MD.read_text(encoding="utf-8")
md = md.replace("Y"*2000, "short manual summary")
fh.HIST_MD.write_text(md, encoding="utf-8")
fh.apply_to_messages(msgs, idmap)
chk("manual edit mirrored", "short manual summary" in msgs[1]["content"])

# new record after manual edit keeps the edit
i3 = fh.record("tool_result", "Z"*100)
chk("manual edit survives new record", "short manual summary" in fh.HIST_MD.read_text(encoding="utf-8"))
chk("new record present", "Z"*100 in fh.HIST_MD.read_text(encoding="utf-8"))

# corruption: garbage
fh.HIST_MD.write_text("garbage <<<FH 2", encoding="utf-8")
v = fh.history_tool({"action":"view"})
chk("corrupt md recovered", v["ok"] and v["recovered_from_log"] and "short manual summary" in fh.HIST_MD.read_text(encoding="utf-8"))
# empty file
fh.HIST_MD.write_text("", encoding="utf-8")
v = fh.history_tool({"action":"view"})
chk("emptied md recovered", v["recovered_from_log"] and len(v["entries"]) == 6)
# duplicate ids
t = fh.HIST_MD.read_text(encoding="utf-8")
fh.HIST_MD.write_text(t + "\n<<<FH 1 owner>>>\ndup\n<<<END 1>>>\n", encoding="utf-8")
v = fh.history_tool({"action":"view"})
chk("duplicate id recovered", v["recovered_from_log"])
# bad utf-8 bytes
fh.HIST_MD.write_bytes(b"\xff\xfe\x00broken")
v = fh.history_tool({"action":"view"})
chk("binary garbage recovered", v["ok"] and v["recovered_from_log"])
# corrupt jsonl line ignored
with open(fh.HIST_JSONL, "a", encoding="utf-8") as f: f.write("{not json\n")
v = fh.history_tool({"action":"view"})
chk("bad jsonl line ignored", v["ok"] and len(v["entries"]) == 6)

# bad prune args
for a in [{"action":"prune"},{"action":"prune","ids":"zz"},{"action":"prune","ids":[999]},{"action":"nope"}, "bad"]:
    r = fh.history_tool(a)
    chk(f"bad history args {a!r} refused cleanly", isinstance(r, dict) and r.get("ok") is False)
r = fh.history_tool({"action":"prune","ids":str(i3)})
chk("string id accepted", r.get("ok") is True)
r = fh.history_tool({"action":"restore"})
chk("restore ok", r.get("ok") is True)

# prompt
p = fh.slim_prompt()
chk("slim prompt 200-300 words", 200 <= len(p.split()) <= 300)
chk("slim prompt identity", "local tool-using AI agent" in p and "abliterated" in p and "agent_playbooks" in p and "TOOLBOX" in p)

# toggle
os.environ.pop("MODEL_B_FREEHAND", None)
print("enabled() now:", fh.enabled())
os.environ["MODEL_B_FREEHAND"] = "1"; chk("env on", fh.enabled())
os.environ["MODEL_B_FREEHAND"] = "0"; chk("env off", not fh.enabled())
os.environ.pop("MODEL_B_FREEHAND", None)

print(f"\n{ok} passed, {fail} failed")
shutil.rmtree(tmp, ignore_errors=True)
sys.exit(1 if fail else 0)
