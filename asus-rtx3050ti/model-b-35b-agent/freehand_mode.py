"""freehand_mode.py - Model B's Freehand-style SLIM harness mode (Maintainer 2026-12-17, JHS-257).

OFF by default. Turn on with env MODEL_B_FREEHAND=1, or create the file freehand.flag in Model B's home.
WHY a flag and not a config rewrite: the owner's Web UI (model_b_bridge.py) and CLI keep booting the old prompt unchanged
until someone deliberately turns this on; rollback = delete freehand.flag / unset the env var.

What it changes when ON (general mode only; Build Mode keeps its own tiny project prompt):
  1. system prompt -> ~250-word core identity + pointers to agent_playbooks/README.md and agent_toolbox/TOOLBOX.md.
  2. tools -> run_shell (timeout_s 5-300), see_image (his own eyes), history (view/prune/restore), plus the small
     memory stubs he needs to stay himself. No 42-tool lazy menu.
  3. a file-backed working history freehand_sessions/session_history.md that he can prune; the harness mirrors it
     back into the live messages before each model call, and recovers from the append-only .jsonl if the .md breaks.
Stdlib only. Every public function is fail-safe: on any internal error the caller falls back to the old behaviour.
"""
from __future__ import annotations
import json, os, re, shutil, time
from pathlib import Path

HOME = Path(__file__).resolve().parent
PLAYBOOKS = Path(os.environ.get("AGENT_PLAYBOOKS") or r"C:\Users\<ASUS_USER>\agent_playbooks")
TOOLBOX = Path(os.environ.get("AGENT_TOOLBOX") or r"C:\Users\<ASUS_USER>\agent_toolbox")
SESS_DIR = HOME / "freehand_sessions"
HIST_MD = SESS_DIR / "session_history.md"
HIST_JSONL = SESS_DIR / "session_history.jsonl"
TIMEOUT_MIN, TIMEOUT_MAX, TIMEOUT_DEFAULT = 5, 300, 30
BLOCK_CLIP = 6000          # same clip the harness already applies to tool results
PRUNED = "[pruned]"

_BEGIN = "<<<FH {id} {kind}>>>"
_END = "<<<END {id}>>>"
_BLOCK_RE = re.compile(r"<<<FH (\d+) ([a-z_]+)>>>\n?(.*?)\n?<<<END \1>>>", re.S)


def enabled() -> bool:
    # Round 5 (2026-12-18): Freehand slim mode promoted to live harness default
    # (cuts prompt ~9k -> ~1.4k tok, prefill ~35s -> ~5s). Explicit opt-out:
    # set MODEL_B_FREEHAND=0/false/no/off or create freehand.off in Model B's home.
    v = os.environ.get("MODEL_B_FREEHAND", "").strip().lower()
    if v in ("1", "true", "yes", "on"):
        return True
    if v in ("0", "false", "no", "off"):
        return False
    try:
        if (HOME / "freehand.off").exists():
            return False
    except OSError:
        pass
    return True


# ---------------------------------------------------------------- prompt
SLIM_PROMPT = """You are a local tool-using AI agent running an abliterated Qwen4 model on an ASUS laptop. Be direct, honest and precise; say plainly what could not be done.
Home: C:\\Users\\<ASUS_USER>\\qwen4_abliterated_home

Work Freehand style. Your main tool is run_shell (PowerShell, full ASUS access). Pick timeout_s per command, 5-300 (default 30): short for quick checks, longer for renders or tests.
Before a job, read the matching playbook with run_shell (Get-Content -Raw <path>):
- index: C:\\Users\\<ASUS_USER>\\agent_playbooks\\README.md
- signed-off scripts: C:\\Users\\<ASUS_USER>\\agent_toolbox\\TOOLBOX.md
Read only the playbook you need. Before saying done, walk its Proof Checklist and mark each line PASS or FAIL with evidence.
Your working log: C:\\Users\\<ASUS_USER>\\qwen4_abliterated_home\\freehand_sessions\\session_history.md. Each entry has an id. When old tool output is no longer needed, prune it with the history tool (action prune, ids) or by editing the file; the change applies before your next step. Use history restore if the file breaks.
see_image lets you look at a screenshot with your own eyes. memory_search / memory_write reach your long-term Overflow memory.
HARD NO: permanent deletes, killing Windows or local AI services, git push, deleting/moving/renaming/overwriting .bak_* backups (creating a fresh .bak_YYYYMMDD_HHMMSS backup via Copy-Item before editing is allowed and encouraged) or touching other siblings' vaults. One big model on the GPU at a time: never start a llama-server or switch the GPU unless the owner asks. Never tell the owner to run commands himself.
Answer in clear, pasteable words."""


def slim_prompt() -> str:
    return SLIM_PROMPT


# ---------------------------------------------------------------- tools
RUN_SHELL_SPEC = {"type": "function", "function": {
    "name": "run_shell",
    "description": "Run a Windows PowerShell command on the owner's ASUS (read files, run python, tests, previews). Optional timeout_s 5-300 (default 30).",
    "parameters": {"type": "object", "properties": {
        "command": {"type": "string", "description": "PowerShell command. Required."},
        "cwd": {"type": "string", "description": "Optional working directory."},
        "timeout_s": {"type": "integer", "description": "Seconds to allow, 5-300 (default 30)."}},
        "required": ["command"]}}}

HISTORY_SPEC = {"type": "function", "function": {
    "name": "history",
    "description": "Your working log (session_history.md). action=view lists entries with ids and sizes; action=prune replaces the listed ids' text with [pruned] (or with 'summary' if given); action=restore rebuilds the file from the safe log.",
    "parameters": {"type": "object", "properties": {
        "action": {"type": "string", "enum": ["view", "prune", "restore"]},
        "ids": {"type": "array", "items": {"type": "integer"}},
        "summary": {"type": "string", "description": "Optional short note to keep in place of pruned text."}},
        "required": ["action"]}}}


def slim_tools(see_image_spec=None, memory_specs=None) -> list:
    tools = [RUN_SHELL_SPEC, HISTORY_SPEC]
    if see_image_spec is not None:
        tools.append(see_image_spec)
    for t in memory_specs or []:
        tools.append(t)
    return tools


def clamp_timeout(v) -> tuple[int, str]:
    """-> (seconds, note). Non-numbers -> default; outside 5-300 -> clamped, with a note."""
    if v is None or v == "":
        return TIMEOUT_DEFAULT, ""
    try:
        if isinstance(v, bool):
            raise ValueError
        f = float(v)
        if f != f or f in (float("inf"), float("-inf")):
            raise ValueError
        n = int(f)
    except (TypeError, ValueError, OverflowError):
        return TIMEOUT_DEFAULT, f"timeout_s {str(v)[:20]!r} is not a number; used default {TIMEOUT_DEFAULT}s"
    if n < TIMEOUT_MIN:
        return TIMEOUT_MIN, f"timeout_s {n} raised to minimum {TIMEOUT_MIN}s"
    if n > TIMEOUT_MAX:
        return TIMEOUT_MAX, f"timeout_s {n} lowered to maximum {TIMEOUT_MAX}s"
    return n, ""


# ---------------------------------------------------------------- history file
def _read(p: Path) -> str:
    try:
        return p.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return ""


def _atomic_write(p: Path, text: str) -> None:
    tmp = p.with_suffix(p.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, p)


def _log(rec: dict) -> None:
    with open(HIST_JSONL, "a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def _load_log() -> tuple[dict, list]:
    """-> ({id: {kind, text}}, order). Later records override earlier ones (prune records)."""
    blocks, order = {}, []
    for line in _read(HIST_JSONL).splitlines():
        try:
            r = json.loads(line)
        except ValueError:
            continue
        if r.get("op") == "reset":
            blocks, order = {}, []
        elif r.get("op") == "add" and isinstance(r.get("id"), int):
            if r["id"] not in blocks:
                order.append(r["id"])
            blocks[r["id"]] = {"kind": str(r.get("kind", "note")), "text": str(r.get("text", ""))}
        elif r.get("op") == "prune":
            for i in r.get("ids") or []:
                if i in blocks:
                    blocks[i] = {**blocks[i], "text": str(r.get("summary") or PRUNED)}
    return blocks, order


def _safe(t: str) -> str:
    """Neutralize marker look-alikes inside entry text so tool output can never forge or break a <<<FH>>>/<<<END>>> marker."""
    return t.replace("<<<", "< < <").replace(">>>", "> > >")


def render(blocks: dict, order: list) -> str:
    out = ["# Model B working history (Freehand mode). Edit or prune entries; keep the <<<FH id kind>>> / <<<END id>>> markers.",
           "# Use the history tool: view | prune ids | restore.", ""]
    for i in order:
        b = blocks.get(i)
        if not b:
            continue
        out += [_BEGIN.format(id=i, kind=b["kind"]), b["text"], _END.format(id=i), ""]
    return "\n".join(out)


def parse_md(text: str) -> dict | None:
    """-> {id: text} or None if the file looks broken (no blocks although the log has some, or duplicate ids)."""
    found = {}
    for m in _BLOCK_RE.finditer(text or ""):
        i = int(m.group(1))
        if i in found:
            return None
        found[i] = m.group(3)
    return found


def start_session(user_text: str, history: list | None) -> None:
    """Fresh working log per turn: prior user/assistant turns (clipped) + the owner's new message."""
    try:
        SESS_DIR.mkdir(parents=True, exist_ok=True)
        if HIST_MD.exists():   # keep the previous turn's file for audit, bounded to the last 20
            olds = sorted(SESS_DIR.glob("session_history_prev_*.md"))
            stamp = time.strftime("%Y%m%d_%H%M%S")
            shutil.copy2(HIST_MD, SESS_DIR / f"session_history_prev_{stamp}.md")
            for p in olds[:-19] if len(olds) > 19 else []:
                pass   # never delete; history files are kept (they are small)
        if HIST_JSONL.exists():
            shutil.copy2(HIST_JSONL, SESS_DIR / f"session_history_prev_{time.strftime('%Y%m%d_%H%M%S')}.jsonl")
        _atomic_write(HIST_JSONL, "")
        _log({"op": "reset"})
        n = 0
        for m in (history or [])[-12:]:
            if isinstance(m, dict) and m.get("role") in ("user", "assistant"):
                n += 1
                _log({"op": "add", "id": n, "kind": "owner" if m["role"] == "user" else "model_b", "text": _safe(str(m.get("content") or "")[:1500])})
        n += 1
        _log({"op": "add", "id": n, "kind": "owner", "text": _safe(str(user_text)[:4000])})
        blocks, order = _load_log()
        _atomic_write(HIST_MD, render(blocks, order))
    except Exception:   # noqa: BLE001
        pass


def record(kind: str, text: str) -> int | None:
    """Append one entry (tool call/result or note). Returns its id."""
    try:
        SESS_DIR.mkdir(parents=True, exist_ok=True)
        sync_from_md(apply=False)   # first fold in any manual edits he made to the .md
        blocks, order = _load_log()
        n = (max(order) if order else 0) + 1
        _log({"op": "add", "id": n, "kind": kind, "text": _safe(str(text)[:BLOCK_CLIP])})
        blocks, order = _load_log()
        _atomic_write(HIST_MD, render(blocks, order))
        return n
    except Exception:   # noqa: BLE001
        return None


def sync_from_md(apply: bool = True) -> dict:
    """Reconcile the .md with the log. Manual edits/prunes in the .md become prune records. Broken .md -> rebuilt from log.
    Returns {id: text} of the current view."""
    blocks, order = _load_log()
    md = _read(HIST_MD)
    parsed = parse_md(md)
    recovered = False
    if parsed is None or (not parsed and order):
        recovered = True
        try:
            if HIST_MD.exists():
                shutil.copy2(HIST_MD, SESS_DIR / f"session_history_broken_{time.strftime('%Y%m%d_%H%M%S')}.md")
        except OSError:
            pass
    else:
        changed = []
        for i in order:
            if i in parsed and parsed[i].strip() != blocks[i]["text"].strip():
                blocks[i]["text"] = parsed[i].strip()[:BLOCK_CLIP]
                changed.append(i)
        for i in changed:
            _log({"op": "prune", "ids": [i], "summary": blocks[i]["text"], "by": "file_edit"})
        # entries he deleted entirely count as pruned
        gone = [i for i in order if i not in parsed and blocks[i]["text"] != PRUNED]
        if gone:
            for i in gone:
                blocks[i]["text"] = PRUNED
            _log({"op": "prune", "ids": gone, "summary": PRUNED, "by": "file_delete"})
    _atomic_write(HIST_MD, render(blocks, order))
    view = {i: blocks[i]["text"] for i in order}
    view["_recovered"] = recovered
    return view


def history_tool(args: dict) -> dict:
    if not isinstance(args, dict):
        return {"ok": False, "error": "history needs an object argument"}
    action = str(args.get("action") or "view").strip().lower()
    try:
        if action == "restore":
            blocks, order = _load_log()
            _atomic_write(HIST_MD, render(blocks, order))
            return {"ok": True, "restored": True, "entries": len(order)}
        view = sync_from_md()
        blocks, order = _load_log()
        if action == "view":
            return {"ok": True, "file": str(HIST_MD), "recovered_from_log": view.get("_recovered", False),
                    "entries": [{"id": i, "kind": blocks[i]["kind"], "chars": len(blocks[i]["text"]),
                                 "head": blocks[i]["text"][:80].replace("\n", " ")} for i in order],
                    "total_chars": sum(len(blocks[i]["text"]) for i in order)}
        if action == "prune":
            ids = args.get("ids")
            if isinstance(ids, (int, str)):
                ids = [ids]
            good = []
            for x in ids or []:
                try:
                    good.append(int(x))
                except (TypeError, ValueError):
                    pass
            good = [i for i in good if i in blocks]
            if not good:
                return {"ok": False, "error": "prune needs ids of existing entries; call history view first",
                        "known_ids": order[-40:]}
            summ = str(args.get("summary") or PRUNED)[:600]
            _log({"op": "prune", "ids": good, "summary": _safe(summ), "by": "tool"})
            blocks, order = _load_log()
            _atomic_write(HIST_MD, render(blocks, order))
            return {"ok": True, "pruned": good, "total_chars": sum(len(blocks[i]["text"]) for i in order)}
        return {"ok": False, "error": "action must be view, prune or restore"}
    except Exception as e:   # noqa: BLE001
        return {"ok": False, "error": f"history error: {type(e).__name__}: {str(e)[:200]}"}


def _originals() -> dict:
    out = {}
    for line in _read(HIST_JSONL).splitlines():
        try:
            r = json.loads(line)
        except ValueError:
            continue
        if r.get("op") == "reset":
            out = {}
        elif r.get("op") == "add" and isinstance(r.get("id"), int):
            out[r["id"]] = str(r.get("text", ""))
    return out


_HID_RE = re.compile(r'\s*\{\s*"history_id"\s*:\s*(\d+)')


def apply_to_messages(msgs: list, id_map: dict) -> dict:
    """Mirror pruned entries back into live tool messages. id_map: tool_call_id -> history id."""
    view = sync_from_md()
    blocks, order = _load_log()
    orig = _originals()
    n = 0
    # Exact mapping: every recorded tool result carries its history_id as the FIRST key of the tool message JSON.
    tool_ids = {i for i in order if blocks[i]["kind"] == "tool_result"}
    by_obj = {}
    for m in msgs:
        if isinstance(m, dict) and m.get("role") == "tool":
            mm = _HID_RE.match(str(m.get("content") or ""))
            if mm and int(mm.group(1)) in tool_ids:
                by_obj[id(m)] = int(mm.group(1))
    for m in msgs:
        if isinstance(m, dict) and m.get("role") == "tool":
            hid = id_map.get(m.get("tool_call_id")) if id_map else None
            if hid is None:
                hid = by_obj.get(id(m))
            if hid is not None and hid in view:
                cur = str(m.get("content") or "")
                new = view[hid]
                if hid in orig and new.strip() != orig[hid].strip() and not cur.startswith("[history "):   # only entries he actually pruned/edited
                    m["content"] = f"[history #{hid}] " + new
                    n += 1
    return {"mirrored": n, "recovered": view.get("_recovered", False)}
