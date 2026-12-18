"""Clean, lean harness for the abliterated Qwen4-35B-A3B agent. Own home, own memory, own Overflow.

This is NOT a copy of Model A's wrapper. WHY: Model A's agent.py is wired to her ports (8091/11435/8092), her vault, her
prompt and her rename flow; copying it would risk the two of them touching each other's files. This file only talks
to an OpenAI-compatible llama-server on its OWN port, reads memory/notes.md, and uses ONLY overflow/overflow.db.

Usage:
  python agent.py --selftest            # no model needed: checks isolation + memory wiring
  python agent.py                       # interactive chat (needs his llama-server on config 'endpoint')
  python agent.py --once "hello"        # one turn
"""
from __future__ import annotations
import argparse, json, os, re, sys, urllib.request, urllib.error
from pathlib import Path
from urllib.parse import urlparse
from overflow_store import HOME, Overflow, OverflowError_, _resolve_inside_home
from identity import load_config, get_name, set_name
try:   # Maintainer 2026-12-17 (JHS-257): Freehand slim mode, OFF unless MODEL_B_FREEHAND=1 or freehand.flag exists. WHY guarded: a broken file must never stop him booting.
    import freehand_mode as fh
except Exception:   # noqa: BLE001
    fh = None
import memory_partition as mp   # general <-> build mode partition (WHY: during a build only the project's memory should load)
import repair_tools as rt       # switch-hit repair tools (Maintainer 2026-12-11). WHY: so Model B and Model A can fix each other; see CROSS_REPAIR_GUIDE.md
import web_tools as wt          # live READ-ONLY web_search + fetch_url (Maintainer 2026-12-11, the owner <msg-id>). WHY: he had no way to check anything current; fetch_url refuses local/private IPs
try:   # Maintainer 2026-12-11 (the owner <msg-id>): aux vision model (LFM3-aux-2B, CPU only) as Model B's eyes and ears. WHY guarded: a missing or broken aux vision model must never stop him from starting.
    import importlib.util as _ilu
    _osp = _ilu.spec_from_file_location("ask_aux_mm", r"C:\Users\<ASUS_USER>\aux_mm_home\ask_aux_mm.py")
    ao = _ilu.module_from_spec(_osp); _osp.loader.exec_module(ao)
    AUX_MM_SPECS, AUX_MM_NAMES = list(ao.TOOL_SPECS), set(ao.NAMES)
except Exception:   # noqa: BLE001
    ao, AUX_MM_SPECS, AUX_MM_NAMES = None, [], set()

try:   # Maintainer 2026-12-12 (the owner <msg-id>): the Status Board as a tool (read / post / comment). WHY loaded by absolute path inside try: the board code lives in Model A's folder
    import importlib.util as _fb_ilu   # (one shared shared_folder.py), and a missing or broken board tool must never stop him from starting.
    _fbsp = _fb_ilu.spec_from_file_location("status_board_tool", r"C:\Users\<ASUS_USER>\AGENT_WRAPPER_30B_2026-10-18\status_board_tool.py")
    fb = _fb_ilu.module_from_spec(_fbsp); sys.modules["status_board_tool"] = fb; _fbsp.loader.exec_module(fb)
    FB_SPECS, FB_NAMES = list(fb.TOOL_SPECS), set(fb.NAMES)
except Exception:   # noqa: BLE001
    sys.modules.pop("status_board_tool", None)
    fb, FB_SPECS, FB_NAMES = None, [], set()
try:   # Maintainer 2026-12-17 (the owner <msg-id>): local CPU-only ASUS Audio & Voice Studio (:8098, 0 MiB VRAM)
    import importlib.util as _ast_ilu
    _astsp = _ast_ilu.spec_from_file_location("audio_studio_tool", r"C:\Users\<ASUS_USER>\audio_studio\audio_studio_tool.py")
    ast_mod = _ast_ilu.module_from_spec(_astsp); sys.modules["audio_studio_tool"] = ast_mod; _astsp.loader.exec_module(ast_mod)
    AST_SPECS, AST_NAMES = list(ast_mod.TOOL_SPECS), set(ast_mod.NAMES)
except Exception:   # noqa: BLE001
    sys.modules.pop("audio_studio_tool", None)
    ast_mod, AST_SPECS, AST_NAMES = None, [], set()


try:   # Maintainer 2026-12-12: web siblings web assistant A (Gemini) / web assistant B (Meta Muse) over the owner's Edge Web Bridge (local CDP). WHY loaded by absolute path inside
    import importlib.util as _ws_ilu   # try: the bridge lives in Model A's folder (one shared rate book + locks), and a broken bridge must never stop him from starting.
    _wssp = _ws_ilu.spec_from_file_location("web_sibling_bridge", r"C:\Users\<ASUS_USER>\AGENT_WRAPPER_30B_2026-10-18\web_sibling_bridge.py")
    wsb = _ws_ilu.module_from_spec(_wssp); sys.modules["web_sibling_bridge"] = wsb; _wssp.loader.exec_module(wsb)
    WSB_SPECS, WSB_NAMES = list(wsb.TOOL_SPECS), set(wsb.NAMES)
except Exception:   # noqa: BLE001
    sys.modules.pop("web_sibling_bridge", None)
    wsb, WSB_SPECS, WSB_NAMES = None, [], set()


try:   # Maintainer 2026-12-12 (the owner <msg-id>): his own ask_sibling (Neo 4B agent on the Neo, Model A here). WHY loaded by absolute path inside try: the bridge lives in Model A's folder beside agent_sibling.py, and a broken file must never stop him from starting.
    import importlib.util as _sb_ilu
    _sbsp = _sb_ilu.spec_from_file_location('model_b_sibling', r'C:\Users\<ASUS_USER>\AGENT_WRAPPER_30B_2026-10-18\model_b_sibling.py')
    wsib = _sb_ilu.module_from_spec(_sbsp); sys.modules['model_b_sibling'] = wsib; _sbsp.loader.exec_module(wsib)
    SIB_SPECS, SIB_NAMES = list(wsib.TOOL_SPECS), set(wsib.NAMES)
except Exception:   # noqa: BLE001
    sys.modules.pop('model_b_sibling', None)
    wsib, SIB_SPECS, SIB_NAMES = None, [], set()

try:   # Maintainer 2026-12-12 (the owner <msg-id>-<msg-id>): preview_web_scene = render HIS OWN local Three.js/HTML scene in muted headless Edge, catch
    import scene_preview as sp   # JS/WebGL errors, blank check, screenshot, then aux vision model critiques it. WHY guarded: a missing file must never stop him from starting.
    SP_SPECS, SP_NAMES = list(sp.TOOL_SPECS), set(sp.NAMES)
except Exception:   # noqa: BLE001
    sp, SP_SPECS, SP_NAMES = None, [], set()

try:   # Maintainer 2026-12-17: surgical edit/verify/search/lesson parity with Model A
    import edit_verify_tools as _evt
except Exception:   # noqa: BLE001
    _evt = None


def _strip_think_keep_fences(text: str) -> str:
    """Strip <think>...</think> blocks and unclosed trailing/leading think tags without breaking fenced code."""
    if not text:
        return ""
    text = re.sub(r"(?is)<think>.*?</think>", "", text)
    text = re.sub(r"(?is)^.*?</think>", "", text)
    if "<think>" in text.lower():
        text = re.sub(r"(?is)<think>.*$", "", text)
    return text.strip()


def _resolve_surgical_path(raw: str) -> Path:
    s = str(raw or "").strip().strip('"')
    if not s or "\x00" in s or s.startswith("\\\\"):
        raise ValueError("invalid or UNC path refused")
    p = Path(s)
    if not p.is_absolute():
        p = (HOME / p)
    p = p.resolve()
    name_low = p.name.lower()
    if ".bak_" in name_low or name_low.endswith(".bak"):
        raise ValueError("refusing to touch backup file (.bak_*)")
    blocked_parts = {".git", "vault", "vaults"}
    if any(part.lower() in blocked_parts for part in p.parts):
        raise ValueError("refusing to touch protected directory")
    allowed_roots = [
        HOME.resolve(),
        Path(r"C:\Users\<ASUS_USER>\Oracle_Core").resolve(),
        Path(r"C:\Users\<ASUS_USER>\AGENT_WRAPPER_30B_2026-10-18\sandbox").resolve(),
    ]
    if not any(p == r or r in p.parents for r in allowed_roots):
        raise ValueError(f"path outside allowed Model B/project roots: {p}")
    return p


def _search_files_tool(args: dict) -> dict:
    q = str(args.get("query") or "").strip()
    if not q:
        return {"ok": False, "error": "query is required"}
    root_raw = str(args.get("path") or "").strip()
    try:
        root = _resolve_surgical_path(root_raw) if root_raw else HOME.resolve()
    except ValueError as e:
        return {"ok": False, "error": str(e)}
    glob_pat = str(args.get("glob") or "*").strip() or "*"
    max_hits = max(1, min(60, int(args.get("max_hits") or 25)))
    try:
        rx = re.compile(q, re.I)
    except re.error:
        rx = re.compile(re.escape(q), re.I)
    hits = []
    skip_dirs = {".git", "__pycache__", "node_modules", ".venv", "venv", "slot_cache", "slot_cache_model_b"}
    files = [root] if root.is_file() else [p for p in root.rglob(glob_pat) if p.is_file()]
    for fp in files:
        if any(part in skip_dirs for part in fp.parts) or ".bak_" in fp.name:
            continue
        if fp.stat().st_size > 1_500_000:
            continue
        try:
            lines = fp.read_text(encoding="utf-8", errors="ignore").splitlines()
        except OSError:
            continue
        for idx, line in enumerate(lines, 1):
            if rx.search(line):
                hits.append({"file": str(fp), "line": idx, "text": line[:200]})
                if len(hits) >= max_hits:
                    return {"ok": True, "hits": hits, "truncated": True}
    return {"ok": True, "hits": hits, "truncated": False}


def _record_lesson_tool(args: dict) -> dict:
    lesson = str(args.get("lesson") or "").strip()
    why = str(args.get("why") or "").strip()
    category = str(args.get("category") or "general").strip()[:40]
    if len(lesson) < 8:
        return {"ok": False, "error": "lesson must be at least 8 characters"}
    if len(why) < 8:
        return {"ok": False, "error": "why must be at least 8 characters (explain WHY this matters so future turns do not have to re-derive it)"}
    import time as _time
    rec = {"ts": _time.strftime("%Y-%m-%dT%H:%M:%S"), "category": category, "lesson": lesson[:400], "why": why[:400]}
    jl = HOME / "memory" / "lessons_learned.jsonl"
    jl.parent.mkdir(parents=True, exist_ok=True)
    with jl.open("a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    return {"ok": True, "saved_to": str(jl), "record": rec}


SURGICAL_SPECS = [
    {"type": "function", "function": {"name": "edit_file",
        "description": "Surgical exact-match string replacement in an existing file (automatic backup before edit). Prefer over rewriting whole files.",
        "parameters": {"type": "object", "properties": {
            "path": {"type": "string", "description": "File path (relative to home or allowed project path)"},
            "old_string": {"type": "string", "description": "Exact existing snippet to replace (must be unique in file)"},
            "new_string": {"type": "string", "description": "Replacement text"}},
            "required": ["path", "old_string", "new_string"]}}},
    {"type": "function", "function": {"name": "verify_file",
        "description": "Verify an edited HTML/JS/Python file using Node JS syntax check + muted headless browser check (catches JS/WebGL console errors).",
        "parameters": {"type": "object", "properties": {
            "path": {"type": "string", "description": "File path to verify"},
            "browser": {"type": "boolean", "description": "Run muted headless browser check for HTML files (default true)"}},
            "required": ["path"]}}},
    {"type": "function", "function": {"name": "search_files",
        "description": "Search code/text files by regex or literal query within home or allowed project folders.",
        "parameters": {"type": "object", "properties": {
            "query": {"type": "string"},
            "path": {"type": "string", "description": "Optional subfolder or file"},
            "glob": {"type": "string", "description": "Optional filename glob like *.py or *.html"},
            "max_hits": {"type": "integer"}},
            "required": ["query"]}}},
    {"type": "function", "function": {"name": "record_lesson",
        "description": "Save a mistake/debugging lesson to memory/lessons_learned.jsonl. MUST include both lesson and why (>=8 chars).",
        "parameters": {"type": "object", "properties": {
            "lesson": {"type": "string"},
            "why": {"type": "string", "description": "Explain WHY this lesson matters (>=8 chars)"},
            "category": {"type": "string"}},
            "required": ["lesson", "why"]}}},
]
SURGICAL_NAMES = {"edit_file", "verify_file", "search_files", "record_lesson"}

try:
    import gfx_kit as gk
    GK_SPECS, GK_NAMES = list(gk.TOOL_SPECS), set(gk.NAMES)
except Exception:   # noqa: BLE001
    gk, GK_SPECS, GK_NAMES = None, [], set()
try:   # Maintainer 2026-12-16 (JHS-209, the owner <msg-id>): show_in_window + look_check = his work LIVE in his chat window, best look round kept
    import model_b_window as ww   # WHY guarded: a missing file must never stop him from starting
    WW_SPECS, WW_NAMES = list(ww.TOOL_SPECS), set(ww.NAMES)
except Exception:   # noqa: BLE001
    ww, WW_SPECS, WW_NAMES = None, [], set()
try:
    import workspace_cleanup as wc
    WC_SPECS, WC_NAMES = list(wc.TOOL_SPECS), set(wc.NAMES)
except Exception:   # noqa: BLE001
    wc, WC_SPECS, WC_NAMES = None, [], set()

try:   # Maintainer 2026-12-12 (the owner <msg-id>): Skills Toolkit = list_skills / read_skill / save_skill over HIS skills folder (one skills_tool.py shared with Model A).
    import skills_tool as sk   # WHY guarded: a missing or broken file must never stop him from starting. WHY lazy group: no skill schema rides on a normal turn.
    SK_SPECS, SK_NAMES = list(sk.TOOL_SPECS), set(sk.NAMES)
except Exception:   # noqa: BLE001
    sk, SK_SPECS, SK_NAMES = None, [], set()


# Developer 2026-12-14 (Kenneth): Model B's OWN resident eyes + build-memory MCP in his registry.
# WHY: he could only ask aux vision model (lossy description) or use shared CLIs outside chat; his abliterated
# backbone already carries the MXFP4 projector resident on :8097 (measured exact still 36.5s,
# video 123.8s). Tools shell to Model A-home tools/see_page.py + see_video.py with --model abliterated,
# and tools/build_memory.py (shared store). Guarded: missing scripts return honest errors.
EYE_SPECS = [
    {"type": "function", "function": {"name": "see_image",
        "description": "LOOK through your OWN resident vision tower (not aux vision model, nothing lossy): target = .html page, http://localhost URL, or image path. Resident on your live server (~36 s measured). Never claim you saw it until it returns; blank/static reported honestly.",
        "parameters": {"type": "object", "properties": {"target": {"type": "string"}, "question": {"type": "string"}}, "required": ["target"]}}},
    {"type": "function", "function": {"name": "see_video",
        "description": "CLIP+WATCH through your OWN resident tower: record your .html page/game yourself (headless Edge, actions/actions_at can play it mid-clip) or ingest gif/webp/frame folder/video; frames watched as motion. Build-clip-watch-fix loop. General-purpose.",
        "parameters": {"type": "object", "properties": {"target": {"type": "string"}, "question": {"type": "string"},
            "seconds": {"type": "number"}, "fps": {"type": "number"},
            "actions": {"type": "array", "items": {"type": "string"}}, "actions_at": {"type": "string"}}, "required": ["target"]}}},
    {"type": "function", "function": {"name": "build_memory",
        "description": "Domain BUILD knowledge MCP (shared store; build_memory/HEADER.md lists all tools/files): FIRST action=header, then projects, then query by domain (html/threejs/vision/...) or project BEFORE rebuilding; record decisions/fixes/outcomes/measurements/artifact paths after building. Survives chat. Dedupe-safe.",
        "parameters": {"type": "object", "properties": {"action": {"type": "string"}, "domain": {"type": "string"},
            "project": {"type": "string"}, "title": {"type": "string"}, "kind": {"type": "string"},
            "body": {"type": "string"}, "decision": {"type": "string"}, "fix": {"type": "string"},
            "outcome": {"type": "string"}, "artifacts": {"type": "array", "items": {"type": "string"}},
            "tags": {"type": "string"}, "query": {"type": "string"}, "format": {"type": "string"},
            "id": {"type": "string"}, "compact": {"type": "boolean"}, "limit": {"type": "integer"}},
            "required": ["action"]}}},
    {"type": "function", "function": {"name": "skill_scout",
        "description": "SKILL SCOUT: when the owner asks what from prior work could be a reusable SKILL next time, action=scout scans build_memory vs your skills folder and proposes candidates; action=save writes the skill (steps+WHY) and records it; action=query lists skills.",
        "parameters": {"type": "object", "properties": {"action": {"type": "string"}, "query": {"type": "string"},
            "domain": {"type": "string"}, "name": {"type": "string"}, "description": {"type": "string"},
            "body": {"type": "string"}, "overwrite": {"type": "boolean"}, "limit": {"type": "integer"}},
            "required": ["action"]}}},
]
EYE_NAMES = {"see_image", "see_video", "build_memory", "skill_scout"}
# Desktop manipulation parity with Model A (Developer 2026-12-14, Kenneth gated): launch/close/open bounded, protected procs refused.
DESKTOP_SPECS = [
    {"type": "function", "function": {"name": "launch_app",
        "description": "Launch a Windows desktop app by name or absolute path (e.g. notepad). No wildcards.",
        "parameters": {"type": "object", "properties": {"target": {"type": "string"}, "args": {"type": "string"}}, "required": ["target"]}}},
    {"type": "function", "function": {"name": "close_app",
        "description": "Gracefully close a named desktop app window (CloseMainWindow). Protected agent/system processes are refused. No wildcards.",
        "parameters": {"type": "object", "properties": {"name": {"type": "string"}}, "required": ["name"]}}},
    {"type": "function", "function": {"name": "open_file",
        "description": "Open a file in its default Windows app on the owner's screen.",
        "parameters": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]}}},
]
DESKTOP_NAMES = {"launch_app", "close_app", "open_file"}
_PROTECTED = {"llama-server","python","pythonw","explorer","winlogon","csrss","smss","lsass","services","system","registry","dwm","svchost"}
def _desktop_run(name, args):
    import os, re, subprocess, shutil
    args = args or {}
    if name == "launch_app":
        raw = str(args.get("target") or "").strip()
        if not raw or any(c in raw for c in "*?"):
            return {"ok": False, "error": "give an app name or path without wildcards"}
        exe = raw if os.path.isabs(raw) else (shutil.which(raw) or shutil.which(raw + ".exe"))
        if not exe or not os.path.exists(exe):
            return {"ok": False, "error": f"app not found: {raw}"}
        # Maintainer 2026-12-16 (JHS-209): WHY: Popen returned ok even when nothing appeared on the owner's screen (session 0). Now it launches in the owner's
        # desktop session and is ok ONLY when a new visible window appeared (tools\desktop_launch.py, shared with Model A).
        dl = _desktop_launch_mod()
        if dl is None:
            return {"ok": False, "error": "desktop_launch.py is missing, so nothing was launched"}
        r = dl.launch(exe, kind="app", args=str(args.get("args") or ""), expect=os.path.splitext(os.path.basename(exe))[0])
        r["launched"] = exe
        return r
    if name == "open_file":
        raw = str(args.get("path") or "").strip()
        if not raw or not os.path.exists(raw):
            return {"ok": False, "error": f"file does not exist: {raw}"}
        dl = _desktop_launch_mod()   # Maintainer 2026-12-16 (JHS-209): verified on the owner's screen, never a false ok (see launch_app)
        if dl is None:
            return {"ok": False, "error": "desktop_launch.py is missing, so nothing was opened"}
        target, kind = raw, "file"
        if raw.lower().endswith((".html", ".htm")):
            try:   # WHY: module pages (Three.js) refuse file://; the :8092 window_art copy works in a normal Edge window
                import window_art as _wa
                pub = _wa.publish_page(raw, "model_b", os.path.basename(raw))
                if pub.get("ok"):
                    target, kind = "http://127.0.0.1:8092" + pub["url"], "page"
            except Exception:   # noqa: BLE001
                pass
        r = dl.launch(target, kind=kind, expect=os.path.splitext(os.path.basename(raw))[0])
        r["opened"] = raw
        return r
    if name == "close_app":
        raw = str(args.get("name") or "").strip()
        if not raw or any(c in raw for c in "*?[]"):
            return {"ok": False, "error": "give a specific app name without wildcards"}
        needle = re.sub(r"\.exe$", "", raw, flags=re.I).lower()
        if len(needle) < 2:
            return {"ok": False, "error": "app name too short"}
        if needle in _PROTECTED:
            return {"ok": False, "error": f"refused: '{raw}' is a protected agent or core system process"}
        ps = ("$n='" + needle.replace("'", "''") + "'; $c=0; "
              "Get-Process | Where-Object { $_.ProcessName.ToLower() -eq $n -and $_.MainWindowHandle -ne 0 } | "
              "ForEach-Object { if ($_.CloseMainWindow()) { $c++ } }; Write-Output $c")
        try:
            r = subprocess.run(["powershell", "-NoProfile", "-Command", ps], capture_output=True, text=True, timeout=30)
            return {"ok": True, "closed_windows": (r.stdout or "").strip(), "name": raw}
        except Exception as e:
            return {"ok": False, "error": f"close failed: {e}"}
    return {"ok": False, "error": f"unknown desktop tool {name}"}

_WRAPPER_TOOLS = Path(r"C:\Users\<ASUS_USER>\AGENT_WRAPPER_30B_2026-10-18\tools")


def _desktop_launch_mod():
    """Maintainer 2026-12-16 (JHS-209): the shared, verified launcher (Model A's tools\desktop_launch.py + the ModelA_Launcher task)."""
    import importlib.util as _u
    m = sys.modules.get("desktop_launch")
    if m is None:
        f = _WRAPPER_TOOLS / "desktop_launch.py"
        if not f.exists():
            return None
        s = _u.spec_from_file_location("desktop_launch", str(f))
        m = _u.module_from_spec(s)
        s.loader.exec_module(m)
        sys.modules["desktop_launch"] = m
    return m

def _eye_run(name, args):
    if name == "skill_scout":
        act = str(args.get("action") or "").strip().lower()
        if act == "query":
            return sk.run("list_skills", {}, skills_dir=str(HOME / "skills"), caller="model_b", max_chars=5000) if sk else {"ok": False, "error": "skills_tool missing"}
        if act == "save":
            if not (args.get("name") and args.get("description") and args.get("body")):
                return {"ok": False, "error": "save needs name, description, body (steps + WHY)"}
            if sk is None:
                return {"ok": False, "error": "skills_tool missing"}
            r = sk.run("save_skill", {"name": args["name"], "description": args["description"],
                       "body": args["body"], "overwrite": args.get("overwrite")},
                       skills_dir=str(HOME / "skills"), caller="model_b", max_chars=5000)
            if isinstance(r, dict) and r.get("ok"):
                _eye_run("build_memory", {"action": "record", "domain": args.get("domain") or "agents",
                    "project": "skills", "kind": "outcome", "title": f"Skill saved: {args['name']}",
                    "outcome": str(args["description"])[:500], "tags": "skill,skill-scout"})
            return r
        if act != "scout":
            return {"ok": False, "error": "action must be scout|save|query"}
        recs = _eye_run("build_memory", {"action": "query", "query": args.get("query") or "",
                        "domain": args.get("domain"), "compact": True, "limit": args.get("limit") or 20})
        skills = sk.run("list_skills", {}, skills_dir=str(HOME / "skills"), caller="model_b", max_chars=5000) if sk else {}
        have = set()
        try:
            for s_ in (skills.get("skills") or []):
                have.add(str(s_.get("name") if isinstance(s_, dict) else s_).lower())
        except Exception:
            pass
        cands = []
        for r in (recs.get("results") or []):
            title = str(r.get("title") or "")
            slug = re.sub(r"[^a-z0-9]+", "-", title.lower()).strip("-")[:48]
            if slug and slug not in have:
                cands.append({"candidate_slug": slug, "title": title, "domain": r.get("domain"),
                              "project": r.get("project"), "kind": r.get("kind"), "id": r.get("id"),
                              "outcome": r.get("outcome"), "fix": r.get("fix")})
        return {"ok": True, "existing_skills": sorted(have), "candidates": cands,
                "how": "Pick a candidate, write steps+WHY, then CALL skill_scout action=save. Ask the owner before saving if he only asked what COULD be a skill."}
    import subprocess as _sp
    py = r"C:\Python314\python.exe"
    if not os.path.exists(py):
        py = sys.executable
    if name == "build_memory":
        script = _WRAPPER_TOOLS / "build_memory.py"
        if not script.exists():
            return {"ok": False, "error": "tools/build_memory.py missing from shared wrapper home"}
        act = str(args.get("action") or "").strip().lower()
        if act not in ("header", "projects", "project", "query", "record", "list", "get", "stats", "sync"):
            return {"ok": False, "error": "action must be header|projects|project|query|record|list|get|stats|sync"}
        argv = [py, str(script), act]
        if act == "header" and args.get("format") in ("summary", "full", "index"):
            argv += ["--format", args["format"]]
        elif act == "projects" and args.get("domain"):
            argv += ["--domain", str(args["domain"])[:120]]
        elif act == "project":
            if not args.get("project"):
                return {"ok": False, "error": "project action needs project"}
            argv += [str(args["project"])[:120]]
        elif act == "get":
            if not args.get("id"):
                return {"ok": False, "error": "get action needs id"}
            argv += [str(args["id"])[:64]]
        elif act == "record":
            fields = {k: args[k] for k in ("domain", "project", "title", "kind", "body", "decision",
                      "fix", "outcome", "artifacts", "tags") if args.get(k)}
            fields["agent"] = "model_b"
            argv += ["--json", json.dumps(fields)[:30000]]
        elif act in ("query", "list"):
            if act == "query":
                argv += [str(args.get("query") or "")[:500]]
            if args.get("domain"): argv += ["--domain", str(args["domain"])[:120]]
            if args.get("project"): argv += ["--project", str(args["project"])[:120]]
            if args.get("kind"): argv += ["--kind", str(args["kind"])[:32]]
            if args.get("compact"): argv += ["--compact"]
        if act in ("query", "list", "project") and args.get("limit") is not None:
            try: argv += ["--limit", str(max(1, min(50, int(float(args["limit"]))))) ]
            except (TypeError, ValueError): pass
        timeout = 60
    else:
        script = _WRAPPER_TOOLS / ("see_page.py" if name == "see_image" else "see_video.py")
        if not script.exists():
            return {"ok": False, "error": f"tools/{script.name} missing from shared wrapper home"}
        t = str(args.get("target") or "").strip().strip('"')
        if not t or "\x00" in t:
            return {"ok": False, "error": "give me a target: .html file, http://localhost URL, image, gif, frame folder, or video"}
        if not re.match(r"(?i)^https?://", t):
            try:
                t = str(_aux_mm_resolve(t))
            except Exception as e:
                return {"ok": False, "error": f"refused target path: {e}"}
        q = (str(args.get("question")).strip() if args.get("question") else "") or (
            "Describe what you see in detail: shapes, colors, positions, and any text." if name == "see_image"
            else "What happens in this clip? Describe the motion and anything broken.")
        argv = [py, str(script), t, "--model", "abliterated", "-q", q[:1500]]
        if name == "see_video":
            try:
                if args.get("seconds") is not None:
                    argv += ["--seconds", str(max(0.5, min(30.0, float(args["seconds"])) ))]
                if args.get("fps") is not None:
                    argv += ["--fps", str(max(0.25, min(8.0, float(args["fps"])) ))]
            except (TypeError, ValueError):
                return {"ok": False, "error": "seconds/fps must be numbers"}
            if args.get("actions"):
                acts = args["actions"] if isinstance(args["actions"], (list, tuple)) else [args["actions"]]
                argv += ["--actions", ",".join(str(x) for x in acts[:16])]
            if args.get("actions_at"):
                argv += ["--actions-at", str(args["actions_at"])[:500]]
        timeout = 900
    try:
        r = _sp.run(argv, capture_output=True, text=True, timeout=timeout,
                    encoding="utf-8", errors="replace", cwd=str(_WRAPPER_TOOLS.parent))
        out = (r.stdout or "").strip()
        data = json.loads(out[out.index("{"):])
    except _sp.TimeoutExpired:
        return {"ok": False, "error": f"{name} timed out after {timeout} s and was stopped"}
    except Exception as e:
        return {"ok": False, "error": f"{name} gave no result: {e}"}
    if isinstance(data, dict) and data.get("ok") and data.get("answer") and name != "build_memory":
        data = {k: data[k] for k in ("ok", "answer", "error", "screenshot", "console", "vision_seconds",
                "model", "mode", "frame_count", "diff_first_last_pct", "clip_gif", "contact_sheet",
                "clip_dir", "capture_seconds", "watch_seconds", "js_exceptions") if k in data}
        data["note"] = "This is what YOUR OWN resident vision tower saw. Judge it against what you meant to build; fix and look/clip again."
    return data if isinstance(data, dict) else {"ok": False, "error": "tool gave no result"}


def _scene_resolve(p):
    """Scene files follow the SAME read rules as the repair tools (his home, Model A's home, Oracle_Core incl. the Three.js kit; memory/keys refused).
    WHY: he can preview anything he could already read, and nothing more."""
    return rt.resolve(str(p or "").strip().strip('"'))


def _aux_mm_resolve(p):
    """Same path rules as the repair tools (memory/models/keys refused), plus aux vision model's own output folder and the owner's Screenshots folder.
    WHY: Model B should be able to show aux vision model a screenshot without being able to read anything the repair rules forbid."""
    s = str(p or "").strip().strip('"')
    try:
        return rt.resolve(s)
    except rt.RepairError:
        extra = [Path(r"C:\Users\<ASUS_USER>\aux_mm_home\out"), Path(r"C:\Users\<ASUS_USER>\OneDrive\Pictures\Screenshots")]
        q = Path(s)
        if q.is_absolute() and "\x00" not in s and not s.startswith("\\\\"):
            q = q.resolve()
            if rt._inside(q, extra) and not rt.DENY_ANY.search(str(q)):
                return q
        raise

try:   # Maintainer 2026-12-11 (the owner <msg-id>): context-window guard. WHY: a long tool run overflowed his window and llama-server answered HTTP 400.
    import ctx_guard as cg
except Exception:   # noqa: BLE001  (a missing file must never stop him from starting)
    cg = None
try:   # Maintainer 2026-12-11 (the owner <msg-id>): EXPERIMENTAL Triple-Loop Thinking Mode, default OFF. WHY guarded: a missing file must
    import triple_loop as tl   # never stop him from starting.
except Exception:   # noqa: BLE001
    tl = None

try:   # Maintainer 2026-12-11 (the owner <msg-id>/<msg-id>): shared tool bug reporter. WHY loaded by absolute path inside try: a missing or broken reporter must NEVER crash a turn.
    import importlib.util as _bsp_ilu
    _bsp = _bsp_ilu.spec_from_file_location("bug_reporter", r"C:\Users\<ASUS_USER>\Hermes_Engine\bug_reports\bug_reporter.py")
    _bug_mod = _bsp_ilu.module_from_spec(_bsp); _bsp.loader.exec_module(_bug_mod)
except Exception:   # noqa: BLE001
    _bug_mod = None

MODEL_A_PORTS = {8091, 8092, 8096, 11435}      # Model A's brain, Model A's web UI, JHS-93's eval, Model A's shim
# Maintainer 2026-12-11 (the owner <msg-id>): raised from 6 to 12 rounds. WHY: a 6-round cap cut Model B off while he was reading several project files
# (rea_ssh_keygen findings/iterations) in one turn. The repeat-failure guard (warns after 2 failures of the same tool/action) and the
# tool-free wrap-up pass still bound runaway loops, so the higher cap cannot spin forever unnoticed.
MAX_STEPS = 24
# Maintainer 2026-12-12 (the owner <msg-id>, BUG-20261212-130448-d0d5): raised from 12 to 24. WHY: a real multi-file investigation (read his own overflow_store.py, then Model A's
# recall functions and harmonic board, then compare) needs more than 12 rounds, and the cap cut him off right before the files that mattered. A higher cap is
# safe now because a STUCK loop no longer burns steps: the same read twice is answered from the turn's read-cache (2nd = note + digest, 3rd = real, 4th = the
# harness ends tool use and he writes up what he has), a tool that fails 6 times ends tool use too, and one tool-free wrap-up call still answers the owner at the cap.
READ_ONLY_TOOLS = ("repair_list_dir", "repair_read_file", "repair_search", "repair_db_schema", "memory_read", "memory_search", "read_skill", "list_skills", "search_files")
DUP_RERUN_AT, DUP_STOP_AT, FAIL_STOP_AT = 3, 4, 6
# Maintainer 2026-12-11 (the owner's S26 screenshots): the old cap returned a canned "(He stopped after too many tool steps...)" and threw all of his work away,
# twice in a row. WHY this wrap-up: when the cap hits he gets ONE tool-free call so he always answers the owner with what he found. The canned text
# is kept ONLY as the last resort if that wrap-up call itself comes back empty.
WRAPUP_PROMPT = ("Tool limit reached for this turn. Do NOT call any more tools. Give the owner a clear, helpful answer right now "
                 "summarizing what you found and what's left to do. If a tool kept failing, say plainly what you could not reach.")
WRAPUP_FALLBACK = "(He stopped after too many tool steps. Ask him to continue.)"
NOTES = HOME / "memory" / "notes.md"


def check_endpoint(url: str) -> int:
    u = urlparse(url)
    if u.hostname not in ("127.0.0.1", "localhost", "::1"):
        raise SystemExit(f"refusing non-local endpoint: {url}")
    port = u.port or 80
    if port in MODEL_A_PORTS:
        raise SystemExit(f"refusing port {port}: it belongs to Model A or another local service")
    return port


TOOLS = [
    {"type": "function", "function": {"name": "memory_search", "description": "Search your Overflow memory (reference notes arcmesh, Lean 4, Omega Compendium, IT playbooks, your own notes).",
        "parameters": {"type": "object", "properties": {"query": {"type": "string"}, "tag": {"type": "string"}, "k": {"type": "integer"}}, "required": ["query"]}}},
    {"type": "function", "function": {"name": "memory_read", "description": "Read one engram in full by id.",
        "parameters": {"type": "object", "properties": {"engram_id": {"type": "string"}}, "required": ["engram_id"]}}},
    # Maintainer 2026-12-12 (the owner <msg-id>): clear card. WHY: Model B called memory_write with {} three times and read the old "text is empty" error as the tool
    # "coming back empty", so a goodnight note was lost. The argument name and an example now ride in the card itself.
    {"type": "function", "function": {"name": "memory_write", "description": "Save a note to your own long-term Overflow memory (kept forever, tagged 'own'). "
        "Put the WHOLE note in the 'text' argument, e.g. {\"text\": \"the owner said goodnight on 2026-12-12; done.\"}. Optional 'title'. "
        "It answers with saved=true and the new engram_id, or saved=false and the reason.",
        "parameters": {"type": "object", "properties": {"text": {"type": "string", "description": "The full note to save, in your own words (max 20,000 chars). Required."},
                                                        "title": {"type": "string", "description": "Optional short title; defaults to the note's first line."}},
                       "required": ["text"]}}},
    {"type": "function", "function": {"name": "memory_amend", "description": "Append a correction to an engram (original stays).",
        "parameters": {"type": "object", "properties": {"engram_id": {"type": "string"}, "content": {"type": "string"}, "reason": {"type": "string"}}, "required": ["engram_id", "content"]}}},
    {"type": "function", "function": {"name": "propose_fix",
        "description": "Test and submit a gated self-improvement proposal for any allowlisted file inside your own home (e.g. 'agent.py', 'overflow_store.py', 'ctx_guard.py'). Runs self_improve_sandbox.py Gates 1-4 in STRICT DRY-RUN mode (sandbox copy + AST check + before/after test suite). Live files are NEVER touched; passing proposals are queued in dream_proposals/ for the owner/Ops promotion.",
        "parameters": {"type": "object", "properties": {
            "target_file": {"type": "string", "description": "Relative path inside your home, e.g. 'agent.py' or 'overflow_store.py'."},
            "edits": {"type": "array", "items": {"type": "object", "properties": {"old": {"type": "string"}, "new": {"type": "string"}}, "required": ["old", "new"]}, "description": "List of {old, new} exact search-and-replace edits."},
            "title": {"type": "string", "description": "Short summary of the fix."},
            "rationale": {"type": "string", "description": "Why this fix is needed and what it proves."}},
            "required": ["target_file", "edits"]}}},
    {"type": "function", "function": {"name": "set_my_name", "description": "Choose your name. Only after the owner says yes in this live chat.",
        "parameters": {"type": "object", "properties": {"name": {"type": "string"}, "why": {"type": "string"}}, "required": ["name"]}}},
]

OVERFLOW_TOOLS = {"memory_search", "memory_read", "memory_write", "memory_amend"}
# Isolated Build IDE Worker tools (work in BOTH General and Build modes, keeping main chat unbloated)
try:
    import shell_tool as _sht
except Exception:   # noqa: BLE001
    _sht = None

BUILD_IDE_SPECS = [
    {"type": "function", "function": {"name": "build_worker",
        "description": "Delegate heavy code reading, debugging, multi-file inspection, or sandboxed fixes to your isolated Build IDE worker. Keeps bulky code dumps and reasoning tokens OUT of your main chat with the owner and updates projects/<slug>/ (build_memory.md, findings.json, failed_ideas.json, iterations/). Returns a crisp executive brief.",
        "parameters": {"type": "object", "properties": {
            "project": {"type": "string", "description": "Short project slug (e.g. 'overflow_audit' or 'model_b_ide_smoke'). Required."},
            "task": {"type": "string", "description": "Clear engineering task for the isolated IDE worker. Required."},
            "max_steps": {"type": "integer", "description": "Optional step cap (default 15, max 20)."}},
            "required": ["project", "task"]}}},
    {"type": "function", "function": {"name": "build_status",
        "description": "List your Build IDE projects or inspect one project's saved build_memory.md, findings.json, and failed_ideas.json.",
        "parameters": {"type": "object", "properties": {
            "project": {"type": "string", "description": "Optional project slug to inspect."}}}}},
    {"type": "function", "function": {"name": "code_map",
        "description": "Query your local AST codebase map (zero VRAM) to jump straight to exact files and line numbers by symbol name or file outline.",
        "parameters": {"type": "object", "properties": {
            "query": {"type": "string", "description": "Symbol or keyword to locate."},
            "file": {"type": "string", "description": "Optional file path for full symbol outline."},
            "refresh": {"type": "boolean", "description": "Force rebuild map."}}}}},
    *([_sht.TOOL_SPEC] if _sht is not None else []),
]

# Build Mode tools. WHY: in build mode his general memory (notes + Overflow) is partitioned OUT, so he gets tools that
# write ONLY to projects/<slug>/ instead.
BUILD_TOOLS = [
    {"type": "function", "function": {"name": "build_memory_save", "description": "Save a note to THIS project's Build Mode memory (projects/<slug>/build_memory.md). Include the WHY.",
        "parameters": {"type": "object", "properties": {"text": {"type": "string"}, "section": {"type": "string"}, "hypothesis": {"type": "string"}}, "required": ["text"]}}},
    {"type": "function", "function": {"name": "build_finding", "description": "Record one structured finding for THIS project (findings.json).",
        "parameters": {"type": "object", "properties": {"title": {"type": "string"}, "detail": {"type": "string"}, "evidence": {"type": "string"}, "confidence": {"type": "string"}}, "required": ["title", "detail"]}}},
    {"type": "function", "function": {"name": "build_plan_save", "description": "Save the WHOLE current plan checklist to THIS project's CURRENT_PLAN.md (numbered steps, sub-steps like 1.1, '- [ ]' todo / '- [x]' done). Write it first; re-save after each verified sub-step. Old plan is backed up.",
        "parameters": {"type": "object", "properties": {"plan": {"type": "string"}}, "required": ["plan"]}}},
]


# ---- Lazy tool loading (Maintainer 2026-12-11, the owner's spec <msg-id>) --------------------------------------------------------------------------
# WHY: every model call used to carry the FULL JSON schema of all ~15 tools (~6,000 chars) whether he needed them or not. Now each tool
# rides as a tiny name-only STUB, plus ONE real meta-tool, load_tools, whose description is the compact group menu; load_tools returns
# the full schemas for only the group(s) he asks for.
# WHY stubs instead of dropping tools: llama-server grammar-constrains tool-call names to the list it is given, so a tool missing from
# the list could not be called directly at all. A stub (parameters = any object) keeps EVERY direct call legal while costing ~70 chars.
# WHY the list never changes mid-turn: a changed tool block changes the prompt prefix and throws away llama-server's prompt cache.
# WHY mode-gated: General/Build gating is exactly the old active_tools(): memory/name/repair/drive are General-only, build_* are
# Build-only, web + aux_mm ride in both. Rollback: "lazy_tools": false in config.json brings back the old full list.
GENERAL_ONLY_GROUPS = ("memory", "self", "repair", "drive")
BUILD_ONLY_GROUPS = ("build",)
LAZY_ALIASES = {"mem": "memory", "memories": "memory", "overflow": "memory", "name": "self", "identity": "self", "fix": "repair",
                "repairs": "repair", "model_a": "repair", "gdrive": "drive", "google": "drive", "search": "web", "internet": "web",
                "eyes": "aux_mm", "vision": "aux_mm", "video": "aux_mm", "clip": "aux_mm", "buildmemory": "aux_mm", "ears": "aux_mm", "audio": "aux_mm", "see": "aux_mm", "sandbox": "build", "project": "build",
                "plan": "build", "board": "collab", "statusboard": "collab", "wall": "collab", "post": "collab", "posts": "collab", "comment": "collab", "comments": "collab",
                "private_model": "collab", "developer": "collab", "gemini": "collab", "muse": "collab", "meta": "collab", "metaai": "collab", "sibling": "collab", "neo_agent": "collab", "agent": "collab", "websibling": "collab", "websiblings": "collab", "web_sibling": "collab", "siblings": "collab", "edge": "collab",
                "skill": "skills", "saveskill": "skills", "lessons": "skills", "playbook": "skills", "playbooks": "skills", "learn": "skills", "recipes": "skills",
                "ide": "ide", "mcp_build": "ide", "build_worker": "ide", "worker": "ide"}
LOAD_TOOLS_PARAMS = {"type": "object", "properties": {"group": {"type": "string"}, "groups": {"type": "array", "items": {"type": "string"}}}}
LOAD_RESULT_BUDGET = 5200   # tool results are cut at 6000 chars; a cut schema is worse than a compact one


def lazy_groups(mode: str) -> dict:
    """group -> [full OpenAI tool specs] for ONE mode (same gating as the pre-lazy active_tools())."""
    g = {}
    if mode == "build":
        g["build"] = list(BUILD_TOOLS) + [t for t in TOOLS if t["function"]["name"] == "propose_fix"]
    else:
        g["memory"] = [t for t in TOOLS if t["function"]["name"] in OVERFLOW_TOOLS]
        g["self"] = [t for t in TOOLS if t["function"]["name"] not in OVERFLOW_TOOLS]
        g["repair"] = [t for t in rt.TOOL_SPECS if t["function"]["name"] != "drive"]
        g["drive"] = [t for t in rt.TOOL_SPECS if t["function"]["name"] == "drive"]
    g["web"] = list(wt.TOOL_SPECS)
    g["aux_mm"] = list(EYE_SPECS) + list(AUX_MM_SPECS) + list(SP_SPECS) + list(GK_SPECS) + list(WW_SPECS)   # + own resident eyes/build_memory (Developer 2026-12-14)   # + preview_web_scene (2026-12-12): his eyes on his own 3D scenes, both modes
    g["collab"] = list(FB_SPECS) + list(WSB_SPECS) + list(SIB_SPECS) + list(AST_SPECS)   # + ask_web_sibling (2026-12-12); Status Board (2026-12-12): rides in both modes like web + aux_mm; one tiny stub when lazy
    g["skills"] = list(SK_SPECS)   # Skills Toolkit (2026-12-12, the owner <msg-id>): list_skills / read_skill / save_skill, both modes; full cards only via load_tools
    g["ide"] = list(BUILD_IDE_SPECS) + list(WC_SPECS) + list(SURGICAL_SPECS)   # Isolated Build IDE worker (both modes, zero main-chat bloat)
    return {k: v for k, v in g.items() if v}


def _tname(spec) -> str:
    return spec["function"]["name"]


def _sig(spec) -> str:
    req = ((spec["function"].get("parameters") or {}).get("required")) or []
    return _tname(spec) + ("(" + ",".join(req) + ")" if req else "")


def lazy_menu(mode: str) -> str:
    groups = lazy_groups(mode)
    off = BUILD_ONLY_GROUPS if mode != "build" else GENERAL_ONLY_GROUPS
    return ("Loads the FULL schemas (arguments, rules) for one or more tool groups. EVERY tool below already works if you know its "
            "arguments; load a group when you need its exact card. Groups (" + mode + " mode):\n"
            + "\n".join(f"{g}: " + ", ".join(_sig(t) for t in ts) for g, ts in groups.items())
            + "\nNot available in " + mode + " mode: " + ", ".join(off) + '. Use {"group": "aux_mm"}, {"groups": ["web", "drive"]} or {"group": "all"}.')


def _stub_params(spec) -> dict:
    """Maintainer 2026-12-12 (the owner <msg-id>): a stub now names its REQUIRED arguments (type only, no prose) and still accepts any extra ones.
    WHY: a bare {"type": "object"} stub told the model the tool takes NO arguments, so Model B called memory_write with {} three times in a row
    (even right after load_tools) and lost the owner's goodnight note. Listing the required keys makes llama-server's grammar insist on them, so an
    empty call cannot happen; additionalProperties keeps every optional argument legal. Costs ~100 chars per tool, cached with the prompt."""
    p = spec["function"].get("parameters") or {}
    props, req = p.get("properties") or {}, [r for r in (p.get("required") or []) if isinstance(r, str)]
    out = {"type": "object"}
    if req:
        out["properties"] = {k: {"type": (props.get(k) or {}).get("type", "string")} for k in req}
        out["required"] = req
    out["additionalProperties"] = True
    return out


def lazy_tool_list(mode: str) -> list:
    stubs = [{"type": "function", "function": {"name": _tname(t), "description": f"[{g}]",
                                               "parameters": _stub_params(t)}}
             for g, ts in lazy_groups(mode).items() for t in ts]
    return [{"type": "function", "function": {"name": "load_tools", "description": lazy_menu(mode), "parameters": LOAD_TOOLS_PARAMS}}] + stubs


def _lazy_resolve(raw, mode: str):
    """-> (groups for this mode, gated [(group, reason)], unknown). Accepts str / list / "all" / "web, aux_mm" / a tool name. Never raises."""
    here, other = lazy_groups(mode), lazy_groups("general" if mode == "build" else "build")
    by_tool = {_tname(t): g for g, ts in {**other, **here}.items() for t in ts}
    items = list(raw) if isinstance(raw, (list, tuple)) else [raw]
    got, gated, unknown = [], [], []
    for it in items[:20]:
        if not isinstance(it, (str, int, float)) or isinstance(it, bool):
            if it is not None:
                unknown.append(type(it).__name__)
            continue
        for p in [x.strip("[]{}()\"'.:;") for x in re.split(r"[,\s|/+&]+", str(it).strip().lower()[:60]) if x]:
            if not p or p in ("and", "group", "groups", "tools", "the"):
                continue
            if p in ("all", "*", "everything", "every"):
                return list(here), gated, unknown
            g = p if (p in here or p in other) else (LAZY_ALIASES.get(p) or by_tool.get(p))
            if g in here:
                if g not in got:
                    got.append(g)
            elif g in other:
                why = ("build tools only work in Build Mode" if g in BUILD_ONLY_GROUPS else
                       "that group works in General Mode only (Build Mode keeps your head on one project); ask the owner to switch to General")
                if (g, why) not in gated:
                    gated.append((g, why))
            else:
                unknown.append(p[:40])
    return got, gated, unknown


def _fh_on() -> bool:
    """Freehand slim mode is ON only in General mode. Fail-safe False."""
    try:
        return fh is not None and fh.enabled() and mp.get_mode()["mode"] != "build"
    except Exception:   # noqa: BLE001
        return False


class Harness:
    def __init__(self, interactive=True, ask=input):
        self.cfg = load_config()
        self.port = check_endpoint(self.cfg["endpoint"])
        self.ov = Overflow(None if os.environ.get("ABLIT_OVERFLOW_DB") else HOME / self.cfg.get("overflow_db", "overflow/overflow.db"))
        self.interactive, self.ask = interactive, ask
        self.reset_guard()

    # ---- Maintainer 2026-12-11: repeat-failure guard + tool-free wrap-up (see WRAPUP_PROMPT above)
    def reset_guard(self):
        """WHY per turn: a failure count must not leak from one of the owner's messages into the next."""
        self._fail_n, self._fail_exact = {}, set()
        self._loaded_groups = set()   # lazy tools: groups whose full schemas he already pulled this turn (next turn starts lean)
        self._search_hits, self._redirected, self._seen_hitsets = {}, set(), {}   # Maintainer 2026-12-12: search-then-read memory (see _redirect_after_search). WHY per turn: files change between turns.
        self._read_cache, self._call_i, self._loop_break = {}, 0, False   # Maintainer 2026-12-12: per-turn read cache + loop breaker (see run_tool). WHY per turn: a file changes between turns.
        try:   # Maintainer 2026-12-11 (the owner <msg-id>/<msg-id>): per-turn bug tracker. WHY reset here: reset_guard runs at the start of EVERY turn (CLI and the Web UI bridge), so nothing leaks between turns.
            self._tb = _bug_mod.TurnBugs("model_b") if _bug_mod else None
        except Exception:   # noqa: BLE001
            self._tb = None

    def guard_result(self, name, args, res):
        """If the same tool+action has failed twice this turn (or the exact same call already failed), put a loud note FIRST in the result
        (first, because tool output is clipped at 6000 chars) telling him to stop repeating it. WHY: he retried a failing drive call ~10 times."""
        if not isinstance(res, dict) or res.get("ok"):
            return res
        try:
            act = str(args.get("action", "")).strip().lower() if isinstance(args, dict) else ""
            exact = str(name) + "|" + json.dumps(args, sort_keys=True, default=str)[:300]
        except (TypeError, ValueError):
            act, exact = "", str(name)
        key = (str(name), act)
        self._fail_n[key] = self._fail_n.get(key, 0) + 1
        n, repeat = self._fail_n[key], exact in self._fail_exact
        self._fail_exact.add(exact)
        if n >= 2 or repeat:
            label = str(name) + (" action=" + act if act else "")
            note = (f"HARNESS NOTE: {label} has now failed {n} times this turn" + (" and this exact call already failed once" if repeat else "") +
                    ". Do NOT repeat that failing call. Try a different approach (a different path, file or tool) or answer the owner now with what you already have, "
                    "and say plainly what you could not reach.")
            res = {"ok": False, "harness_note": note, **{k: v for k, v in res.items() if k != "ok"}}
        return res

    def wrapup_chat(self, messages):
        msgs = list(messages)
        if cg is not None:
            try:
                n_ctx, reply = self._limits() if hasattr(self, "_limits") else cg.limits(self.cfg, self.cfg.get("endpoint"))
                msgs = cg.fit(msgs, [], n_ctx, min(reply, 3072))[0]
            except Exception:   # noqa: BLE001  (fitting must never block the answer)
                pass
        return self.plain_chat(msgs, 3072)

    def wrapup(self, msgs) -> str:
        """ONE tool-free call asking him to answer the owner from what he already found. Returns WRAPUP_FALLBACK only if that also comes back empty."""
        try:
            txt = self.wrapup_chat(list(msgs) + [{"role": "user", "content": WRAPUP_PROMPT}])
        except Exception:   # noqa: BLE001
            txt = ""
        txt = _strip_think_keep_fences(txt or "")
        txt = re.sub(r"(?s)<tool_call>.*?(</tool_call>|$)", "", txt).strip()
        return txt or WRAPUP_FALLBACK

    # ---- prompt
    def system_prompt(self) -> str:
        if _fh_on():
            return fh.slim_prompt()   # Freehand slim prompt
        nm = get_name()
        pm = mp.get_active_prompt_memory(nm["name"])
        if pm["mode"] == "build":          # tiny anchor + ONLY this project's memory; notes.md/Overflow stay out
            return (
                pm["block"]
                + "\n\nFULL ASUS ACCESS (run_shell): full PowerShell access on the ASUS is available to inspect processes, run scripts, and verify work; run commands directly instead of asking the user to run them."
                + "\nHARD NO: Permanent deletes (rm/del/Remove-Item), killing Windows or model services, git push, or touching other agents' vaults or .bak_* backups."
                + "\nResident vision: see_image / see_video (load_tools group vision) - review a build, check it, fix it. build_memory: header first, query before rebuilding, record after."
            )
        notes = NOTES.read_text(encoding="utf-8") if NOTES.exists() else ""
        # memory/pinned_pointers.md rides in full right before notes.md so its pointers survive any future trim of notes.md.
        try:
            pinned = (HOME / "memory" / "pinned_pointers.md").read_text(encoding="utf-8", errors="ignore").strip()[:2600]
        except OSError:
            pinned = ""
        return (f"You are a local tool-using AI agent. Working folder: {HOME}.\n"
                "Long-term memory is Overflow: use memory_search before answering about stored notes, reference documents, Lean 4, or the local machines. "
                "Different reference sources are separate perspectives; never let one silence another.\n"
                "Cross-repair: the other model-serving agent's code, notes and Web UI can be read and, with the owner's approval, edited with the repair_* tools "
                "(a .bak_model_b_ backup is made first). Before any repair, read CROSS_REPAIR_GUIDE.md in the working folder.\n"
                "FULL ASUS ACCESS (run_shell): full PowerShell access on the ASUS is available to inspect processes, run scripts, and verify work; run commands directly instead of asking the user to run them.\n"
                "HARD NO: Permanent deletes (rm/del/Remove-Item), killing Windows or model services, git push, or touching other agents' vaults or .bak_* backups.\n"
                "Resident vision: see_image / see_video run through the abliterated backbone projector (load_tools group vision) - prefer them over the auxiliary vision model's descriptions (lossy). build_memory is the shared domain build-knowledge MCP: header first, query before rebuilding, record after. "
                "An auxiliary small CPU-only multimodal model is available through ask_aux_mm: it can look at an image/screenshot (path=png/jpg) or listen to an audio clip (path=wav/mp3) "
                "and answer a question in seconds; with no path (or mode=chat) it answers in plain text. Use it to check a page that was just built; it can misread tiny text, so read the page code for exact words.\n\n"
                + (("=== PINNED POINTERS (memory/pinned_pointers.md) ===\n" + pinned + "\n\n") if pinned else "")
                + "=== ALWAYS-LOADED NOTES (memory/notes.md) ===\n" + notes)

    def active_tools(self) -> list:
        if _fh_on():   # Maintainer 2026-12-17 (JHS-257): Freehand slim tool set
            see = next((t for t in EYE_SPECS if t["function"]["name"] == "see_image"), None)
            mem = [t for t in TOOLS if t["function"]["name"] in ("memory_search", "memory_write")]
            return fh.slim_tools(see, mem)
        # Lazy tool loading (Maintainer 2026-12-11): stubs + load_tools, gated by mode (see lazy_tool_list). getattr: tests call this with a bare self.
        if (getattr(self, "cfg", None) or {}).get("lazy_tools", True):
            return lazy_tool_list(mp.get_mode()["mode"])
        # WHY repair tools are General-only: Build Mode keeps his head on ONE project; repairs are a General-mode job.
        # WHY web tools ride in BOTH modes: looking things up is read-only and a build often needs current docs.
        return (BUILD_TOOLS if mp.get_mode()["mode"] == "build" else TOOLS + rt.TOOL_SPECS) + wt.TOOL_SPECS + EYE_SPECS + DESKTOP_SPECS + AUX_MM_SPECS + SP_SPECS + GK_SPECS + WW_SPECS + WC_SPECS + FB_SPECS + WSB_SPECS + SIB_SPECS + AST_SPECS + SK_SPECS + BUILD_IDE_SPECS

    def load_tools(self, args: dict, mode: str) -> dict:
        """Full schemas for ONLY the requested group(s), mode-gated. Repeats this turn are cheap (signatures only). Never blocks a direct call."""
        groups = lazy_groups(mode)
        valid = {g: [_tname(t) for t in ts] for g, ts in groups.items()}
        req = []
        for k in ("group", "groups"):
            v = args.get(k)
            if v is not None:
                req.extend(list(v) if isinstance(v, (list, tuple)) else [v])
        if not any(isinstance(x, (str, int, float)) and not isinstance(x, bool) and str(x).strip() for x in req):
            return {"ok": False, "error": 'say which group: {"group": "aux_mm"}, {"groups": ["web", "drive"]} or {"group": "all"}', "valid_groups": valid}
        got, gated, unknown = _lazy_resolve(req, mode)
        if not got:
            out = {"ok": False, "error": "no loadable group in " + json.dumps(req, default=str)[:120], "mode": mode, "valid_groups": valid}
            if gated:
                out["gated"] = {g: why for g, why in gated}
            return out
        loaded = self._loaded_groups if isinstance(getattr(self, "_loaded_groups", None), set) else set()
        fresh, again = [g for g in got if g not in loaded], [g for g in got if g in loaded]
        cards = {g: [t["function"] for t in groups[g]] for g in fresh}
        compact = len(json.dumps(cards, ensure_ascii=False)) > LOAD_RESULT_BUDGET
        if compact:   # WHY: "all" can pass the 6000-char cut; keep every name, required key and arg type, drop long prose
            cards = {g: [{"name": f["name"], "description": str(f.get("description", ""))[:130],   # Maintainer 2026-12-12: 160 -> 130 so the new repair_db_schema card still fits the 6000-char tool cut for group "all"
                          "required": (f.get("parameters") or {}).get("required", []),
                          "args": {p: (d or {}).get("type", "any") for p, d in ((f.get("parameters") or {}).get("properties") or {}).items()}}
                         for f in fs] for g, fs in cards.items()}
        res = {"ok": True, "mode": mode, "loaded": fresh, "schemas": cards}
        if compact:
            res["note"] = "Many groups at once, so descriptions are shortened. Load ONE group for its full card."
        if again:   # WHY signatures: the full card is already above in this turn (unless the context guard trimmed it - then load again next turn)
            res["already_loaded"] = {g: [_sig(t) for t in groups[g]] for g in again}
        if gated:
            res["gated"] = {g: why for g, why in gated}
        if unknown:
            res["unknown"], res["valid_groups"] = unknown[:10], list(valid)
        self._loaded_groups = loaded | set(fresh)
        res["next"] = "Now call the tool you need with these exact argument names."
        return res

    def recall(self, text: str) -> str:
        if _fh_on():
            return ""
        if mp.get_mode()["mode"] == "build":   # Overflow is partitioned out in build mode
            return ""
        try:
            hits = self.ov.search(text, k=3)
        except Exception:
            return ""
        if not hits:
            return ""
        return "[OVERFLOW RECALL]\n" + "\n".join(f"- ({h['id']}) {h['title']}: {h['snip']}"[:420] for h in hits)

    # ---- tools
    MEMORY_TEXT_ALIASES = ("note", "content", "memory", "message", "value", "body", "summary", "entry")

    def _memory_write(self, args: dict) -> dict:
        """Maintainer 2026-12-12 (the owner <msg-id>). WHY: Model B sent memory_write {} three times; the old reply "text is empty" read to him like the TOOL came
        back empty, so he gave up and told the owner the note was lost. Now: (1) a note sent under a near-miss key (note/content/...) is still saved,
        (2) a call with no note gets a loud, plain NOTHING-SAVED error with the exact argument name and an example, (3) a save always answers with
        saved=true, the engram id, the title and a one-line confirmation he can repeat to the owner."""
        txt, used = args.get("text"), "text"
        if not (isinstance(txt, str) and txt.strip()):
            for k in self.MEMORY_TEXT_ALIASES:
                v = args.get(k)
                if isinstance(v, str) and v.strip():
                    txt, used = v, k
                    break
        if not (isinstance(txt, str) and txt.strip()):
            got = ", ".join(sorted(str(k)[:30] for k in args)[:8]) or "no arguments at all"
            return {"ok": False, "saved": False,
                    "error": "NOTHING WAS SAVED: memory_write needs the note itself in a 'text' argument (it got " + got + "). "
                             "Call it again like this: {\"text\": \"<the whole note, in your own words>\"}.",
                    "example": {"text": "the owner said goodnight on 2026-12-12 - done."}}
        title = args.get("title") if isinstance(args.get("title"), str) and args.get("title").strip() else None
        r = self.ov.write(txt, title=title)
        out = {"ok": True, "saved": True, **r, "chars": len(txt),
               "confirmation": "Saved to your Overflow memory as engram " + str(r.get("engram_id")) + ": \"" + str(r.get("title", ""))[:80] +
                               "\". Find it again with memory_search."}
        if used != "text":
            out["note"] = "Saved from the '" + used + "' argument; next time put the note in 'text'."
        return out

    def loop_broken(self) -> bool:
        """True when this turn is stuck: the same read asked 4 times, or any one tool failed 6 times. The turn loops then stop calling tools and make the tool-free wrap-up call."""
        try:
            return bool(getattr(self, "_loop_break", False)) or any(v >= FAIL_STOP_AT for v in (getattr(self, "_fail_n", None) or {}).values())
        except Exception:   # noqa: BLE001
            return False

    def _dup_digest(self, name, res):
        try:
            raw = json.dumps(res, ensure_ascii=False)[:6000]
            dg = cg.digest_tool_result(raw, name, limit=900, with_note=False) if cg is not None else None
            return json.loads(dg) if dg else {"summary": raw[:500]}
        except Exception:   # noqa: BLE001
            return {"summary": "(no digest available)"}

    def _fh_run_tool_orig(self, name: str, args: dict) -> dict:
        """Maintainer 2026-12-12 (the owner <msg-id>, BUG-20261212-130448-d0d5): READ-CACHE for read-only tools, per turn. WHY: he read overflow_store.py 5 times in one turn
        (the guard had shortened his older read and a long result had been clipped without a word), burning 5 of his 12 steps. Now: the 1st call runs; the 2nd
        identical call is NOT run - he gets a short note plus a structured digest of what he already has; the 3rd runs for real (maybe the old result was shortened and he
        truly needs it); the 4th ends tool use for the turn (loop_broken). Any tool that is not a pure read clears the cache, so a re-read after an edit is always real.
        Cached/refused repeats never reach the bug tracker; real runs still do."""
        cache = self.__dict__.setdefault("_read_cache", {})
        self._call_i = getattr(self, "_call_i", 0) + 1
        key = None
        try:
            if name in READ_ONLY_TOOLS and isinstance(args, dict):
                key = (name, json.dumps(args, sort_keys=True, default=str)[:600])
            elif name != "load_tools":
                cache.clear()
        except (TypeError, ValueError):
            key = None
        if name == "repair_read_file" and isinstance(args, dict):
            red = self._redirect_after_search(args)
            if red is not None:
                return red
        ent = cache.get(key) if key else None
        if ent and ent.get("next") and name == "repair_read_file":
            # Maintainer 2026-12-12 (live test, red-team pass 2): he re-sent the SAME default read 4 times because the first chunk ended mid-file and he never paged. Repeating a read
            # of a file that CONTINUES is a request for more, so serve the next chunk (clearly labelled) instead of a refusal. WHY: a refusal taught him nothing and ended his turn.
            a2 = dict(ent["args"]); a2["start_line"] = ent["next"]
            res2 = self._run_tool_core(name, a2)
            if isinstance(res2, dict) and res2.get("ok"):
                ent["next"] = res2.get("next_start_line") if res2.get("more") else None
                return {"harness_note": f"You sent the same read again, but this file CONTINUES, so here is the NEXT chunk (lines {res2.get('from')}-{res2.get('to')} of {res2.get('total_lines')}), not a repeat. "
                        + ("Keep going with continue_with." if res2.get("more") else "That was the end of the file."), **res2}
            ent["next"] = None
        if ent:
            ent["n"] += 1
            if ent["n"] >= DUP_STOP_AT:
                self._loop_break = True
                return {"ok": True, "duplicate_read": True, "harness_note": f"STOP: you have now asked for this exact {name} {ent['n']} times this turn and it has not changed. The harness is ending tool use for this turn: "
                        "answer the owner now from what you already have, and say plainly what you still could not see.", "earlier_result_digest": ent["digest"]}
            if ent["n"] < DUP_RERUN_AT:
                return {"ok": True, "duplicate_read": True, "earlier_call": ent["call"],
                        "harness_note": f"You already ran this exact {name} call earlier this turn (call #{ent['call']}). NOT running it again. Its result is above in this conversation "
                        "(older results are shortened to the digest below). Ask for a DIFFERENT start_line/line_count, search for the one symbol you need (repair_search), or answer the owner with what you have.",
                        "earlier_result_digest": ent["digest"]}
        res = self._run_tool_core(name, args)
        if name == "repair_search" and isinstance(res, dict) and res.get("ok"):
            res = self._note_search(args, res)
        elif name == "repair_read_file" and isinstance(res, dict) and res.get("ok"):
            self._mark_served(args, res)
        if key and isinstance(res, dict) and res.get("ok"):
            if ent:
                ent["call"] = self._call_i
                res = {"harness_note": f"3rd identical {name} call: re-run for real. One more identical call ends tool use for this turn.", **res}
            else:
                cache[key] = {"n": 1, "call": self._call_i, "digest": self._dup_digest(name, res), "args": dict(args),
                              "next": (res.get("next_start_line") if (name == "repair_read_file" and res.get("more")) else None)}
        return res

    # ---- Maintainer 2026-12-12 (the owner <msg-id>): search-then-read. Live runs 4-5: he found recall_block/recall_research_agent with repair_search (line numbers!) and then paged Model A's
    # 3,838-line agent.py from line 1, spending 8+ of his 24 steps and never reaching them. The search result now carries jump_to hints; here the HARNESS also
    # (1) remembers every hit of this turn, (2) serves a read from the first unread hit when he asks for the top of a file he just searched (labelled; asking
    # the identical thing again gives him exactly what he asked), (3) answers a re-search that finds the same hits with a short pointer instead of a long repeat.
    @staticmethod
    def _pkey(path):
        try:
            p = Path(str(path or "").strip().strip('"'))
            if not p.is_absolute():
                p = rt.MODEL_B_HOME / p
            return os.path.normcase(str(p))
        except Exception:   # noqa: BLE001
            return ""

    def _note_search(self, args, res):
        try:
            hits = [h for h in (res.get("hits") or []) if isinstance(h, str)]
            parsed = []
            for h in hits:
                m = re.match(r"^(.+?):(\d+): ", h)
                if m:
                    parsed.append((self._pkey(m.group(1)), int(m.group(2))))
            sig = frozenset(hits)
            prev = self._seen_hitsets.get(sig) if sig else None
            if sig and prev is None:
                self._seen_hitsets[sig] = str(args.get("query"))
            for pk, ln in parsed:
                self._search_hits.setdefault(pk, {}).setdefault(ln, False)
            if prev is not None and prev != str(args.get("query")):
                first = parsed[0][1] if parsed else None
                return {"ok": True, "duplicate_search": True,
                        "harness_note": f"This search found the SAME places as your earlier search for {prev!r}, so no new information. Do not search again: read the code with repair_read_file from "
                                        f"the jump_to line (first hit is line {first}), or answer the owner with what you have.",
                        "hits": hits[:6], "jump_to": res.get("jump_to")}
        except Exception:   # noqa: BLE001
            pass
        return res

    def _mark_served(self, args, res):
        try:
            lines = self._search_hits.get(self._pkey(args.get("path") or res.get("path")))
            lo, hi = int(res.get("from") or 0), int(res.get("to") or 0)
            for l in list((lines or {}).keys()):
                if lo <= l <= hi:
                    lines[l] = True
        except Exception:   # noqa: BLE001
            pass

    def _redirect_after_search(self, args):
        try:
            lines = self._search_hits.get(self._pkey(args.get("path")))
            if not lines:
                return None
            start = max(1, int(args.get("start_line") or 1))
            pk = self._pkey(args.get("path"))
            if (pk, start) in self._redirected:
                return None          # he asked for the same thing a second time: give him exactly that
            todo = sorted(l for l, served in lines.items() if not served and l - start > 250)
            if not todo:
                return None
            h = todo[0]
            a2 = {"path": args.get("path"), "start_line": max(1, h - 1)}
            if args.get("line_count"):
                a2["line_count"] = args["line_count"]
            res = self._run_tool_core("repair_read_file", a2)
            if not (isinstance(res, dict) and res.get("ok")):
                return None
            self._redirected.add((pk, start))
            self._mark_served(args, res)
            others = sorted(l for l, served in lines.items() if not served)
            note = (f"You asked for line {start}, but you already searched this file and it matched at line {h}, {h - start} lines further down. Paging there would take many steps, so here is the code "
                    f"from that match (lines {res.get('from')}-{res.get('to')}). " + (f"More matches not shown yet: {others[:5]}. " if others else "")
                    + "Want the top anyway? Send the same request again.")
            return {"harness_note": note, **res}
        except Exception:   # noqa: BLE001
            return None

    def run_tool(self, name: str, args: dict) -> dict:
        """Maintainer 2026-12-17 (JHS-257): Freehand mode logs EVERY tool result (including cached/redirected returns) to the working
        history, so history ids line up with the tool messages. OFF -> identical behaviour to before."""
        res = self._fh_run_tool_orig(name, args)
        if _fh_on():
            try:
                hid = fh.record("tool_result", str(name) + " " + json.dumps(args, ensure_ascii=False, default=str)[:400] + chr(10)
                                + json.dumps(res, ensure_ascii=False, default=str)[:6000])
                if isinstance(res, dict) and hid is not None:
                    res = {"history_id": hid, **res}   # FIRST key so it survives the 6000-char clip of tool results   # so he can prune this entry later by id
            except Exception:   # noqa: BLE001
                pass
        return res

    def _run_tool_core(self, name: str, args: dict) -> dict:
        """Maintainer 2026-12-11 (the owner <msg-id>/<msg-id>): every tool call passes through the bug tracker. SILENT by default: only a no-response (None/blank/empty,
        timeout, exception) or the 5th identical call / 5th failure of one tool in a turn logs a bug report. WHY: the owner wants silent failures never hidden or guessed over,
        but no chatter on normal turns. If the reporter is missing/broken this is just the plain tool call."""
        tb = getattr(self, "_tb", None)
        if tb is None or not isinstance(args, dict):   # reporter missing/broken (or bad args): plain call; a None result must still not crash the turn
            res = self._run_tool_inner(name, args)
            return res if isinstance(res, dict) else {"ok": False, "error": "tool gave no result"}
        try:
            res = self._run_tool_inner(name, args)
            exc = None
        except Exception as e:   # noqa: BLE001  (an unhandled tool exception used to crash the whole turn)
            res, exc = None, e
        return tb.observe(name, args, res, exc)

    def _tb_offer(self, text):
        """Append the one-line 'want me to go check it out?' offer ONLY if this turn logged a bug and the reply does not already ask it."""
        try:
            tb = getattr(self, "_tb", None)
            return tb.offer(text) if tb is not None and tb.bugs else text
        except Exception:   # noqa: BLE001
            return text

    def __init_subclass__(cls, **kw):
        """WHY: the Web UI bridge (model_b_bridge.Bridge) has its own run_turn loop that returns (answer, steps). Wrapping it here adds the offer
        without editing the bridge file. Fail-safe: any problem leaves the reply untouched."""
        super().__init_subclass__(**kw)
        rt_ = cls.__dict__.get("run_turn")
        if callable(rt_) and not getattr(rt_, "_bug_wrapped", False):
            import functools
            @functools.wraps(rt_)
            def run_turn(self, *a, **k):
                r = rt_(self, *a, **k)
                try:
                    if isinstance(r, tuple) and r and isinstance(r[0], str):
                        return (self._tb_offer(r[0]),) + tuple(r[1:])
                except Exception:   # noqa: BLE001
                    pass
                return r
            run_turn._bug_wrapped = True
            cls.run_turn = run_turn
        ch_ = cls.__dict__.get("chat")
        if callable(ch_) and not getattr(ch_, "_fh_wrapped", False):
            import functools as _ft2
            @_ft2.wraps(ch_)
            def chat(self, messages, *a, **k):
                if _fh_on():
                    try:
                        fh.apply_to_messages(messages, {})
                    except Exception:   # noqa: BLE001
                        pass
                return ch_(self, messages, *a, **k)
            chat._fh_wrapped = True
            cls.chat = chat
        rt2_ = cls.__dict__.get("run_turn")
        if callable(rt2_) and not getattr(rt2_, "_fh_wrapped", False):
            import functools as _ft3
            @_ft3.wraps(rt2_)
            def run_turn_fh(self, *a, **k):
                if _fh_on():
                    try:
                        fh.start_session(a[0] if a else k.get("user_text", ""), a[1] if len(a) > 1 else k.get("history"))
                    except Exception:   # noqa: BLE001
                        pass
                return rt2_(self, *a, **k)
            run_turn_fh._fh_wrapped = True
            cls.run_turn = run_turn_fh

    def _run_tool_inner(self, name: str, args: dict) -> dict:
        try:
            if not isinstance(args, dict):
                return {"ok": False, "error": "arguments must be an object"}
            build = mp.get_mode()["mode"] == "build"
            if name == "load_tools":   # lazy tool loading: full schemas for the asked-for group(s) only
                return self.load_tools(args, "build" if build else "general")
            if build and name in OVERFLOW_TOOLS:
                return {"ok": False, "error": "general memory is partitioned out in Build Mode; use build_memory_save / build_finding, or ask the owner to switch to general"}
            if name == "build_plan_save":   # the owner's Plan -> Chunk -> Verify workflow (2026-12-11)
                if not build:
                    return {"ok": False, "error": "build tools only work in Build Mode"}
                return mp.save_plan(str(args.get("plan", "")))
            if name == "build_memory_save" or name == "build_finding":
                if not build:
                    return {"ok": False, "error": "build tools only work in Build Mode"}
                if name == "build_memory_save":
                    return mp.update_build_memory(str(args.get("text", "")), str(args.get("section", "")), hypothesis=args.get("hypothesis"))
                return mp.add_finding(str(args.get("title", "")), str(args.get("detail", "")), str(args.get("evidence", "")), str(args.get("confidence", "medium")))
            if name in EYE_NAMES:
                return _eye_run(name, args)
            if name in AUX_MM_NAMES and ao is not None:   # aux vision model: eyes + ears teammate, both modes (read-only, CPU only, never plays sound)
                return ao.run_tool(name, args, resolve=_aux_mm_resolve, caller="model_b")   # caller="model_b": no path = live chat with aux vision model (Maintainer 2026-12-12)
            if name in AST_NAMES and ast_mod is not None:
                return ast_mod.handle(args, author="model_b")
            if name in FB_NAMES and fb is not None:   # Status Board: author is forced to "model_b" by the tool itself, no delete exists (Maintainer 2026-12-12)
                return fb.run(args, author="model_b", name=name)
            if name in WSB_NAMES and wsb is not None:   # Web siblings: caller is forced to "model_b" here, never taken from his arguments (Maintainer 2026-12-12)
                return wsb.run(args, caller="model_b", name=name)
            if name in SIB_NAMES and wsib is not None:   # his own ask_sibling: caller forced to 'model_b' HERE; sibling_hop (set by model_b_bridge while he ANSWERS a sibling) turns it off = loop guard (Maintainer 2026-12-12)
                return wsib.run(args, caller="model_b", name=name, hop=bool(getattr(self, "sibling_hop", False)))
            if name in SP_NAMES and sp is not None:   # scene preview: read-only, muted, zero internet; shots land in HIS scene_previews folder
                _r = sp.run(name, args, resolve=_scene_resolve, shot_dir=str(HOME / "scene_previews"), caller="model_b")
                if ww is not None:   # Maintainer 2026-12-16 (JHS-209): remembered for the inline screenshot + auto-show
                    try:
                        ww.note_preview(_scene_resolve(args.get("path")), _r)
                    except Exception:   # noqa: BLE001
                        pass
                return _r
            if name in WW_NAMES and ww is not None and sp is not None:
                if name == "show_in_window":
                    return ww.show(args, _scene_resolve, sp)
                return ww.look(args, _scene_resolve, sp, lambda img, q: _eye_run("see_image", {"target": img, "question": q}))
            if name in GK_NAMES and gk is not None:
                return gk.run(name, args, resolve=_scene_resolve)
            if name in WC_NAMES and wc is not None:
                return wc.run(name, args, home=HOME)
            if name in SK_NAMES and sk is not None:   # Skills Toolkit: folder + caller fixed HERE (never from his arguments); result size stays under the 6000-char tool cut
                return sk.run(name, args, skills_dir=str(HOME / "skills"), caller="model_b", max_chars=5000)
            if name in wt.NAMES:
                return wt.run(name, args)
            if name in rt.NAMES:
                if build:
                    return {"ok": False, "error": "repair tools work in General Mode only (Build Mode keeps your head on one project); ask the owner to switch to General"}
                return rt.run(name, args, ask=self.ask if self.interactive else None)
            if name == "memory_search":
                return {"ok": True, "hits": self.ov.search(args.get("query", ""), args.get("k", 5), args.get("tag"))}
            if name == "memory_read":
                d = self.ov.read(args.get("engram_id", "")); d["text"] = d["text"][:10000]; return {"ok": True, **d}
            if name == "memory_write":   # Maintainer 2026-12-12 (the owner <msg-id>): never an ambiguous or empty answer; see _memory_write
                return self._memory_write(args)
            if name == "memory_amend":
                return {"ok": True, **self.ov.amend(args.get("engram_id", ""), args.get("content"), args.get("reason", ""))}
            if name == "propose_fix":
                import sandbox_propose as _sp
                return _sp.run_propose_fix(
                    member="model_b",
                    home=HOME,
                    target_file=args.get("target_file", ""),
                    edits=args.get("edits", []),
                    title=args.get("title", ""),
                    rationale=args.get("rationale", ""),
                )
            if name == "build_worker":
                import model_b_build_ide as _wbi
                return _wbi.run_build_worker(
                    cfg=self.cfg,
                    project=args.get("project", ""),
                    task=args.get("task", ""),
                    max_steps=max(1,min(20,int(args.get("max_steps", 15) or 15))),
                )
            if name == "build_status":
                import model_b_build_ide as _wbi
                return _wbi.build_status(args.get("project"))
            if name in SURGICAL_NAMES:
                if name == "search_files":
                    return _search_files_tool(args)
                if name == "record_lesson":
                    return _record_lesson_tool(args)
                if _evt is None:
                    return {"ok": False, "error": "edit_verify_tools.py not available"}
                try:
                    p = _resolve_surgical_path(args.get("path", ""))
                except ValueError as e:
                    return {"ok": False, "error": str(e)}
                if name == "edit_file":
                    return _evt.edit_file_surgical(p, str(args.get("old_string", "")), str(args.get("new_string", "")))
                if name == "verify_file":
                    return _evt.verify_file(p, browser=bool(args.get("browser", True)))
            if name == "code_map":
                import code_map as _cm
                return _cm.query_code_map(HOME, query=args.get("query", ""), file=args.get("file", ""), refresh=bool(args.get("refresh", False)))
            if name in DESKTOP_NAMES:
                return _desktop_run(name, args)
            if name == "history" and _fh_on():
                return fh.history_tool(args)
            if name == "run_shell":
                import shell_tool as _st
                _to = args.get("timeout_s", 30)
                _note = ""
                if _fh_on():   # model-chosen timeout, bounded 5-300 s
                    _to, _note = fh.clamp_timeout(args.get("timeout_s"))
                    _r = _st.run_shell(args.get("command", ""), cwd=args.get("cwd"), timeout_s=_to,
                                       full_access=bool(self.cfg.get("asus_full_access", True)), max_timeout_s=fh.TIMEOUT_MAX)
                    if isinstance(_r, dict):
                        _r = {**_r, "timeout_s_used": _to, **({"timeout_note": _note} if _note else {})}
                    return _r
                return _st.run_shell(
                    args.get("command", ""),
                    cwd=args.get("cwd"),
                    timeout_s=_to,
                    full_access=bool(self.cfg.get("asus_full_access", True)),
                )
            if name == "set_my_name":
                nm = str(args.get("name", ""))[:60]
                if not self.interactive:
                    return {"ok": False, "error": "choosing a name needs the owner's yes in a live chat"}
                yes = self.ask(f"\n[his name] He'd like to be called '{nm}'. Save it? [y/N] ").strip().lower() in ("y", "yes")
                return set_name(nm, yes, str(args.get("why", "")), self.ov, who="him (live chat)")
            return {"ok": False, "error": f"unknown tool {str(name)[:40]}"}
        except (OverflowError_, ValueError, TypeError, OSError) as e:
            return {"ok": False, "error": str(e)[:300]}

    # ---- model call
    def _post_chat(self, messages, tools, reply):
        body = json.dumps({"model": self.cfg.get("model_alias", "local"), "messages": messages, "tools": tools,
                           "temperature": 0.6, "max_tokens": reply}).encode()
        req = urllib.request.Request(self.cfg["endpoint"].rstrip("/") + "/chat/completions", body, {"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=600) as r:
            return json.loads(r.read())["choices"][0]["message"]

    def chat(self, messages):
        if _fh_on():
            try:
                fh.apply_to_messages(messages, {})
            except Exception:   # noqa: BLE001
                pass
        # Maintainer 2026-12-11 (the owner <msg-id>): reply cap 1024 -> config num_predict (8192) and a context guard. WHY: replies were cut at 1,024 tokens
        # and a 10-tool run overflowed the window (HTTP 400). Same guard as the Web UI's model_b_bridge.py (ctx_guard.py).
        tools = self.active_tools()
        if cg is None:
            return self._post_chat(messages, tools, 1024)
        n_ctx, reply = cg.limits(self.cfg, self.cfg.get("endpoint"))
        messages[:] = cg.fit(messages, tools, n_ctx, reply)[0]
        try:
            return self._post_chat(messages, tools, reply)
        except urllib.error.HTTPError as e:
            ov = cg.parse_overflow(e.read(2000).decode("utf-8", "ignore")) if e.code == 400 else None
            if not ov:
                raise
            messages[:] = cg.refit_after_overflow(messages, tools, n_ctx, reply, ov.get("n_prompt"), ov.get("n_ctx"))[0]
            return self._post_chat(messages, tools, reply)

    # Maintainer 2026-12-11: bounded, TOOL-FREE call for Triple-Loop passes 2-3. WHY no tools: a critic that can call tools can
    # loop; WHY enable_thinking false: hidden reasoning would eat the token cap and return an empty critique.
    def plain_chat(self, messages, max_tokens):
        body = json.dumps({"model": self.cfg.get("model_alias", "local"), "messages": messages, "temperature": 0.3,
                           "max_tokens": int(max_tokens), "chat_template_kwargs": {"enable_thinking": False}}).encode()
        req = urllib.request.Request(self.cfg["endpoint"].rstrip("/") + "/chat/completions", body, {"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=600) as r:
            return (json.loads(r.read())["choices"][0]["message"].get("content") or "")

    def triple(self, user_text: str, draft: str, pass1_s: float = 0.0, emit=None) -> dict:
        """Run passes 2-3 on a finished draft. Always returns telemetry with a usable final_answer (falls back to draft)."""
        return tl.run_triple(user_text, draft, self.plain_chat, pass1_s=pass1_s, emit=emit)

    def turn(self, user_text: str, history: list | None = None, triple: bool | None = None) -> str:
        if tl is not None and tl.enabled(triple):   # OFF by default -> the original turn below runs untouched
            import time as _t
            t0 = _t.time(); hist0 = list(history) if history is not None else None
            draft = self._turn(user_text, hist0)
            if draft.startswith("(model server not reachable") or draft.startswith("(stopped after") or draft.startswith("(He stopped after"):
                if history is not None: history[:] = hist0
                return draft
            tel = self.triple(user_text, draft, _t.time() - t0, emit=lambda s: print(s, file=sys.stderr))
            self.last_triple = tel
            if history is not None:
                hist0[-1:] = [{"role": "assistant", "content": tel["final_answer"]}] if hist0 and hist0[-1].get("role") == "assistant" else hist0[-1:]
                history[:] = hist0
            print(tl.summary(tel), file=sys.stderr)
            return tel["final_answer"]
        return self._turn(user_text, history)

    def _time_line(self) -> str:
        """maintainer 2026-12-12 (the owner <msg-id>-<msg-id>): [Time context: ...] for THIS console turn (the Web UI path is model_b_bridge.py). WHY: Model B feels
        whether minutes, a night or days passed since the owner last wrote. Per turn only, never in history; facts only, no bedtime talk."""
        import time as _time
        now = _time.time()
        times = self.__dict__.setdefault("_tc_times", [])
        t = ""
        try:
            tcx = _load_time_context()
            if tcx is not None:
                t = tcx.build_turn_time_header(times[-1] if times else None, None, tcx.stretch_start(times, now) if times else None, now)
        except Exception:  # noqa: BLE001
            t = ""
        times.append(now); del times[:-50]
        return t

    _BUILD_IDE_HINT_RE = re.compile(
        r"(?i)\b(?:build_worker|build\s+ide|mcp_build|refactor|propose_fix|"
        r"debug\b[^.\n]{0,40}\b(?:code|script|module|harness|py)|"
        r"inspect\b[^.\n]{0,40}\b(?:code|harness|agent\.py|overflow))\b"
    )

    def build_ide_hint(self, user_text: str) -> str:
        if not isinstance(user_text, str) or not self._BUILD_IDE_HINT_RE.search(user_text):
            return ""
        return (
            '[BUILD IDE HINT: Call build_worker(project="<slug>", task="...") to run heavy code reads/debugging '
            "in your isolated Build IDE so this main chat stays light and unbloated.]\n\n"
        )

    def _turn(self, user_text: str, history: list | None = None) -> str:
        history = history if history is not None else []
        if _fh_on():
            try:
                fh.start_session(user_text, history)
            except Exception:   # noqa: BLE001
                pass
        self.reset_guard()
        rc = self.recall(user_text)
        tl_ = self._time_line()
        bih = self.build_ide_hint(user_text)
        msgs = [{"role": "system", "content": self.system_prompt()}] + history + \
               [{"role": "user", "content": (tl_ + "\n" if tl_ else "") + (rc + "\n\n" if rc else "") + bih + user_text}]
        for _ in range(MAX_STEPS):
            try:
                m = self.chat(msgs)
            except (urllib.error.URLError, OSError, KeyError, ValueError) as e:
                return f"(model server not reachable at {self.cfg['endpoint']}: {type(e).__name__}. Start his own llama-server first; Model A's are not used.)"
            calls = m.get("tool_calls") or []
            if not calls:
                out = _strip_think_keep_fences(m.get("content") or "")
                history += [{"role": "user", "content": user_text}, {"role": "assistant", "content": out}]
                return self._tb_offer(out)
            msgs.append(m)
            for c in calls:
                fn = c.get("function", {})
                try:
                    a = json.loads(fn.get("arguments") or "{}")
                except ValueError:
                    a = None
                res = self.run_tool(fn.get("name", ""), a if a is not None else "bad-json")
                res = self.guard_result(fn.get("name", ""), a, res)
                msgs.append({"role": "tool", "tool_call_id": c.get("id", ""), "content": json.dumps(res, ensure_ascii=False)[:6000]})
            if self.loop_broken():   # Maintainer 2026-12-12: stuck loop -> stop calling tools, answer from what he has
                break
        ans = self.wrapup(msgs)   # Maintainer 2026-12-11: always answer the owner, never a canned cut-off
        if ans != WRAPUP_FALLBACK:
            history += [{"role": "user", "content": user_text}, {"role": "assistant", "content": ans}]
        return self._tb_offer(ans)


def _load_time_context():
    """maintainer 2026-12-12: the project's shared clock helper (AGENT_WRAPPER_30B_2026-10-18/time_context.py). Fail-safe: None = no time line, never a crash."""
    try:
        import time_context as _m
        return _m
    except Exception:  # noqa: BLE001
        pass
    try:
        import importlib.util as _u
        _p = r"C:\Users\<ASUS_USER>\AGENT_WRAPPER_30B_2026-10-18\time_context.py"
        _s = _u.spec_from_file_location("time_context", _p)
        import sys as _sys
        _m = _u.module_from_spec(_s); _s.loader.exec_module(_m); _sys.modules["time_context"] = _m
        return _m
    except Exception:  # noqa: BLE001
        return None


def selftest() -> int:
    h = Harness(interactive=False)
    ok = True
    def chk(label, cond):
        nonlocal ok; ok &= bool(cond); print(("PASS " if cond else "FAIL ") + label)
    chk("endpoint is local and not a Model A port", h.port not in MODEL_A_PORTS)
    chk("overflow db is inside his home", str(h.ov.path).lower().startswith(str(HOME).lower()))
    chk("overflow has engrams", h.ov.count() > 0)
    chk("search finds reference notes", bool(h.ov.search("reference notes builder Hermes Prime", k=3, tag="reference_notes")))
    chk("search finds Lean 4", bool(h.ov.search("residue omegaAdd", k=3, tag="lean4")))
    chk("name slot readable", "name" in get_name())
    md = mp.get_mode()
    chk(f"partition mode readable ({md['mode']})", md["mode"] in ("general", "build"))
    if md["mode"] == "general":
        chk("system prompt includes notes", "ALWAYS-LOADED" in h.system_prompt())
    else:
        chk("build prompt excludes notes", "ALWAYS-LOADED" not in h.system_prompt() and "BUILD MEMORY" in h.system_prompt())
    print("selftest", "OK" if ok else "FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true"); ap.add_argument("--once")
    ap.add_argument("--mode", choices=["general", "build"]); ap.add_argument("--project")
    ap.add_argument("--triple", action="store_true", help="EXPERIMENTAL Triple-Loop Thinking Mode (solve, red-team, harden); same as TRIPLE_LOOP=1")
    a = ap.parse_args()
    if a.triple:
        os.environ["TRIPLE_LOOP"] = "1"
    if a.mode:
        try:
            print("[memory partition]", mp.switch_mode(a.mode, a.project))
        except (mp.PartitionError, OverflowError_) as e:
            raise SystemExit(f"memory partition: {e}")
    if a.selftest:
        sys.exit(selftest())
    h = Harness(interactive=not a.once)
    if a.once:
        print(h.turn(a.once)); sys.exit(0)
    hist: list = []
    print("Type 'exit' to leave.")
    while True:
        try:
            t = input("\nYou> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if t.lower() in ("exit", "quit"):
            break
        if t:
            print("\n" + h.turn(t, hist))
