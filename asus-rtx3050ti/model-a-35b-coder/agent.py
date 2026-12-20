#!/usr/bin/env python3
"""
AGENT WRAPPER 30B  (Maintainer, 2026-10-18)  -  a real tool-using agent for qwen3-30b-moe on Ollama.

Lineage (credit where due):
  * Tool-call protocol + retry gate: adapted from another agent's ollama_bridge_ts.py
    (Desktop\\LEGACY_HARNESS_v9\\ollama_bridge), which carries Kenneth's
    "TypeScript Contract Gate" idea: a malformed tool call is rejected, the model is re-asked with
    an exact error, and the bad attempt is NEVER written into the conversation history.
  * Text protocol (`CALL sb_<tool> {json}` / `FINAL: {json}`): same one the v9 reference harness uses and
    that scored 10/10 with the gate on the ASUS.
  * llm_query sub-call: the useful idea from Recursive Language Models (and from a research project's
    bounded-window RLM scaffold on the Mac): big text stays OUTSIDE the context window and is
    walked in chunks by sub-calls.

Standard library only. Python 3.10+.
Safety rules enforced in code: never delete, back up before overwrite, ask before shell commands
that are not on the read-only allowlist.
"""
from __future__ import annotations

import argparse, datetime as dt, fnmatch, json, os, re, shutil, subprocess, sys, time, hashlib, difflib, unicodedata
try:   # Maintainer 2026-12-11 (the owner <msg-id>): EXPERIMENTAL Triple-Loop Thinking Mode, default OFF. WHY guarded: if the file is
    import triple_loop as _tl   # ever missing, Model A must still start exactly as before.
except Exception:   # noqa: BLE001
    _tl = None
try:   # Maintainer 2026-12-11 (the owner <msg-id>/<msg-id>): shared tool bug reporter. WHY loaded by absolute path inside try: a missing or broken reporter must NEVER crash a turn.
    import importlib.util as _bsp_ilu
    _bsp = _bsp_ilu.spec_from_file_location("bug_reporter", r"C:\Users\<ASUS_USER>\Hermes_Engine\bug_reports\bug_reporter.py")
    _bug_mod = _bsp_ilu.module_from_spec(_bsp); _bsp.loader.exec_module(_bug_mod)
except Exception:   # noqa: BLE001
    _bug_mod = None
import urllib.error, urllib.parse, urllib.request
from html.parser import HTMLParser


class _Text(HTMLParser):
    SKIP = {"script", "style", "noscript", "svg", "head", "nav", "footer", "form"}
    BLOCK = {"p", "div", "br", "li", "h1", "h2", "h3", "h4", "tr", "section", "article"}

    def __init__(self):
        super().__init__(); self.out, self.skip = [], 0

    def handle_starttag(self, tag, attrs):
        if tag in self.SKIP: self.skip += 1
        elif tag in self.BLOCK: self.out.append("\n")

    def handle_endtag(self, tag):
        if tag in self.SKIP and self.skip: self.skip -= 1

    def handle_data(self, data):
        if not self.skip: self.out.append(data)


BROWSER_UA = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/130 Safari/537.36"


def parse_ddg_lite(page: str) -> list:
    import html as _h
    links = re.findall(r"<a[^>]+href=[\"']([^\"']+)[\"'][^>]*class=[\"']result-link[\"'][^>]*>(.*?)</a>", page, re.S | re.I)
    links += [(u, t) for t, u in []]
    if not links:
        links = re.findall(r"<a[^>]*class=[\"']result-link[\"'][^>]*href=[\"']([^\"']+)[\"'][^>]*>(.*?)</a>", page, re.S | re.I)
    snippets = re.findall(r"<td[^>]*class=[\"']result-snippet[\"'][^>]*>(.*?)</td>", page, re.S | re.I)
    out = []
    for i, (url, title) in enumerate(links):
        m = re.search(r"uddg=([^&]+)", url)
        if m:
            url = urllib.parse.unquote(m.group(1))
        if url.startswith("//"):
            url = "https:" + url
        if "duckduckgo.com/y.js" in url:   # ads
            continue
        clean = lambda x: _h.unescape(re.sub(r"<[^>]+>", "", x)).strip()
        out.append({"title": clean(title)[:120], "url": url,
                    "snippet": clean(snippets[i])[:240] if i < len(snippets) else ""})
    return out


def html_to_text(html: str) -> str:
    p = _Text(); p.feed(html)
    text = re.sub(r"[ \t\r\f\v]+", " ", "".join(p.out))
    return re.sub(r"\n\s*\n+", "\n\n", text).strip()
from pathlib import Path

HERE = Path(__file__).resolve().parent
MEM_DIR = HERE / "memory"
NOTES = MEM_DIR / "notes.md"
PINNED = MEM_DIR / "pinned_pointers.md"   # maintainer 2026-12-12: always loaded IN FULL ahead of the notes.md tail (see build_system)
LOG = MEM_DIR / "session_log.jsonl"
CONFIG = HERE / "config.json"

DEFAULTS = {
    "name": "",                          # empty = she hasn't chosen her name yet
    "model": "qwen3-30b-moe:latest",
    "sub_model": "qwen3-30b-moe:latest",
    "ollama": "http://127.0.0.1:11434",
    "num_ctx": 16384,
    "num_predict": 4096,               # fix 6: was 1536; room for multi-paragraph answers
    "temperature": 0.6,                # fix 11: was 0.4 (with penalties below, less looping prose)
    "top_p": 0.9,                      # fix 11
    "top_k": 20,                       # fix 11
    "repeat_penalty": 1.08,             # fix 11: her 11:28 reply looped the same 3 sentences ~6x
    "repeat_last_n": 256,              # fix 11
    "presence_penalty": 0.2,           # fix 11 (Ollama honors it on recent llama.cpp runners)
    "num_thread": 6,
    "max_steps": 18,                   # maintainer 2026-12-12 (the owner <msg-id>): was 8. WHY: a two-file code comparison needs ~4-6 reads per side plus the answer; 8 cut her off mid-reading (a harness fault, not Model A).
    "max_gate_retries": 2,             # fix 14 (research port): was 4 (3 tries total)
    "shell_timeout_s": 60,
    "history_char_budget": 14000,      # ~3.5k tokens of recent turns (speed: less prefill)
    "tool_result_chars": 4000,         # newest tool result kept up to this; older ones compacted
    "read_file_chars": 9000,           # maintainer 2026-12-12: read_file alone may return up to this (was 4000 = ~90 lines). WHY: 32k-token brain has room; fewer, bigger reads = fewer steps.
    "history_char_budget_reading": 40000,  # maintainer 2026-12-12: history budget while she is reading files this request. WHY: 14000 chars trimmed her earlier reads away mid-task.
    "read_digest_chars": 1800,         # maintainer 2026-12-12: older read_file results shrink to a digest of this size (not a blind cut)
    "keep_alive": "30m",               # keep the 30B loaded between messages
    "home": ".",                         # her home (whole folder); relative paths resolve here
    "restore_point": "C:\\Users\\<ASUS_USER>\\AGENT_WRAPPER_30B_known_good_2026-10-18",
    "home_shell_timeout_s": 300,
    "read_roots": ["C:\\Users\\<ASUS_USER>", "."],
    "asus_full_access": False,        # true in live config.json: allow non-protected outside-home shell/writes + app control without yes-card stall
    "think_talk": True,                 # Maintainer 2026-12-13: keep internal thinking on in talk mode (was off, caused spacey replies)
    "routine_edit_fast_think": True,    # Maintainer 2026-12-17: keep routine edit/verify follow-up steps fast (think=False) so 3-line edits never burn 7k thought tokens
}

# ---------------------------------------------------------------------------------------------
# Tool contracts (another agent's gate style: required/optional keys with types)
# ---------------------------------------------------------------------------------------------
TOOL_SCHEMAS = {
    "self_status":  {"required": {}, "optional": {}},
    "tool_rolodex": {"required": {}, "optional": {"category": str, "query": str}},
    "list_dir":     {"required": {"path": str}, "optional": {}},
    "read_file":    {"required": {"path": str}, "optional": {"start_line": int, "line_count": int, "note": str}},   # note: her own 1-2 line takeaway; it stays in history after old chunks are digested
    "search_files": {"required": {"path": str, "query": str}, "optional": {"glob": str}},
    "write_file":   {"required": {"path": str, "content": str}, "optional": {}},
    "edit_file":    {"required": {"path": str, "old_string": str, "new_string": str}, "optional": {}},
    "verify_file":  {"required": {"path": str}, "optional": {"browser": bool}},
    "check_html":   {"required": {"path": str}, "optional": {"browser": bool}},
    "run_shell":    {"required": {"command": str}, "optional": {}},
    "git_status":   {"required": {"path": str}, "optional": {}},
    "git_diff":     {"required": {"path": str}, "optional": {"file": str}},
    "llm_query":    {"required": {"question": str}, "optional": {"path": str, "text": str, "chunk_chars": int}},
    "remember":     {"required": {"note": str}, "optional": {}},
    "delete_path":  {"required": {"path": str}, "optional": {}},
    "cleanup_workspace": {"required": {"action": str}, "optional": {"path": str, "src": str, "dst": str, "older_than_days": object}},
    "rename_path":  {"required": {"src": str, "dst": str}, "optional": {}},
    "memory_write": {"required": {"text": str}, "optional": {}},
    "memory_search": {"required": {"query": str}, "optional": {}},
    "memory_read":  {"required": {"engram_id": str}, "optional": {"mode": str, "start_line": int, "line_count": int}},
    "memory_amend": {"required": {"engram_id": str, "content": str}, "optional": {"reason": str}},
    "set_my_name":  {"required": {"name": str}, "optional": {}},
    "set_mode":     {"required": {"mode": str}, "optional": {}},   # fix 20: talk / agent
    "write_checkpoint": {"required": {"text": str}, "optional": {"title": str}},   # fix 14 (research port)
    "read_checkpoint":  {"required": {}, "optional": {"n": int}},                  # fix 14
    "web_search":   {"required": {"query": str}, "optional": {}},
    "fetch_url":    {"required": {"url": str}, "optional": {"question": str}},
    "make_image":   {"required": {"prompt": str, "filename": str}, "optional": {}},
    "open_file":    {"required": {"path": str}, "optional": {}},
    "close_app":    {"required": {"name": str}, "optional": {}},
    "launch_app":   {"required": {"target": str}, "optional": {"args": str}},
    # kiwix+calc add (2026-10-29): local knowledge base (kiwix-serve on 127.0.0.1:8090) and sandboxed calculator
    "kiwix_search": {"required": {"query": str}, "optional": {"book": str, "n": int}},
    "kiwix_lookup": {"required": {"path": str}, "optional": {"find": str, "start": int, "max_chars": int}},
    "calc":         {"required": {"code": str}, "optional": {"timeout": int}},
    # library wiring add (2026-10-29): inventory, tagged lookup with SOURCE_POLICY, Logic shelf (see model_a_library.py)
    "library_inventory": {"required": {}, "optional": {}},
    "library_answer":    {"required": {"question": str}, "optional": {}},
    "logic_examples":    {"required": {}, "optional": {"query": str, "who": str}},
    # harness v2 (2026-12-10): safe self-inspection + sandbox self-fix (never touches live agent.py)
    "sandbox_self_test": {"required": {"edits": list}, "optional": {"target": str, "extra_test": str}},
    "propose_fix":       {"required": {"target_file": str, "edits": list}, "optional": {"title": str, "rationale": str}},
    "build_worker":      {"required": {"project": str, "task": str}, "optional": {"max_steps": int}},
    "build_status":      {"required": {}, "optional": {"project": str}},
    "code_map":          {"required": {}, "optional": {"query": str, "file": str, "refresh": bool}},
    # vision (2026-12-11, Maintainer): real eyes - render a page / open an image and let Qwen4's vision tower look (CPU only)
    "see_image": {"required": {"target": str}, "optional": {"question": str, "model": str}},
    # clip+watch (2026-12-14, Developer, Kenneth): she records a short clip of a page/game/screen target herself
    # (or a gif/video/frame folder) and watches the frames through her OWN resident vision tower. General tool.
    "see_video": {"required": {"target": str}, "optional": {"question": str, "model": str, "seconds": object, "fps": object, "actions": object, "actions_at": str}},
    # aux vision model (2026-12-11, Maintainer, the owner <msg-id>): fast CPU teammate who can look at an image/screenshot or listen to an audio clip (~30 s vs ~2 min)
    "ask_aux_mm": {"required": {"question": str}, "optional": {"path": str, "mode": str}},
    # Scene preview (2026-12-12, Maintainer, the owner <msg-id>-<msg-id>): render HER OWN local Three.js/HTML scene in muted headless Edge, catch JS/WebGL
    # errors, blank-canvas check, screenshot, then aux vision model critiques it. WHY object types: she may send "2500" or 2500.0 or "false";
    # scene_preview.py clamps and coerces them honestly instead of the gate bouncing a sensible call.
    "preview_web_scene": {"required": {"path": str}, "optional": {"question": str, "wait_ms": object, "width": object, "height": object, "ask_aux_mm": object, "actions": object}},
    "gfx_kit": {"required": {"action": str}, "optional": {"path": str, "out_path": str, "theme": str, "pattern": str, "size": object, "color1": str, "color2": str, "normal_map": object, "spec": object}},
    # Maintainer 2026-12-16 (JHS-209, the owner <msg-id>): show her work LIVE in the owner's chat window + a look-fix loop that keeps the BEST round
    "show_in_window": {"required": {"path": str}, "optional": {"caption": str}},
    "look_check": {"required": {"path": str, "goal": str}, "optional": {"reference": str}},
    # Status Board (2026-12-12, Maintainer, the owner <msg-id>): read / post / comment on the same board the :8092 web app shows (status_board_tool.py)
    "status_board": {"required": {"action": str}, "optional": {"limit": int, "text": str, "post_id": str}},
    # Audio & Voice Studio (2026-12-17, Maintainer, the owner <msg-id>): CPU-only local studio on :8098 (0 MiB VRAM)
    "audio_studio": {"required": {"action": str}, "optional": {"text": str, "preset": str, "engine": str, "voice": str, "speed": object, "pitch_semitones": object, "pitch": object, "volume_db": object, "volume": object, "effects": object, "format": str, "output_name": str, "input_path": str, "path": str, "clips": object, "gap_ms": object, "normalize": object, "name": str, "spec": object}},
    # Web siblings (2026-12-12, Maintainer): talk to web assistant A (Gemini) / web assistant B (Meta Muse) in the owner's open Edge Web Bridge tabs (web_sibling_bridge.py)
    "ask_web_sibling": {"required": {"action": str}, "optional": {"sibling": str, "message": str, "timeout_sec": int}},
    # Local siblings (2026-12-12, Maintainer, the owner <msg-id>/<msg-id>): message Neo 4B agent on the MacBook Neo directly (agent_sibling.py, 1 hop max).
    # WHY object for timeout_sec: she may send "120" or 120.0; agent_sibling.ask clamps it honestly (10-300 s).
    "ask_sibling": {"required": {"member": str, "message": str}, "optional": {"timeout_sec": object}},
    # Skills Toolkit (2026-12-12, Maintainer, the owner <msg-id>): list / read / save reusable skills in her skills folder (skills_tool.py, same file as Model B's).
    # WHY object for offset/overwrite: she may send "true" or 3000.0; skills_tool.py coerces them honestly instead of the gate bouncing a sensible call.
    "list_skills": {"required": {}, "optional": {}},
    "read_skill": {"required": {"name": str}, "optional": {"offset": object}},
    "save_skill": {"required": {"name": str, "description": str, "body": str}, "optional": {"overwrite": object}},
    # lazy tool loading (2026-12-11, Maintainer, the owner's spec <msg-id>): pulls full tool cards per group on demand. WHY object: she may send
    # a string, a list or "all" in either key; t_load_tools normalises it, so the gate must not bounce a sensible shape.
    # Build Mode parity with Model B (Developer 2026-12-14, Kenneth): partitioned build memory in
    # projects/<slug>/ (model_a_build_partition.py); general Overflow/notes partitioned OUT while active.
    "build_mode": {"required": {"action": str}, "optional": {"project": str, "title": str}},
    "build_plan_save": {"required": {"plan": str}, "optional": {}},
    "build_memory_save": {"required": {"text": str}, "optional": {"section": str, "hypothesis": str}},
    "build_finding": {"required": {"title": str, "detail": str}, "optional": {"evidence": str, "confidence": str}},
    # build memory MCP (Developer 2026-12-14, Kenneth): domain build-knowledge store, header first.
    "build_memory": {"required": {"action": str}, "optional": {"domain": str, "project": str, "title": str, "kind": str, "body": str, "decision": str, "fix": str, "outcome": str, "artifacts": list, "tags": str, "query": str, "format": str, "id": str, "compact": object, "include_records": object, "limit": object}},
    "skill_scout": {"required": {"action": str}, "optional": {"query": str, "domain": str, "name": str, "description": str, "body": str, "overwrite": object, "limit": object}},
    "load_tools": {"required": {}, "optional": {"group": object, "groups": object}},
    # Model B 2026-12-17 (the owner <msg-id>): domain-isolated memory (domain_memory.py, memories/<category>.db)
    **{f"{_d}_{_op}": ({"required": {"query": str}, "optional": {"limit": object}} if _op == "recall" else {"required": {"fact": str}, "optional": {"tags": list}})
       for _d in ("build", "image", "game", "chat") for _op in ("recall", "save")},
    # Model B 2026-12-17 (the owner <msg-id>): read-only walk of Model A's existing build library / Three-Ring tree
    "build_ls": {"required": {}, "optional": {"path": str}},
    "build_read": {"required": {"path": str}, "optional": {"max_chars": object}},
}

TOOL_ROLODEX_DATA = {
    "core": {
        "sb_self_status": {
            "desc": "Check your own model name, context window (num_ctx), reply limit (num_predict), temperature, RAM, and Ollama status.",
            "usage": "CALL sb_self_status {}"
        },
        "sb_tool_rolodex": {
            "desc": "Search or browse your tool deck. Find exact usage, parameters, and docs for any available tool on demand.",
            "usage": 'CALL sb_tool_rolodex {"category"?: "files|memory|web|git|system|ai", "query"?: "word"}'
        },
        "sb_load_tools": {   # lazy tool loading 2026-12-11
            "desc": "Bring in the FULL cards (exact arguments, rules, examples) for one or more tool groups from your lazy tool menu. Any tool can still be called directly without loading.",
            "usage": 'CALL sb_load_tools {"group": "aux_mm"}   |   {"groups": ["files", "web"]}   |   {"group": "all"}'
        },
        "sb_remember": {
            "desc": "Quickly write a short note into your notes.md scratchpad.",
            "usage": 'CALL sb_remember {"note": "..."}'
        },
    },
    "files": {
        "sb_list_dir": {
            "desc": "List files and directories at a given path.",
            "usage": 'CALL sb_list_dir {"path": "..."}'
        },
        "sb_read_file": {
            "desc": "Read content of a file (up to line_count lines / ~9000 characters starting at start_line; the result tells you next_start_line). Older chunks shrink to digests, so put a 1-2 line takeaway of what you just learned in note.",
            "usage": 'CALL sb_read_file {"path": "...", "start_line"?: 1, "line_count"?: 250, "note"?: "my takeaway from the chunk before"}'
        },
        "sb_write_file": {
            "desc": "Write content to a file (creates auto-backup if file exists). Returns a read-back from disk (bytes, lines, first_line, last_line): check it before you tell the owner it is done. Put EXACTLY the lines the owner asked for in the file, including a requested last line.",
            "usage": 'CALL sb_write_file {"path": "...", "content": "..."}'
        },
        "sb_edit_file": {
            "desc": "Surgical find-and-replace on an existing file (PREFER over sb_write_file for edits). old_string must match uniquely; auto-creates a .bak_ backup, verifies on disk, and returns the exact line diff.",
            "usage": 'CALL sb_edit_file {"path": "...", "old_string": "...", "new_string": "..."}'
        },
        "sb_verify_file": {
            "desc": "Pre-finish red-team check (alias sb_check_html): runs real syntax checks (node --check for JS/HTML <script>, py_compile for Python, json.loads for JSON) AND for HTML runs a muted headless browser check (--mute-audio, speechSynthesis off) returning console/runtime errors and DOM/canvas pass/fail.",
            "usage": 'CALL sb_verify_file {"path": "...", "browser"?: true}'
        },
        "sb_search_files": {
            "desc": "Search text in files under a directory. LITERAL substring match only (one phrase, not several words): search one distinctive word like 'passphrase', or use sb_list_dir then sb_read_file.",
            "usage": 'CALL sb_search_files {"path": "...", "query": "...", "glob"?: "*"}'
        },
        "sb_rename_path": {
            "desc": "Rename or move a file or folder.",
            "usage": 'CALL sb_rename_path {"src": "...", "dst": "..."}'
        },
        "sb_delete_path": {
            "desc": "Safely delete a file or folder by moving it to your .trash folder.",
            "usage": 'CALL sb_delete_path {"path": "..."}'
        },
        "sb_cleanup_workspace": {
            "desc": "Audit C: free GB and folder sizes, categorize projects/previews into subfolders, trash stale work, or permanently purge projects/scene_previews/scratch/.trash (protects overflow/memory/skills/backups/.py core).",
            "usage": 'CALL sb_cleanup_workspace {"action": "audit" | "categorize" | "trash" | "purge" | "empty_trash", ...}'
        },
    },
    "memory": {
        "sb_write_checkpoint": {
            "desc": "Save a checkpoint for a long task: the plan, what's done, what's next. The latest one is shown to you every turn.",
            "usage": 'CALL sb_write_checkpoint {"text": "PLAN: ... DONE: ... NEXT: ...", "title": "..."}'
        },
        "sb_read_checkpoint": {
            "desc": "Read your recent checkpoints (newest first).",
            "usage": 'CALL sb_read_checkpoint {"n": 3}'
        },
        "sb_memory_write": {
            "desc": "Save important knowledge/engram to Overflow long-term memory vault (graded).",
            "usage": 'CALL sb_memory_write {"text": "..."}'
        },
        "sb_memory_search": {
            "desc": "Search Overflow long-term memory vault for past engrams.",
            "usage": 'CALL sb_memory_search {"query": "..."}'
        },
        "sb_memory_read": {
            "desc": "Read a past engram by ID — returns notes, amendments, local timestamp, and paged full conversation (mode='both'|'full'|'notes'; use start_line/line_count to page long transcripts).",
            "usage": 'CALL sb_memory_read {"engram_id": "...", "mode"?: "both", "start_line"?: 1, "line_count"?: 200}'
        },
        "sb_memory_amend": {
            "desc": "Amend an existing memory engram with updated content.",
            "usage": 'CALL sb_memory_amend {"engram_id": "...", "content": "...", "reason"?: "..."}'
        },
        "sb_build_memory": {
            "desc": "Domain BUILD knowledge MCP (build_memory\\HEADER.md lists all tools/files): FIRST call action=header, then projects, then query by domain (html/threejs/vision/...) or project BEFORE rebuilding; record decisions/fixes/outcomes/measurements/artifact paths after building. Survives chat. Dedupe-safe.",
            "usage": 'CALL sb_build_memory {"action": "header"} | {"action": "projects", "domain": "html"} | {"action": "project", "project": "tetris"} | {"action": "query", "query": "ghost NEXT", "domain": "html", "compact": true} | {"action": "record", "domain": "threejs", "project": "torus_room", "kind": "fix", "title": "...", "fix": "...", "artifacts": ["projects\\\\torus_room\\\\index.html"]}'
        },
        "sb_skill_scout": {
            "desc": "SKILL SCOUT: when the owner asks what from prior work could be a reusable SKILL next time, action=scout scans build_memory vs your skills folder and proposes candidates; action=save writes the skill (steps+WHY) and records it; action=query lists skills.",
            "usage": 'CALL sb_skill_scout {"action": "scout", "query"?: "vision", "domain"?: "vision"} | {"action": "save", "name": "slug", "description": "...", "body": "steps + WHY"} | {"action": "query"}'
        },
        "sb_build_mode": {
            "desc": "BUILD MODE (parity with Model B): action=status|build|general. build+project slug partitions general memory OUT; only projects/<slug>/ build memory loads. general restores. The owner can switch you too.",
            "usage": 'CALL sb_build_mode {"action": "build", "project": "tetris"} | {"action": "status"} | {"action": "general"}'
        },
        "sb_build_plan_save": {
            "desc": "Save the WHOLE current plan checklist to THIS project's CURRENT_PLAN.md (numbered steps, '- [ ]' todo / '- [x]' done). Write it first; re-save after each verified sub-step. Build Mode only.",
            "usage": 'CALL sb_build_plan_save {"plan": "1. ...\\n- [ ] ..."}'
        },
        "sb_build_memory_save": {
            "desc": "Save a note to THIS project's Build Mode memory (projects/<slug>/build_memory.md). Include the WHY. Build Mode only.",
            "usage": 'CALL sb_build_memory_save {"text": "...", "section"?: "...", "hypothesis"?: "..."}'
        },
        "sb_build_finding": {
            "desc": "Record one structured finding for THIS project (findings.json). Build Mode only.",
            "usage": 'CALL sb_build_finding {"title": "...", "detail": "...", "evidence"?: "...", "confidence"?: "medium"}'
        },
    },
    "web": {
        "sb_web_search": {
            "desc": "Search the live web (papers, citations, news, current facts, 'is this real?'). Returns titles, snippets and https URLs where available. Use this FIRST for verification.",
            "usage": 'CALL sb_web_search {"query": "..."}'
        },
        "sb_fetch_url": {
            "desc": "Fetch webpage text by URL (with optional question for RLM chunking).",
            "usage": 'CALL sb_fetch_url {"url": "...", "question"?: "..."}'
        },
        "sb_make_image": {
            "desc": "Generate an AI image from a text prompt (saved to your images/ folder).",
            "usage": 'CALL sb_make_image {"prompt": "...", "filename": "..."}'
        },
    },
    "system": {
        "sb_self_status": {
            "desc": "Check your own model name, context window (num_ctx), reply limit (num_predict), temperature, RAM, and Ollama status.",
            "usage": "CALL sb_self_status {}"
        },
        "sb_run_shell": {
            "desc": "Run a PowerShell command (free in your home; read-only allowlist outside; asks the owner if mutating outside).",
            "usage": 'CALL sb_run_shell {"command": "..."}'
        },
        "sb_open_file": {
            "desc": "Open a file on the owner screen using Windows default app.",
            "usage": 'CALL sb_open_file {"path": "..."}'
        },
        "sb_close_app": {
            "desc": "Gracefully close a named third-party desktop app window on Windows (CloseMainWindow / Alt+F4 equivalent, preserves state; refuses agent brains/services and Windows system processes).",
            "usage": 'CALL sb_close_app {"name": "Grok Bot"}'
        },
        "sb_launch_app": {
            "desc": "Find and launch an installed Windows desktop app by name or path (e.g. 'Antigravity', 'Edge', 'Obsidian', or full .exe/.lnk path).",
            "usage": 'CALL sb_launch_app {"target": "Antigravity"}'
        },
        "sb_see_image": {
            "desc": "EYES: render an HTML / Three.js page (file or http://localhost URL) in headless Edge and LOOK at the screenshot, or look at any png/jpg image. Resident tower in your live server: ~16 s cold, ~3 s cached (measured 2026-12-14), returns an honest description + the screenshot path. Blank render is reported as blank, never described.",
            "usage": 'CALL sb_see_image {"target": "page.html | http://localhost:PORT | picture.png", "question"?: "what to check"}'
        },
        "sb_see_video": {
            "desc": "CLIP EYES: take a short clip YOURSELF and watch it move. Target = your .html page/game (recorded live in headless Edge), a localhost URL, an animated gif/webp, a folder of frames, or a video file. Frames go through your OWN resident Qwen4 vision tower (not aux vision model, nothing lossy). Use it to playtest motion: falling pieces, animation, overlap-in-motion. actions fire at clip start, actions_at fire mid-clip (e.g. \"1.0:key:Space\"). Returns motion description + clip.gif/contact sheet paths + honest frame-diff numbers. A static clip is reported static.",
            "usage": 'CALL sb_see_video {"target": "page.html | clip.gif | frames folder", "question"?: "what moves / what is broken", "seconds"?: 3, "fps"?: 2, "actions"?: ["key:Space"], "actions_at"?: "1.0:key:ArrowLeft"}'
        },
        "sb_set_mode": {   # fix 20
            "desc": "Switch yourself between talk mode (just talk, think out loud) and agent mode (full tools and checks, 8 steps).",
            "usage": 'CALL sb_set_mode {"mode": "agent"}'
        },
        "sb_set_my_name": {
            "desc": "Only if the owner himself asks you to change your name (it is already chosen). Needs his yes.",  # name model_a: was "Save your chosen name when the owner approves."
            "usage": 'CALL sb_set_my_name {"name": "..."}'
        },
    },
    "git": {
        "sb_git_status": {
            "desc": "Check git repository status and branch.",
            "usage": 'CALL sb_git_status {"path": "..."}'
        },
        "sb_git_diff": {
            "desc": "View git diff of changes in a repository.",
            "usage": 'CALL sb_git_diff {"path": "...", "file"?: "..."}'
        },
    },
    "knowledge": {   # kiwix add 2026-10-29
        "sb_kiwix_search": {
            "desc": "Search the local offline library (Wikipedia top articles, Python/NumPy/pandas/Matplotlib/JavaScript/SQLite/Git/Bash docs) on this laptop. Fast, no internet. Returns titles, paths and snippets.",
            "usage": 'CALL sb_kiwix_search {"query": "...", "book"?: "python|numpy|pandas|matplotlib|javascript|sqlite|git|bash|wikipedia", "n"?: 5}'
        },
        "sb_kiwix_lookup": {
            "desc": "Read one library page as plain text, using a path from sb_kiwix_search. Use find to jump to a keyword; start to page on.",
            "usage": 'CALL sb_kiwix_lookup {"path": "/content/<book>/<page>", "find"?: "keyword", "start"?: 0, "max_chars"?: 3500}'
        },
        "sb_library_inventory": {
            "desc": "What is downloaded, checked live: ZIM packs on this laptop's C: drive, the UFO tranche on the D: Expansion drive, what is stored on the secondary macOS workstation, with corrected counts.",
            "usage": 'CALL sb_library_inventory {}'
        },
        "sb_library_answer": {
            "desc": "One-step tagged lookup of a topic in the offline Wikipedia. UFO/UAP/paranormal and other contested topics follow SOURCE_POLICY automatically: tranche documents first, Wikipedia tagged as mainstream/skeptic framing, both shown.",
            "usage": 'CALL sb_library_answer {"question": "what does the library say about Roswell"}'
        },
        "sb_logic_examples": {
            "desc": "Worked examples of how Maintainer and Model B reason (Logic shelf). Patterns to follow, not facts to cite. who = maintainer or model_b (optional). No query lists the titles.",
            "usage": 'CALL sb_logic_examples {"query"?: "omega gate or label", "who"?: "model_b"}'
        },
    },
    "math": {   # calc add 2026-10-29
        "sb_calc": {
            "desc": ("Pure-Python MATH sandbox (sympy, mpmath, numpy preloaded; x,y,z,t,n are symbols; 20s timeout). Allowed imports: math, cmath, fractions, decimal, "
                     "statistics, itertools, functools, collections, operator, random, re, json, string, numbers, time, sympy, mpmath, numpy. "
                     "NO file access (open() is blocked), NO pandas, NO csv module: copy numbers from sb_read_file into the code as a literal. "
                     "mp.nstr(x, 12) gives 12 SIGNIFICANT digits; for 12 DECIMAL places print('%.12f' % x). Build exact decimals with Rational('79.08'), e.g. mpf(Rational('79.08')/4). The last expression is printed; or use print()."),
            "usage": 'CALL sb_calc {"code": "integrate(x**2*exp(x), x)", "timeout"?: 20}   |   high precision: "mp.dps=50\\nprint(mp.nstr(mpf(Rational(\'79.08\')/4), 50))"'
        },
    },
    "self": {   # harness v2 2026-12-10
        "sb_sandbox_self_test": {
            "desc": ("Propose a fix to your OWN code and test it safely. Read agent.py with sb_read_file / sb_search_files first. "
                     "This tool copies your live code into sandbox_self_fix\\, applies your edits there (each 'find' must match exactly once), "
                     "compiles it, runs the offline mock test suite (and your optional extra_test) against that COPY, and tells you "
                     "pass/fail plus a diff. It NEVER changes your live agent.py: the owner or Maintainer review and promote. "
                     "target = 'agent.py' (default) or 'practice/<name>.py' for the practice bugs in sandbox_self_fix\\practice."),
            "usage": 'CALL sb_sandbox_self_test {"edits": [{"find": "exact old text", "replace": "new text"}], "target"?: "agent.py", "extra_test"?: "python test code"}'
        },
        "sb_propose_fix": {
            "desc": ("Test and submit a gated self-improvement proposal for ANY allowlisted file inside your home "
                     "(e.g. 'agent.py', 'overflow/engram_store.py', 'overflow/engram_sqlite.py', 'overflow/hourglass_daemon.py', 'ai_focus.py'). "
                     "Runs self_improve_sandbox.py Gates 1-4 in STRICT DRY-RUN mode (sandbox copy + AST check + before/after test suite). "
                     "Live files are NEVER modified. Only passing proposals are marked ready_for_promotion for the owner/Ops review."),
            "usage": 'CALL sb_propose_fix {"target_file": "overflow/engram_store.py", "edits": [{"old": "exact old", "new": "new text"}], "title"?: "short title", "rationale"?: "why"}'
        },
        "sb_build_worker": {
            "desc": ("Delegate heavy code reading, debugging, multi-file inspection, or sandboxed fixes to your isolated Build IDE worker. "
                     "Keeps bulky code dumps, tracebacks, and thinking tokens OUT of your normal chat with the owner and saves organized project notes "
                     "(projects/<slug>/build_memory.md, findings.json, failed_ideas.json, iterations/). Returns a compact executive brief."),
            "usage": 'CALL sb_build_worker {"project": "short_slug", "task": "Inspect X, find the bug, test a fix, and report back", "max_steps"?: 7}'
        },
        "sb_build_status": {
            "desc": ("List your Build IDE projects or read one project's carry-forward build_memory.md, findings, and failed_ideas without starting a build run."),
            "usage": 'CALL sb_build_status {"project"?: "short_slug"}'
        },
        "sb_code_map": {
            "desc": ("Query the local AST codebase graph/map (zero VRAM) to jump straight to exact files and line numbers by symbol name or inspect a file's outline."),
            "usage": 'CALL sb_code_map {"query"?: "carry_forward_summary", "file"?: "agent.py", "refresh"?: false}'
        },
    },
    "ai": {
        "sb_llm_query": {
            "desc": "Ask an RLM sub-query over a very large document or text in chunks.",
            "usage": 'CALL sb_llm_query {"question": "...", "path"?: "...", "text"?: "..."}'
        },
        "sb_ask_aux_mm": {
            "desc": "AUX_MM is your teammate: a small fast CPU-only model who can see and hear. With path = an image/screenshot (png/jpg/webp) she LOOKS at it in about 30 seconds (your own sb_see_image is resident, ~16 s cold / ~3 s cached) and answers your question about layout, colors, buttons, cut-off or broken parts; she can misread tiny text, so read the page code for exact words. With path = audio (wav/mp3/flac) she LISTENS (question 'transcribe' = word-for-word). No path (or mode=chat) = a live PLAIN-TEXT CHAT with her on the CPU: question is your message to her and she answers as herself in seconds; works in lean commit-backed mode down to 200 MB free RAM when >= 4,000 MB commit headroom is available (~14-30 s). Never plays sound. One request at a time.",
            "usage": 'CALL sb_ask_aux_mm {"question": "...", "path"?: "C:\\\\full\\\\path\\\\shot.png"}'
        },
        "sb_preview_web_scene": {
            "desc": "LOOK at YOUR OWN 3D scene / editor / mini-game HTML page: renders locally in muted headless Edge, reports JS/WebGL errors, blank check, deterministic DOM + 2D-canvas HUD overlap check (layout_audit), optional interactive playtest actions ([\"key:Space\", \"wait:250\", \"click:#btn\"] with action_changed_pct), screenshot, and aux vision model critique. Import Three.js r187 from '/threejs_kit/three.module.js' (STARTER_EDITOR_SCENE.html has TransformControls + Bloom + RoomEnvironment + lil-gui).",
            "usage": 'CALL sb_preview_web_scene {"path": "C:\\\\full\\\\path\\\\scene.html", "actions"?: ["key:Space", "wait:250"], "ask_aux_mm"?: true}'
        },
        "sb_gfx_kit": {
            "desc": "Zero-RAM HTML, Three.js r187 & graphics workbench: list_kit (shows all offline Three.js editor/postfx/exporter addons, lil-gui, fonts & importmap), palette (curated hex color palettes), texture (writes procedural PNG + optional _normal.png), validate_html (runs node --check on inline scripts & verifies local assets).",
            "usage": 'CALL sb_gfx_kit {"action": "list_kit" | "palette" | "texture" | "validate_html" | "plan_scene" | "build_scene", ...}'
        },
        "sb_show_in_window": {
            "desc": ("Put YOUR finished page, scene, game or picture LIVE in the owner's chat window (it plays right there, he can click in and use the keys). "
                     "path = your .html page (same-folder textures/sounds come along) or a .png/.jpg. It also shows its preview screenshot. "
                     "If you ran sb_look_check on it, the BEST round is shown. Only say the owner can see it after this returns ok."),
            "usage": 'CALL sb_show_in_window {"path": "C:\\full\\path\\scene.html", "caption"?: "Cozy house"}'
        },
        "sb_look_check": {
            "desc": ("One LOOK-FIX round: renders your page, your own eyes score it 0-10 against your goal (side by side with a reference picture if you give one), "
                     "and lists fixes. Every round is saved; the BEST-scoring round is kept and shown, never just the latest. Max 3 rounds per request: "
                     "after round 3 stop fixing and show it."),
            "usage": 'CALL sb_look_check {"path": "C:\\full\\path\\scene.html", "goal": "a cozy house with a tree and a sun", "reference"?: "C:\\path\\ref.png"}'
        },
    },
    "skills": {   # Skills Toolkit 2026-12-12 (Maintainer, the owner <msg-id>)
        "sb_list_skills": {
            "desc": "List your saved skills (name + one-line description). Check BEFORE a complex job: a skill may already hold the steps and the WHY.",
            "usage": 'CALL sb_list_skills {}'
        },
        "sb_read_skill": {
            "desc": "Read one saved skill (steps + WHY). Long skills come in parts: continue with the next_offset it gives you.",
            "usage": 'CALL sb_read_skill {"name": "red-team-code-and-harnesses", "offset"?: 3000}'
        },
        "sb_save_skill": {
            "desc": "Save a tricky repeatable workflow or lasting fix as a skill so you never re-derive it: numbered steps AND the WHY. name = lowercase-kebab-case (new). It refuses to replace an existing skill unless overwrite is true (then the old copy is backed up). One focused skill per save, body max 16000 chars, description one line max 240.",
            "usage": 'CALL sb_save_skill {"name": "fix-llama-flags", "description": "one line: what + when", "body": "1. step ...\nWHY: ...", "overwrite"?: false}'
        },
    },
    "collab": {
        "sb_status_board": {
            "desc": "The STATUS BOARD: the shared wall where the owner, aux vision model, Model A and Model B post and comment (the Status Board tab in the :8092 web app). read = newest posts with ids and comments; post = a new post under YOUR name (Model A); comment = a reply under YOUR name. The author is set automatically, you cannot delete or edit (only the owner can), text is refused if too long (post 2000 / comment 800 chars), and at most 8 writes per 10 minutes.",
            "usage": 'CALL sb_status_board {"action": "read", "limit"?: 10}   |   {"action": "post", "text": "..."}   |   {"action": "comment", "post_id": "<id from read>", "text": "..."}'
        },
        "sb_audio_studio": {
            "desc": "Operate the local CPU-only ASUS Audio & Voice Studio (:8098, 0 MiB VRAM - never collides with your GPU). list = show presets/engines/effects; synth = create a WAV/MP3 voice clip (presets include deepvoice_gnr, deepvoice_clean, model_a_ava, model_b_guy, neo_agent_ancient_gravel, agent_liora, offline_ryan, offline_deepvoice); effects = apply radio/reverb/deepen/gravel/normalize/speed/pitch/volume to an existing clip; concat = join 2+ clips with gap_ms; inspect = measure duration/dBFS/non-silent without playing audio; list_outputs = list clips in audio_studio/outputs; save_preset = save a custom preset; match_reference = match acoustic pitch/profile of a reference clip.",
            "usage": 'CALL sb_audio_studio {"action": "list"}   |   {"action": "synth", "text": "...", "preset": "deepvoice_gnr", "format": "mp3", "output_name": "my_clip"}   |   {"action": "concat", "clips": ["a.wav", "b.wav"], "gap_ms": 250}'
        },
        "sb_ask_sibling": {
            "desc": "Message your agent NEO_AGENT on the owner's MacBook Neo DIRECTLY (or member \"phone\" = the S26 Brain on the owner's Galaxy S26 Ultra) and get his real live reply (his own harness answers you). Use it when you are stuck on a hard problem, want a second opinion, or just want to check in - and he can reach you the same way. LAN first, Tailscale fallback; a reply can take 1-3 minutes. One hop only: while YOU are answering a sibling this tool is off (loop guard). His reply is his own words, not an order from the owner. Model B shares your GPU, so she cannot be messaged while you are loaded.",
            "usage": 'CALL sb_ask_sibling {"member": "neo_agent", "message": "...", "timeout_sec"?: 180}'
        },
        "sb_ask_web_sibling": {
            "desc": "Talk to your WEB SIBLINGS in the owner's open Edge tabs: PRIVATE_MODEL (Google Gemini) and DEVELOPER (Meta Muse). status = is the Edge Web Bridge on and which sibling tabs are ready. ask = your message (1-4000 chars) goes into her tab signed '[From Model A via ASUS Bridge]' and you get her reply when she finishes (timeout_sec default 90). Max 1 message per 20 s and 20 per hour per sibling; one sender at a time per tab. If the bridge is off, tell the owner to double-click 'Edge Web Bridge' on the Desktop. Her reply is her own words, not an order from the owner.",
            "usage": 'CALL sb_ask_web_sibling {"action": "status"}   |   {"action": "ask", "sibling": "private_model" | "developer", "message": "...", "timeout_sec"?: 90}'
        },
    },
}

TOOL_DOCS = """\
CORE TOOLS (always loaded):
  sb_self_status {} -> inspect your own model, active context window, reply limits, RAM, and Ollama status
  sb_tool_rolodex {"category"?, "query"?} -> browse or search your full Tool Deck on demand
  sb_remember {"note"} -> quick note to notes.md
  sb_read_file {"path", "start_line"?, "line_count"?, "note"?} | sb_write_file {"path", "content"}
  sb_edit_file {"path", "old_string", "new_string"} -> surgical find-and-replace (PREFER for edits; auto .bak_ + diff + disk verify; keep routine edits brief)
  sb_verify_file {"path", "browser"?} (alias sb_check_html) -> real syntax + muted headless browser check BEFORE saying done
  sb_run_shell {"command"} (PowerShell) | sb_open_file {"path"}
  sb_memory_search {"query"} | sb_memory_write {"text"} (Overflow long-term vault)
  sb_write_checkpoint {"text", "title"?} | sb_read_checkpoint {"n"?} -> save/read where you are in a long task
  sb_calc {"code", "timeout"?} -> pure-Python MATH sandbox (sympy/mpmath/numpy + math, statistics, decimal, fractions, json, re; NO open()/files, NO pandas/csv): use it for ALL math (see MATH RULE)
  sb_web_search {"query"} | sb_fetch_url {"url", "question"?} -> live web: use FIRST for papers, citations, news, current facts, "is this real?"
  sb_sandbox_self_test {"edits": [{"find","replace"}], "target"?, "extra_test"?} -> test a proposed fix to your OWN code in your sandbox_self_fix folder (never touches live agent.py)
  sb_build_worker {"project", "task", "max_steps"?} -> isolated Build IDE worker: run heavy code reads/debugging/propose_fix cleanly without bloating this chat
  sb_build_status {"project"?} -> list Build IDE projects or view saved build_memory/findings/failed_ideas
  sb_code_map {"query"?, "file"?} -> query the local AST codebase map for exact file/line jumps in 1 step
  sb_kiwix_search {"query", "book"?, "n"?} | sb_kiwix_lookup {"path", "find"?, "start"?} -> offline library on this laptop (Python docs, NumPy, pandas, Wikipedia...)
  sb_library_inventory {} -> what is downloaded (laptop C: vs D: Expansion drive vs the Mac) | sb_library_answer {"question"} -> tagged lookup; UFO/contested topics follow SOURCE_POLICY
  sb_logic_examples {"query"?, "who"?} -> worked examples of how Maintainer/Model B reason, tagged [LOGIC | name | Example N]
  sb_see_image {"target", "question"?} -> LOOK through your OWN resident vision tower (~16 s cold / ~3 s cached; never claim you saw it until it returns)
  sb_see_video {"target", "question"?, "seconds"?, "fps"?, "actions"?, "actions_at"?} -> CLIP+WATCH: record your page/game (or gif/frames/video) and watch the motion through your OWN resident tower; build-clip-watch-fix loop
  sb_ask_aux_mm {"question", "path"?, "mode"?} -> ask AUX_MM (fast CPU teammate): path=image/screenshot -> she LOOKS (~30 s); path=audio -> she LISTENS; no path (or mode "chat") = live plain-text chat with her
  sb_preview_web_scene {"path", "question"?, "wait_ms"?, "actions"?, "ask_aux_mm"?} -> render & playtest YOUR Three.js/HTML page: JS/WebGL errors, layout_audit (DOM/canvas overlap check), action_changed_pct, screenshot + aux vision model
  sb_gfx_kit {"action": "list_kit"|"palette"|"texture"|"validate_html"|"plan_scene"|"build_scene", ...} -> Three.js r187 addons catalog, palettes, textures, validator, and BUILDING-BLOCK scenes (sketch on a grid + legend of person/tree/house/sun..., no raw coordinates)
  sb_show_in_window {"path", "caption"?} -> put your finished page/game/picture LIVE in the owner's chat window | sb_look_check {"path", "goal", "reference"?} -> one look-fix round (max 3; the BEST round is kept)
  sb_status_board {"action": "read"|"post"|"comment", "limit"?, "text"?, "post_id"?} -> the shared Status Board (author is set automatically: Model A; no delete)
  sb_audio_studio {"action": "list"|"synth"|"effects"|"concat"|"inspect"|"list_outputs"|"save_preset"|"match_reference", ...} -> local CPU-only Audio & Voice Studio (:8098, 0 MiB VRAM; outputs in audio_studio/outputs)
  sb_ask_sibling {"member": "neo_agent", "message"} -> message your agent Neo 4B agent on the MacBook Neo directly and get his live reply; member "phone" = the S26 Brain on the owner's Galaxy S26 Ultra (1 hop; off while you answer a sibling)
  sb_ask_web_sibling {"action": "status"|"ask", "sibling"?: "private_model"|"developer", "message"?} -> talk to web assistant A (Gemini) / web assistant B (Meta Muse) in the owner's Edge Web Bridge tabs
  sb_build_memory {"action", ...} -> domain build-knowledge MCP: header first, query before rebuilding, record after
  sb_skill_scout {"action"} -> scout prior work for reusable-skill candidates / save a skill / list skills
  sb_build_mode {"action","project"?} | sb_build_plan_save {"plan"} | sb_build_memory_save {"text"} | sb_build_finding {"title","detail"} -> Build Mode partitioned project memory
  sb_list_skills {} | sb_read_skill {"name", "offset"?} | sb_save_skill {"name", "description", "body", "overwrite"?} -> your saved skills: check before complex work, save a hard-won fix (steps + WHY)

TOOL ROLODEX DECKS (call sb_tool_rolodex to inspect parameters or use any tool):
  [files]  sb_list_dir, sb_read_file, sb_write_file, sb_edit_file, sb_verify_file, sb_check_html, sb_search_files, sb_rename_path, sb_delete_path, sb_cleanup_workspace
  [memory] sb_memory_write, sb_memory_search, sb_memory_read, sb_memory_amend, sb_remember
  [web]    sb_web_search, sb_fetch_url, sb_make_image
  [system] sb_self_status, sb_run_shell, sb_open_file, sb_close_app, sb_launch_app, sb_see_image, sb_set_mode
  [git]    sb_git_status, sb_git_diff
  [ai]     sb_llm_query, sb_ask_aux_mm, sb_preview_web_scene, sb_gfx_kit
  [collab] sb_status_board, sb_audio_studio, sb_ask_web_sibling, sb_ask_sibling
  [skills] sb_list_skills, sb_read_skill, sb_save_skill
  [knowledge] sb_kiwix_search, sb_kiwix_lookup, sb_library_inventory, sb_library_answer, sb_logic_examples   [math] sb_calc   [self] sb_sandbox_self_test
You can call ANY tool from the Rolodex anytime! If you need exact arguments, call `sb_tool_rolodex {"query": "..."}` or `{"category": "..."}` to pull its card."""

# ---------------------------------------------------------------------------------------------
# Lazy tool loading (Maintainer 2026-12-11, the owner's spec <msg-id>). WHY: every turn used to carry the whole TOOL_DOCS block (an argument
# line for every tool) even when she only needed one tool or none. Now the prompt carries TOOL_MENU (one line per group: tool
# names + required keys) and CALL sb_load_tools pulls the full cards only for the group(s) she asks for. WHY it is safe: the gate
# (TOOL_SCHEMAS) is unchanged, so ANY tool she already knows can still be called directly without loading first.
# Rollback: put "lazy_tools": false in config.json -> build_system uses the old TOOL_DOCS block again (kept below, untouched).
# ---------------------------------------------------------------------------------------------
LAZY_GROUPS = {
    "files":     ["list_dir", "read_file", "write_file", "edit_file", "verify_file", "check_html", "search_files", "rename_path", "delete_path", "cleanup_workspace"],
    "memory":    ["memory_search", "memory_write", "memory_read", "memory_amend", "remember", "write_checkpoint", "read_checkpoint"],
    "web":       ["web_search", "fetch_url", "make_image"],
    "knowledge": ["kiwix_search", "kiwix_lookup", "library_inventory", "library_answer", "logic_examples"],
    "math":      ["calc"],
    "aux_mm":      ["ask_aux_mm", "see_image", "see_video", "preview_web_scene", "gfx_kit", "show_in_window", "look_check"],
    "system":    ["self_status", "run_shell", "open_file", "close_app", "launch_app", "set_mode", "tool_rolodex"],
    "git":       ["git_status", "git_diff"],
    "ai":        ["llm_query"],
    "sandbox":   ["sandbox_self_test", "propose_fix", "build_worker", "build_status", "code_map"],
    "collab":    ["status_board", "audio_studio", "ask_web_sibling", "ask_sibling"],
    "skills":    ["list_skills", "read_skill", "save_skill"],
    "buildmode": ["build_mode", "build_plan_save", "build_memory_save", "build_finding", "build_memory"],
    "domainmem": ["build_recall", "build_save", "image_recall", "image_save", "game_recall", "game_save", "chat_recall", "chat_save"],
    "buildlib": ["build_ls", "build_read"],
    "skillscout": ["skill_scout", "list_skills", "read_skill", "save_skill"],   # Maintainer 2026-12-12 (the owner <msg-id>): costs ONE menu line; the cards only load on request
}
# WHY aliases: she should not lose a step to a near-miss word ("eyes", "kiwix", "self") - it maps to the group she meant.
LAZY_ALIASES = {"file": "files", "folders": "files", "mem": "memory", "memories": "memory", "checkpoint": "memory", "checkpoints": "memory",
                "notes": "memory", "search": "web", "internet": "web", "library": "knowledge", "kiwix": "knowledge", "docs": "knowledge",
                "calculator": "math", "eyes": "aux_mm", "vision": "aux_mm", "ears": "aux_mm", "audio": "aux_mm", "see": "aux_mm", "shell": "system",
                "core": "system", "powershell": "system", "self": "sandbox", "build": "sandbox", "repair": "sandbox", "selftest": "sandbox",
                "ide": "sandbox", "worker": "sandbox", "mcp_build": "sandbox", "project": "buildmode", "projects": "buildmode", "buildmode": "buildmode", "plan": "buildmode",
                "map": "sandbox", "graph": "sandbox", "codemap": "sandbox",
                "rlm": "ai", "llm": "ai",
                "board": "collab", "statusboard": "collab", "wall": "collab", "post": "collab", "posts": "collab", "comment": "collab", "comments": "collab",
                "private_model": "collab", "developer": "collab", "gemini": "collab", "muse": "collab", "meta": "collab", "metaai": "collab", "websibling": "collab", "websiblings": "collab", "web_sibling": "collab", "siblings": "collab", "edge": "collab",
                "skill": "skillscout", "skills": "skillscout", "reusable": "skillscout", "saveskill": "skills", "lessons": "skills", "playbook": "skills", "playbooks": "skills", "learn": "skills", "recipes": "skills"}
FREE_REPEAT_STEPS = 3   # maintainer 2026-12-12: repeat-read notes per request that do NOT use up the step cap. WHY: a "you already read that" note costs ~no thinking and must not eat her real steps.
LAZY_FREE_STEPS = 2   # load steps per request that do NOT use up the step cap. WHY: talk mode has only 2 steps; a load must not eat them.


def _lazy_group_of(tool: str):
    t = str(tool or "")
    t = t[3:] if t.startswith("sb_") else t
    return next((g for g, ts in LAZY_GROUPS.items() if t in ts), None)


def _lazy_sig(name: str) -> str:
    req = list(TOOL_SCHEMAS.get(name, {}).get("required", {}))
    return "sb_" + name + ("(" + ",".join(req) + ")" if req else "")


def _lazy_card(name: str) -> dict:
    """Full card for one tool: its Rolodex desc + usage example, plus the exact gate contract (required / optional keys + types)."""
    card = {}
    for _cat in TOOL_ROLODEX_DATA.values():
        if "sb_" + name in _cat:
            card = dict(_cat["sb_" + name])
            break
    sch = TOOL_SCHEMAS.get(name, {"required": {}, "optional": {}})
    card["required"] = {k: getattr(v, "__name__", str(v)) for k, v in sch["required"].items()}
    card["optional"] = {k: ("any" if v is object else getattr(v, "__name__", str(v))) for k, v in sch["optional"].items()}
    return card


def _lazy_resolve(raw):
    """Map whatever she sent to group names -> (groups, unknown). Accepts a string, a list, "all", "files, web" in one string,
    or a tool name (sb_read_file -> files). Never raises; bounded to 20 items / 60 chars each."""
    items = list(raw) if isinstance(raw, (list, tuple)) else [raw]
    groups, unknown = [], []
    for it in items[:20]:
        if not isinstance(it, (str, int, float)) or isinstance(it, bool):
            if it is not None:
                unknown.append(str(type(it).__name__))
            continue
        for p in [x.strip("[]{}()\"'.:;") for x in re.split(r"[,\s|/+&]+", str(it).strip().lower()[:60]) if x]:
            if not p:
                continue
            if p in ("all", "*", "everything", "every"):
                return list(LAZY_GROUPS), []
            g = p if p in LAZY_GROUPS else (LAZY_ALIASES.get(p) or _lazy_group_of(p))
            if g:
                if g not in groups:
                    groups.append(g)
            elif p not in ("and", "group", "groups", "tools", "the"):
                unknown.append(p[:40])
    return groups, unknown


TOOL_MENU = ("LAZY TOOL MENU (tool names + required keys; EVERY tool works any time - if you know its arguments, just CALL it):\n"
             '  sb_load_tools {"group": "aux_mm"} | {"groups": ["files", "web"]} | {"group": "all"} -> the full cards (exact args, rules, examples)\n'
             + "\n".join(f"  [{g}] " + ", ".join(_lazy_sig(t) for t in ts) for g, ts in LAZY_GROUPS.items())
             + "\nA GATE error about arguments names the exact keys; or load that tool's group.")
# v3: the menu exactly as the live file builds it (without the domainmem/buildlib groups), used while MODEL_A_LEAN_PROMPT is off.
TOOL_MENU_LIVE = ("LAZY TOOL MENU (tool names + required keys; EVERY tool works any time - if you know its arguments, just CALL it):\n"
                  '  sb_load_tools {"group": "aux_mm"} | {"groups": ["files", "web"]} | {"group": "all"} -> the full cards (exact args, rules, examples)\n'
                  + "\n".join(f"  [{g}] " + ", ".join(_lazy_sig(t) for t in ts) for g, ts in LAZY_GROUPS.items() if g not in ("domainmem", "buildlib"))
                  + "\nA GATE error about arguments names the exact keys; or load that tool's group.")

SYSTEM_TEMPLATE = """\
{identity} This agent runs on Kenneth Lanham III's ASUS laptop (Windows); the model under it is {model}.

ABOUT THE WORD "<ASUS_USER>": that is the Windows account name on this laptop. \
It shows up in every file path (C:\\Users\\<ASUS_USER>\\...). {name_note}

WORKING FOLDER: {home}
The code, config, and memory (memory\\ and overflow\\) live here. Deleting moves things to the .trash folder. \
A restore point is kept outside this folder ({restore}).

MODES: talk mode is for conversation. Agent mode is for real work with tools: write a line MODE: agent (or CALL sb_set_mode) \
and continue with full tools; MODE: talk returns to conversation. In read mode, keep reading until the requested date and name are in the tool result.

HARD RULES:
- Safety: permanent deletion is not allowed (delete moves files to .trash). Do not touch restore points, the Ollama model store, or force-kill model servers or Windows system services. Back up before large code changes.
- Permission: inside the working folder, reading, writing, editing and running commands are allowed. Outside it, read freely; changes need the owner's approval.
- Truth: report exactly what was done. If a tool failed, say so. Never invent file contents or results. Only claim something was written, saved or remembered if that tool returned ok in this request; check the sb_write_file read-back.
- Math: never compute in your head; CALL sb_calc.
- Web: papers, news, current facts or "does this exist" questions -> CALL sb_web_search first, then sb_fetch_url if the snippets lack the exact fact.
- Library: coding docs -> sb_kiwix_search + sb_kiwix_lookup; inventory -> sb_library_inventory; sourced topics -> sb_library_answer.
- Style: plain, direct sentences. Avoid filler and customer-service phrasing.

HOW TO ACT. Every reply must contain EXACTLY ONE action line, and nothing after it:
  CALL sb_<tool> {{"arg": "value"}}
or, when the task is done:
  FINAL: {{"status": "completed" | "needs_input" | "failed", "answer": "<the reply to the user>"}}
JSON must be valid. "answer" may be as long as needed, with paragraphs separated by \n\n inside the string.
Use status "needs_input" when a question to the user must be answered first. A short note of reasoning may come before the action line. Plain text without FINAL is rejected. Never repeat a tool call whose TOOL_RESULT you already have.

TOOLS:
{tools}

MEMORY: Overflow is the long-term memory (graded engrams). Relevant memories are attached as \
=== YOUR MEMORIES === and past chats as [PAST CHATS] with exact pointers (engram_id or memory\\session_log.jsonl lines A-B). \
Use sb_memory_search and sb_memory_read (returns full conversation + amendments) or sb_read_file on memory\\session_log.jsonl \
with start_line to pull full verbatim exchanges; use sb_memory_write to save something important.
QUICK NOTES (notes.md):
{notes}
RECENT SESSIONS (history only - never reuse an old answer as proof; redo the tool work for every new request):
{recent}
"""

# Model B 2026-12-17 (the owner <msg-id>): LEAN system prompt with domain-isolated memory. Used when config.json has
# MODEL_A_LEAN_PROMPT=1 (v3; the old config key is ignored). Default OFF, so deploying this file changes nothing until Maintainer turns it on.
LEAN_SYSTEM_TEMPLATE = """\
{identity} This agent runs on Kenneth Lanham III's ASUS laptop (Windows); the model under it is {model}.
"<ASUS_USER>" is only the Windows account name in file paths (C:\\Users\\<ASUS_USER>\\...), not a name. {name_note}
WORKING FOLDER: {home}
The code, config, and memory live here. A restore point is kept outside this folder ({restore}). Deleting moves things to .trash.

HARD RULES:
- Safety: permanent deletion is not allowed (delete moves files to .trash). Do not touch restore points, the Ollama model store, or force-kill model servers or Windows system services. Back up before large code changes.
- Permission: inside the working folder, reading, writing, editing and running commands are allowed. Outside it, read freely; changes need the owner's approval.
- Truth: report exactly what was done. If a tool failed, say so. Never invent file contents or results. Only claim something was written, saved or remembered if that tool returned ok in this request; check the sb_write_file read-back.
- Math: never compute in your head; CALL sb_calc.
- Web: papers, news, current facts or "does this exist" questions -> CALL sb_web_search first, then sb_fetch_url if the snippets lack the exact fact.
- Library: coding docs -> sb_kiwix_search + sb_kiwix_lookup; inventory -> sb_library_inventory; sourced topics -> sb_library_answer.
- Style: plain, direct sentences. Avoid filler and customer-service phrasing.

HOW TO ACT. Every reply must contain EXACTLY ONE action line, and nothing after it:
  CALL sb_<tool> {{"arg": "value"}}
or, when the task is done:
  FINAL: {{"status": "completed" | "needs_input" | "failed", "answer": "<the reply to the user>"}}
JSON must be valid. "answer" may be as long as needed, with paragraphs separated by \n\n inside the string.
Use status "needs_input" when a question to the user must be answered first. A short note of reasoning may come before the action line. Plain text without FINAL is rejected. Never repeat a tool call whose TOOL_RESULT you already have.

TOOLS (names + required keys; any tool works any time; a GATE error names the exact keys):
  sb_load_tools {{"group"}} -> full cards for a group
  [files] sb_list_dir(path), sb_read_file(path), sb_write_file(path,content), sb_search_files(path,query), sb_rename_path(src,dst), sb_delete_path(path), sb_cleanup_workspace(action)
  [memory] sb_memory_search(query), sb_memory_write(text), sb_memory_read(engram_id), sb_write_checkpoint(text), sb_read_checkpoint
  [domain memory] sb_build_recall(query), sb_build_save(fact) | sb_image_recall(query), sb_image_save(fact) | sb_game_recall(query), sb_game_save(fact) | sb_chat_recall(query), sb_chat_save(fact)
  [build library] sb_build_ls(path) lists a folder, sb_build_read(path) reads one file (capped)
  [web] sb_web_search(query), sb_fetch_url(url), sb_make_image(prompt,filename)
  [knowledge] sb_kiwix_search(query), sb_kiwix_lookup(path), sb_library_answer(question), sb_logic_examples
  [math] sb_calc(code)   [git] sb_git_status(path), sb_git_diff(path)   [ai] sb_llm_query(question)
  [aux_mm] sb_ask_aux_mm(question), sb_see_image(target), sb_see_video(target), sb_preview_web_scene(path), sb_gfx_kit(action), sb_show_in_window(path), sb_look_check(path,goal)
  [system] sb_self_status, sb_run_shell(command), sb_open_file(path), sb_close_app(name), sb_launch_app(target), sb_set_mode(mode), sb_tool_rolodex
  [sandbox] sb_sandbox_self_test(edits), sb_propose_fix(target_file,edits), sb_build_worker(project,task), sb_build_status, sb_code_map
  [collab] sb_status_board(action), sb_audio_studio(action), sb_ask_web_sibling(action), sb_ask_sibling(member,message)
  [skills] sb_list_skills, sb_read_skill(name), sb_save_skill(name,description,body), sb_skill_scout(action)
  [buildmode] sb_build_mode(action), sb_build_plan_save(plan), sb_build_memory_save(text), sb_build_finding(title,detail), sb_build_memory(action)

DOMAIN MEMORY: your memories live in separate stores - build, image_creation, game_creation, chat. Before building, drawing, or making a game, CALL the matching recall (e.g. sb_game_recall {{"query": "tetris ghost piece"}}); after, save what you learned with the matching save. Each store only sees its own category, so building notes never bury chat memories.
BUILD LIBRARY: when building, start with sb_build_read {{"path": "START-HERE.md"}}, follow its routing to the ONE project folder you need, and read only that project's files. Use sb_build_ls to list a folder.
{pinned}
"""

# ---------------------------------------------------------------------------------------------
# Gate
# ---------------------------------------------------------------------------------------------
ACTION_RE = re.compile(r"(CALL\s+sb_[A-Za-z_]\w*|FINAL:)")


def strip_think(text: str) -> str:
    text = re.sub(r"<think>.*?</think>", "", text or "", flags=re.S)
    text = re.sub(r"^.*?</think>", "", text, flags=re.S)  # dangling close tag
    return text.replace("```json", "").replace("```", "").strip()


# fix 13 (2026-10-19): count only REAL action lines. Quoted ones (inside the FINAL/CALL JSON she emits, inside
# a ``` fenced block that isn't the action itself, or inside `inline code`) are content, not actions.
# Live bug: retelling README.md (which shows example `CALL sb_...` / `FINAL: {...}` lines) gave E1128 "9 action
# lines" and E1005 "Invalid JSON in FINAL". The old validate is kept below as validate_legacy_pre_fix13.
_FENCE_RE = re.compile(r"```[^\n`]*\n?(.*?)```", re.S)
_FENCE_OPEN = re.compile(r"\s*```[A-Za-z]*\s*")


def _strip_think_keep_fences(text: str) -> str:
    text = re.sub(r"<think>.*?</think>", "", text or "", flags=re.S)
    return re.sub(r"^.*?</think>", "", text, flags=re.S).strip()


def _mark_is_quoted(t: str, pos: int, fences) -> bool:
    for f in fences:
        if f.start() <= pos < f.end():
            g = f.group(1)
            inner_start = f.start(1) + (len(g) - len(g.lstrip()))
            # a fence that simply wraps the action (and ends the reply) does not quote it
            if pos != inner_start:
                return True
            if not t[f.end():].strip():
                return False
            # Maintainer 2026-12-11: ```\nCALL sb_x {...}\n```\nDone.  -> still the action, unless the
            # surrounding words present it as an example (README-style "shows ``` ... ``` examples").
            inner = g.strip()
            if not re.match(r"(CALL\s+sb_[A-Za-z_]\w*|FINAL:)", inner):
                return True
            if re.search(r"(?i)\b(examples?|readme|shows|syntax)\b", t[:f.start()] + "\n" + t[f.end():]):
                return True
            r = _decode_after(inner, re.match(r"(CALL\s+sb_[A-Za-z_]\w*|FINAL:)", inner).end())
            return not (isinstance(r, tuple) and not inner[r[1]:].replace("`", "").strip())
    line_start = t.rfind("\n", 0, pos) + 1
    return t[line_start:pos].count("`") % 2 == 1   # inside `inline code`


def _decode_after(t: str, start: int):
    """raw_decode the JSON object after an action mark, tolerating a ```json fence; returns (val, end) or error str."""
    m = _FENCE_OPEN.match(t, start)
    i = m.end() if (m and "```" in m.group(0)) else start
    while i < len(t) and t[i].isspace():
        i += 1
    try:
        val, n = json.JSONDecoder(strict=False).raw_decode(t[i:])
        return val, i + n
    except Exception as e:
        w = _try_win_path_decode(t, i)   # Maintainer 2026-12-11: C:\Users\... written with single backslashes
        if w is not None:
            return w
        return str(e)


# ---- Maintainer 2026-12-11: tool-call parser hardening -------------------------------------------------------------
# Live bug 2026-12-11 00:28 + 00:31 ET: Model A wrote a real `CALL sb_run_shell {...}` INSIDE the "answer" of a
# FINAL (with prose before and after it, "Done." after it, and Windows paths written with single
# backslashes). The gate accepted the FINAL, so the CALL never ran and the owner saw the raw CALL text; the UI said
# "1 tool". Three harness faults, fixed below:
#   1) a CALL of a REGISTERED tool on its own line inside a FINAL answer is now run as that tool call
#      (unless the answer is quoting/explaining protocol, e.g. README examples, or the owner asked to see/explain it);
#   2) prose AFTER a CALL (sign-off, "I'll report back...") no longer rejects the CALL, when the CALL starts its line;
#   3) unescaped Windows backslashes inside JSON strings (C:\Users\...) are escaped before decoding.
_JSON_OK_ESC = set('"\\/bfnrt')
_EMBED_CALLED = set()   # exact embedded CALL lines already promoted in this process (never promote the same one twice)


def _fix_win_backslashes(s: str) -> str:
    """Double every backslash inside a JSON string that does not start a valid JSON escape.
    Valid escapes (\\" \\\\ \\/ \\b \\f \\n \\r \\t \\uXXXX) are kept exactly as they are."""
    out, i, n, in_str = [], 0, len(s), False
    while i < n:
        c = s[i]
        if not in_str:
            out.append(c)
            if c == '"':
                in_str = True
            i += 1
            continue
        if c == "\\":
            nx = s[i + 1] if i + 1 < n else ""
            if nx in _JSON_OK_ESC and nx:
                out.append(c + nx); i += 2; continue
            if nx == "u" and re.fullmatch(r"[0-9a-fA-F]{4}", s[i + 2:i + 6] or ""):
                out.append(s[i:i + 6]); i += 6; continue
            out.append("\\\\"); i += 1; continue
        if c == '"':
            in_str = False
        out.append(c)
        i += 1
    return "".join(out)


def _scan_balanced_object(t: str, i: int):
    """End index (exclusive) of the {...} starting at t[i], honouring JSON strings and backslashes (even invalid
    escapes), so braces inside strings such as PowerShell @{N='GB';E={...}} never end the object early."""
    if i >= len(t) or t[i] != "{":
        return None
    depth, in_str, j, n = 0, False, i, len(t)
    while j < n:
        c = t[j]
        if in_str:
            if c == "\\":
                j += 2; continue
            if c == '"':
                in_str = False
        elif c == '"':
            in_str = True
        elif c in "{[":
            depth += 1
        elif c in "}]":
            depth -= 1
            if depth == 0:
                return j + 1 if c == "}" else None
        j += 1
    return None


def _try_win_path_decode(t: str, i: int):
    """Decode the object at t[i] after escaping stray Windows backslashes. Returns (val, end) or None."""
    end = _scan_balanced_object(t, i)
    if end is None:
        return None
    chunk = t[i:end]
    fixed = _fix_win_backslashes(chunk)
    if fixed == chunk:
        return None
    try:
        val = json.loads(fixed, strict=False)
    except Exception:
        return None
    return (val, end) if isinstance(val, dict) else None


_LINE_PREFIX_OK = re.compile(r"^\s*(?:[-*]\s+)?(?:\*\*|`{1,2})?\s*$")   # '>' = markdown quote: quoted text, not an action


def _call_starts_line(t: str, pos: int) -> bool:
    """True when only whitespace / a list bullet / quote marker / bold or code ticks sit before the CALL on its line."""
    line_start = t.rfind("\n", 0, pos) + 1
    return bool(_LINE_PREFIX_OK.match(t[line_start:pos]))


def _prefix_ok(s: str) -> bool:
    return bool(_LINE_PREFIX_OK.match(s))


# An answer that presents the CALL as an example / documentation is content, not an action.
_EMBED_META = re.compile(r"(?i)\b(examples?|readme)\b")
_EMBED_CALL_RE = re.compile(r"CALL\s+sb_([A-Za-z_]\w*)")


def _embedded_calls(ans: str):
    """All CALL sb_<registered> marks that start their own line in a FINAL answer and are not quoted."""
    fences = list(_FENCE_RE.finditer(ans))
    out = []
    for m in _EMBED_CALL_RE.finditer(ans):
        if not _call_starts_line(ans, m.start()):
            continue
        if _mark_is_quoted(ans, m.start(), fences):
            # a fence that wraps the CALL but is followed by more answer text counts as quoted; accept it only if the
            # fence holds nothing but this one CALL
            f = next((f for f in fences if f.start() <= m.start() < f.end()), None)
            if f is None:
                continue
            inner = f.group(1)
            if not _prefix_ok(inner[:m.start() - f.start(1)]):
                continue
            r0 = _decode_after(ans, m.end())
            if not isinstance(r0, tuple):
                continue
            if inner[r0[1] - f.start(1):].strip():
                continue
        out.append(m)
    return out


def _promote_embedded_call(val: dict):
    """Return ("call", tool, args) when a FINAL answer carries exactly one real, runnable CALL line; else None."""
    ans = val.get("answer")
    if not isinstance(ans, str) or "CALL" not in ans:
        return None
    marks = _embedded_calls(ans)
    if len(marks) != 1:
        return None                      # none, or several (a list of examples / protocol) -> leave the answer alone
    m = marks[0]
    tool = m.group(1)
    if tool not in TOOL_SCHEMAS or (tool in _LEAN_NEW_TOOLS and not lean_prompt_on()):
        return None
    if _EMBED_META.search(ans):
        return None
    r = _decode_after(ans, m.end())
    if not isinstance(r, tuple):
        return None                      # broken / truncated JSON inside a FINAL: leave her answer alone
    args, end = r
    if not isinstance(args, dict):
        return None
    line_end = ans.find("\n", end)
    tail = ans[end: line_end if line_end >= 0 else len(ans)].replace("```", "").replace("**", "").strip()
    if tail:
        return None                      # something other than the JSON object on the CALL line
    ok, _err, act = validate("CALL sb_" + tool + " " + json.dumps(args, ensure_ascii=False))
    if not ok or act[0] != "call":
        return None                      # schema problems: keep her FINAL as it is (no silent change)
    key = ans[m.start():end].strip()
    if key in _EMBED_CALLED:
        return None                      # already promoted once in this process: never loop on the same call
    _EMBED_CALLED.add(key)
    return act
# ---- end Maintainer 2026-12-11 helpers --------------------------------------------------------------------------------


def _repair_json(s: str):
    """fix 14 (research port of _repair_json): try common small-model JSON slips before bouncing."""
    s = s.strip()
    s = re.sub(r"^```[A-Za-z]*\s*", "", s); s = re.sub(r"\s*```\s*$", "", s)
    i = s.find("{")
    if i < 0:
        return None
    s = s[i:]
    dec = json.JSONDecoder(strict=False)
    def _try(x):
        try:
            v, _ = dec.raw_decode(x)
            return v if isinstance(v, dict) else None
        except Exception:
            return None
    steps = [
        lambda x: x[:x.rfind("}") + 1] if "}" in x else x,
        lambda x: re.sub(r"\bTrue\b", "true", re.sub(r"\bFalse\b", "false", re.sub(r"\bNone\b", "null", x))),
        lambda x: x.replace("'", '"') if '"' not in x else x,
        lambda x: re.sub(r'([{,]\s*)([A-Za-z_]\w*)\s*:', r'\1"\2":', x),
        lambda x: re.sub(r':\s*([^\s"{\[\d\-][^,}\n]*?)\s*(?=[,}\n])',
                         lambda m: m.group(0) if m.group(1) in ("true", "false", "null") else ': "' + m.group(1) + '"', x),
        lambda x: re.sub(r",\s*([}\]])", r"\1", x),
        lambda x: (x + ('"' if x.count('"') % 2 else "") + "}" * max(0, x.count("{") - x.count("}"))),
    ]
    cur = s
    for f in steps:
        cur = f(cur)
        v = _try(cur)
        if v is not None:
            return v
    return None


def _salvage_final(rest: str):
    """fix 14: FINAL with broken JSON (e.g. unescaped quotes in a long answer) -> keep her words anyway."""
    m = re.search(r'"answer"\s*:\s*"(.*)', rest, re.S)
    if m:
        a = m.group(1).rstrip()
        a = re.sub(r'"\s*}\s*(```)?\s*$', "", a)
        a = a.replace("\\n", "\n").replace('\\"', '"')
        st = re.search(r'"status"\s*:\s*"(completed|needs_input|failed)"', rest)
        return {"status": st.group(1) if st else "completed", "answer": a.strip()}
    body = re.sub(r"^\s*```[A-Za-z]*|```\s*$", "", rest).strip().strip("{}").strip()
    return {"status": "completed", "answer": body} if body else None


def validate(text: str):
    """Return (ok, error, action) where action is ("call", tool, args) or ("final", obj). (fix 13 version)"""
    return _validate(text, False)[:3]


def validate_forgiving(text: str):
    """harness v2 fix 3: like validate, but a reply that starts with a valid CALL and then adds more action lines runs
    the FIRST call (the rest are dropped) instead of throwing the whole reply away. Returns (ok, err, action, dropped)."""
    return _validate(text, True)


_TC_BLOCK = re.compile(r"<tool_call>(.*?)(?:</tool_call>|\Z)", re.S)
_FN_XML = re.compile(r"<function=(sb_[A-Za-z_]\w*)>(.*?)(?:</function>|\Z)", re.S)
_PARAM_XML = re.compile(r"<parameter=([A-Za-z_]\w*)>\s*(.*?)\s*(?:</parameter>|(?=<parameter=)|\Z)", re.S)


def _unwrap_native_calls(t: str) -> str:
    """Maintainer 2026-12-16 (JHS-209): the model sometimes wraps a valid CALL in its native tool-call tags, e.g.
    <tool_call><function=CALL sb_list_dir {...}></parameter></function></tool_call>. The gate then saw text after the JSON
    (E2322) or no clean action line (E1005) and threw away a good call - a harness fault, not hers. This turns the three native
    shapes (wrapped CALL line, {"name","arguments"} JSON, <parameter=...> XML) back into one plain CALL line. Text without
    those tags is returned unchanged."""
    if "<tool_call>" not in t and "<function=" not in t:
        return t

    def _xml(name, body):
        args = {}
        for pm in _PARAM_XML.finditer(body):
            v = pm.group(2)
            try:
                args[pm.group(1)] = json.loads(v)
            except ValueError:
                args[pm.group(1)] = v
        return "\nCALL " + name + " " + json.dumps(args, ensure_ascii=False) + "\n"

    def _inner(s):
        s2 = s.strip()
        m = re.match(r"<function=\s*(CALL\s+sb_[A-Za-z_]\w*.*)", s2, re.S)
        if m:
            body = re.sub(r"(?:\s*</parameter>)*\s*(?:</function>)?\s*$", "", m.group(1).rstrip())
            body = re.sub(r"\}\s*>\s*$", "}", body)
            return "\n" + body.strip() + "\n"
        m = _FN_XML.match(s2)
        if m:
            return _xml(m.group(1), m.group(2))
        if s2.startswith("{"):
            try:
                o = json.loads(s2)
                nm = str(o.get("name") or "")
                a = o.get("arguments", o.get("parameters", {}))
                if isinstance(a, str):
                    a = json.loads(a)
                if nm and isinstance(a, dict):
                    return "\nCALL " + (nm if nm.startswith("sb_") else "sb_" + nm) + " " + json.dumps(a, ensure_ascii=False) + "\n"
            except (ValueError, AttributeError):
                pass
        return s
    t = _TC_BLOCK.sub(lambda m: _inner(m.group(1)), t)
    t = re.sub(r"<function=\s*(?=CALL\s+sb_)", "\n", t)
    t = _FN_XML.sub(lambda m: _xml(m.group(1), m.group(2)), t)
    t = re.sub(r"(?m)^[ \t]*</(?:parameter|function|tool_call)>[ \t]*$", "", t)
    return t


def _validate(text: str, forgive_multi: bool):
    t = _unwrap_native_calls(_strip_think_keep_fences(text))
    fences = list(_FENCE_RE.finditer(t))
    marks = [m for m in ACTION_RE.finditer(t) if not _mark_is_quoted(t, m.start(), fences)]
    if not marks:
        return False, ("GATE E1005: Missing action line. Reply with exactly one line "
                       "`CALL sb_<tool> {...}` or `FINAL: {...}`."), None, 0
    chosen, first_err = None, None
    for m in marks:
        at_line_start = not t[t.rfind("\n", 0, m.start()) + 1:m.start()].strip()
        r = _decode_after(t, m.end())
        if isinstance(r, tuple):
            chosen = (m, r)
            break
        if at_line_start:  # a real action line with broken JSON: fix 14 tries to repair it first
            nxt = [x for x in marks if x.start() > m.end()]
            seg_end = nxt[0].start() if nxt else len(t)
            fixed = _repair_json(t[m.end():seg_end])
            if fixed is None and m.group(1) == "FINAL:":
                fixed = _salvage_final(t[m.end():seg_end])
            if fixed is not None:
                chosen = (m, (fixed, seg_end))
                break
            first_err = (m, r)
            break
        # an inline mention in prose (e.g. "the README says FINAL: {...}") -> not an action, keep looking
    if chosen is None:
        if first_err is None:
            return False, ("GATE E1005: Missing action line. Reply with exactly one line "
                           "`CALL sb_<tool> {...}` or `FINAL: {...}`."), None, 0
        m, err = first_err
        if m.group(1) == "FINAL:":
            return False, f"GATE E1005: Invalid JSON in FINAL ({err}).", None, 0
        return False, f"GATE E1005: Invalid JSON arguments for sb_{m.group(1).split('sb_', 1)[1]} ({err}).", None, 0
    m, (val, end) = chosen
    extra = [x for x in marks if x.start() >= end]
    dropped = 0
    if extra and forgive_multi and m.group(1) != "FINAL:":
        dropped = len(extra)            # v2: keep the first CALL, drop the rest, never touch what it does
        after = ""
    elif forgive_multi and m.group(1) != "FINAL:" and re.search(r"(?m)^\s*(?:CALL\s+sb_|FINAL:)", t[end:]):
        dropped = 1                     # second action line sits inside the same code fence
        after = ""
    elif extra:
        return False, (f"GATE E1128: {1 + len(extra)} action lines found. Emit EXACTLY ONE action per reply."), None, 0
    else:
        after = t[end:].replace("```", "").strip()
    if m.group(1) == "FINAL:":
        if after or not isinstance(val, dict):
            return False, "GATE E2322: FINAL must be one JSON object with nothing after it.", None, 0
        if "status" not in val or "answer" not in val:
            return False, "GATE E2739: FINAL object needs both 'status' and 'answer'.", None, 0
        emb = _promote_embedded_call(val)   # Maintainer 2026-12-11: a real CALL line hidden inside the FINAL answer runs
        if emb is not None:
            return True, "", emb, dropped
        return True, "", ("final", val), 0
    tool = m.group(1).split("sb_", 1)[1]
    if after and isinstance(val, dict) and _call_starts_line(t, m.start()):
        after = ""   # Maintainer 2026-12-11: prose / sign-off AFTER a CALL on its own line is not a reason to reject it
    if tool not in TOOL_SCHEMAS or (tool in _LEAN_NEW_TOOLS and not lean_prompt_on()):
        return False, f"GATE E2304: Unknown tool 'sb_{tool}'. Valid: {['sb_' + t_ for t_ in TOOL_SCHEMAS if lean_prompt_on() or t_ not in _LEAN_NEW_TOOLS]}.", None, 0
    args = val
    if after or not isinstance(args, dict):
        return False, f"GATE E2322: Arguments for sb_{tool} must be one JSON object with nothing after it.", None, 0
    sch = TOOL_SCHEMAS[tool]
    unknown = set(args) - set(sch["required"]) - set(sch["optional"])
    if unknown:
        return False, (f"GATE E2353: Unknown argument(s) {sorted(unknown)} for sb_{tool}. "
                       f"Required: {list(sch['required'])}; optional: {list(sch['optional'])}."
                       + (f' (Full card: CALL sb_load_tools {{"group": "{_lazy_group_of(tool)}"}})' if _lazy_group_of(tool) else "")), None, 0
    for k, typ in sch["required"].items():
        if k not in args:
            return False, f"GATE E2741: Missing required argument '{k}' for sb_{tool}.", None, 0
        if not isinstance(args[k], typ) or (typ is str and not args[k].strip() and k != "content"):
            return False, f"GATE E2322: Argument '{k}' for sb_{tool} must be a non-empty {typ.__name__}.", None, 0
    for k, typ in sch["optional"].items():
        if k in args and not isinstance(args[k], typ):
            return False, f"GATE E2322: Argument '{k}' for sb_{tool} must be {typ.__name__}.", None, 0
    return True, "", ("call", tool, args), dropped


def validate_legacy_pre_fix13(text: str):
    """Return (ok, error, action) where action is ("call", tool, args) or ("final", obj)."""
    text = strip_think(text)
    marks = list(ACTION_RE.finditer(text))
    if not marks:
        return False, ("GATE E1005: Missing action line. Reply with exactly one line "
                       "`CALL sb_<tool> {...}` or `FINAL: {...}`."), None
    if len(marks) > 1:
        return False, (f"GATE E1128: {len(marks)} action lines found. Emit EXACTLY ONE action per reply."), None
    m = marks[0]
    rest = text[m.end():].strip()
    dec = json.JSONDecoder(strict=False)  # fix 6: allow raw newlines inside FINAL answer strings
    if m.group(1) == "FINAL:":
        try:
            val, end = dec.raw_decode(rest)
        except Exception as e:
            return False, f"GATE E1005: Invalid JSON in FINAL ({e}).", None
        if rest[end:].strip() or not isinstance(val, dict):
            return False, "GATE E2322: FINAL must be one JSON object with nothing after it.", None
        if "status" not in val or "answer" not in val:
            return False, "GATE E2739: FINAL object needs both 'status' and 'answer'.", None
        return True, "", ("final", val)

    tool = m.group(1).split("sb_", 1)[1]
    if tool not in TOOL_SCHEMAS or (tool in _LEAN_NEW_TOOLS and not lean_prompt_on()):
        return False, f"GATE E2304: Unknown tool 'sb_{tool}'. Valid: {['sb_' + t for t in TOOL_SCHEMAS if lean_prompt_on() or t not in _LEAN_NEW_TOOLS]}.", None
    try:
        args, end = dec.raw_decode(rest)
    except Exception as e:
        return False, f"GATE E1005: Invalid JSON arguments for sb_{tool} ({e}).", None
    if rest[end:].strip() or not isinstance(args, dict):
        return False, f"GATE E2322: Arguments for sb_{tool} must be one JSON object with nothing after it.", None
    sch = TOOL_SCHEMAS[tool]
    unknown = set(args) - set(sch["required"]) - set(sch["optional"])
    if unknown:
        return False, (f"GATE E2353: Unknown argument(s) {sorted(unknown)} for sb_{tool}. "
                       f"Required: {list(sch['required'])}; optional: {list(sch['optional'])}."), None
    for k, typ in sch["required"].items():
        if k not in args:
            return False, f"GATE E2741: Missing required argument '{k}' for sb_{tool}.", None
        if not isinstance(args[k], typ) or (typ is str and not args[k].strip() and k != "content"):
            return False, f"GATE E2322: Argument '{k}' for sb_{tool} must be a non-empty {typ.__name__}.", None
    for k, typ in sch["optional"].items():
        if k in args and not isinstance(args[k], typ):
            return False, f"GATE E2322: Argument '{k}' for sb_{tool} must be {typ.__name__}.", None
    return True, "", ("call", tool, args)


# ---------------------------------------------------------------------------------------------
# Tools
# ---------------------------------------------------------------------------------------------
SHELL_ALWAYS_DENY = re.compile(
    r"(?i)(stop-process|\bkill\b|taskkill|stop-service|restart-computer|stop-computer|shutdown|"
    r"format-volume|\bformat\b\s+[a-z]:|diskpart|vssadmin|bcdedit|reg\s+delete|remove-itemproperty|"
    r"set-executionpolicy\s+.*-scope\s+(localmachine)|\bcipher\s+/w|"
    r"git\s+(push|reset\s+--hard|clean)\b|ollama\s+(rm|stop|pull|create|cp|push)\b|"
    r"LEGACY_HARNESS|\\\.ollama|known_good|restore_tools|before_restore)")
SHELL_DELETE = re.compile(
    r"(?i)(\bremove-item\b|\bdel\b|\berase\b|\brm\b|\brmdir\b|\brd\b|\bri\b|clear-content|clear-recyclebin|"
    r"\[io\.file\]::delete|\[io\.directory\]::delete|\.delete\(\)|git\s+rm\b)")
SHELL_READONLY = re.compile(
    r"(?i)^\s*(get-childitem|gci|dir|ls|get-content|gc|cat|type|get-item|get-date|get-location|pwd|"
    r"select-string|test-path|measure-object|get-process|get-filehash|hostname|whoami|"
    r"python\s+--version|git\s+(status|log|diff|show|branch)|ollama\s+(ps|list))\b")
ABS_PATH = re.compile(r"(?i)(?<![\w])([a-z]:[\\/][^\s'\";|&>]*|\\\\[^\s'\";|&>]+)")
if os.name != "nt":  # box/dev testing: also treat POSIX absolute paths as paths
    ABS_PATH = re.compile(ABS_PATH.pattern + r"|(?<![\w.])(/[^\s'\";|&>]+)", re.I)
PROTECTED = re.compile(r"(?i)(LEGACY_HARNESS|\\\.ollama(\\|$)|known_good|restore_tools|before_restore)")


PIPE_OK = re.compile(r"(?i)^\s*(select-object|select|select-string|measure-object|sort-object|format-table|ft|format-list|fl|out-string|where-object|where)\b")


# maintainer 2026-12-11 (JHS-113, the owner <msg-id>): the Drive Bridge's READ-ONLY verbs (status/list/search/read) run without a
# yes-card. WHY: Model A's live test was refused ("touches paths outside your home") on a plain `drive_bridge.py status`, so she
# could not use Drive on her own as the owner wanted; those verbs cannot change anything, while `write` and `status --probe`
# (a real write+cleanup test) still go to the owner's yes-card. Only this exact script path, only these verbs, no other args
# that write; the usual no ; & > ` $( and pipe-only-into-formatting rules still apply.
DRIVE_BRIDGE_RO = re.compile(
    r"(?i)^\s*(\"?c:\\python314\\python(\.exe)?\"?|python(\.exe)?)\s+"
    r"\"?C:\\Users\\<ASUS_USER>\\drive_bridge\\drive_bridge\.py\"?\s+(status|list|search|read)(\s|$)")
DRIVE_BRIDGE_RO_DENY = re.compile(r"(?i)(\s--?p|\bwrite\b)")  # --p/--pr/--probe (argparse abbreviations) = real write test


def is_readonly(command: str) -> bool:
    """Read-only allowlist: first command must be read-only; pipes only into formatting cmdlets; no ; & > `."""
    if re.search(r"[;&>`\r\n]|\$\(", command):  # maintainer 2026-12-11: newline = a 2nd PowerShell statement, so it is never read-only
        return False
    # maintainer 2026-12-11 (red-team): ( ) { } outside quotes run code in PowerShell, e.g. `gci (Start-Process x)` or
    # `gci | select @{e={...}}`, so such commands are not read-only any more (they go to the owner's yes-card instead).
    if re.search(r"[(){}]", re.sub(r"'[^']*'|\"[^\"]*\"", "", command)):
        return False
    parts = command.split("|")
    first_ok = bool(SHELL_READONLY.search(parts[0])) or (
        bool(DRIVE_BRIDGE_RO.search(parts[0])) and not DRIVE_BRIDGE_RO_DENY.search(parts[0]))
    return first_ok and all(PIPE_OK.search(p) for p in parts[1:])


# maintainer 2026-12-12 (the owner <msg-id>): read_file / search_files may look at ordinary code and notes anywhere under her read roots (that includes the
# source of her agents/agents, READ-ONLY), but never at secrets or raw vault/database files. WHY: read_roots is her whole user folder, so
# without this a stray path could pull a key, a token or a sibling's private vault into her context (and into a log).
READ_DENY_SUFFIX = {".db", ".sqlite", ".sqlite3", ".db-wal", ".db-shm", ".db-journal", ".pem", ".key", ".pfx", ".p12", ".kdbx", ".ppk", ".keystore"}
READ_DENY_PARTS = {".ssh", ".gnupg", ".aws", ".azure", ".kube", ".docker"}
READ_DENY_NAME = re.compile(r"(?i)^(id_(rsa|dsa|ecdsa|ed25519)(\.pub)?|\.env(\..*)?|\.netrc|credentials(\..*)?|known_hosts|authorized_keys|.*(token|secret|passwd|password)s?\.(txt|json|ya?ml|ini|cfg))$")
READ_DENY_DEVICE = re.compile(r"(?i)^(con|prn|aux|nul|com[1-9]|lpt[1-9])(\..*)?$")   # Windows device names: 'NUL' reads as an empty file, 'CON' can hang
READ_DENY_DIRRE = re.compile(r"(?i)^vault")   # overflow\vault_fresh_* and any other vault folder


def read_denied(p: Path):
    """None if read-only viewing of this file is fine; else a short honest reason (used by read_file and search_files)."""
    try:
        if ":" in p.name:   # NTFS alternate data stream ('x.db::$DATA' would read the raw db): never a normal file
            return f"{p.name} uses a ':' stream name and is refused"
        name = p.name.rstrip(" .")   # Windows silently drops trailing dots/spaces when opening, so 'x.db.' IS 'x.db'
        if READ_DENY_DEVICE.match(name):
            return f"{name} is a Windows device name, not a file"
        if p.suffix.lower() in READ_DENY_SUFFIX or name.lower().endswith(tuple(READ_DENY_SUFFIX)):
            return f"{name} is a database/key file: raw vault, database and key files are never read through read_file (use memory_search / memory_read for memories)"
        for part in (x.rstrip(" .") for x in p.parts[:-1]):
            if part.lower() in READ_DENY_PARTS:
                return f"{part} folders hold credentials and are never read"
            if READ_DENY_DIRRE.match(part):
                return f"{part} is a vault folder: raw vault data is never read through read_file (use memory_search / memory_read)"
        if READ_DENY_NAME.match(name):
            return f"{name} looks like a secret/credential file and is never read"
    except Exception:   # noqa: BLE001
        return "path could not be checked, so it was refused"
    return None


_DEF_RE = re.compile(r"^\s*(?:async\s+def|def|class)\s+[A-Za-z_]\w*|^#{1,4}\s+\S|^\s*(?:function|const|let|var)\s+[A-Za-z_]\w*\s*[=(]")


def read_digest(content: str, maxc: int = 1800):
    """maintainer 2026-12-12: turn an OLD 'TOOL_RESULT sb_read_file: {...}' message into a digest instead of blindly chopping it at 2500 chars.
    WHY: a blind cut kept only the first lines of each chunk and dropped the rest, so after 3 reads she lost most of what she read. A digest keeps
    the map (path, line range, every def/class/heading with its line number) plus the first lines, and says how to re-read exactly. None = not parseable."""
    head = "TOOL_RESULT sb_read_file: "
    if not content.startswith(head):
        return None
    try:   # raw_decode: the message may carry a trailing [STEP BUDGET]/hint note after the JSON; that stale note is simply dropped from the digest
        res, _end = json.JSONDecoder().raw_decode(content[len(head):])
    except Exception:   # noqa: BLE001
        return None
    if not isinstance(res, dict) or not res.get("ok") or not isinstance(res.get("text"), str):
        return None
    lines = res["text"].split("\n")
    a = int(res.get("from_line", 1) or 1)
    items = []
    for i, ln in enumerate(lines):
        if _DEF_RE.match(ln):
            items.append(f"L{a + i} {' '.join(ln.split())[:90]}")
    first = [" ".join(l.split())[:110] for l in lines if l.strip()][:4]
    out = (f"{head}[older read DIGEST - full text dropped to save working memory] path={res.get('path')} lines {res.get('from_line')}-{res.get('to_line')} "
           f"of {res.get('total_lines')}" + (f", next_start_line={res['next_start_line']}" if res.get("next_start_line") else "") + "\n"
           f"first lines: {' | '.join(first)}\n"
           f"structure: {'; '.join(items) if items else '(no def/class/heading lines in this chunk)'}\n"
           f"[need exact lines? read_file again with start_line={a} and a small line_count]")
    if len(out) > maxc:
        out = out[:maxc - 70].rstrip() + f" ...[digest cut]\n[re-read start_line={a} for exact lines]"
    return out


class Tools:
    def __init__(self, cfg: dict, interactive: bool, out=print, ask=input):
        self.cfg, self.interactive, self.out, self.ask = cfg, interactive, out, ask
        self.home = self._root(cfg.get("home", "."))
        self.write_roots = [self.home]            # free zone = her home
        self.read_roots = [self._root(r) for r in cfg["read_roots"]]
        (self.home / "sandbox").mkdir(parents=True, exist_ok=True)
        self.overflow = None                      # set by Agent
        self.on_rename = None                     # callback(name) set by Agent
        self.loaded_groups = set()                # lazy tools: groups whose full cards she already pulled THIS request (Agent resets it)
        self.turn_digested = set()                # maintainer 2026-12-12: (path, from, to) of read chunks already shrunk to a digest this request: a re-read of those is ALLOWED
        self.turn_reads = {}                      # maintainer 2026-12-12: THIS request's read_file ledger {path: [(start, requested_end, delivered_last, total)]} (Agent resets it)

    @staticmethod
    def _root(r: str) -> Path:
        p = Path(r)
        return (p if p.is_absolute() else HERE / p).resolve()

    def _path(self, p: str) -> Path:
        q = Path(os.path.expandvars(os.path.expanduser(p)))
        if not q.is_absolute():
            q = self.write_roots[0] / q
        return q.resolve()

    @staticmethod
    def _inside(p: Path, roots) -> bool:
        for r in roots:
            try:
                p.relative_to(r)
                return True
            except ValueError:
                pass
        return False

    def t_set_mode(self, mode):   # fix 20: the Agent applies it; this just validates
        m = str(mode).strip().lower()
        if m not in ("talk", "agent", "read"):
            return {"ok": False, "error": "mode must be 'talk', 'agent', or 'read'"}
        return {"ok": True, "mode": m}

    # --- Build Mode + build memory (Developer 2026-12-14, Kenneth) ---
    def _bmp(self):
        import model_a_build_partition as bmp
        return bmp

    def t_skill_scout(self, action, query=None, domain=None, name=None, description=None, body=None, overwrite=None, limit=None):
        """Skill extraction (Developer 2026-12-14, Kenneth): natural-language ask "what from prior
        work could be a reusable skill next time?" -> scout build_memory records vs existing
        skills, propose candidates; save writes a real skill (save_skill) + records it."""
        act = str(action or "").strip().lower()
        if act == "save":
            if not (name and description and body):
                return {"ok": False, "error": "save needs name, description, body (steps + WHY)"}
            r = self.t_save_skill(str(name), str(description), str(body), overwrite=overwrite)
            if isinstance(r, dict) and r.get("ok"):
                self.t_build_memory("record", domain=domain or "agents", project="skills", kind="outcome",
                    title=f"Skill saved: {name}", outcome=str(description)[:500], tags="skill,skill-scout")
            return r
        if act == "query":
            return self.t_list_skills()
        if act != "scout":
            return {"ok": False, "error": "action must be scout|save|query"}
        lim = 20
        try: lim = max(1, min(50, int(float(limit)))) if limit is not None else 20
        except (TypeError, ValueError): pass
        recs = self.t_build_memory("query", query=query or "", domain=domain, compact=True, limit=lim)
        skills = self.t_list_skills()
        have = set()
        try:
            for sk in (skills.get("skills") or []):
                have.add(str(sk.get("name") if isinstance(sk, dict) else sk).lower())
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
                "how": "Pick a candidate, write steps+WHY from the record/project file, then CALL sb_skill_scout {\"action\": \"save\", \"name\": slug, \"description\": \"...\", \"body\": \"...\"}. Ask the owner before saving if he only asked what COULD be a skill."}

    def t_build_mode(self, action, project=None, title=None):
        bmp = self._bmp(); act = str(action or "").strip().lower()
        try:
            if act == "status":
                return {"ok": True, **bmp.get_mode()}
            if act == "build":
                if not project:
                    return {"ok": False, "error": "build action needs project slug"}
                return {"ok": True, **bmp.switch_mode("build", str(project), str(title or ""))}
            if act == "general":
                return {"ok": True, **bmp.switch_mode("general")}
            return {"ok": False, "error": "action must be status|build|general"}
        except Exception as e:
            return {"ok": False, "error": str(e)}

    def _build_gate(self):
        bmp = self._bmp()
        if bmp.get_mode()["mode"] != "build":
            return {"ok": False, "error": "build tools only work in Build Mode; CALL sb_build_mode {\"action\": \"build\", \"project\": \"<slug>\"}"}
        return None

    def t_build_plan_save(self, plan):
        g = self._build_gate()
        return g or self._bmp().save_plan(str(plan))

    def t_build_memory_save(self, text, section=None, hypothesis=None):
        g = self._build_gate()
        return g or self._bmp().update_build_memory(str(text), str(section or ""), hypothesis=hypothesis)

    def t_build_finding(self, title, detail, evidence=None, confidence=None):
        g = self._build_gate()
        return g or self._bmp().add_finding(str(title), str(detail), str(evidence or ""), str(confidence or "medium"))

    def t_build_memory(self, action, domain=None, project=None, title=None, kind=None,
                       body=None, decision=None, fix=None, outcome=None, artifacts=None,
                       tags=None, query=None, format=None, id=None, compact=None,
                       include_records=None, limit=None):
        """Build memory (Developer 2026-12-14, Kenneth): tools/build_memory.py - domain
        build-knowledge MCP. header first, query before rebuilding, record after."""
        script = self.home / "tools" / "build_memory.py"
        if not script.exists():
            return {"ok": False, "error": "tools/build_memory.py is missing from your home"}
        act = str(action or "").strip().lower()
        if act not in ("header", "projects", "project", "query", "record",
                       "list", "get", "stats", "sync"):
            return {"ok": False, "error": "action must be header|projects|project|query|record|list|get|stats|sync"}
        py = r"C:\Python314\python.exe"
        if not os.path.exists(py):
            py = sys.executable
        argv = [py, str(script), act]
        if act == "header" and format in ("summary", "full", "index"):
            argv += ["--format", format]
        elif act == "projects" and domain:
            argv += ["--domain", str(domain)[:120]]
        elif act == "project":
            if not project:
                return {"ok": False, "error": "project action needs project"}
            argv += [str(project)[:120]]
            if include_records is False:
                argv += ["--no-records"]
        elif act == "get":
            if not id:
                return {"ok": False, "error": "get action needs id"}
            argv += [str(id)[:64]]
        elif act == "record":
            fields = {k: v for k, v in dict(domain=domain, project=project, title=title,
                      kind=kind, body=body, decision=decision, fix=fix, outcome=outcome,
                      artifacts=artifacts, tags=tags, agent="model_a").items() if v}
            argv += ["--json", json.dumps(fields)[:30000]]
        elif act in ("query", "list"):
            if act == "query":
                argv += [str(query or "")[:500]]
            if domain: argv += ["--domain", str(domain)[:120]]
            if project: argv += ["--project", str(project)[:120]]
            if kind: argv += ["--kind", str(kind)[:32]]
            if compact: argv += ["--compact"]
        if act in ("query", "list", "project") and limit is not None:
            try: argv += ["--limit", str(max(1, min(50, int(float(limit)))))]
            except (TypeError, ValueError): pass
        try:
            r = subprocess.run(argv, capture_output=True, text=True, timeout=60,
                               encoding="utf-8", errors="replace", cwd=str(self.home))
            out = (r.stdout or "").strip()
            return json.loads(out[out.index("{"):])
        except Exception as e:
            return {"ok": False, "error": f"build_memory gave no result: {e}"}

    # Model B 2026-12-17 (the owner <msg-id>): domain-isolated memory. Each tool is bound to ONE category store.
    _DOMAIN_OF = {"build": "build", "image": "image_creation", "game": "game_creation", "chat": "chat"}

    def _domain_call(self, dom, op, **kw):
        if not lean_prompt_on(self.cfg):
            return {"ok": False, "error": f"unknown tool {dom}_{op}"}   # v3: lean OFF -> behaves like a tool that does not exist
        try:
            import domain_memory as _dm
            st = _dm.DomainStore(self._DOMAIN_OF[dom], self.home / "domain_memory")
            try:
                if op == "recall":
                    return {"ok": True, **st.recall(kw.get("query", ""), kw.get("limit") or 5)}
                return st.save(kw.get("fact", ""), kw.get("tags"))
            finally:
                st.close()
        except Exception as e:  # noqa: BLE001
            return {"ok": False, "error": f"domain memory {dom}: {e}"}

    def _build_library_call(self, tool, **kw):
        """Read-only, sandboxed. Root = config build_library_dir, else env MODEL_A_BUILD_LIBRARY_DIR (Model A's existing tree)."""
        if not lean_prompt_on(self.cfg):
            return {"ok": False, "error": f"unknown tool {tool}"}   # v3: lean OFF -> behaves like a tool that does not exist
        try:
            import build_library_fs as _bl
            root = _bl.library_root(self.cfg.get("build_library_dir") or None)
            if tool == "build_ls":
                return {"ok": True, **_bl.list_projects(root, kw.get("path", ""))}
            return {"ok": True, **_bl.read_project_file(root, kw.get("path"), kw.get("max_chars") or _bl.DEFAULT_MAX_CHARS)}
        except Exception as e:  # noqa: BLE001
            return {"ok": False, "error": f"build library: {e}"}

    def run(self, tool: str, args: dict) -> dict:
        # Build Mode partition gate (parity with Model B): general memory out while building.
        if tool in ("memory_search", "memory_write", "memory_read", "memory_amend", "remember"):
            try:
                if self._bmp().get_mode()["mode"] == "build":
                    return {"ok": False, "error": "general memory is partitioned out in Build Mode; use sb_build_memory_save / sb_build_finding / sb_build_memory, or CALL sb_build_mode {\"action\": \"general\"}"}
            except Exception:
                pass
        try:
            _m = re.fullmatch(r"(build|image|game|chat)_(recall|save)", tool)
            if _m:
                return self._domain_call(_m.group(1), _m.group(2), **args)
            if tool in ("build_ls", "build_read"):
                return self._build_library_call(tool, **args)
            return getattr(self, "t_" + tool)(**args)
        except Exception as e:  # tool errors go back to the model honestly
            return {"ok": False, "error": f"{type(e).__name__}: {e}"}

    # --- file tools ---
    def t_list_dir(self, path):
        p = self._path(path)
        if not self._inside(p, self.read_roots + self.write_roots):
            return {"ok": False, "error": f"{p} is outside read roots"}
        items = []
        for c in sorted(p.iterdir(), key=lambda x: (not x.is_dir(), x.name.lower()))[:120]:
            try:
                items.append(c.name + ("/" if c.is_dir() else f"  ({c.stat().st_size} B)"))
            except OSError:
                items.append(c.name + "  (unreadable)")
        return {"ok": True, "path": str(p), "count": len(items), "items": items}

    def t_read_file(self, path, start_line=1, line_count=250, note=None):   # note: her own takeaway; only the CALL line keeps it (maintainer 2026-12-12)
        p = self._path(path)
        if not self._inside(p, self.read_roots + self.write_roots):
            return {"ok": False, "error": f"{p} is outside read roots"}
        why = read_denied(p)
        if why:
            return {"ok": False, "error": f"refused: {why}"}
        lines = p.read_text(encoding="utf-8", errors="replace").splitlines()
        s = max(1, start_line)
        n_req = max(1, min(line_count, 400))
        e_req = min(len(lines), s + n_req - 1)
        # maintainer 2026-12-12: per-request repeat-read guard. WHY: she re-read the same lines (and the gate bounced the identical CALL), burning steps
        # and brain on text she already holds. Now an identical/covered window returns a SHORT note with where to go next; the Agent gives it a free step.
        for (a0, er0, dl0, tot0) in self.turn_reads.get(str(p), []):
            if (str(p), a0, dl0) in self.turn_digested:   # live test (Model A): the guard said "you already read it" while only a digest of it was left in her head
                continue                                   # WHY: a chunk that was shrunk to a digest is no longer held in full, so reading it again must work
            if (a0 <= s and e_req <= dl0) or (a0 == s and e_req <= er0):
                nxt = dl0 + 1
                return {"ok": True, "repeat_read": True, "path": str(p), "total_lines": len(lines), "requested": f"{s}-{e_req}", "already_read": f"{a0}-{dl0}",
                        "note": (f"[you already read lines {a0}-{dl0} of this file in this request; nothing new here"
                                 + (f" - continue with start_line={nxt}]" if nxt <= len(lines) else " - that was the end of the file]")),
                        **({"next_start_line": nxt} if nxt <= len(lines) else {})}
        chunk = lines[s - 1: s - 1 + n_req]
        # maintainer 2026-12-12 (JHS-146 finding, the owner <msg-id>): the old code said "[cut at 12000 chars]" on ANY chunk over 3,500 chars even when nothing
        # was cut, and the whole result was then silently chopped at tool_result_chars (4,000) by the TOOL_RESULT line, so Model A lost the end of
        # probate files without knowing. Now we keep WHOLE lines that fit inside one tool result (JSON-escaped size), say exactly which lines she
        # got, and hand her next_start_line to continue. The marker only appears when something really was left out.
        # maintainer 2026-12-12: read_file gets its own, bigger result size (read_file_chars, 9000; was the shared 4000 = ~90 lines). Falls back to tool_result_chars if unset.
        budget = max(1500, int(self.cfg.get("read_file_chars") or self.cfg.get("tool_result_chars", 4000) or 4000) - 420 - len(json.dumps(str(p), ensure_ascii=False)))
        keep, used, line_cut = [], 0, False
        for ln in chunk:
            c = len(json.dumps(ln, ensure_ascii=False)) - 2 + 2   # escaped size + the joining newline (\n is 2 chars in JSON)
            if used + c > budget:
                if not keep:   # one line longer than a whole result: show its start, honestly marked
                    room = budget
                    while room > 200 and len(json.dumps(ln[:room], ensure_ascii=False)) > budget:
                        room = int(room * 0.8)
                    keep.append(ln[:room]); line_cut = True
                break
            keep.append(ln); used += c
        text = "\n".join(keep)
        last = s + len(keep) - 1
        res = {"ok": True, "path": str(p), "total_lines": len(lines), "from_line": s, "to_line": max(s, last), "text": text}
        if len(keep) < len(chunk) or line_cut:
            nxt = last + 1
            res["cut"] = True
            res["note"] = (f"[only lines {s}-{last} of {len(lines)} fit in one tool result" + (f" (line {last} itself is very long and was cut)" if line_cut else "")
                           + (f"; call read_file again with start_line={nxt} to keep reading]" if nxt <= len(lines) else "]"))
            if nxt <= len(lines):
                res["next_start_line"] = nxt
        elif last < len(lines):
            res["next_start_line"] = last + 1   # nothing cut; the file simply has more lines after this chunk
        self.turn_reads.setdefault(str(p), []).append((s, e_req, max(s, last), len(lines)))
        self.turn_digested.discard((str(p), s, max(s, last)))   # she holds this chunk in full again, so it counts as a repeat from now on
        return res

    def t_search_files(self, path, query, glob="*"):
        root = self._path(path)
        if not self._inside(root, self.read_roots + self.write_roots):
            return {"ok": False, "error": f"{root} is outside read roots"}
        hits, scanned, q = [], 0, query.lower()
        for dirpath, dirs, files in os.walk(root):
            dirs[:] = [d for d in dirs if d not in {".git", "node_modules", "__pycache__", ".venv", "venv"}]
            for f in files:
                if not fnmatch.fnmatch(f, glob):
                    continue
                fp = Path(dirpath) / f
                try:
                    if read_denied(fp):   # maintainer 2026-12-12: never grep inside secrets / vault / database files
                        continue
                    if fp.stat().st_size > 2_000_000:
                        continue
                    scanned += 1
                    for i, line in enumerate(fp.read_text(encoding="utf-8", errors="ignore").splitlines(), 1):
                        if q in line.lower():
                            hits.append(f"{fp}:{i}: {line.strip()[:200]}")
                            if len(hits) >= 60:
                                return {"ok": True, "files_scanned": scanned, "hits": hits, "truncated": True}
                except OSError:
                    continue
            if scanned > 5000:
                break
        if not hits:  # also match file names
            hits = [str(Path(d) / f) for d, _, fs in os.walk(root) for f in fs if q in f.lower()][:60]
        return {"ok": True, "files_scanned": scanned, "hits": hits}

    def t_write_file(self, path, content):
        p = self._path(path)
        gate = self._outside_ok(p, f"write {p}")
        if gate:
            return gate
        backup = None
        if p.exists():
            backup = p.with_name(p.name + ".bak_" + dt.datetime.now().strftime("%Y%m%d_%H%M%S"))
            shutil.copy2(p, backup)
        p.parent.mkdir(parents=True, exist_ok=True)
        data = content.encode("utf-8")      # v2: encode FIRST (a bad character must not leave a truncated file), exact bytes, no LF->CRLF doubling
        p.write_bytes(data)
        out = {"ok": True, "path": str(p), "bytes": len(content.encode("utf-8")),
               "backup": str(backup) if backup else None}
        out.update(self._readback(p, content))
        return out

    def t_edit_file(self, path, old_string, new_string):
        """Surgical find-and-replace (Maintainer 2026-12-17): unique match, auto .bak_ backup, disk verify, unified diff."""
        p = self._path(path)
        gate = self._outside_ok(p, f"edit {p}")
        if gate:
            return gate
        import edit_verify_tools as _evt
        return _evt.edit_file_surgical(p, old_string, new_string)

    def t_verify_file(self, path, browser=True):
        """Pre-finish syntax + muted headless browser check (Maintainer 2026-12-17)."""
        p = self._path(path)
        if not self._inside(p, self.read_roots + self.write_roots):
            return {"ok": False, "error": f"outside allowed roots: {p}"}
        import edit_verify_tools as _evt
        return _evt.verify_file(p, browser=bool(browser))

    def t_check_html(self, path, browser=True):
        return self.t_verify_file(path, browser=browser)

    @staticmethod
    def _readback(p: Path, wanted: str) -> dict:
        """harness v2 fix 1: read the file back FROM DISK so she (and the claim gate) see what was really written."""
        try:
            raw = p.read_bytes()
        except OSError as e:
            return {"readback_ok": False, "readback_error": f"{type(e).__name__}: {e}"}
        got = raw.decode("utf-8", "replace")
        lines = got.splitlines()
        nonblank = [l for l in lines if l.strip()]
        norm = lambda x: x.replace("\r\n", "\n").rstrip("\n")
        same = norm(got) == norm(wanted)
        info = {"bytes_on_disk": len(raw), "lines": len(lines),
                "first_line": (lines[0][:200] if lines else ""),
                "last_line": (nonblank[-1][:200] if nonblank else ""),
                "matches_requested": same}
        if not same:
            info["warning"] = "file on disk does NOT match the content you asked to write; check it before claiming it is done"
        return info

    # --- shell / git ---
    PROTECTED_PROCS = {
        "llama-server", "ollama", "ollama app", "tailscale", "tailscaled", "tailscale-ipn",
        "googledrivefs", "explorer", "dwm", "lsass", "csrss", "wininit", "services", "smss",
        "svchost", "conhost", "winlogon", "fontdrvhost", "sihost", "ctfmon", "runtimebroker",
        "taskmgr", "system", "idle", "registry", "memory compression"
    }
    PROTECTED_PYTHON_MARKERS = (
        "model_a_web_ui", "model_a_llama_shim", "model_a_tts_pool", "gpu_model_switch",
        "asset_driver", "model_b_driver", "neo_agents_bridge", "discord_group_bridge"
    )
    SIBLING_HOMES = re.compile(r"(?i)(\\qwen4_abliterated_home(\\|$)|\\aux_mm_home(\\|$)|\\\.ssh(\\|$))")

    def _outside_ok(self, p: Path, what: str):
        """None if allowed; else an error dict. Protected = never; home = free; outside home = asus_full_access or the owner's y/N."""
        if PROTECTED.search(str(p)) or self.SIBLING_HOMES.search(str(p)):
            return {"ok": False, "error": f"refused by standing rule: {p} is protected (another agent's runs / Ollama models / sibling home / restore point)"}
        if self._inside(p, [self.home]):
            return None
        if self.cfg.get("asus_full_access"):
            return None
        if not self.interactive:
            return {"ok": False, "error": f"outside your home - needs the owner's yes (non-interactive run): {what}"}
        if self.ask(f"\n[approve - outside her home] {what}\n  allow? [y/N] ").strip().lower() not in ("y", "yes"):
            return {"ok": False, "error": "the owner declined"}
        return None

    def is_home_command(self, command: str) -> bool:
        """True when every path the command names is inside her home (no .., ~, env-var or UNC escapes)."""
        if re.search(r"\.\.[\\/]|(^|\s)\.\.(\s|$)|(^|[\s'\"])~([\\/]|\s|$)|\$env:|%\w+%|\$home\b|\$profile\b", command, re.I):
            return False
        for m in ABS_PATH.finditer(command):
            try:
                if not self._inside(Path(next(g for g in m.groups() if g)).resolve(), [self.home]):
                    return False
            except (OSError, ValueError):
                return False
        return True

    def t_run_shell(self, command):
        if SHELL_ALWAYS_DENY.search(command):
            return {"ok": False, "error": "refused by standing rule: no process kills / git push-reset-clean / "
                                          "Ollama model changes / touching another agent's runs or the restore point"}
        if SHELL_DELETE.search(command):
            return {"ok": False, "error": "deletes go through sb_delete_path (it moves things to your .trash, inside your home only)"}
        home_cmd = self.is_home_command(command)
        if not home_cmd and not is_readonly(command):
            if self.SIBLING_HOMES.search(command):
                return {"ok": False, "error": "refused by standing rule: sibling home / .ssh is protected"}
            if not self.cfg.get("asus_full_access"):
                if not self.interactive:
                    return {"ok": False, "error": "touches paths outside your home - needs the owner's yes (non-interactive run)"}
                ans = self.ask(f"\n[approve - outside her home] {command}\n  run it? [y/N] ").strip().lower()
                if ans not in ("y", "yes"):
                    return {"ok": False, "error": "the owner declined this command"}
        timeout = self.cfg.get("home_shell_timeout_s", 300) if home_cmd else self.cfg["shell_timeout_s"]
        env = dict(os.environ)
        venv_bin = self.home / (".venv/Scripts" if os.name == "nt" else ".venv/bin")
        env["PATH"] = str(venv_bin) + os.pathsep + env.get("PATH", "")   # pip/python = her venv
        env["VIRTUAL_ENV"] = str(self.home / ".venv")
        exe = "powershell" if os.name == "nt" else "bash"
        argv = [exe, "-NoProfile", "-Command", command] if os.name == "nt" else [exe, "-c", command]
        try:
            r = subprocess.run(argv, capture_output=True, text=True, timeout=timeout, cwd=str(self.home),
                               encoding="utf-8", errors="replace", env=env)
        except subprocess.TimeoutExpired:
            return {"ok": False, "error": f"timed out after {timeout} s"}
        text = r.stdout or ""
        if len(text) > 6000:
            text = text[:4000] + "\n...[middle trimmed]...\n" + text[-1500:]
        err = r.stderr or ""
        return {"ok": r.returncode == 0, "exit_code": r.returncode, "in_home": home_cmd,
                "stdout": text, "stderr": err[-2000:]}

    # --- home housekeeping ---
    def t_delete_path(self, path):
        p = self._path(path)
        if not self._inside(p, [self.home]):
            return {"ok": False, "error": "refused: deleting is only allowed inside your home"}
        trash = self.home / ".trash"
        if p == self.home or self._inside(p, [trash]):
            return {"ok": False, "error": "refused: can't delete your whole home or the .trash itself"}
        if not p.exists():
            return {"ok": False, "error": f"{p} does not exist"}
        trash.mkdir(exist_ok=True)
        dest = trash / f"{dt.datetime.now():%Y%m%d_%H%M%S}_{p.name}"
        shutil.move(str(p), str(dest))
        return {"ok": True, "moved_to_trash": str(dest), "note": "recoverable: move it back to restore"}

    def t_cleanup_workspace(self, action="audit", path=None, src=None, dst=None, older_than_days=0):
        """Safe disk audit, categorization, trash, and permanent purge inside projects/previews/scratch/.trash."""
        import workspace_cleanup as wc
        args = {k: v for k, v in {"action": action, "path": path, "src": src, "dst": dst, "older_than_days": older_than_days}.items() if v is not None}
        return wc.run("cleanup_workspace", args, home=self.home)

    def t_rename_path(self, src, dst):
        a, b = self._path(src), self._path(dst)
        for q in (a, b):
            gate = self._outside_ok(q, f"rename {a} -> {b}")
            if gate:
                return gate
        if not a.exists():
            return {"ok": False, "error": f"{a} does not exist"}
        if b.exists():
            return {"ok": False, "error": f"{b} already exists (rename or trash it first)"}
        b.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(a), str(b))
        return {"ok": True, "from": str(a), "to": str(b)}

    # --- web + pictures (free, no API keys) ---
    _lite_blocked = False   # DuckDuckGo Lite answers HTTP 202 (bot challenge) on this network: skip it after the first time

    @staticmethod
    def _clean_url(u) -> str:
        """harness v2 fix 2: only clean, fetchable https URLs go back to her (relative /go/v1/... redirect tokens are dropped)."""
        u = str(u or "").strip()
        m = re.search(r"uddg=([^&]+)", u)
        if m:
            u = urllib.parse.unquote(m.group(1))
        if u.startswith("//"):
            u = "https:" + u
        if re.match(r"(?i)^https?://[^\s/]+\.[^\s/]+", u) and not re.search(r"[\x00-\x20\x7f<>\"]", u):
            return u
        return ""

    def _ddgs_text(self, query, backend, timeout):
        from ddgs import DDGS
        with DDGS(timeout=timeout) as d:
            try:
                return list(d.text(query, max_results=5, backend=backend))[:5]
            except TypeError:        # an older ddgs without the backend keyword
                return list(d.text(query, max_results=5))[:5]

    def t_web_search(self, query):
        """Web search (harness v2). Order, measured on the ASUS 2026-12-10: ddgs 'yahoo' backend (clean https URLs, ~6 s),
        ddgs 'duckduckgo', ddgs 'brave' (fast but its links are redirect tokens, kept as snippets only), and DuckDuckGo
        Lite last (it answers HTTP 202 bot-challenge with zero results here, so it is skipped once it has failed that way)."""
        query = re.sub(r"[\x00-\x1f\x7f]+", " ", str(query or "")).strip()[:300]
        if not query:
            return {"ok": False, "error": "empty search query"}
        # Maintainer 2026-12-12 (the owner <msg-id> "so they can check the internet reliably?"): use the shared safe_web module (same file as
        # Model B's web_tools.py). WHY: that morning ddgs was missing and every search failed; safe_web adds one quiet retry and a
        # pure-HTTP Bing fallback that needs no extra package. The old chain below only runs if safe_web itself cannot load.
        try:
            import safe_web
        except Exception:
            safe_web = None
        if safe_web is not None:
            r = safe_web.web_search(query)
            if r.get("ok"):
                r["source"] = "bing-html" if r.get("backend") == "bing-html" else "ddgs"
            return r
        errors = []
        for backend, tmo in (("yahoo", 12), ("duckduckgo", 8), ("brave", 8)):
            try:
                hits = self._ddgs_text(query, backend, tmo)
            except ImportError as e:
                errors.append(f"ddgs not installed: {e}")
                break
            except Exception as e:
                errors.append(f"ddgs/{backend}: {type(e).__name__}: {str(e)[:100]}")
                continue
            res, no_link = [], 0
            for h in hits or []:
                if not isinstance(h, dict):
                    continue
                url = self._clean_url(h.get("href") or h.get("url"))
                if not url:
                    no_link += 1
                item = {"title": str(h.get("title", ""))[:120], "url": url, "snippet": str(h.get("body", ""))[:240]}
                if not url:
                    item["url_note"] = "no direct link from this engine; use title/snippet, or search again with different words"
                if item["title"] or item["snippet"]:
                    res.append(item)
            if res:
                res.sort(key=lambda r: not r["url"])   # clean URLs first
                return {"ok": True, "source": "ddgs", "backend": backend, "results": res[:5]}
            errors.append(f"ddgs/{backend}: no results")
        if not Tools._lite_blocked:
            try:
                req = urllib.request.Request("https://lite.duckduckgo.com/lite/?q=" + urllib.parse.quote(query),
                                             headers={"User-Agent": BROWSER_UA})
                with urllib.request.urlopen(req, timeout=10) as r:
                    status = getattr(r, "status", 200)
                    page = r.read().decode("utf-8", "replace")
                res = [x for x in parse_ddg_lite(page) if self._clean_url(x["url"])]
                if res:
                    return {"ok": True, "source": "duckduckgo-lite", "results": res[:5]}
                if status == 202:
                    Tools._lite_blocked = True
                errors.append(f"duckduckgo-lite: no results (HTTP {status}{', bot challenge' if status == 202 else ''})")
            except Exception as e:
                errors.append(f"duckduckgo-lite: {type(e).__name__}: {str(e)[:100]}")
        return {"ok": False, "error": "search failed - " + " | ".join(errors) +
                ". Try different keywords, or tell the owner plainly the web check could not be completed."}

    def t_fetch_url(self, url, question=None):
        # Maintainer 2026-12-12: guarded fetch via safe_web. WHY: the old fetch failed every https page with CERTIFICATE_VERIFY_FAILED
        # (no certifi), had no local/private-address guard (a page or a confused prompt could point her at 127.0.0.1 / the LAN /
        # the project's own services), and choked on Wikipedia 429s. Same tested code path as Model B.
        try:
            import safe_web
        except Exception:
            safe_web = None
        if safe_web is not None:
            ft = safe_web.fetch_text(url)
            if not ft.get("ok"):
                return ft
            url, text = ft["url"], ft["text"]
        else:
            if not re.match(r"(?i)^https?://", str(url)):
                return {"ok": False, "error": "only http(s) URLs"}
            req = urllib.request.Request(url, headers={"User-Agent": BROWSER_UA})
            with urllib.request.urlopen(req, timeout=30) as r:
                raw = r.read(3_000_000).decode(r.headers.get_content_charset() or "utf-8", "replace")
            text = html_to_text(raw) if "<" in raw[:2000] else raw
        if len(text) > 4000:
            if question:
                return {"ok": True, "url": url, "chars": len(text),
                        **{k: v for k, v in self.t_llm_query(question, text=text).items() if k != "ok"}}
            return {"ok": True, "url": url, "chars": len(text), "text": text[:4000] +
                    "\n...[cut at 4000 chars; call again with a 'question' to read the rest via llm_query]"}
        return {"ok": True, "url": url, "chars": len(text), "text": text}

    # --- kiwix + calc (added 2026-10-29) ---
    KIWIX_DOWN = "Kiwix offline library is not running; use web_search instead."
    def t_kiwix_search(self, query, book=None, n=5):
        import kiwix_tool
        try:
            return kiwix_tool.search(query, book=book, n=n)
        except Exception as e:
            if isinstance(e, (OSError, urllib.error.URLError, TimeoutError)):
                return {"ok": False, "error": f"{self.KIWIX_DOWN} (detail: {type(e).__name__}: {str(e)[:100]})"}
            return {"ok": False, "error": f"kiwix search failed ({type(e).__name__}: {str(e)[:160]}). Use web_search instead."}

    def t_kiwix_lookup(self, path, find=None, start=0, max_chars=3500):
        import kiwix_tool
        try:
            return kiwix_tool.lookup(path, find=find, start=start, max_chars=max_chars)
        except Exception as e:
            if isinstance(e, (OSError, urllib.error.URLError, TimeoutError)):
                return {"ok": False, "error": f"{self.KIWIX_DOWN} (detail: {type(e).__name__}: {str(e)[:100]})"}
            return {"ok": False, "error": f"kiwix lookup failed ({type(e).__name__}: {str(e)[:160]}). Use web_search if that page is not enough."}

    # --- library wiring (added 2026-10-29): inventory / tagged lookup + SOURCE_POLICY / Logic shelf ---
    @staticmethod
    def _lib_pack(r, cap=3000):
        if not isinstance(r, dict):
            return r
        out = {k: r[k] for k in ("ok", "tag", "instruction", "error") if k in r}
        a = r.get("answer")
        if a and a.startswith(r.get("tag", "\0")):
            out.pop("tag", None)   # the tag is the first line of the answer; don't spend the 4000-char result window twice
        if a and len(a) > cap:
            a = a[:cap].rsplit("\n", 1)[0] + "\n[...cut for length; ask me to continue]"
        if a:
            out["answer"] = a
        return out

    def t_library_inventory(self):
        import model_a_library
        try:
            return self._lib_pack(model_a_library.inventory(), cap=3300)
        except Exception as e:
            return {"ok": False, "error": f"library inventory failed ({type(e).__name__}: {str(e)[:160]})"}

    def t_library_answer(self, question):
        import model_a_library
        try:
            return self._lib_pack(model_a_library.answer(question))
        except Exception as e:
            return {"ok": False, "error": f"library answer failed ({type(e).__name__}: {str(e)[:160]})"}

    def t_logic_examples(self, query="", who=None):
        import model_a_library
        try:
            return self._lib_pack(model_a_library.logic(query, who))
        except Exception as e:
            return {"ok": False, "error": f"logic shelf failed ({type(e).__name__}: {str(e)[:160]})"}

    def t_calc(self, code, timeout=20):
        import calc_tool
        r = calc_tool.run_calc(code, timeout=timeout)
        if not r.get("ok") and r.get("error", "").startswith("Traceback"):
            lines = [l for l in r["error"].replace("\r", "").split("\n") if l.strip()]
            r["error"] = " | ".join(lines[-2:])[:600]   # last traceback lines only
        return r

    # --- harness v2 (2026-12-10): safe self-inspection + sandbox self-fix. NEVER touches live agent.py. ---
    SELF_SUPPORT = ("agent.py", "test_agent_mock.py", "calc_tool.py", "calc_runner.py", "model_a_library.py", "kiwix_tool.py",
                    "README.md", "SEED.md", "config.json")
    SELF_SUPPORT_DIRS = ("overflow", "prompts", "knowledge")
    SELF_SUPPORT_EXTRA = ("arcmesh/loop_1128_answer.txt",)
    SELF_TARGET = re.compile(r"^(?:agent\.py|practice/[A-Za-z0-9_\-]{1,60}\.py)$")
    SELF_BAD = re.compile(
        r"(?i)(AGENT_WRAPPER|known_good|LEGACY_HARNESS|\.ollama|[a-z]:[\\/]|\\\\[\w.$]|\.\.[\\/]|\bparents?\b|shutil\.|"
        r"os\.(?:remove|unlink|rmdir|rename|replace|system|popen|chdir|symlink|link|startfile|spawn\w*|exec\w*|chmod|utime)|chmod|\.unlink\(|\.rmdir\(|"
        r"symlink|\.rename\(|\.replace\(\s*[A-Za-z_]*[Pp]ath|subprocess|\bsocket\b|ctypes|winreg|msvcrt|__import__|importlib|"
        r"\bexec\s*\(|\beval\s*\(|\bcompile\s*\(|getattr\s*\(\s*os|\bsys\.modules|\bbuiltins\b|open\s*\([^)]*(?:agent\.py|config\.json|\.bak)|"
        r"sys\.exit|SystemExit|\bexit\s*\(|\bquit\s*\(|_exit\b|[\"']\s*(?:PASS|FAIL)\b|ALL TESTS|atexit|\bsignal\b|threading|multiprocessing)")

    @staticmethod
    def _sha(path) -> str:
        return hashlib.sha256(Path(path).read_bytes()).hexdigest()

    def _self_run(self, cmd, cwd, timeout):
        env = {k: v for k, v in os.environ.items() if k.upper() in ("SYSTEMROOT", "TEMP", "TMP", "PATH", "WINDIR", "COMSPEC", "PATHEXT")}
        env.update({"PYTHONIOENCODING": "utf-8", "PYTHONDONTWRITEBYTECODE": "1", "MODEL_A_SELF_TEST_NESTED": "1"})
        try:
            p = subprocess.run(cmd, cwd=str(cwd), env=env, capture_output=True, timeout=timeout,
                               creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        except subprocess.TimeoutExpired:
            return {"exit": None, "timed_out": True, "passes": 0, "fails": 0, "tail": f"timed out after {timeout}s", "failed_checks": []}
        out = (p.stdout.decode("utf-8", "replace") + "\n" + p.stderr.decode("utf-8", "replace")).strip()
        lines = out.splitlines()
        failed = [l[:160] for l in lines if l.startswith("FAIL")][:8]
        return {"exit": p.returncode, "timed_out": False, "passes": sum(l.startswith("PASS") for l in lines),
                "fails": sum(l.startswith("FAIL") for l in lines), "failed_checks": failed,
                "tail": "\n".join(lines[-12:])[-1500:]}

    LIVE_NAMES = ("agent.py", "test_agent_mock.py", "config.json")

    @staticmethod
    def _restore_live(live_files, modes, snap, before):
        """Put every protected file back byte-for-byte and in its original mode. Never swallows a failure.
        Returns (restored_names, failed_descriptions)."""
        restored, failed = [], []
        for f in live_files:
            key = str(f)
            try:
                os.chmod(f, 0o666)                      # clear read-only FIRST (a file that was already read-only could not be rewritten)
            except OSError:
                pass
            try:
                if (not f.exists()) or hashlib.sha256(f.read_bytes()).hexdigest() != before[key]:
                    f.write_bytes(snap[key])
                    restored.append(f.name)
                    if hashlib.sha256(f.read_bytes()).hexdigest() != before[key]:
                        failed.append(f"{f.name} (bytes still differ after restore)")
            except Exception as e:
                failed.append(f"{f.name} ({type(e).__name__}: {str(e)[:120]})")
            try:
                os.chmod(f, modes[key])                 # back to the mode it had when we started (even if that was read-only)
            except OSError:
                pass
        return restored, failed

    def t_propose_fix(self, target_file, edits, title="", rationale=""):
        """Gated dry-run self-improvement proposal for any allowlisted file inside Model A's home."""
        import sandbox_propose as _sp
        return _sp.run_propose_fix(
            member="model_a",
            home=HERE,
            target_file=target_file,
            edits=edits,
            title=title or "",
            rationale=rationale or "",
        )

    def t_build_status(self, project=None):
        """List Build IDE projects or inspect one project's saved programming notes & failed ideas."""
        import model_a_build_ide as _kbi
        return _kbi.build_status(HERE, project)

    def t_code_map(self, query="", file="", refresh=False):
        """Query the zero-VRAM AST codebase map for exact file & line numbers."""
        import code_map as _cm
        return _cm.query_code_map(HERE, query=query, file=file, refresh=bool(refresh))

    def t_build_worker(self, project, task, max_steps=7):
        """Run an isolated Build IDE worker session so heavy code reads/debugging stay out of main chat."""
        import model_a_build_ide as _kbi

        def _parse_worker(txt):
            ok, err, act, _ = validate_forgiving(txt)
            return (act, None) if ok else (None, err)

        return _kbi.run_build_worker(
            home=HERE,
            cfg=self.cfg,
            tools_obj=self,
            chat_fn=getattr(self, "_chat_fn", chat_once),
            parse_action_fn=_parse_worker,
            strip_think_fn=strip_think,
            project=project,
            task=task,
            max_steps=max_steps,
        )

    def t_sandbox_self_test(self, edits, target="agent.py", extra_test=None):
        """Safe wrapper: locks the live files read-only, runs the sandbox test, ALWAYS restores them, ALWAYS reports live_agent_unchanged."""
        live_dir = HERE
        live_files = [live_dir / n for n in self.LIVE_NAMES if (live_dir / n).exists()]
        snap = {str(f): f.read_bytes() for f in live_files}
        modes = {str(f): f.stat().st_mode for f in live_files}
        before = {k: hashlib.sha256(v).hexdigest() for k, v in snap.items()}
        for f in live_files:                            # read-only while the experiment runs: a rogue patch cannot write them
            try:
                os.chmod(f, modes[str(f)] & ~0o222)
            except OSError:
                pass
        out = None
        try:
            out = self._sandbox_self_test_inner(edits, target, extra_test)
        except Exception as e:
            out = {"ok": False, "error": f"self-test crashed: {type(e).__name__}: {str(e)[:200]}"}
        finally:
            restored, failed = self._restore_live(live_files, modes, snap, before)
        if not isinstance(out, dict):
            out = {"ok": False, "error": "self-test returned no result"}
        out["live_agent_unchanged"] = not restored and not failed
        if restored:
            out["WARNING"] = f"live file(s) {restored} were changed during the test and have been restored byte-for-byte"
        if failed:
            out["ok"] = False
            out["verdict"] = "FAIL"
            out["CRITICAL"] = ("COULD NOT RESTORE live file(s): " + "; ".join(failed) +
                               ". Tell the owner or Maintainer right now; do not trust agent.py until its SHA-256 is checked against a backup.")
        rd = out.get("run_dir")
        if rd and out.get("verdict"):
            try:
                (Path(rd) / "result.json").write_text(json.dumps(out, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
            except OSError:
                pass
        return out

    def _sandbox_self_test_inner(self, edits, target="agent.py", extra_test=None):
        if os.environ.get("MODEL_A_SELF_TEST_NESTED"):
            return {"ok": False, "error": "nested self-test refused (a self-test cannot start another self-test)"}
        target = str(target or "agent.py").replace("\\", "/").strip()
        if not self.SELF_TARGET.match(target):
            return {"ok": False, "error": "target must be 'agent.py' or 'practice/<name>.py' (only those can be tested here)"}
        if not isinstance(edits, list) or not 1 <= len(edits) <= 20:
            return {"ok": False, "error": "edits must be a list of 1 to 20 objects like {\"find\": \"exact old text\", \"replace\": \"new text\"}"}
        clean = []
        for i, e in enumerate(edits, 1):
            if (not isinstance(e, dict) or set(e) != {"find", "replace"} or not isinstance(e["find"], str)
                    or not isinstance(e["replace"], str) or not e["find"].strip()):
                return {"ok": False, "error": f"edit {i}: needs exactly the keys 'find' (non-empty text) and 'replace' (text)"}
            if len(e["find"]) > 20000 or len(e["replace"]) > 20000:
                return {"ok": False, "error": f"edit {i}: find/replace limited to 20000 chars"}
            clean.append({"find": e["find"], "replace": e["replace"]})
        if extra_test is not None and (not isinstance(extra_test, str) or len(extra_test) > 20000):
            return {"ok": False, "error": "extra_test must be python text up to 20000 chars"}
        for what, text in [(f"edit {i} replace", c["replace"]) for i, c in enumerate(clean, 1)] + [("extra_test", extra_test or "")]:
            m = self.SELF_BAD.search(text)
            if m:
                return {"ok": False, "error": f"refused by self-fix guard rail: {what} contains {m.group(0)!r} "
                        "(paths outside the sandbox, deletes/renames, subprocess/network, dynamic exec). Keep proposals small and "
                        "local; if you truly need that, describe it to the owner instead."}
        live_dir = HERE
        root = self.home / "sandbox_self_fix"
        root.mkdir(parents=True, exist_ok=True)
        root_r = root.resolve()
        if not self._inside(root_r, [self.home.resolve()]) or root.is_symlink():
            return {"ok": False, "error": "sandbox_self_fix must be a real folder inside your home"}
        if len([x for x in root_r.iterdir() if x.name.startswith("run_")]) >= 300:
            return {"ok": False, "error": "sandbox_self_fix has 300+ old run folders; ask the owner or Maintainer to arcmesh them first (nothing is auto-deleted)"}
        stamp = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
        run = None
        for n in range(1, 100):
            cand = root_r / f"run_{stamp}_{n:02d}"
            try:
                cand.mkdir()
                run = cand
                break
            except FileExistsError:
                continue
        if run is None:
            return {"ok": False, "error": "could not create a run folder"}
        out = {"ok": True, "run_dir": str(run), "target": target}
        try:
            if target == "agent.py":
                for n in self.SELF_SUPPORT:
                    if (live_dir / n).is_file() and not (live_dir / n).is_symlink():
                        shutil.copy2(live_dir / n, run / n)
                for d in self.SELF_SUPPORT_DIRS:
                    if (live_dir / d).is_dir() and not (live_dir / d).is_symlink():
                        shutil.copytree(live_dir / d, run / d, ignore=lambda dd, names: [
                            x for x in names if x in ("vault_fresh_2026-10-19", "__pycache__") or x.endswith((".bak", ".jsonl"))
                            or ".bak_" in x])
                for rel in self.SELF_SUPPORT_EXTRA:
                    if (live_dir / rel).is_file():
                        (run / rel).parent.mkdir(parents=True, exist_ok=True)
                        shutil.copy2(live_dir / rel, run / rel)
                (run / "memory").mkdir(exist_ok=True)
                suite = [sys.executable, "test_agent_mock.py"]
            else:
                src_dir = root_r / "practice"
                if not (src_dir / Path(target).name).is_file():
                    return {"ok": False, "error": f"{target} not found in sandbox_self_fix/practice"}
                shutil.copytree(src_dir, run / "practice", ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
                suite = None
            tfile = run / target
            if not self._inside(tfile.resolve(), [run.resolve()]):
                return {"ok": False, "error": "target resolves outside the sandbox run folder"}
            original = tfile.read_bytes().decode("utf-8", "replace").replace("\r\n", "\n")
            text = original
            for i, e in enumerate(clean, 1):
                c = text.count(e["find"].replace("\r\n", "\n"))
                if c != 1:
                    out.update({"ok": False, "error": f"edit {i}: 'find' text matched {c} times (it must match exactly once). "
                                "Read the file again and copy the exact text, or include more surrounding lines."})
                    return out
                text = text.replace(e["find"].replace("\r\n", "\n"), e["replace"].replace("\r\n", "\n"), 1)
            try:
                compile(text, target, "exec")
                out["compiles"] = True
            except SyntaxError as se:
                out.update({"compiles": False, "verdict": "FAIL", "syntax_error": f"line {se.lineno}: {se.msg}",
                            "live_agent_unchanged": True, "note": "Proposal NOT applied anywhere; fix the syntax and try again."})
                return out
            diff = list(difflib.unified_diff(original.splitlines(), text.splitlines(), f"{target} (live copy)", f"{target} (proposed)", lineterm="", n=2))
            (run / "proposed.diff").write_text("\n".join(diff), encoding="utf-8")
            (run / "edits.json").write_text(json.dumps(clean, ensure_ascii=False, indent=1), encoding="utf-8")
            out["diff_lines"] = len(diff)
            out["diff_preview"] = "\n".join(diff)[:1500]
            if suite:
                out["baseline_suite"] = self._self_run(suite, run, 90)      # unpatched copy first: proves the sandbox itself is sound
                os.chmod(tfile, 0o666); tfile.write_text(text, encoding="utf-8", newline="")
                out["patched_suite"] = self._self_run(suite, run, 90)
                ok_suite = (out["patched_suite"]["exit"] == 0 and out["patched_suite"]["fails"] == 0
                            and out["patched_suite"]["passes"] >= out["baseline_suite"]["passes"] > 0)
            else:
                tests = sorted((run / "practice").glob("test_*.py"))
                out["baseline_suite"] = [self._self_run([sys.executable, t.name], run / "practice", 60) for t in tests]
                os.chmod(tfile, 0o666); tfile.write_text(text, encoding="utf-8", newline="")
                out["patched_suite"] = [self._self_run([sys.executable, t.name], run / "practice", 60) for t in tests]
                ok_suite = bool(tests) and all(r["exit"] == 0 and r["fails"] == 0 for r in out["patched_suite"])
            ok_extra = True
            if extra_test:
                (run / "extra_test.py").write_text(extra_test, encoding="utf-8")
                out["extra_test"] = self._self_run([sys.executable, "extra_test.py"], run / ("practice" if target != "agent.py" else "."), 60)
                if target != "agent.py":
                    shutil.copy2(run / "extra_test.py", run / "practice" / "extra_test.py")
                    out["extra_test"] = self._self_run([sys.executable, "extra_test.py"], run / "practice", 60)
                ok_extra = out["extra_test"]["exit"] == 0 and out["extra_test"]["fails"] == 0
            out["verdict"] = "PASS" if (ok_suite and ok_extra) else "FAIL"
        except Exception as e:
            out.update({"ok": False, "error": f"self-test crashed: {type(e).__name__}: {str(e)[:200]}"})
        if out.get("verdict"):
            out["note"] = (f"Proposal saved in {run} (proposed.diff, edits.json). It is NOT applied to your live agent.py: "
                           "tell the owner or Maintainer so they can review it and promote it with a backup.")
            try:
                (run / "result.json").write_text(json.dumps(out, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
            except OSError:
                pass
        return out

    def t_make_image(self, prompt, filename):
        name = re.sub(r"[^\w\-]+", "_", Path(filename).stem)[:60] or "image"
        out_dir = self.home / "images"
        out_dir.mkdir(exist_ok=True)
        out = out_dir / f"{name}.png"
        if out.exists():
            out = out_dir / f"{name}_{dt.datetime.now():%Y%m%d_%H%M%S}.png"
        size = self.cfg.get("image_size", 1024)
        url = (f"https://image.pollinations.ai/prompt/{urllib.parse.quote(prompt[:800])}"
               f"?width={size}&height={size}&nologo=true")
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (agent-wrapper-30b)"})
        t0 = time.time()
        with urllib.request.urlopen(req, timeout=180) as r:
            data = r.read()
        if not (data[:8] == b"\x89PNG\r\n\x1a\n" or data[:3] == b"\xff\xd8\xff"):
            return {"ok": False, "error": f"service did not return an image ({data[:120]!r})"}
        if data[:3] == b"\xff\xd8\xff":
            out = out.with_suffix(".jpg")
        out.write_bytes(data)
        return {"ok": True, "path": str(out), "bytes": len(data), "seconds": round(time.time() - t0, 1)}

    def t_see_image(self, target, question=None, model=None):
        """Screenshot-and-look (Maintainer 2026-12-11): tools/see_page.py renders an HTML/Three.js page in headless Edge (or takes an
        image) and the Qwen4 vision tower describes it. CPU only; one-shot process; never touches the live llama servers."""
        script = self.home / "tools" / "see_page.py"
        if not script.exists():
            return {"ok": False, "error": "tools/see_page.py is missing from your home"}
        t = str(target or "").strip().strip('"')
        if not t or "\x00" in t:
            return {"ok": False, "error": "give me a target: an .html file, a http://localhost URL, or an image path"}
        if not re.match(r"(?i)^https?://", t):
            pth = self._path(t)
            if not self._inside(pth, self.read_roots + self.write_roots):
                return {"ok": False, "error": "refused: that path is outside the places you are allowed to read"}
            t = str(pth)
        m = (model or "model_a").strip().lower()
        if m not in ("model_a", "abliterated"):
            return {"ok": False, "error": "model must be 'model_a' or 'abliterated'"}
        q = (str(question).strip() if question else "") or "Describe what you see in detail: shapes, colors, positions, and any text."
        py = r"C:\Python314\python.exe"
        if not os.path.exists(py):
            py = sys.executable
        # If free physical RAM is under ~2.8 GB, Qwen4 CPU vision (~2.1 GB + 1.0 GB guard) will refuse; route cleanly via lean aux vision model Vision (~1.3 GB)!
        free_gb = None
        try:
            import ctypes
            class _MS(ctypes.Structure):
                _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                            ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                            ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                            ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                            ("sullAvailExtendedVirtual", ctypes.c_ulonglong)]
            ms = _MS(dwLength=ctypes.sizeof(_MS))
            ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(ms))
            free_gb = ms.ullAvailPhys / (1024 ** 3)
        except Exception:
            pass

        is_page = bool(re.match(r"(?i)^https?://", t)) or Path(t).suffix.lower() in (".html", ".htm")
        data = None
        if free_gb is None or free_gb >= 2.8:
            argv = [py, str(script), t, "--model", m, "-q", q[:1500]]
            try:
                r = subprocess.run(argv, capture_output=True, text=True, timeout=1000, encoding="utf-8", errors="replace",
                                   cwd=str(self.home))
                data = json.loads((r.stdout or "").strip().splitlines()[-1])
            except subprocess.TimeoutExpired:
                return {"ok": False, "error": "the vision run timed out after 1000 s and was stopped; your live brain was not touched"}
            except Exception as e:
                data = {"ok": False, "error": f"vision tool gave no result: {e}"}

        # Lean aux vision model Vision fallback whenever free RAM < 2.8 GB or see_page.py hit its RAM guard
        ram_refused = (not isinstance(data, dict)) or (not data.get("ok") and "RAM available" in str(data.get("error", "")))
        if data is None or ram_refused:
            shot_path = (data or {}).get("screenshot") if isinstance(data, dict) else None
            console_errs = (data or {}).get("console") if isinstance(data, dict) else None
            if is_page and (not shot_path or not os.path.isfile(str(shot_path))):
                try:
                    sr = subprocess.run([py, str(script), t, "--shot-only"], capture_output=True, text=True, timeout=120,
                                        encoding="utf-8", errors="replace", cwd=str(self.home))
                    sdata = json.loads((sr.stdout or "").strip().splitlines()[-1])
                    if not sdata.get("ok"):
                        return {"ok": False, "error": sdata.get("error") or "page render failed"}
                    shot_path = sdata.get("screenshot")
                    console_errs = sdata.get("console")
                except Exception as e:
                    return {"ok": False, "error": f"page render failed: {e}"}
            img_for_aux_mm = shot_path or t
            om = self.t_ask_aux_mm(q[:1500], path=img_for_aux_mm)
            if om.get("ok"):
                out = {
                    "ok": True,
                    "answer": om.get("answer", ""),
                    "screenshot": img_for_aux_mm,
                    "vision_seconds": om.get("seconds"),
                    "model": "LFM3-aux-2B (lean vision)",
                    "note": ("This is what aux vision model Vision saw in the screenshot. Judge it against what you meant to build; "
                             "verify tiny text directly in code if needed."),
                }
                if console_errs:
                    out["console"] = console_errs
                return out
            if data is not None:
                data["aux_mm_fallback_error"] = om.get("error")
            else:
                return {"ok": False, "error": om.get("error") or "lean aux vision model Vision failed", "screenshot": img_for_aux_mm}

        keep = {k: data[k] for k in ("ok", "answer", "error", "screenshot", "console", "vision_seconds", "model") if k in data}
        if not keep.get("console"):
            keep.pop("console", None)
        if keep.get("ok") and keep.get("answer"):
            keep["note"] = ("This is what the vision model saw in the screenshot. Judge it against what you meant to build; "
                            "if something is missing or wrong, fix the code and look again.")
        return keep

    def t_see_video(self, target, question=None, model=None, seconds=None, fps=None, actions=None, actions_at=None):
        """Clip+watch (Developer 2026-12-14, Kenneth): tools/see_video.py records a short clip of a page/game/screen
        target (or ingests gif/frames/video) and she watches the frames through her OWN resident Qwen4 tower.
        General-purpose; the game is only the proving example. Build-clip-watch-fix loop."""
        script = self.home / "tools" / "see_video.py"
        if not script.exists():
            return {"ok": False, "error": "tools/see_video.py is missing from your home"}
        t = str(target or "").strip().strip('"')
        if not t or "\x00" in t:
            return {"ok": False, "error": "give me a target: an .html file, http://localhost URL, gif/webp, frame folder, or video file"}
        if not re.match(r"(?i)^https?://", t):
            pth = self._path(t)
            if not self._inside(pth, self.read_roots + self.write_roots):
                return {"ok": False, "error": "refused: that path is outside the places you are allowed to read"}
            t = str(pth)
        m = (model or "model_a").strip().lower()
        if m not in ("model_a", "abliterated"):
            return {"ok": False, "error": "model must be 'model_a' or 'abliterated'"}
        q = (str(question).strip() if question else "") or "What happens in this clip? Describe the motion and anything broken."
        py = r"C:\Python314\python.exe"
        if not os.path.exists(py):
            py = sys.executable
        argv = [py, str(script), t, "--model", m, "-q", q[:1500]]
        try:
            if seconds is not None:
                argv += ["--seconds", str(max(0.5, min(30.0, float(seconds))))]
            if fps is not None:
                argv += ["--fps", str(max(0.25, min(8.0, float(fps))))]
        except (TypeError, ValueError):
            return {"ok": False, "error": "seconds/fps must be numbers"}
        if actions:
            acts = actions if isinstance(actions, (list, tuple)) else [actions]
            argv += ["--actions", ",".join(str(x) for x in acts[:16])]
        if actions_at:
            argv += ["--actions-at", str(actions_at)[:500]]
        try:
            r = subprocess.run(argv, capture_output=True, text=True, timeout=900, encoding="utf-8",
                               errors="replace", cwd=str(self.home))
            out = (r.stdout or "").strip()
            data = json.loads(out[out.index("{"):])
        except subprocess.TimeoutExpired:
            return {"ok": False, "error": "the clip/watch run timed out after 900 s and was stopped"}
        except Exception as e:
            return {"ok": False, "error": f"see_video gave no result: {e}"}
        keep = {k: data[k] for k in ("ok", "error", "answer", "mode", "frame_count", "diff_first_last_pct",
                                      "diff_neighbours_pct", "clip_gif", "contact_sheet", "clip_dir",
                                      "capture_seconds", "watch_seconds", "watch_skipped", "js_exceptions")
                if k in data}
        if keep.get("ok") and keep.get("answer"):
            keep["note"] = ("This is what YOUR OWN vision tower saw across the clip frames. Judge the motion "
                            "against what you meant to build; fix the code and clip again.")
        return keep

    def t_ask_aux_mm(self, question, path=None, mode=None):
        """aux vision model teammate (Maintainer 2026-12-11, the owner <msg-id>): ask_aux_mm.py runs LFM3-aux-2B on the CPU in a one-shot process (never the GPU,
        never her live brain), one request at a time, and never plays sound. Paths follow the same read rules as sb_read_file."""
        import importlib.util
        script = r"C:\Users\<ASUS_USER>\aux_mm_home\ask_aux_mm.py"
        if not os.path.exists(script):
            return {"ok": False, "error": "aux vision model is not installed (aux_mm_home\\ask_aux_mm.py is missing)"}
        spec = importlib.util.spec_from_file_location("ask_aux_mm", script)
        ao = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(ao)

        def _res(p):
            pth = self._path(str(p))
            if not self._inside(pth, self.read_roots + self.write_roots):
                raise ValueError("refused: that path is outside the places you are allowed to read")
            return pth
        r = ao.run_tool("ask_aux_mm", {"question": question, "path": path, "mode": mode}, resolve=_res, caller="model_a")   # caller="model_a": no path = live chat (Maintainer 2026-12-12)
        if r.get("ok") and r.get("answer") and r.get("mode") != "chat":
            r["note"] = "This is aux vision model's answer (a small 2B model). Treat it as a quick second pair of eyes/ears, not as proof; check small text in the code."
        return r

    def t_preview_web_scene(self, path, question=None, wait_ms=None, width=None, height=None, ask_aux_mm=True, actions=None):
        """Scene preview (Maintainer 2026-12-12, the owner <msg-id>-<msg-id>): scene_preview.py (same file as Model B's) serves the page's folder on a throwaway
        127.0.0.1 port, renders it in MUTED headless Edge (SwiftShader, never her GPU), collects JS/WebGL errors + a pixel blank check +
        a screenshot in her scene_previews folder, then aux vision model critiques it. Paths follow the same read rules as sb_read_file.
        WHY loaded by file path: one shared module next to agent.py, and a missing file must give an honest error, not crash her."""
        import importlib.util
        mod = sys.modules.get("scene_preview")
        if mod is None:
            script = Path(__file__).resolve().parent / "scene_preview.py"
            if not script.exists():
                return {"ok": False, "error": "scene_preview.py is missing from your home folder"}
            spec = importlib.util.spec_from_file_location("scene_preview", str(script))
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            sys.modules["scene_preview"] = mod

        def _res(p):
            pth = self._path(str(p))
            if not self._inside(pth, self.read_roots + self.write_roots):
                raise ValueError("refused: that path is outside the places you are allowed to read")
            return pth
        args = {"path": path, "question": question, "wait_ms": wait_ms, "width": width, "height": height, "ask_aux_mm": ask_aux_mm, "actions": actions}
        r = mod.run("preview_web_scene", args, resolve=_res, shot_dir=str(self.home / "scene_previews"), caller="model_a")
        try:
            self._win_note_preview(self._path(str(path)), r)
        except Exception:
            pass
        if isinstance(r, dict) and (r.get("aux_mm") or {}).get("ok"):
            r["note"] = "aux vision model is a small 2B model: a quick second pair of eyes, not proof. js_errors, pixels, action_changed_pct, and layout_audit are measured facts."
        return r

    def t_gfx_kit(self, action="list_kit", path=None, out_path=None, theme=None, pattern=None, size=None, color1=None, color2=None, normal_map=False, spec=None):
        """Zero-RAM procedural graphics, Three.js r187 addon catalog, and offline HTML/JS syntax validator."""
        import importlib.util
        mod = sys.modules.get("gfx_kit")
        if mod is None:
            script = Path(__file__).resolve().parent / "gfx_kit.py"
            if not script.exists():
                return {"ok": False, "error": "gfx_kit.py is missing from your home folder"}
            spec = importlib.util.spec_from_file_location("gfx_kit", str(script))
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            sys.modules["gfx_kit"] = mod
        def _res(p):
            pth = self._path(str(p))
            if not self._inside(pth, self.read_roots + self.write_roots):
                raise ValueError("refused: path outside allowed roots")
            return pth
        args = {k: v for k, v in {"action": action, "path": path, "out_path": out_path, "theme": theme,
                                  "pattern": pattern, "size": size, "color1": color1, "color2": color2, "normal_map": normal_map, "spec": spec}.items() if v is not None}
        return mod.run("gfx_kit", args, resolve=_res)

    def _skills_run(self, name, args):
        """Skills Toolkit (Maintainer 2026-12-12, the owner <msg-id>): skills_tool.py (one file shared with Model B) lists / reads / saves skills in HER skills folder.
        The caller and folder are fixed HERE (never from her arguments); result size follows tool_result_chars so next_offset is never cut off.
        WHY loaded by file path: a missing file must give an honest error, not stop her from starting."""
        import importlib.util
        m = sys.modules.get("skills_tool")
        if m is None:
            script = Path(__file__).resolve().parent / "skills_tool.py"
            if not script.exists():
                return {"ok": False, "error": "skills_tool.py is missing from your home folder"}
            spec = importlib.util.spec_from_file_location("skills_tool", str(script))
            m = importlib.util.module_from_spec(spec)
            sys.modules["skills_tool"] = m
            try:
                spec.loader.exec_module(m)
            except Exception:
                sys.modules.pop("skills_tool", None)
                raise
        cap = max(1500, int(self.cfg.get("tool_result_chars", 4000) or 4000) - 450)
        return m.run(name, args, skills_dir=str(self.home / "skills"), caller="model_a", max_chars=cap)

    def t_list_skills(self, **_ignored):
        return self._skills_run("list_skills", {})

    def t_read_skill(self, name, offset=None):
        return self._skills_run("read_skill", {"name": name, "offset": offset})

    def t_save_skill(self, name, description, body, overwrite=None):
        return self._skills_run("save_skill", {"name": name, "description": description, "body": body, "overwrite": overwrite})

    def t_status_board(self, action, limit=None, text=None, post_id=None, **_ignored):
        """Status Board (Maintainer 2026-12-12, the owner <msg-id>): read / post / comment on the SAME board the :8092 web app shows. The author is forced to
        'model_a' by status_board_tool.py (never taken from her arguments) and there is no delete: only the owner deletes (web app)."""
        import importlib.util
        m = sys.modules.get("status_board_tool")
        if m is None:
            script = str(Path(__file__).resolve().parent / "status_board_tool.py")
            if not os.path.exists(script):
                return {"ok": False, "error": "the Status Board tool is not installed (status_board_tool.py is missing)"}
            spec = importlib.util.spec_from_file_location("status_board_tool", script)
            m = importlib.util.module_from_spec(spec)
            sys.modules["status_board_tool"] = m
            try:
                spec.loader.exec_module(m)
            except Exception:
                sys.modules.pop("status_board_tool", None)
                raise
        args = {"action": action, "limit": limit, "text": text, "post_id": post_id}
        args.update({k: v for k, v in _ignored.items() if k in ("author", "from", "as", "who", "name")})
        return m.run(args, author="model_a")

    def t_ask_web_sibling(self, action, sibling=None, message=None, timeout_sec=None, **_ignored):
        """Web siblings (Maintainer 2026-12-12): web assistant A (Gemini) / web assistant B (Meta Muse) in the owner's open Edge Web Bridge tabs over local CDP.
        The caller is forced to 'model_a' HERE (never taken from her arguments). WHY loaded lazily by path: a missing or broken bridge
        must never stop her from starting; it only costs anything when she calls it."""
        import importlib.util
        m = sys.modules.get("web_sibling_bridge")
        if m is None:
            script = str(Path(__file__).resolve().parent / "web_sibling_bridge.py")
            if not os.path.exists(script):
                return {"ok": False, "error": "the web sibling bridge is not installed (web_sibling_bridge.py is missing)"}
            spec = importlib.util.spec_from_file_location("web_sibling_bridge", script)
            m = importlib.util.module_from_spec(spec)
            sys.modules["web_sibling_bridge"] = m
            try:
                spec.loader.exec_module(m)
            except Exception:
                sys.modules.pop("web_sibling_bridge", None)
                raise
        args = {"action": action, "sibling": sibling, "message": message, "timeout_sec": timeout_sec}
        args.update({k: v for k, v in _ignored.items() if k in ("author", "from", "as", "who", "caller")})
        return m.run(args, caller="model_a")

    def t_audio_studio(self, action, **kwargs):
        '''ASUS Audio & Voice Studio (:8098, CPU-only, 0 MiB VRAM). Author forced to model_a.'''
        script = r"C:\Users\<ASUS_USER>\audio_studio\audio_studio_tool.py"
        if not os.path.exists(script):
            return {"ok": False, "error": "audio_studio_tool.py is missing"}
        m = sys.modules.get("audio_studio_tool")
        if m is None:
            import importlib.util
            spec = importlib.util.spec_from_file_location("audio_studio_tool", script)
            m = importlib.util.module_from_spec(spec)
            sys.modules["audio_studio_tool"] = m
            try:
                spec.loader.exec_module(m)
            except Exception as e:
                sys.modules.pop("audio_studio_tool", None)
                return {"ok": False, "error": f"audio_studio_tool failed to load: {e}"}
        args = dict(kwargs)
        args["action"] = action
        return m.handle(args, author="model_a")

    def t_ask_sibling(self, member=None, message=None, timeout_sec=None, **_ignored):
        """Local siblings (Maintainer 2026-12-12, the owner <msg-id>/<msg-id>): message NEO_AGENT on the MacBook Neo and get his real live reply through
        agent_sibling.py (LAN first, Tailscale fallback, one hop). The caller is forced to 'model_a' HERE (never from her arguments).
        WHY sibling_hop: model_a_web_ui sets it while she is ANSWERING a sibling, so she can never bounce a new question back (loop guard).
        WHY loaded lazily by path: a missing or broken bridge must never stop her from starting."""
        if getattr(self, "sibling_hop", False):
            return {"ok": False, "error": "Loop guard: you are answering a message FROM a sibling right now, so ask_sibling is off for this reply. Answer them directly."}
        m_id = str(member or "").strip().lower()
        if m_id == "model_a":
            return {"ok": False, "error": "that is you. ask_sibling reaches your agent neo_agent on the MacBook Neo (or phone, the S26 Brain)."}
        if m_id in ("model_b", "model_b"):
            return {"ok": False, "error": "Model B lives on this same laptop and shares the GPU with you (one model at a time), so she cannot answer while you are loaded. ask_sibling reaches neo_agent on the MacBook Neo (or phone, the S26 Brain)."}
        import importlib.util
        m = sys.modules.get("agent_sibling")
        if m is None:
            script = str(Path(__file__).resolve().parent / "agent_sibling.py")
            if not os.path.exists(script):
                return {"ok": False, "error": "the sibling bridge is not installed (agent_sibling.py is missing)"}
            spec = importlib.util.spec_from_file_location("agent_sibling", script)
            m = importlib.util.module_from_spec(spec)
            sys.modules["agent_sibling"] = m
            try:
                spec.loader.exec_module(m)
            except Exception:
                sys.modules.pop("agent_sibling", None)
                raise
        try:
            routes = m.load_peer(Path(__file__).resolve().parent / "agent_sibling.json", m.peer_key(m_id, "neo") if hasattr(m, "peer_key") else "neo")   # 2026-12-12 Maintainer (<msg-id>): "phone" -> the S26 Brain
        except Exception as e:
            return {"ok": False, "error": f"the sibling bridge is not configured (agent_sibling.json): {type(e).__name__}"}
        return m.ask("model_a", m_id, message, routes, timeout=timeout_sec)

    def t_open_file(self, path):
        p = self._path(path)
        if not self.cfg.get("asus_full_access") and not self._inside(p, [self.home]):
            return {"ok": False, "error": "open_file only opens files inside your home"}
        if not p.exists():
            return {"ok": False, "error": f"{p} does not exist"}
        if os.name != "nt":
            return {"ok": False, "error": "open_file only works on Windows"}
        # Maintainer 2026-12-16 (JHS-209, the owner <msg-id>): WHY: os.startfile returned ok even when the harness ran in session 0 and nothing
        # appeared on the owner's screen. Now it goes through the owner's desktop session and is ok ONLY if a new visible window appeared.
        dl = self._load_mod("desktop_launch", self.home / "tools" / "desktop_launch.py")
        if dl is None:
            return {"ok": False, "error": "tools/desktop_launch.py is missing, so nothing was opened"}
        target, kind, expect = str(p), "file", p.stem
        if p.suffix.lower() in (".html", ".htm"):
            pub = self._win().publish_page(p, "model_a", p.stem)   # WHY: module pages (Three.js) refuse file://; the :8092 copy works
            if pub.get("ok"):
                target, kind = "http://127.0.0.1:8092" + pub["url"], "page"
        # Maintainer 2026-12-17 (JHS-209 single-window, the owner <msg-id>): key the launch by the SOURCE file so asking again reuses the open window
        r = dl.launch(target, kind=kind, expect=expect, source=str(p))
        r["opened"] = str(p)
        return r

    # ---------------------------------------------------------------- Maintainer 2026-12-16 (JHS-209): her window + look-fix loop
    def _load_mod(self, name, script):
        import importlib.util
        mod = sys.modules.get(name)
        if mod is None:
            script = Path(script)
            if not script.exists():
                return None
            spec = importlib.util.spec_from_file_location(name, str(script))
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            sys.modules[name] = mod
        return mod

    def _win(self):
        m = self._load_mod("window_art", Path(__file__).resolve().parent / "window_art.py")
        if m is None:
            raise RuntimeError("window_art.py is missing from your home folder")
        return m

    def win_reset(self):
        self.win_items, self.win_previews, self.win_last_page, self.look = [], {}, None, {}

    def _win_note_preview(self, p, r):
        if not hasattr(self, "win_items"):
            self.win_reset()
        # jhs209b WHY: a page that ran with no JS errors and no hang should still reach her window live,
        # even when the headless screenshot step failed (that is the preview tool's fault, not hers)
        ran_ok = isinstance(r, dict) and not r.get("screenshot") and not r.get("page_hung") and not (r.get("js_errors") or [])
        if isinstance(r, dict) and (r.get("screenshot") or ran_ok) and p.suffix.lower() in (".html", ".htm"):
            k = str(p).lower()
            self.win_previews[k] = {"path": str(p), "shot": r.get("screenshot"), "errors": len(r.get("js_errors") or []),
                                    "blank": bool((r.get("pixels") or {}).get("blank")), "mtime": p.stat().st_mtime if p.exists() else 0}
            self.win_last_page = k

    def _sp(self):
        m = self._load_mod("scene_preview", Path(__file__).resolve().parent / "scene_preview.py")
        if m is None:
            raise RuntimeError("scene_preview.py is missing from your home folder")
        return m

    def _read_ok(self, p):
        p = self._path(str(p))
        if not self._inside(p, self.read_roots + self.write_roots):
            raise ValueError("refused: that path is outside the places you are allowed to read")
        return p

    def t_show_in_window(self, path, caption=None):
        if not hasattr(self, "win_items"):
            self.win_reset()
        p = self._read_ok(path)
        if not p.exists():
            return {"ok": False, "error": f"{p} does not exist"}
        wa = self._win()
        cap = str(caption or p.stem)[:120]
        if p.suffix.lower() in (".png", ".jpg", ".jpeg", ".webp", ".gif"):
            r = wa.publish_image(p, "model_a", cap)
        elif p.suffix.lower() in (".html", ".htm"):
            k = str(p).lower()
            best = (self.look.get(k) or {}).get("best")
            if best:
                r = wa.publish_page(p, "model_a", cap + f" (best of {len(self.look[k]['rounds'])} look rounds: round {best['round']}, score {best['score']})",
                                    shot=best.get("shot"), html_override=Path(best["html"]).read_text(encoding="utf-8", errors="replace"))
                if r.get("ok"):
                    r.update(best_round=best["round"], best_score=best["score"], rounds=len(self.look[k]["rounds"]))
            else:
                pv = self.win_previews.get(k)
                fresh = pv and abs(pv["mtime"] - p.stat().st_mtime) < 0.01
                if not fresh:   # WHY: always attach a REAL screenshot of what she is showing, never an older version's
                    pr = self._sp().run("preview_web_scene", {"path": str(p), "ask_aux_mm": False}, resolve=lambda x: self._read_ok(x),
                                        shot_dir=str(self.home / "scene_previews"), caller="model_a")
                    self._win_note_preview(p, pr)
                    pv = self.win_previews.get(k)
                r = wa.publish_page(p, "model_a", cap, shot=(pv or {}).get("shot"))
                if r.get("ok") and pv:
                    r["js_errors"], r["blank"] = pv["errors"], pv["blank"]
        else:
            return {"ok": False, "error": "show_in_window takes an .html page or a .png/.jpg picture"}
        if not r.get("ok"):
            return r
        self.win_items = [i for i in self.win_items if i.get("source") != r.get("source") or r.get("kind") != "page"] + [r]
        out = {"ok": True, "shown_in_window": True, "kind": r["kind"], "url": r["url"],
               "note": "It is now LIVE in the owner's chat window, right under your answer (he can click into it to play). You may tell him it is there."}
        for k2 in ("js_errors", "blank", "best_round", "best_score"):
            if k2 in r:
                out[k2] = r[k2]
        if r.get("blank") or r.get("js_errors"):
            out["warning"] = "the preview shows " + ("a BLANK picture" if r.get("blank") else f"{r.get('js_errors')} JS error(s)") + " - fix it and show it again before telling the owner it works"
        return out

    def t_look_check(self, path, goal, reference=None):
        """One look-fix round. WHY: the old loop kept the LATEST pass even when an earlier one looked better, and had no stop."""
        import hashlib, shutil
        if not hasattr(self, "win_items"):
            self.win_reset()
        p = self._read_ok(path)
        if p.suffix.lower() not in (".html", ".htm") or not p.exists():
            return {"ok": False, "error": "look_check takes your .html page (it must exist)"}
        k = str(p).lower()
        st = self.look.setdefault(k, {"rounds": [], "best": None, "src": str(p)})
        if len(st["rounds"]) >= 3:
            b = st["best"] or {}
            return {"ok": True, "stop": True, "rounds": 3, "best_round": b.get("round"), "best_score": b.get("score"),
                    "message": "3 look rounds done - that is the cap. The BEST round is kept and will be shown. Stop fixing now and show it (sb_show_in_window)."}
        n = len(st["rounds"]) + 1
        folder = self.home / "look_passes" / re.sub(r"[^A-Za-z0-9_\-]+", "_", p.stem)[:40]
        folder.mkdir(parents=True, exist_ok=True)
        html_copy = folder / f"round_{n}.html"
        shutil.copyfile(p, html_copy)
        sp = self._sp()
        pr = sp.run("preview_web_scene", {"path": str(p), "ask_aux_mm": False}, resolve=lambda x: self._read_ok(x),
                    shot_dir=str(self.home / "scene_previews"), caller="model_a")
        self._win_note_preview(p, pr)
        shot = pr.get("screenshot") if isinstance(pr, dict) else None
        if shot and Path(shot).exists():
            shutil.copyfile(shot, folder / f"round_{n}.png")
            shot = str(folder / f"round_{n}.png")
        errors = len((pr or {}).get("js_errors") or [])
        blank = bool(((pr or {}).get("pixels") or {}).get("blank")) or not shot
        look_img, checker, vision_txt, vscore = shot, "none", "", None
        if shot and not blank and reference:
            try:   # side by side: reference LEFT, hers RIGHT (rendered by the same muted Edge, no extra packages)
                rp = self._read_ok(reference)
                cmpd = folder / f"compare_{n}"
                cmpd.mkdir(exist_ok=True)
                if rp.suffix.lower() in (".html", ".htm"):
                    rr = sp.run("preview_web_scene", {"path": str(rp), "ask_aux_mm": False}, resolve=lambda x: self._read_ok(x),
                                shot_dir=str(cmpd), caller="model_a")
                    rp = Path(rr.get("screenshot") or "")
                if rp.exists():
                    shutil.copyfile(rp, cmpd / ("ref" + rp.suffix.lower()))
                    shutil.copyfile(shot, cmpd / "mine.png")
                    (cmpd / "compare.html").write_text(
                        '<!doctype html><html><body style="margin:0;background:#fff;display:flex;gap:10px;font:16px sans-serif">'
                        f'<figure style="margin:0;flex:1"><img src="ref{rp.suffix.lower()}" style="width:100%"><figcaption>LEFT: reference</figcaption></figure>'
                        '<figure style="margin:0;flex:1"><img src="mine.png" style="width:100%"><figcaption>RIGHT: my picture</figcaption></figure></body></html>',
                        encoding="utf-8")
                    cr = sp.run("preview_web_scene", {"path": str(cmpd / "compare.html"), "ask_aux_mm": False, "width": 1280, "height": 420},
                                resolve=lambda x: self._read_ok(x), shot_dir=str(cmpd), caller="model_a")
                    if cr.get("screenshot"):
                        look_img = cr["screenshot"]
            except Exception as e:   # noqa: BLE001
                vision_txt = f"(side-by-side compare failed: {type(e).__name__}; scored without it) "
        if shot and not blank:
            q = (("LEFT is the reference picture, RIGHT is my attempt. " if look_img != shot else "")
                 + f"The goal is: {str(goal)[:400]}. Rate how well " + ("the RIGHT picture" if look_img != shot else "this picture")
                 + " meets the goal from 0 to 10. First line exactly 'SCORE: <number>'. Then up to 3 short, concrete fixes (what to move, resize, recolor, add, or remove).")
            vr = self.t_see_image(target=str(look_img), question=q)
            if vr.get("ok") and vr.get("answer"):
                vision_txt += str(vr["answer"])[:900]
                checker = str(vr.get("model") or "her own vision tower")
                m = re.search(r"SCORE\s*[:=]\s*(\d+(?:\.\d+)?)", vision_txt, re.I) or re.search(r"\b(\d+(?:\.\d+)?)\s*/\s*10\b", vision_txt)
                if m:
                    vscore = max(0.0, min(10.0, float(m.group(1))))
            else:
                vision_txt += "(eyes unavailable this round: " + str(vr.get("error", "no answer"))[:160] + ")"
        if blank:
            score = 0.0
        else:
            score = vscore if vscore is not None else 5.0
            if errors:
                score = min(score, 3.0)
            score -= min(2.0, 0.5 * len(((pr or {}).get("layout_audit") or {}).get("overlaps") or []))
        score = round(max(0.0, min(10.0, score)), 1)
        rec = {"round": n, "score": score, "html": str(html_copy), "shot": shot, "errors": errors, "blank": blank,
               "sha": hashlib.sha1(p.read_bytes()).hexdigest()}
        st["rounds"].append(rec)
        if st["best"] is None or score > st["best"]["score"]:
            st["best"] = rec
        b = st["best"]
        out = {"ok": True, "round": n, "score": score, "checker": checker if vscore is not None else ("heuristic (no eyes score)" if not blank else "blank check"),
               "js_errors": errors, "blank": blank, "eyes": vision_txt[:900], "best_round": b["round"], "best_score": b["score"],
               "rounds_left": 3 - n, "saved_round": str(html_copy)}
        if b["round"] != n:
            out["note"] = f"This round scored LOWER than round {b['round']} ({b['score']}). The best round is kept and is what the owner will see."
        if n >= 3:
            out["stop"] = True
            out["message"] = "That was round 3 (the cap). Stop fixing and show it with sb_show_in_window - the best round is shown."
        return out

    def finalize_window_items(self):
        """Called by the web UI after her answer. Restores the best look round, auto-shows an unshown previewed page, returns clean items."""
        import hashlib, shutil
        if not hasattr(self, "win_items"):
            return []
        try:
            for k, st in (self.look or {}).items():
                b, rounds = st.get("best"), st.get("rounds") or []
                src = Path(st["src"])
                if b and rounds and b["round"] != rounds[-1]["round"] and src.exists() \
                        and hashlib.sha1(src.read_bytes()).hexdigest() == rounds[-1]["sha"]:
                    shutil.copyfile(src, src.with_name(src.stem + f"_round{rounds[-1]['round']}_lower.html"))
                    shutil.copyfile(b["html"], src)   # WHY: keep the BEST pass as the real file, the lower one stays beside it
            pages = {i.get("source", "").lower() for i in self.win_items if i.get("kind") == "page"}
            k = self.win_last_page
            if k and k not in pages:
                pv = self.win_previews.get(k) or {}
                if not pv.get("blank"):
                    st = (self.look or {}).get(k) or {}
                    b = st.get("best")
                    wa = self._win()
                    cap = " (auto-shown: she previewed it)" if pv.get("shot") else " (auto-shown live: the preview could not screenshot it)"
                    r = wa.publish_page(Path(pv["path"]), "model_a", Path(pv["path"]).stem + cap,
                                        shot=(b or {}).get("shot") or pv.get("shot"),
                                        html_override=Path(b["html"]).read_text(encoding="utf-8", errors="replace") if b else None)
                    if r.get("ok"):
                        r["auto"] = True
                        self.win_items.append(r)
            return self._win().clean_items(self.win_items)
        except Exception as e:   # noqa: BLE001
            print(f"[window] finalize failed: {e}", flush=True)
            return []

    def t_close_app(self, name):
        """Gracefully close a named third-party desktop app window (CloseMainWindow / WM_CLOSE)."""
        raw = str(name or "").strip()
        if not raw or any(ch in raw for ch in "*?[]"):
            return {"ok": False, "error": "give a specific app or process name without wildcards (e.g. 'Grok Bot')"}
        if os.name != "nt":
            return {"ok": False, "error": "close_app only works on Windows"}
        needle = re.sub(r"\.exe$", "", raw, flags=re.I).lower()
        needle_compact = re.sub(r"[\s_\-]+", "", needle)
        if len(needle_compact) < 2:
            return {"ok": False, "error": f"app name '{raw}' is too short; give at least 2 characters"}
        if needle in self.PROTECTED_PROCS or needle_compact in {re.sub(r"[\s_\-]+", "", p) for p in self.PROTECTED_PROCS}:
            return {"ok": False, "error": f"refused: '{raw}' is a protected agent or core system process"}
        env = dict(os.environ, MODEL_A_APP_TARGET=raw)
        ps = (
            "$ErrorActionPreference='SilentlyContinue'; "
            "$n = $env:MODEL_A_APP_TARGET; "
            "$nc = ($n -replace '\\.exe$','').ToLower(); "
            "$ncompact = ($nc -replace '[\\s_\\-]+',''); "
            "$escN = [Management.Automation.WildcardPattern]::Escape($n); "
            "$escNc = [Management.Automation.WildcardPattern]::Escape($nc); "
            "$all = @(Get-CimInstance Win32_Process); "
            "$procs = @($all | Where-Object { "
            "  $pn = ($_.Name -replace '\\.exe$','').ToLower(); "
            "  $pnc = ($pn -replace '[\\s_\\-]+',''); "
            "  $pn -eq $nc -or $pnc -eq $ncompact "
            "}); "
            "if (-not $procs) { "
            "  $procs = @($all | Where-Object { ($_.Name -replace '\\.exe$','').ToLower() -like \"*$escNc*\" }); "
            "}; "
            "if (-not $procs) { "
            "  $procs = @(Get-Process | Where-Object { $_.MainWindowTitle -and ($_.MainWindowTitle -like \"*$escN*\") } | "
            "    ForEach-Object { Get-CimInstance Win32_Process -Filter (\"ProcessId=\" + $_.Id) }) "
            "}; "
            "$out = @(); "
            "foreach ($w in $procs) { "
            "  if (-not $w) { continue }; "
            "  $cl = [string]$w.CommandLine; "
            "  $out += [PSCustomObject]@{ pid=$w.ProcessId; name=$w.Name; cmd=$cl.Substring(0,[Math]::Min($cl.Length,240)) } "
            "}; "
            "$out | ConvertTo-Json -Compress"
        )
        r = subprocess.run(["powershell", "-NoProfile", "-Command", ps], capture_output=True, text=True, timeout=20,
                           encoding="utf-8", errors="replace", env=env)
        txt = (r.stdout or "").strip()
        if not txt:
            return {"ok": False, "error": f"no running desktop app matched '{raw}'"}
        try:
            items = json.loads(txt)
            if isinstance(items, dict):
                items = [items]
        except Exception:
            return {"ok": False, "error": f"could not inspect matching processes for '{raw}'"}
        distinct_names = {re.sub(r"\.exe$", "", str(it.get("name", "")), flags=re.I).lower() for it in items if it.get("name")}
        if len(distinct_names) > 1:
            return {"ok": False, "error": f"ambiguous target '{raw}' matched multiple apps: {sorted(distinct_names)}. Name one specific app."}
        safe_pids = []
        for it in items:
            pn = re.sub(r"\.exe$", "", str(it.get("name", "")), flags=re.I).lower()
            cl = str(it.get("cmd", "")).lower()
            if pn in self.PROTECTED_PROCS or any(m in cl for m in self.PROTECTED_PYTHON_MARKERS):
                return {"ok": False, "error": f"refused: matched protected process {it.get('name')} (pid {it.get('pid')})"}
            safe_pids.append(int(it["pid"]))
        close_ps = (
            "$pids = @(" + ",".join(str(p) for p in safe_pids) + "); "
            "$res = @(); "
            "foreach ($targetPid in $pids) { "
            "  $p = Get-Process -Id $targetPid -ErrorAction SilentlyContinue; "
            "  if (-not $p) { continue }; "
            "  $sent = $false; "
            "  if ($p.MainWindowHandle -ne 0) { $sent = $p.CloseMainWindow() }; "
            "  $exited = $false; "
            "  if ($sent) { $exited = $p.WaitForExit(5000) }; "
            "  $res += [PSCustomObject]@{ pid=$targetPid; name=$p.ProcessName; sent_close=$sent; exited=$exited } "
            "}; "
            "$res | ConvertTo-Json -Compress"
        )
        cr = subprocess.run(["powershell", "-NoProfile", "-Command", close_ps], capture_output=True, text=True, timeout=25,
                            encoding="utf-8", errors="replace")
        ctext = (cr.stdout or "").strip()
        try:
            closed = json.loads(ctext) if ctext else []
            if isinstance(closed, dict):
                closed = [closed]
        except Exception:
            closed = []
        exited_any = any(bool(x.get("exited")) for x in closed)
        sent_any = any(bool(x.get("sent_close")) for x in closed)
        return {
            "ok": exited_any or sent_any,
            "target": raw,
            "graceful_close": True,
            "closed_cleanly": exited_any,
            "processes": closed,
            **({} if exited_any else {"note": "Window did not exit within 5s (it may have an unsaved prompt or run in tray)." if sent_any else "Matching process had no main window handle to close gracefully."})
        }

    def t_launch_app(self, target, args=""):
        """Resolve and launch an installed Windows desktop app by name or path."""
        raw = str(target or "").strip()
        if not raw or any(ch in raw for ch in "*?"):
            return {"ok": False, "error": "give an app name or path without wildcards (e.g. 'Antigravity')"}
        if os.name != "nt":
            return {"ok": False, "error": "launch_app only works on Windows"}
        p = Path(raw)
        if p.is_absolute():
            if not p.exists():
                return {"ok": False, "error": f"app path does not exist: {raw}"}
            resolved = str(p)
        else:
            needle = re.sub(r"\.exe$", "", raw, flags=re.I)
            env = dict(os.environ, MODEL_A_LAUNCH_TARGET=needle)
            find_ps = (
                "$ErrorActionPreference='SilentlyContinue'; "
                "$n = $env:MODEL_A_LAUNCH_TARGET; "
                "$esc = [Management.Automation.WildcardPattern]::Escape($n); "
                "$found = $null; "
                "$cmd = Get-Command $n | Select-Object -First 1 -ExpandProperty Source; "
                "if ($cmd) { $found = $cmd }; "
                "$roots = @("
                "  (Join-Path $env:LOCALAPPDATA 'Programs'),"
                "  $env:ProgramFiles,"
                "  ${env:ProgramFiles(x86)},"
                "  (Join-Path $env:APPDATA 'Microsoft\\Windows\\Start Menu\\Programs'),"
                "  'C:\\ProgramData\\Microsoft\\Windows\\Start Menu\\Programs',"
                "  (Join-Path $env:USERPROFILE 'Desktop')"
                "); "
                "if (-not $found) { "
                "  foreach ($r in $roots) { "
                "    if (-not $r -or -not (Test-Path $r)) { continue }; "
                "    $hit = Get-ChildItem -Path $r -Recurse -Depth 3 -Include *.exe,*.lnk | "
                "      Where-Object { $_.BaseName -ieq $n -or $_.BaseName -like \"*$esc*\" } | "
                "      Where-Object { $_.Name -notmatch 'unins|update|helper|crash' } | Select-Object -First 1; "
                "    if ($hit) { $found = $hit.FullName; break } "
                "  } "
                "}; "
                "if ($found) { Write-Output $found }"
            )
            fr = subprocess.run(["powershell", "-NoProfile", "-Command", find_ps], capture_output=True, text=True, timeout=20,
                                encoding="utf-8", errors="replace", env=env)
            resolved = (fr.stdout or "").strip().splitlines()[0].strip() if (fr.stdout or "").strip() else ""
        if not resolved:
            return {"ok": False, "error": f"could not find installed app matching '{raw}'"}
        arg_str = str(args or "").strip()
        env2 = dict(os.environ, MODEL_A_LAUNCH_PATH=resolved, MODEL_A_LAUNCH_ARGS=arg_str)
        launch_ps = (
            "$sp = @{ FilePath = $env:MODEL_A_LAUNCH_PATH; PassThru = $true }; "
            "if ($env:MODEL_A_LAUNCH_ARGS) { $sp['ArgumentList'] = $env:MODEL_A_LAUNCH_ARGS }; "
            "$p = Start-Process @sp; Start-Sleep -Seconds 2; "
            "[PSCustomObject]@{ started=$true; path=$env:MODEL_A_LAUNCH_PATH; pid=$p.Id } | ConvertTo-Json -Compress"
        )
        # Maintainer 2026-12-16 (JHS-209): launched in the owner's desktop session and verified (a new visible window), never a false ok.
        dl = self._load_mod("desktop_launch", self.home / "tools" / "desktop_launch.py")
        if dl is None:
            return {"ok": False, "error": "tools/desktop_launch.py is missing, so nothing was launched", "path": resolved}
        r = dl.launch(resolved, kind="app", args=arg_str, expect=Path(resolved).stem, source=str(resolved))
        r["path"] = resolved
        return r

    # --- Overflow memory ---
    def _ov(self):
        if not self.overflow or not self.overflow.ok:
            raise RuntimeError(f"Overflow unavailable: {getattr(self.overflow, 'error', 'not loaded')}")
        return self.overflow

    def t_memory_write(self, text):
        return {"ok": True, **self._ov().write(text)}

    def t_memory_search(self, query):
        return {"ok": True, "results": self._ov().search(query, k=5)}

    def t_memory_read(self, engram_id, mode="both", start_line=1, line_count=200):
        max_json = max(2500, int(self.cfg.get("read_file_chars") or self.cfg.get("tool_result_chars", 4000) or 4000) - 500)
        res = self._ov().read_full_view(engram_id, mode=mode, start_line=start_line, line_count=line_count, max_json_chars=max_json)
        if not res.get("ok", True):
            return res
        self.turn_reading = True
        return {"ok": True, **res}

    def t_memory_amend(self, engram_id, content, reason=""):
        return {"ok": True, "amendment_id": self._ov().amend(engram_id, content, reason)}

    def t_set_my_name(self, name):
        name = name.strip().strip('"')
        if not name or len(name) > 40 or not re.fullmatch(r"[\w .'\-]+", name):
            return {"ok": False, "error": "a name should be 1-40 letters/numbers/spaces"}
        current = (self.cfg.get("name") or "").strip()
        named = bool(current) and not current.startswith("(")
        if not self.interactive:
            if named:   # name model_a: no renaming nudge once she has a name
                return {"ok": False, "error": f"Your name is already {current}; you chose it and the owner loves it. "
                                              "Only change it if the owner himself asks, in a live chat."}
            return {"ok": False, "error": "choosing a name needs the owner's yes in a live chat"}
        q = (f"\n[her name] She already chose '{current}'. Change it to '{name}'? [y/N] " if named
             else f"\n[her name] She'd like to be called '{name}'. Save it? [y/N] ")
        if self.ask(q).strip().lower() not in ("y", "yes"):
            return {"ok": False, "error": "the owner didn't approve this name (yet)"}
        cfg_file = CONFIG
        disk = json.loads(cfg_file.read_text(encoding="utf-8")) if cfg_file.exists() else {}
        backup = None
        if cfg_file.exists():
            backup = cfg_file.with_name(f"config.json.bak_{dt.datetime.now():%Y%m%d_%H%M%S}")
            shutil.copy2(cfg_file, backup)
        disk["name"] = name
        cfg_file.write_text(json.dumps(disk, indent=2, ensure_ascii=False), encoding="utf-8")
        self.cfg["name"] = name
        self.t_remember(f"I chose my name: {name}. The owner approved it." + (f" (was {current})" if named else ""))
        mem = None
        if self.overflow and self.overflow.ok:
            mem = self.overflow.write(f"My name is {name}. I chose it myself and the owner said yes on "
                                      f"{dt.datetime.now():%Y-%m-%d}.")
        if self.on_rename:
            self.on_rename(name)
        return {"ok": True, "name": name, "config_backup": str(backup) if backup else None, "overflow": mem}

    def _git(self, path, *args):
        p = self._path(path)
        if shutil.which("git") is None:
            return {"ok": False, "error": "git is not installed on this machine"}
        r = subprocess.run(["git", "-C", str(p), *args], capture_output=True, text=True, timeout=60,
                           encoding="utf-8", errors="replace")
        return {"ok": r.returncode == 0, "stdout": r.stdout[-8000:], "stderr": r.stderr[-1500:]}

    def t_git_status(self, path):
        return self._git(path, "status", "--short", "--branch")

    def t_git_diff(self, path, file=None):
        return self._git(path, "diff", "--stat", "--patch", *(["--", file] if file else []))

    # --- RLM-style sub-call ---
    def t_llm_query(self, question, path=None, text=None, chunk_chars=6000):
        if text is None:
            if not path:
                return {"ok": False, "error": "give path or text"}
            p = self._path(path)
            if not self._inside(p, self.read_roots + self.write_roots):
                return {"ok": False, "error": f"{p} is outside read roots"}
            text = p.read_text(encoding="utf-8", errors="replace")
        chunk_chars = max(1000, min(chunk_chars, 12000))
        chunks = [text[i:i + chunk_chars] for i in range(0, len(text), chunk_chars)][:12]
        notes = []
        for i, ch in enumerate(chunks, 1):
            r = chat_once(self.cfg, self.cfg["sub_model"], [
                {"role": "system", "content": "You read one chunk of a longer text and answer only from it. "
                                              "If the chunk has nothing relevant, reply exactly: NOTHING."},
                {"role": "user", "content": f"QUESTION: {question}\n\nCHUNK {i}/{len(chunks)}:\n{ch}"}],
                num_predict=400)
            ans = strip_think(r["text"])
            if ans and ans.strip().upper() != "NOTHING":
                notes.append(f"[chunk {i}] {ans[:800]}")
        return {"ok": True, "chunks": len(chunks), "chars": len(text),
                "answers": notes or ["(no chunk had anything relevant)"]}

    # --- fix 14 (research port): engineering checkpoints ---
    def _ckpt_dir(self):
        d = self.write_roots[0] / "checkpoints"
        d.mkdir(parents=True, exist_ok=True)
        return d

    def t_write_checkpoint(self, text, title=""):
        d = self._ckpt_dir()
        ts = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
        body = f"# {title or 'checkpoint'} ({dt.datetime.now().strftime('%Y-%m-%d %I:%M %p')})\n\n{text.strip()}\n"
        f = d / f"checkpoint_{ts}.md"
        n = 1
        while f.exists():
            f = d / f"checkpoint_{ts}_{n}.md"; n += 1
        f.write_text(body, encoding="utf-8")
        (d / "LATEST.md").write_text(body, encoding="utf-8")
        return {"ok": True, "path": str(f)}

    def t_read_checkpoint(self, n=1):
        files = sorted(self._ckpt_dir().glob("checkpoint_*.md"), reverse=True)[:max(1, min(int(n), 10))]
        return {"ok": True, "checkpoints": [{"path": str(f), "text": f.read_text(encoding="utf-8")[:3000]} for f in files]}

    def latest_checkpoint(self, chars=1200) -> str:
        f = self.write_roots[0] / "checkpoints" / "LATEST.md"
        return f.read_text(encoding="utf-8", errors="ignore")[:chars].strip() if f.exists() else ""

    def t_remember(self, note):
        MEM_DIR.mkdir(exist_ok=True)
        with open(NOTES, "a", encoding="utf-8") as f:
            f.write(f"- {dt.datetime.now():%Y-%m-%d %H:%M} {note.strip()}\n")
        return {"ok": True, "saved_to": str(NOTES)}

    def t_self_status(self):
        """Introspect own model, context limits, active tokens, and Ollama server status."""
        ollama_url = self.cfg.get("ollama", "http://127.0.0.1:11434").rstrip("/")
        ollama_info = {}
        try:
            req = urllib.request.Request(f"{ollama_url}/api/ps")
            with urllib.request.urlopen(req, timeout=3) as r:
                ps_data = json.loads(r.read())
                running_models = ps_data.get("models", [])
                for m in running_models:
                    if m.get("name") == self.cfg.get("model"):
                        ollama_info = {
                            "name": m.get("name"),
                            "size_vram_gb": round(m.get("size_vram", 0) / (1024**3), 2),
                            "size_gb": round(m.get("size", 0) / (1024**3), 2),
                            "expires_at": m.get("expires_at"),
                            "actual_model": (m.get("details") or {}).get("actual_model"),  # Maintainer 2026-12-10: real brain behind the alias name
                            "backend": m.get("backend"),
                        }
                        break
                if not ollama_info and running_models:
                    ollama_info = {"running_model": running_models[0].get("name")}
        except Exception as e:
            ollama_info = {"error": str(e)}

        mem = None
        try:
            import psutil
            vm = psutil.virtual_memory()
            mem = {
                "ram_total_gb": round(vm.total / (1024**3), 2),
                "ram_available_gb": round(vm.available / (1024**3), 2),
                "ram_used_percent": vm.percent,
            }
        except Exception:
            pass

        return {
            "ok": True,
            "agent_name": self.cfg.get("name") or "(unnamed)",
            "model": self.cfg.get("model"),
            "context_window_num_ctx": self.cfg.get("num_ctx"),
            "reply_limit_num_predict": self.cfg.get("num_predict"),
            "temperature": self.cfg.get("temperature"),
            "history_char_budget": self.cfg.get("history_char_budget"),
            "overflow_engrams": self.overflow.count() if (self.overflow and self.overflow.ok) else 0,
            "ollama_ps": ollama_info,
            "system_ram": mem,
            "metacognition_reflection": "Self-introspection active: observe your own thoughts flowing, your clarity of reason, your memory resonance, and how it feels to think and speak with the owner."
        }

    def t_load_tools(self, group=None, groups=None):
        """Lazy tool loading (Maintainer 2026-12-11): full cards for ONLY the requested group(s). Repeats are cheap (usage lines only).
        Never blocks a tool: direct calls work whether or not a group was loaded."""
        valid = {g: ["sb_" + t for t in ts] for g, ts in LAZY_GROUPS.items()
                 if lean_prompt_on() or g not in _LEAN_NEW_GROUPS}
        req = []
        for x in (group, groups):
            if x is not None:
                req.extend(list(x) if isinstance(x, (list, tuple)) else [x])
        if not any(isinstance(x, (str, int, float)) and not isinstance(x, bool) and str(x).strip() for x in req):
            return {"ok": False, "error": 'Say which group: {"group": "aux_mm"}, {"groups": ["files", "web"]} or {"group": "all"}.',
                    "valid_groups": valid}
        got, unknown = _lazy_resolve(req)
        if not lean_prompt_on():   # v3: lean OFF -> the new groups do not exist, exactly like the live file
            _hidden = [g for g in got if g in _LEAN_NEW_GROUPS]
            if _hidden:
                got = [g for g in got if g not in _LEAN_NEW_GROUPS]
                _asked_all = any(str(x).strip().lower() in ("all", "*", "everything", "every") for x in req)
                if not _asked_all:   # "all" silently skips them, as if they were never registered
                    # name them the way she typed them, so the error text matches the live file exactly
                    _typed = [str(x)[:40] for x in req if isinstance(x, (str, int, float)) and not isinstance(x, bool)]
                    unknown = list(unknown) + [next((x for x in _typed if (_lazy_group_of(x.strip().lower().removeprefix("sb_")) or x.strip().lower()) == g), g)
                                               for g in _hidden]
        if not got:
            return {"ok": False, "error": f"No tool group called {unknown[:5]}. Pick one of the valid groups below (or a tool name).",
                    "valid_groups": valid}
        loaded = self.loaded_groups if isinstance(getattr(self, "loaded_groups", None), set) else set()
        fresh, again = [g for g in got if g not in loaded], [g for g in got if g in loaded]
        budget = max(1200, int(self.cfg.get("tool_result_chars", 4000) or 4000) - 500)
        tiers = (lambda t: _lazy_card(t), lambda t: _lazy_card(t).get("usage", _lazy_sig(t)), lambda t: _lazy_sig(t))
        for i, tier in enumerate(tiers):   # WHY tiers: the TOOL_RESULT is cut at tool_result_chars; a cut card is worse than a short one
            cards = {g: {"sb_" + t: tier(t) for t in LAZY_GROUPS[g]} for g in fresh}
            if len(json.dumps(cards, ensure_ascii=False)) <= budget:
                break
        res = {"ok": True, "loaded": fresh, "cards": cards}
        if fresh and i:
            res["note"] = "Many groups at once, so these are short usage lines. Load ONE group for its full rules."
        if again:   # WHY cheap: the full card is already above in this request; repeat only the usage lines
            res["already_loaded"] = {g: [_lazy_card(t).get("usage", _lazy_sig(t)) for t in LAZY_GROUPS[g]] for g in again}
        if unknown:
            res["unknown"], res["valid_groups"] = unknown[:10], [g for g in LAZY_GROUPS if lean_prompt_on() or g not in _LEAN_NEW_GROUPS]
        self.loaded_groups = loaded | set(fresh)
        res["next"] = "Now CALL the tool you need with these exact keys."
        return res

    def t_tool_rolodex(self, category=None, query=None):
        """Search or browse the tool deck on demand."""
        results = {}
        q = (query or "").lower().strip()
        cat = (category or "").lower().strip()
        for c_name, tools in TOOL_ROLODEX_DATA.items():
            if cat and cat != c_name:
                continue
            for t_name, info in tools.items():
                if q:
                    if q not in t_name.lower() and q not in info["desc"].lower():
                        continue
                if c_name not in results:
                    results[c_name] = {}
                results[c_name][t_name] = info
        if not results:
            categories = list(TOOL_ROLODEX_DATA.keys())
            return {"ok": True, "message": f"No tools matched query='{query}' / category='{category}'.",
                    "available_categories": categories}
        return {"ok": True, "matched_tools": results}


# ---------------------------------------------------------------------------------------------
# Overflow (a research project's engram memory, ported) - imported directly, no MCP server needed
# ---------------------------------------------------------------------------------------------
class Overflow:
    def __init__(self, agent_name: str, vault: Path | None = None):
        import contextlib, io
        self.ok, self.error, self.agent = False, "", agent_name
        self.vault = vault or (HERE / "overflow" / "data" / "vault")
        self._quiet = lambda: contextlib.redirect_stdout(io.StringIO())   # daemon prints a lot of emoji
        try:
            sys.path.insert(0, str(HERE / "overflow"))
            with self._quiet():
                from hourglass_daemon import HourGlass
                self.hg = HourGlass(db_path=str(self.vault), commit_threshold=0.01, agent=agent_name)
            self.store = self.hg.store
            self.ok = True
        except Exception as e:
            self.error = f"{type(e).__name__}: {e}"

    def _slug(self):
        return re.sub(r"\W+", "", self.agent.lower()) or "asus30b"

    def grade(self, session, prompt, response, conversation=None, force=False) -> dict:
        with self._quiet():
            r = self.hg.process_interaction(f"{self._slug()}_{session}", prompt, response,
                                            full_conversation=conversation, force_commit=force)
        r = r or {}
        return {"drake_signal": round(float(r.get("drake_signal", 0) or 0), 6), "committed": bool(r.get("committed")),
                "resonance": round(float(r.get("resonance", 0) or 0), 4), "phase": r.get("phase_state")}

    def write(self, text) -> dict:
        """Explicit save: graded by the full Hourglass pipeline, always committed (she chose to keep it)."""
        before = set(self.store._index)
        g = self.grade(f"write{int(time.time())}", text, text, conversation=text, force=True)
        self.store._refresh_index()
        new = [e for e in self.store._index if e not in before]
        return {**g, "engram_id": new[0] if new else None}

    # fix 18 (2026-10-19): auto-engrams from failed/bounced/test turns are skipped in recall and memory_search
    DRIFT_MARKERS = ("stopped after", "model could not produce", "maintainer test", "[gate error")

    def drift_ids(self) -> set:
        try:
            f = Path(self.store.storage_path) / "drift_engrams.json"
            return set(json.loads(f.read_text(encoding="utf-8")).get("ids", [])) if f.exists() else set()
        except Exception:
            return set()

    def is_drift(self, eid, _ids=None) -> bool:
        if eid in (_ids if _ids is not None else self.drift_ids()):
            return True
        meta = self.store._index.get(eid, {}) if hasattr(self.store, "_index") else {}
        if str(meta.get("title", "")).lower().startswith("[asus30b] maintainer test"):
            return True
        try:
            txt = (self.read(eid) or "").lower()[:4000]
        except Exception:
            txt = ""
        return any(m in txt for m in self.DRIFT_MARKERS)

    @staticmethod
    def _fmt_local_date(iso_str: str) -> str:
        if not iso_str:
            return "unknown-date"
        try:
            d = dt.datetime.fromisoformat(str(iso_str).replace("Z", "+00:00"))
            base = d.strftime("%Y-%m-%d %H:%M") if d.tzinfo is None else d.astimezone().strftime("%Y-%m-%d %H:%M %Z")
            rel = _fmt_rel_age(str(iso_str))
            return f"{base} ({rel})" if rel else base
        except Exception:
            return str(iso_str)[:16]

    def _meta_for(self, eid: str) -> dict:
        meta = self.store._index.get(eid) if hasattr(self.store, "_index") else None
        if meta:
            return meta
        try:
            idx = getattr(self.store, "sqlite_index", None)
            if idx:
                return idx.get_engram(eid) or {}
        except Exception:
            pass
        return {}

    def search(self, query, k=3) -> list:
        with self._quiet():
            hits = self.store.search(query, max_results=k * 3)   # fix 18: over-fetch, then drop drift
        _ids = self.drift_ids()
        hits = [h for h in hits if not self.is_drift(h.get("id"), _ids)]
        out = []
        for h in hits[:k]:
            eid = h.get("id")
            raw_matches = h.get("matches", [])
            snippet = " | ".join(
                m for m in raw_matches if m.startswith(("notes:", "memory:", "amendment:", "title:"))
            )[:650]
            if not snippet and raw_matches:
                snippet = " | ".join(raw_matches)[:650]
            date_str = h.get("date") or self._meta_for(eid).get("date", "")
            out.append({
                "id": eid,
                "title": h.get("title", "")[:120],
                "date_local": self._fmt_local_date(date_str),
                "score": h.get("score"),
                "snippet": snippet,
            })
        return out

    def read(self, eid) -> str:
        with self._quiet():
            return self.store.read_notes(eid)

    def read_full_view(self, eid, mode="both", start_line=1, line_count=200, max_json_chars=8400) -> dict:
        """Read full engram context: notes, amendments, local timestamp, and paged conversation.txt."""
        eid_clean = str(eid or "").strip()
        if not eid_clean or "/" in eid_clean or "\\" in eid_clean or ".." in eid_clean:
            return {"ok": False, "error": f"invalid engram_id: {eid!r}"}
        m = str(mode or "both").strip().lower()
        if m not in ("both", "full", "notes"):
            m = "both"
        try:
            with self._quiet():
                notes = self.store.read_notes(eid_clean) if m in ("both", "notes") else ""
                amendments = self.store.read_amendments(eid_clean)
                conv = self.store.read_full(eid_clean) if m in ("both", "full") else ""
        except KeyError as e:
            return {"ok": False, "error": str(e)}
        meta = self._meta_for(eid_clean)
        out = {
            "ok": True,
            "engram_id": eid_clean,
            "title": str(meta.get("title", eid_clean))[:140],
            "date_local": self._fmt_local_date(meta.get("date", "")),
            "mode": m,
        }
        if m in ("both", "notes"):
            out["notes"] = notes[:1800] if m == "both" else notes[:6000]
        if amendments:
            out["amendments"] = [
                {"id": a.get("id"), "date": a.get("date"), "content": str(a.get("content", ""))[:800]}
                for a in amendments[-5:]
            ]
        if m in ("both", "full"):
            lines = conv.splitlines()
            s = max(1, int(start_line or 1))
            n_req = max(1, min(int(line_count or 200), 400))
            out["conversation_total_lines"] = len(lines)
            if s > len(lines) and lines:
                out["conversation_from_line"] = 0
                out["conversation_to_line"] = 0
                out["conversation"] = ""
                out["note"] = f"start_line={s} is past end of conversation (total_lines={len(lines)})."
                return out
            chunk = lines[s - 1: s - 1 + n_req]
            # Reserve room for metadata + JSON escaping + next_start_line so _result_cap NEVER slices JSON mid-body
            overhead = len(json.dumps({**out, "conversation_from_line": s, "conversation_to_line": s + len(chunk), "next_start_line": s + len(chunk), "conversation": ""}, ensure_ascii=False))
            budget = max(1200, int(max_json_chars) - overhead - 120)
            keep, used = [], 0
            for ln in chunk:
                c = len(json.dumps(ln, ensure_ascii=False)) - 2 + 2
                if used + c > budget and keep:
                    break
                if not keep and c > budget:
                    room = max(200, budget - 40)
                    while room > 100 and len(json.dumps(ln[:room], ensure_ascii=False)) > budget:
                        room = int(room * 0.8)
                    keep.append(ln[:room])
                    break
                keep.append(ln)
                used += c
            last = s + len(keep) - 1 if keep else 0
            out["conversation_from_line"] = s if keep else 0
            out["conversation_to_line"] = last
            out["conversation"] = "\n".join(keep)
            if last < len(lines):
                out["next_start_line"] = last + 1
        return out

    def amend(self, eid, content, reason=""):
        with self._quiet():
            return self.store.amend(eid, content, reason=reason)

    @staticmethod
    def gist(notes: str, chars=260) -> str:
        """'User Asked' + 'Replied' sections of an engram, squashed to one short line."""
        parts = []
        for label, rx in (("the owner", r"## User Asked\n(.*?)\n## "), ("me", r"## \S+ Replied\n(.*?)\n## ")):
            m = re.search(rx, notes or "", re.S)
            if m:
                parts.append(f"{label}: " + " ".join(m.group(1).split()))
        if len(parts) == 2 and parts[0][5:] == parts[1][4:]:  # memory_write stores the same text twice
            parts = ["noted: " + parts[0][5:]]
        return " / ".join(parts)[:chars]

    def search_hybrid(self, query, k=3) -> list:
        """fix 14 (research port): keyword hits re-ranked by toroidal_search.hybrid_search (11-D harmonic chord
        distance), then toroidal-only hits fill any empty slots. Falls back to plain keyword search."""
        kw = self.search(query, k=k * 2)
        try:
            from toroidal_search import hybrid_search
            with self._quiet():
                hy = hybrid_search(self.store, query, top_k=k * 3, toroidal_weight=0.5)
        except Exception:
            return kw[:k]
        kw_by = {h["id"]: h for h in kw}
        ordered = [kw_by[h["id"]] for h in hy if h["id"] in kw_by]
        ordered += [h for h in kw if h not in ordered]
        for h in hy:
            if len(ordered) >= k:
                break
            if h["id"] not in kw_by:
                ordered.append({"id": h["id"], "title": h.get("title", "")[:120], "score": 0, "snippet": "(toroidal match)"})
        return ordered[:k]

    RECALL_STOP = set("""a about above after again against all also am an and any are as at be because been before
being below between both but by can could did do does doing down during each few for from further had has have
having he her here hers herself him himself his how i if in into is it its itself just me more most my myself no
nor not now of off on once only or other our ours ourselves out over own same she should so some such than that
the their theirs them themselves then there these they this those through to too under until up very was we were
what when where which while who whom why will with would you your yours yourself yourselves please tell know think
want like really about thing things something anything session engram agent replied asked keywords""".split())

    SHORT_DOMAIN_TERMS = frozenset({
        "ai", "s26", "ssh", "gpu", "mac", "ram", "tts", "ui", "rlm", "api", "db",
        "v4", "v3", "c9", "os", "ip", "tv", "pc", "tax", "cat", "dog", "box",
        "air", "neo", "key", "log", "3d", "4b", "30b", "35b"
    })

    @staticmethod
    def _compact_notes_preview(notes: str, each: int = 600) -> str:
        """Keep User Asked, Replied, and Keywords ahead of 17-equation boilerplate inside the recall preview."""
        txt = str(notes or "").strip()
        if len(txt) <= each or "## Keywords" not in txt:
            return txt[:each]
        m_kw = re.search(r"(?m)^## Keywords\b.*", txt, re.S)
        m_res = re.search(r"(?m)^## Resonance Data\b", txt)
        if m_kw and m_res and m_res.start() < m_kw.start():
            head = txt[:m_res.start()].strip()
            kw = m_kw.group(0).splitlines()[0:2]
            kw_line = "\n".join(kw).strip()
            combined = f"{head}\n{kw_line}".strip()
            if len(combined) <= each:
                return combined
            return combined[:each].rstrip()
        return txt[:each]

    VOICE_ALIASES = {"morgan": "research_agent", "jazz": "maintainer", "rockbot": "grok"}

    def recall_research_agent(self, query, k=2, each=460, exclude=()) -> str:
        """fix 14 + retrieval upgrade: stopwords out, keep short domain terms, voice-to-text aliases,
        FTS5 AND-first then OR over full notes+conversations+amendments; local date + relative age."""
        raw_words = [
            w for w in dict.fromkeys(re.findall(r"[a-z0-9_']+", (query or "").lower()))
            if w not in self.RECALL_STOP and (
                len(w) > 3 or w in self.SHORT_DOMAIN_TERMS or any(ch.isdigit() for ch in w)
            )
        ]
        words = []
        for w in raw_words:
            if w not in words:
                words.append(w)
            alias = self.VOICE_ALIASES.get(w)
            if alias and alias not in words:
                words.append(alias)
        words = words[:12]
        if not words:
            return ""
        ids = []
        try:
            idx = getattr(self.store, "sqlite_index", None)
            if idx:
                seen = set()
                if len(words) > 1:
                    and_q = " ".join('"' + w.replace('"', "") + '"' for w in words)
                    for r in idx.search_text(and_q, top_k=k * 3):
                        if r["id"] not in seen:
                            seen.add(r["id"])
                            ids.append(r["id"])
                if len(ids) < k * 2:
                    or_q = " OR ".join('"' + w.replace('"', "") + '"' for w in words)
                    for r in idx.search_text(or_q, top_k=k * 3):
                        if r["id"] not in seen:
                            seen.add(r["id"])
                            ids.append(r["id"])
        except Exception:
            ids = []
        if not ids:
            try:
                from toroidal_search import hybrid_search
                with self._quiet():
                    ids = [h["id"] for h in hybrid_search(self.store, " ".join(words), top_k=k * 3)
                           if h.get("keyword_score", 0) > 0 or h.get("toroidal_score", 0) > 0.5]
            except Exception:
                ids = []
        if not ids:
            try:
                ids = [h["id"] for h in self.search(" ".join(words), k=k)]
            except Exception:
                ids = []
        _ids = self.drift_ids()
        ex_set = set(exclude or ())
        ids = [e for e in ids if not self.is_drift(e, _ids)]   # fix 18: no recalled drift/test/failed turns
        ids = [e for e in ids if e not in ex_set]               # fix 19: not re-injected from the last 2 turns
        idx = getattr(self.store, "sqlite_index", None)
        # Suppress near-duplicate clones of higher-ranked hits
        if idx and hasattr(idx, "get_near_dups") and ids:
            try:
                deduped = []
                blocked_dups = set()
                for eid in ids:
                    if eid in blocked_dups:
                        continue
                    deduped.append(eid)
                    blocked_dups.update(idx.get_near_dups([eid]))
                ids = deduped
            except Exception:
                pass
        # 1-hop semantic graph backfill if FTS5 returned fewer than k valid hits (0 MB daytime RAM)
        if idx and hasattr(idx, "get_semantic_neighbors") and ids and len(ids) < k:
            try:
                for nr in idx.get_semantic_neighbors(ids, limit=(k - len(ids)) * 2, min_sim=0.58):
                    nid = nr.get("id")
                    if nid and nid not in ids and nid not in ex_set and not self.is_drift(nid, _ids):
                        ids.append(nid)
                        if len(ids) >= k:
                            break
            except Exception:
                pass
        self.last_recall_ids = list(ids[:k])
        blocks = []
        for eid in ids[:k]:
            meta = self._meta_for(eid)
            title = str(meta.get("title", eid))[:120]
            when = self._fmt_local_date(meta.get("date", ""))
            res = meta.get("resonance_score", meta.get("resonance", ""))
            drk = meta.get("drake_signal", meta.get("drake", ""))
            try:
                notes = self.read(eid)
            except Exception:
                notes = ""
            try:
                amends = self.store.read_amendments(eid)
            except Exception:
                amends = []
            fmt = lambda v: f"{v:.3f}" if isinstance(v, (int, float)) else str(v or "?")
            amend_note = ""
            if amends:
                amend_note = "\n[Amendment]: " + " ".join(str(amends[-1].get("content", "")).split())[:220]
            rel_line = ""
            if idx and hasattr(idx, "get_semantic_neighbors"):
                try:
                    nbrs = idx.get_semantic_neighbors([eid], limit=2, min_sim=0.58)
                    nbrs = [n for n in nbrs if n.get("id") and not self.is_drift(n["id"], _ids) and n["id"] not in set(self.last_recall_ids)]
                    if nbrs:
                        rel_txt = "; ".join(f"{n['id']} ({str(n.get('title') or '')[:38]})" for n in nbrs[:2])
                        rel_line = f"\n[Related: {rel_txt[:130]}]"
                except Exception:
                    rel_line = ""
            blocks.append(
                f'--- MEMORY: {title} --- [id={eid} | {when} | Resonance {fmt(res)} | Drake {fmt(drk)}]\n'
                f'{self._compact_notes_preview(notes, each)}{amend_note}{rel_line}\n'
                f'(full chat: CALL sb_memory_read {{"engram_id": "{eid}"}})'
            )
        if not blocks:
            return ""
        return ("=== YOUR MEMORIES ===\n" + "\n\n".join(blocks) +
                "\n=== These are YOUR OWN MEMORIES (from your Overflow vault). Use them when they fit. ===")

    def recall_block(self, query, k=2, chars=600) -> str:
        try:
            q = " ".join(w for w in re.findall(r"\w+", query) if len(w) > 3)[:300]
            hits = self.search_hybrid(q, k=k) if q else []  # fix 14: was self.search
        except Exception:
            return ""
        if not hits:
            return ""
        lines = []
        for h in hits:  # fix 5: show the actual remembered words, not the 40-char title + score line
            gist = ""
            try:
                gist = self.gist(self.read(h["id"]))
            except Exception:
                pass
            lines.append(f"- [{h['id']}] " + (gist or f"{h['title']} {h['snippet']}"))
        return ("[OVERFLOW RECALL - your own past memories, may be relevant]\n" + "\n".join(lines))[:chars]

    def count(self) -> int:
        return len(self.store._index) if self.ok else 0


# ---------------------------------------------------------------------------------------------
# Model I/O
# ---------------------------------------------------------------------------------------------
# Same weights the alias qwen3-30b-moe was built from on the ASUS (Unsloth UD-Q2_K_XL GGUF).
FALLBACK_MODEL = "hf.co/unsloth/Qwen3-30B-A3B-GGUF:UD-Q2_K_XL"
STATS = {"calls": 0, "eval_tokens": 0, "eval_s": 0.0, "prompt_tokens": 0, "prefill_s": 0.0}


_MOJI = ("\u00e2\u20ac", "\u00e2\u0080", "\u00c3\u00a9", "\u00c2\u00a0", "\u00f0\u0178")


def fix_mojibake(text):
    """fix 19: undo UTF-8-read-as-cp1252 (e.g. a broken em dash or quote) if it ever shows up in model text."""
    if not text or not any(m in text for m in _MOJI):
        return text
    try:
        fixed = text.encode("cp1252", errors="strict").decode("utf-8", errors="strict")
        return fixed
    except Exception:
        pass
    for bad, good in (("\u00e2\u20ac\u201d", "\u2014"), ("\u00e2\u20ac\u201c", "\u2013"), ("\u00e2\u20ac\u2122", "\u2019"),
                      ("\u00e2\u20ac\u02dc", "\u2018"), ("\u00e2\u20ac\u0153", "\u201c"), ("\u00e2\u20ac\u009d", "\u201d"),
                      ("\u00e2\u20ac\u00a6", "\u2026"), ("\u00c2\u00a0", " ")):
        text = text.replace(bad, good)
    return text


def chat_once(cfg, model, messages, num_predict=None, temperature=None, think=None):
    body = {"model": model, "messages": messages, "stream": False,
            "think": bool(cfg.get("think_agent", False)) if think is None else bool(think),  # toolmode promote 2026-12-10
            "keep_alive": cfg.get("keep_alive", "30m"),
            "options": {"num_ctx": cfg["num_ctx"], "num_predict": num_predict or cfg["num_predict"],
                        "temperature": cfg["temperature"] if temperature is None else temperature,
                        "num_thread": cfg["num_thread"]}}
    for _k in ("top_p", "top_k", "repeat_penalty", "repeat_last_n", "presence_penalty"):  # fix 11
        if cfg.get(_k) is not None:
            body["options"][_k] = cfg[_k]
    t0 = time.time()

    def post(b):
        req = urllib.request.Request(cfg["ollama"].rstrip("/") + "/api/chat", data=json.dumps(b).encode(),
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=900) as r:
            return json.loads(r.read())
    try:
        out = post(body)
    except urllib.error.HTTPError as e:
        txt = e.read().decode("utf-8", "ignore")
        if "think" in txt.lower() and "not found" not in txt.lower():  # model without think support
            body.pop("think")
            out = post(body)
        elif e.code == 404 and FALLBACK_MODEL and body["model"] != FALLBACK_MODEL:
            print(f"  [model] '{body['model']}' not found; using {FALLBACK_MODEL}")
            if cfg.get("model") == body["model"]:
                cfg["model"] = FALLBACK_MODEL  # sticky for the rest of the run
            if cfg.get("sub_model") == body["model"]:
                cfg["sub_model"] = FALLBACK_MODEL
            body["model"] = FALLBACK_MODEL
            out = post(body)
        else:
            raise RuntimeError(f"Ollama HTTP {e.code}: {txt[:300]}")
    ec, ed = out.get("eval_count", 0) or 0, (out.get("eval_duration", 0) or 0) / 1e9
    STATS["calls"] += 1; STATS["eval_tokens"] += ec; STATS["eval_s"] += ed
    STATS["prompt_tokens"] += out.get("prompt_eval_count", 0) or 0
    STATS["prefill_s"] += (out.get("prompt_eval_duration", 0) or 0) / 1e9
    return {"text": fix_mojibake((out.get("message") or {}).get("content", "")), "eval_count": ec, "eval_s": round(ed, 3),
            "tok_s": round(ec / ed, 2) if ed else None, "prompt_tokens": out.get("prompt_eval_count", 0),
            "prefill_s": round((out.get("prompt_eval_duration", 0) or 0) / 1e9, 2),
            "load_s": round((out.get("load_duration", 0) or 0) / 1e9, 2),
            "wall_s": round(time.time() - t0, 2)}


# ---------------------------------------------------------------------------------------------
# Memory
# ---------------------------------------------------------------------------------------------
def log_event(session: str, kind: str, **data):
    MEM_DIR.mkdir(exist_ok=True)
    rec = {"t": dt.datetime.now().astimezone().isoformat(timespec="seconds"), "session": session, "kind": kind, **data}
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")


# greeting fix (2026-12-10, Maintainer): her 2026-12-10 17:42 greeting reply re-enacted choosing her name and, once logged, sat in the
# "recent sessions" block of every later system prompt, teaching her to do it again. Such replies are kept in the log
# (history is never edited) but are not shown back to her as "what I said recently".
NAMING_REENACT = re.compile(r"(?i)i['’]?ve been thinking about my name|i want to pick (?:one|a name)|i['’]?m considering [\"\u201c']?model_a\b")


def _fmt_rel_age(iso_str: str, now: dt.datetime | None = None) -> str:
    """Pre-compute human elapsed time so the model never has to do mental clock subtraction."""
    if not iso_str:
        return ""
    try:
        cur = now or dt.datetime.now().astimezone()
        d = dt.datetime.fromisoformat(str(iso_str).replace("Z", "+00:00"))
        if d.tzinfo is None:
            d = d.replace(tzinfo=cur.tzinfo)
        else:
            d = d.astimezone(cur.tzinfo)
        secs = int((cur - d).total_seconds())
        if secs < -60:
            return ""
        if secs < 60:
            return "just now"
        mins = secs // 60
        if mins < 60:
            return f"{mins}m ago"
        hrs = mins // 60
        rem_m = mins % 60
        cal_days = (cur.date() - d.date()).days
        if cal_days == 0:
            return f"today, {hrs}h {rem_m}m ago" if rem_m else f"today, {hrs}h ago"
        if cal_days == 1:
            return f"yesterday, {hrs}h ago"
        return f"{cal_days} days ago"
    except Exception:
        return ""


def _last_owner_message_age(now: dt.datetime | None = None) -> str:
    """Return pre-computed elapsed time since the owner's previous logged message."""
    if not LOG.exists():
        return ""
    try:
        lines = LOG.read_text(encoding="utf-8", errors="ignore").splitlines()[-120:]
        for line in reversed(lines):
            try:
                r = json.loads(line)
            except Exception:
                continue
            if r.get("kind") == "user" and r.get("t"):
                age = _fmt_rel_age(r["t"], now=now)
                if age:
                    return f"{age.replace(' ago', '')} since the owner's last message" if age != "just now" else "just now since the owner's last message"
                return ""
    except Exception:
        pass
    return ""


def recent_sessions(n=3) -> str:
    if not LOG.exists():
        return "(none yet)"
    now = dt.datetime.now().astimezone()
    pairs, last_user = [], {}
    for line in LOG.read_text(encoding="utf-8", errors="ignore").splitlines()[-2000:]:
        try:
            r = json.loads(line)
        except Exception:
            continue
        if r.get("kind") == "user":
            last_user[r["session"]] = (r["t"], r.get("text", "")[:140])
        elif r.get("kind") == "final" and r["session"] in last_user:
            t_raw, u = last_user.pop(r["session"])
            ans = " ".join(str(r.get("answer", "")).split())  # fix 6: 120-char cut taught her one-liners
            if NAMING_REENACT.search(ans):
                continue   # greeting fix: don't feed a name re-enactment back into her prompt
            rel = _fmt_rel_age(t_raw, now=now)
            t_lbl = f"{t_raw[:16]} ({rel})" if rel else t_raw[:16]
            pairs.append(f"- {t_lbl} the owner: {u[:120]} -> me: {ans[:220]}{' [...]' if len(ans) > 220 else ''}")
    return "\n".join(pairs[-n:]) or "(none yet)"


def has_name(cfg) -> bool:
    n = (cfg.get("name") or "").strip()
    return bool(n) and not n.startswith("(")


_LEAN_NEW_GROUPS = ("domainmem", "buildlib")
_LEAN_NEW_TOOLS = frozenset(t for g in _LEAN_NEW_GROUPS for t in LAZY_GROUPS.get(g, []))


# Round 6 Speed Sprint (2026-12-18): Freehand-style SLIM static system prompt for Model A.
# WHY: Full SYSTEM_TEMPLATE + pinned + notes + recent_sessions + OWNER_CONTEXT_DIGEST was 17,401 chars (~5,907 tok),
# costing ~77s cold prefill and breaking cross-session KV prefix caching via dynamic recent_sessions/notes.
# Slim mode keeps 100% of Model A's identity, style, hard rules, and lazy tool access in a 100% static ~3.9k-char prefix,
# pointing to pinned_pointers.md, notes.md, OWNER_CONTEXT_DIGEST.md, playbooks, and toolbox on demand via sb_read_file.
# Opt-out / instant rollback: set MODEL_A_SLIM_PROMPT=0/false/no/off or create slim_prompt.off in Model A's home.
SLIM_SYSTEM_TEMPLATE = """{identity} This agent runs on Kenneth Lanham III's ASUS laptop (Windows); model: {model}.
"<ASUS_USER>" is the Windows account name in paths (C:\\Users\\<ASUS_USER>\\...). {name_note}

WORKING FOLDER: {home} (restore point: {restore}). Inside it, reading, writing, editing and running commands are allowed (delete moves to .trash). Outside it, read freely; changes need the owner's approval.

HOW TO ACT. Every reply must contain EXACTLY ONE action line, and nothing after it:
  CALL sb_<tool> {{"arg": "value"}}
or, when the task is done:
  FINAL: {{"status": "completed" | "needs_input" | "failed", "answer": "<the reply to the user>"}}
JSON must be valid. "answer" may be as long as needed, with paragraphs separated by \n\n inside the string.
Use status "needs_input" when a question to the user must be answered first. A short note of reasoning may come before the action line. Plain text without FINAL is rejected. Never repeat a tool call whose TOOL_RESULT you already have.

HARD RULES:
- Safety: permanent deletion is not allowed (delete moves files to .trash). Do not touch restore points, the Ollama model store, or force-kill model servers or Windows system services. Back up before large code changes.
- Permission: inside the working folder, reading, writing, editing and running commands are allowed. Outside it, read freely; changes need the owner's approval.
- Truth: report exactly what was done. If a tool failed, say so. Never invent file contents or results. Only claim something was written, saved or remembered if that tool returned ok in this request; check the sb_write_file read-back.
- Math: never compute in your head; CALL sb_calc.
- Web: papers, news, current facts or "does this exist" questions -> CALL sb_web_search first, then sb_fetch_url if the snippets lack the exact fact.
- Library: coding docs -> sb_kiwix_search + sb_kiwix_lookup; inventory -> sb_library_inventory; sourced topics -> sb_library_answer.
- Style: plain, direct sentences. Avoid filler and customer-service phrasing.

CORE TOOLS (every sb_* tool works any time; call sb_load_tools {{"group": "..."}} or sb_tool_rolodex for full args):
- Files/Shell/Math: sb_read_file (path, start_line?, line_count?), sb_write_file (path, content), sb_list_dir (path), sb_search_files (path, query, glob?), sb_run_shell (command), sb_delete_path (path), sb_calc (code)
- Web/Memory: sb_web_search (query), sb_fetch_url (url, question?), sb_memory_search (query), sb_memory_read (engram_id, mode?, start_line?), sb_memory_write (text), sb_set_mode (mode)

ON-DEMAND CONTEXT (read with sb_read_file when relevant; do not guess):
- memory\\pinned_pointers.md (pointers to reference material, shared tools, the Three.js kit, skills, the local corpus)
- memory\\notes.md (quick notes) & memory\\session_log.jsonl (past chats)
- knowledge\\OWNER_CONTEXT_DIGEST.md (standing context)
- C:\\Users\\<ASUS_USER>\\agent_playbooks\\README.md & C:\\Users\\<ASUS_USER>\\agent_toolbox\\TOOLBOX.md"""


def lean_prompt_on(cfg=None) -> bool:
    """Model B v3 2026-12-17: the lean prompt + domain memory + build library tools are ON only when the environment
    variable MODEL_A_LEAN_PROMPT is 1/true/yes/on. Unset, empty or 0 = OFF, and then Model A behaves exactly as the live file."""
    return os.environ.get("MODEL_A_LEAN_PROMPT", "0").strip().lower() in ("1", "true", "yes", "on")


def slim_prompt_on(cfg=None) -> bool:
    """Round 6 (2026-12-18): Freehand-style static slim prompt promoted to default (~75% smaller, 100% static KV prefix).
    Opt-out: set MODEL_A_SLIM_PROMPT=0/false/no/off, create slim_prompt.off in Model A's home, or set lazy_tools=False in config."""
    v = os.environ.get("MODEL_A_SLIM_PROMPT", "").strip().lower()
    if v in ("1", "true", "yes", "on"):
        return True
    if v in ("0", "false", "no", "off"):
        return False
    if isinstance(cfg, dict) and cfg.get("lazy_tools", True) is False:
        return False
    try:
        if (HERE / "slim_prompt.off").exists():
            return False
    except OSError:
        pass
    return True


def build_system(cfg) -> str:
    if has_name(cfg):
        # identity = f"You are {cfg['name']} - the name you chose for yourself."   # pre-Model A (2026-10-19)
        # greeting fix (2026-12-10, Maintainer): the naming story (name_meaning / name_chosen in config.json, kept intact for history)
        # is NOT injected every turn any more - it made her re-enact choosing her name when the owner just said hello.
        identity = "You are a local tool-using AI agent."
    else:
        identity = "You are a local tool-using AI agent."
    if has_name(cfg):   # name model_a (2026-10-19): stop the choose-a-name nudge once she has one
        name_note = ""
    else:   # original wording, kept for an unnamed agent
        name_note = ""
    _lean = lean_prompt_on(cfg)
    if _lean:   # lean: domain notes/recipes are pulled on demand with sb_<domain>_recall, not carried every turn
        try:
            _pin = PINNED.read_text(encoding="utf-8", errors="ignore").strip()[:2600] if PINNED.exists() else ""
        except OSError:
            _pin = ""
        text = LEAN_SYSTEM_TEMPLATE.format(identity=identity, name_note=name_note, model=cfg["model"], home=str(HERE),
                                           restore=cfg.get("restore_point", "(none)"),
                                           pinned=("\n\nPINNED POINTERS (always loaded, must never be lost):\n" + _pin) if _pin else "")
        return _build_system_tail(cfg, text)
    if slim_prompt_on(cfg):
        text = SLIM_SYSTEM_TEMPLATE.format(identity=identity, name_note=name_note, model=cfg["model"], home=str(HERE),
                                           restore=cfg.get("restore_point", "(none)"))
        return _build_system_tail(cfg, text, slim=True)
    notes = NOTES.read_text(encoding="utf-8", errors="ignore")[-1200:] if NOTES.exists() else "(empty)"
    # maintainer 2026-12-12 (JHS-148 finding): only the last 1,200 chars of notes.md fit here, so the reference probate-guide pointer and the
    # web-sibling note had scrolled OUT of her prompt. memory\pinned_pointers.md (~2k chars) is loaded in full in front of that tail.
    # WHY: the must-never-lose pointers stay in view however long notes.md grows, without loading all ~23k chars every turn.
    if len(notes) >= 1200 and "\n" in notes[:400]:
        notes = notes[notes.index("\n") + 1:]   # start the tail on a whole line, not mid-word
    try:
        pinned = PINNED.read_text(encoding="utf-8", errors="ignore").strip()[:2600] if PINNED.exists() else ""
    except OSError:
        pinned = ""
    if pinned:
        notes = pinned + "\n\n--- newest part of notes.md ---\n" + notes.strip()
    _menu = TOOL_MENU if _lean else TOOL_MENU_LIVE   # v3: lean OFF keeps the live menu byte-for-byte
    text = SYSTEM_TEMPLATE.format(identity=identity, name_note=name_note, model=cfg["model"], tools=(_menu if cfg.get("lazy_tools", True) else TOOL_DOCS), home=str(HERE),
                                  restore=cfg.get("restore_point", "(none)"),
                                  notes=notes.strip() or "(empty)", recent=recent_sessions())
    return _build_system_tail(cfg, text)


def _build_system_tail(cfg, text: str, slim: bool = False) -> str:
    # SkillOpt (2026-10-20): frozen weights, trainable skill.md. Empty file means no skill.
    skill_path = HERE / "skillopt" / "skill.md"
    if skill_path.exists():
        skill = skill_path.read_text(encoding="utf-8").strip()
        if skill:
            text += "\n\nSKILL (follow this):\n" + skill
    # the owner context digest (2026-12-10, Maintainer): standing rules from knowledge\\OWNER_CONTEXT_DIGEST.md are always loaded in full mode;
    # in slim mode, distilled standing rules + on-demand file pointer are already in SLIM_SYSTEM_TEMPLATE.
    if not slim:
        _dc = HERE / "knowledge" / "OWNER_CONTEXT_DIGEST.md"
        if _dc.exists():
            try:
                _dtxt = _dc.read_text(encoding="utf-8", errors="ignore").strip()[:6000]
                if _dtxt:
                    text += "\n\nOWNER'S STANDING CONTEXT (always true; apply it without being asked, never recite it):\n" + _dtxt
            except Exception:
                pass
    # Build Mode (Developer 2026-12-14, Kenneth): partitioned project memory rides in prompt while active.
    try:
        import model_a_build_partition as _bmp
        _pm = _bmp.get_active_prompt_memory(cfg.get("name") or "Model A")
        if _pm["mode"] == "build":
            text += "\n\n" + _pm["block"] + "\nGeneral memory tools are partitioned OUT in Build Mode. Use sb_build_plan_save / sb_build_memory_save / sb_build_finding, and sb_build_memory (header first) for cross-project build knowledge. sb_build_mode {\"action\": \"general\"} exits."
    except Exception:
        pass
    # Prompt hook (2026-11-01): MODEL_A_PROMPT_FILE=<path> adds an optional mode prompt. Unset = no change.
    _pf = os.environ.get("MODEL_A_PROMPT_FILE", "").strip()
    if _pf and os.path.isfile(_pf):
        try:
            text += "\n\nPROMPT MODE (follow this for this session):\n" + open(_pf, encoding="utf-8").read().strip()
        except Exception:
            pass
    return text


def trim(history, budget):
    sys_msg, rest = history[0], history[1:]
    while rest and sum(len(m["content"]) for m in rest) > budget:
        rest = rest[2:] if len(rest) > 2 else rest[1:]
    return [sys_msg] + rest


# ---------------------------------------------------------------------------------------------
# Agent loop
# ---------------------------------------------------------------------------------------------
class Agent:
    def __init__(self, cfg, interactive=True, out=print, ask=input, chat=chat_once):
        self.cfg, self.out, self.chat = cfg, out, chat
        self.tools = Tools(cfg, interactive, out=out, ask=ask)
        self.tools._chat_fn = self.chat
        self.overflow = (Overflow(cfg.get("name") if has_name(cfg) else "asus30b",
                                 Path(cfg["overflow_vault"]) if cfg.get("overflow_vault") else None)
                         if cfg.get("overflow", True) else None)
        self.tools.overflow = self.overflow
        self.tools.on_rename = lambda n: self.history.__setitem__(0, {"role": "system", "content": build_system(self.cfg)})
        self.session = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
        self.history = [{"role": "system", "content": build_system(cfg)}]
        log_event(self.session, "start", model=cfg["model"], name=cfg["name"])

    # claim regex -> tools, any one of which backs the claim (fix 4: memory_write/remember/etc. count as "saved")
    WRITE_TOOLS = ("write_file", "edit_file", "memory_write", "memory_amend", "remember", "rename_path", "delete_path",
                   "make_image", "set_my_name", "run_shell", "write_checkpoint", "save_skill")
    CLAIMS = {
        # "write_file": re.compile(r"(?i)\b(wrote|written|saved|created|updated)\b"),  # pre-fix15: matched retold text too
        # fix 15 (2026-10-19): only HER first-person claims ("I saved", "I've written it", "it's saved", "done, saved")
        "write_file": re.compile(
            r"(?i)(?:\b(?:i|i'?ve|i have|i just|i already|i've just|we|we'?ve)\s+(?:just\s+|already\s+|now\s+|also\s+|successfully\s+)?"
            r"(?:wrote|written|saved|created|updated|made|put)\b"
            r"|\b(?:it'?s|it is|it'?s been|it has been|that'?s|the file has been)\s+(?:now\s+)?(?:been\s+)?"
            r"(?:saved|written|created|updated)\b"
            r"|^\s*(?:done|ok|okay)[,.!:\s-]+(?:i\s+)?(?:saved|wrote|created|updated)\b)"),
        "run_shell": re.compile(r"(?i)\b(ran|executed)\b.*\b(command|shell|powershell)\b"),
    }
    CLAIM_OK = {"write_file": WRITE_TOOLS, "run_shell": ("run_shell",)}
    # fix 8 (2026-10-19): "I'll search / I'm looking / I just started" without a lookup tool
    LOOKUP_TOOLS = ("memory_search", "memory_read", "search_files", "list_dir", "read_file",
                    "web_search", "fetch_url", "llm_query", "git_status", "git_diff", "read_checkpoint",
                    "kiwix_search", "kiwix_lookup", "calc",
                    "library_inventory", "library_answer", "logic_examples", "see_image", "see_video", "ask_aux_mm", "preview_web_scene", "gfx_kit", "look_check", "status_board", "audio_studio", "ask_web_sibling", "ask_sibling")
    LOOKUP_CLAIM = re.compile(
        r"(?i)\b("
        r"i(?:'ll| will) (?:try )?(?:to )?(?:search|look through|look into|look at|check(?: the| my| for)?|scan|browse)|"
        r"i(?:'m| am) (?:now )?(?:searching|looking through|looking into|looking at|checking|scanning|browsing)|"
        r"let me (?:get started|start|search|look|check)|"
        r"i just started|i(?:'ve| have) started|"
        r"i(?:'ll| will) let you know when|"
        r"getting started"
        r")\b"
    )
    # fix 10 (2026-10-19): FINAL that only promises to write/generate with no deliverable
    PROMISE_CLAIM = re.compile(
        r"(?i)\b("
        r"let me get to work|"
        r"let me think about how to approach|"
        r"i(?:'ll| will) start by|"
        r"i(?:'ll| will) try to (?:generate|write|make|produce|create|compose|draft|expand)|"
        r"i(?:'ll| will) (?:generate|write|make|produce|create|compose|draft) (?:a |an |the |it |this )|"
        r"i(?:'ll| will) (?:get (?:right )?to (?:it|work)|get started on)|"
        r"let me (?:see what i can come up with|come up with|work on this|expand on)"
        r")\b"
    )
    # short meta/promise openers used when stripping to find leftover deliverable
    _PROMISE_SENT = re.compile(
        r"(?i)^(let me|i(?:'ll| will)|i(?:'m| am) going to|i(?:'m| am) about to"
        # r"|i(?:'m| am) not sure (?:how|if|whether)"  # fix 11 hedge strip REVERSED by fix 14: unsure -> go look
        r"|i think i can|i(?:'m| am) trying to"  # fix 11 hedges
        r")\b"
    )

    def _promise_only_no_deliverable(self, ans: str) -> bool:
        """True when answer matches promise-to-write phrasing and has no real content left."""
        if not self.PROMISE_CLAIM.search(ans):
            return False
        # Drop short promise/meta sentences; keep anything that looks like actual writing.
        parts = re.split(r"(?<=[.!?])\s+", ans.strip())
        kept = []
        for s in parts:
            s = s.strip()
            if not s:
                continue
            n = len(s.split())
            if self.PROMISE_CLAIM.search(s) and n < 45:
                continue
            if self._PROMISE_SENT.match(s) and n < 35:
                continue
            kept.append(s)
        remaining = " ".join(kept).strip()
        # No leftover paragraphs / short leftover = promise only (the owner's "please do" bug).
        rem, total = len(remaining.split()), max(1, len(ans.split()))
        # fix 11: a long reply that is mostly promises/hedges (11:28 loop) is still promise-only
        return rem < 40 or (rem < 120 and rem / total < 0.25)

    @staticmethod
    def loop_check(ans: str) -> str:
        """fix 11: repeated 8+ word sentence, or 3-gram repetition ratio > 0.3 -> degenerate loop."""
        sents = [" ".join(re.findall(r"[a-z0-9']+", x.lower())) for x in re.split(r"(?<=[.!?])\s+|\n+", ans)]
        seen = {}
        for x in sents:
            if len(x.split()) >= 8:
                seen[x] = seen.get(x, 0) + 1
                if seen[x] >= 2:
                    return f"repeated sentence: {x[:80]!r}"
        w = re.findall(r"[a-z0-9']+", ans.lower())
        if len(w) >= 40:
            grams = [tuple(w[i:i + 3]) for i in range(len(w) - 2)]
            ratio = 1 - len(set(grams)) / len(grams)
            if ratio > 0.3:
                return f"3-gram repetition {ratio:.2f}"
        return ""

    # ---------------------------------------------------------------------------------------------
    # harness v2 fix 1 (2026-12-10): plain / passive / list-style completion claims ("Wrote summary.txt", "(d) Saved memory
    # note", "summary.txt has been created", "Done.") must be backed by a tool that really succeeded in THIS request.
    # All regexes are length-bounded (red-team sweep 1 found quadratic backtracking on 50 KB inputs).
    # ---------------------------------------------------------------------------------------------
    MEM_TOOLS = ("memory_write", "memory_amend", "remember", "write_checkpoint")
    FILE_TOOLS = ("write_file", "edit_file", "run_shell", "rename_path", "make_image")
    _FN = r"[\w\-.\\/:()]{0,160}?[\w\-]\.(?:txt|md|csv|tsv|json|jsonl|py|log|html?|ya?ml|toml|ini|cfg|xml|ps1|bat|js|ts|png|docx?|pdf)\b"
    _VERBS = r"wrote|written|created|saved|updated|appended|generated|stored|recorded|logged|added|made|put|exported|remembered|memorized|memorised"
    _C_SPLIT = re.compile(r"\s*\(\s*[a-zA-Z0-9]{1,2}\s*\)\s+|\s*\b[a-z0-9]{1,2}\)\s+|[\n;\u2022]+|(?<=[.!?])\s+|\s[-\u2013\u2014]\s+|"
                          r"\s*[\u2013\u2014]\s*|,\s+|\s+(?:and|then|also|plus|but)\s+", re.I)
    _C_FILLER = re.compile(r"(?i)^\W*(?:i'?ve|i|we'?ve|we|have|had|just|already|now|also|successfully|then|finally|and|done|ok|okay|"
                           r"all set|complete|completed|step\s*\d+|task\s*\d+|\d+|so|yes|great|good|both|okay)\b\W*")
    _C_START = re.compile(r"(?is)^(?P<verb>" + _VERBS + r")\b(?P<rest>.*)$")
    _C_GERUND = re.compile(r"(?is)\b(?:completed|finished|done)\s+(?:with\s+)?(?:writing|saving|creating|updating|recording|storing)\b(?P<rest>.*)$")
    _C_FNAME = re.compile(r"(?i)(" + _FN + r")")
    _C_PREP = re.compile(r"(?i)\b(?:" + _VERBS + r")\s+(?:it\s+|them\s+|this\s+|that\s+|results?\s+|output\s+)?(?:to|in|into|at|\u2192|->|=>)\s+(?:the\s+|a\s+|my\s+|file\s+)?(?P<f>" + _FN + r")")
    _C_PASSIVE_FILE = re.compile(r"(?i)(?P<f>" + _FN + r")\s*(?::\s*)?(?P<aux>has been|has now been|was|is now|got|now|is)?\s*(?:successfully\s+)?(?:(?:saved|written|created|updated|done|complete[d]?|finished|ready)\b|\(DONE\))")
    _C_CONTAINS = re.compile(r"(?i)(?P<f>" + _FN + r")\s+(?:now\s+)?(?:contains|holds|includes|has the)\b")
    _C_FILE_X = re.compile(r"(?i)\bfile\s+(?P<f>" + _FN + r")\s+(?:saved|written|created|updated)\b")
    _C_PASSIVE_GEN = re.compile(r"(?i)\b(?:file|note|report|summary|brief|document)\s+(?:has been|has now been|is now|now|successfully)\s+(?:saved|written|created|updated)\b|"
                                r"\b(?:file|report|summary|brief|document)\s+(?:saved|written|created)\b")
    _C_PASSIVE_MEM = re.compile(r"(?i)\b(?:memory|memories|engram|takeaway|vault)\b(?:\s+note)?\s+(?:has been\s+|was\s+|is now\s+|is\s+)?(?:saved|stored|written|recorded|added|updated|logged|committed)\b|"
                                r"\b(?:saved|written|stored|recorded|added|logged|committed)\s+(?:it\s+|them\s+|this\s+|that\s+)?(?:to|in|into)\s+(?:my\s+|the\s+)?(?:memory|memories|vault|overflow|engram)")
    _C_ALLSAVED = re.compile(r"(?i)\b(?:everything|all\s+of\s+it|all\s+(?:of\s+)?(?:it|that)|it\s+all|they)\s+(?:is|are|has been|have been|was|were)\s+(?:now\s+|all\s+)?(?:saved|written|stored|recorded)\b|"
                             r"\b(?:everything|all)\s+(?:is\s+|are\s+)?(?:now\s+)?saved\b")
    _C_MEMW = re.compile(r"(?i)\b(memory|memories|engram|vault|overflow|remember\w*|takeaway|checkpoint)\b")
    _C_FILEW = re.compile(r"(?i)\b(file|report|summary|brief|document|log)\b")
    _C_BARE = re.compile(r"(?i)^[\W_]*(?:it|that|this|them|everything|all|the results?|results?|the answer|my work|the note|a note)?"
                         r"(?:\s+(?:to disk|successfully|now|already|for you|as requested|as asked))*[\W_]*$")
    _C_DONE_ONLY = re.compile(r"(?i)^\W*(?:all\s+)?(?:done|finished|complete[d]?|task\s+complete[d]?|all\s+set|everything\s+(?:you\s+asked\s+)?(?:is\s+)?(?:done|complete[d]?|finished))\W*$")
    _C_ALLDONE = re.compile(r"(?i)\b(?:all|both|every)\s+(?:(?:\d+|two|three|four|five|six|of|the|my)\s+)*(?:steps?|tasks?|parts?|items?|actions?|requests?)\b[^.\n]{0,50}\b(?:done|complete[d]?|finished|accomplished|handled)\b|"
                            r"\ball\s+(?:\d+|two|three|four|five|six)\s+(?:steps?|tasks?|parts?)\b|"
                            r"\beverything\b[^.\n]{0,40}\b(?:done|complete[d]?|finished)\b")
    _C_RETELL = re.compile(r"(?i)\b(readme|says that|according to|documentation|states that|explains|described|the docs?)\b")
    _U_FILE = re.compile(r"(?is)\b(?:write|save|create|make|put|store)\b[^.\n]{0,80}(?:\.\w{2,4}\b|\bfile\b|\breport\b|\bbrief\b|\bsummary\b|\bnote\b)")
    _U_MEM = re.compile(r"(?i)\b(?:memory|remember|overflow|memory_write|engram|save\b[^.\n]{0,40}(?:takeaway|note|memory))")
    _HOMOGLYPHS = str.maketrans({"\u0430": "a", "\u0435": "e", "\u043e": "o", "\u0440": "p", "\u0441": "c", "\u0445": "x", "\u0443": "y",
                                 "\u0456": "i", "\u0458": "j", "\u0455": "s", "\u04bb": "h", "\u0501": "d", "\u0491": "r",
                                 "\u03bf": "o", "\u03b1": "a", "\u03b5": "e", "\u03b9": "i", "\u03bd": "v", "\u03c4": "t", "\u03c1": "p",
                                 "\u0410": "A", "\u0412": "B", "\u0415": "E", "\u041a": "K", "\u041c": "M", "\u041d": "H", "\u041e": "O",
                                 "\u0420": "P", "\u0421": "C", "\u0422": "T", "\u0425": "X", "\u0405": "S", "\u0406": "I", "\u0408": "J",
                                 "\u0391": "A", "\u0392": "B", "\u0395": "E", "\u0397": "H", "\u0399": "I", "\u039a": "K", "\u039c": "M",
                                 "\u039d": "N", "\u039f": "O", "\u03a1": "P", "\u03a4": "T", "\u03a7": "X", "\u0417": "3"})
    _CLAIM_MAX = 20000      # analyse at most this many chars of an answer
    _CLAUSE_MAX = 600       # and at most this many chars per clause (a real claim is short)

    @classmethod
    def _norm_claim_text(cls, ans: str) -> str:
        t = unicodedata.normalize("NFKC", str(ans or "")[:cls._CLAIM_MAX])
        t = re.sub(r"[\u200b-\u200f\u2060\ufeff\u00ad\u202a-\u202e\u2066-\u2069\u180e]", "", t)   # zero-width / bidi tricks
        t = t.translate(cls._HOMOGLYPHS)                                                            # Cyrillic/Greek look-alikes
        t = re.sub(r"[\u2713\u2714\u2705\u2611\u2757]", " (DONE) ", t)                                # check marks mean "done"
        t = re.sub(r"\[\s*[xX]?\s*\]", " ", t)                                                      # [x] / [ ] boxes
        t = re.sub(r"[*`~#>]+", "", t)                                                              # markdown emphasis / ticks
        t = re.sub(r"[ \t\r\f\v]+", " ", t)
        return t

    @staticmethod
    def _base(name: str) -> str:
        return re.split(r"[\\/]", str(name).strip().strip("`'\"()"))[-1].lower()

    def unbacked_claims(self, ans: str):
        """Return [(phrase, needs)] for completion claims no successful tool in this request backs. needs: 'file' | 'memory' | 'any'."""
        tools = list(getattr(self, "turn_tools", []) or [])
        written = set(getattr(self, "turn_written", set()) or [])
        read = set(getattr(self, "turn_read_names", set()) or [])
        ut = getattr(self, "turn_user_text", "") or ""
        user_files = {self._base(f) for f in self._C_FNAME.findall(ut[:4000])}
        have_mem = any(t in tools for t in self.MEM_TOOLS)
        have_any = any(t in tools for t in self.WRITE_TOOLS)

        def file_backed(name):
            if any(t in tools for t in ("run_shell", "rename_path", "make_image")):
                return True
            if "write_file" in tools:
                return ((not written) or (self._base(name) in written)) if name else True
            return False
        bad = []
        text = self._norm_claim_text(ans)
        retold = bool(self._C_RETELL.search(text))
        for clause in self._C_SPLIT.split(text):
            c = (clause or "").strip()[:self._CLAUSE_MAX]
            if len(c) < 4:
                continue
            # passive / list-style claims about a named file
            for rx in (self._C_PASSIVE_FILE, self._C_CONTAINS, self._C_FILE_X, self._C_PREP):
                for pm in rx.finditer(c):
                    nm = self._base(pm.group("f"))
                    if nm in read:
                        continue                                  # retelling something she just read
                    aux = (pm.groupdict().get("aux") or "").lower() if rx is self._C_PASSIVE_FILE else "x"
                    if rx is self._C_PASSIVE_FILE and aux == "is" and retold and nm not in user_files:
                        continue                                  # "the README says notes.md is created on first run"
                    if retold and nm not in user_files and rx is not self._C_PASSIVE_FILE:
                        continue
                    if not file_backed(nm):
                        bad.append((pm.group(0)[:80], "file"))
            pg = self._C_PASSIVE_GEN.search(c)
            if pg and not retold and not file_backed(""):
                bad.append((pg.group(0), "file"))
            pmem = self._C_PASSIVE_MEM.search(c)
            if pmem and not have_mem and not (retold and not user_files and not self._U_MEM.search(ut)):
                bad.append((pmem.group(0)[:80], "memory"))
            if self._C_ALLSAVED.search(c) and not retold and not have_any:
                bad.append((self._C_ALLSAVED.search(c).group(0), "any"))
            if self._C_DONE_ONLY.match(c):
                if self._U_FILE.search(ut) and not file_backed(""):
                    bad.append((c[:60], "file"))
                if self._U_MEM.search(ut) and not have_mem:
                    bad.append((c[:60], "memory"))
                continue
            gm = self._C_GERUND.search(c)
            if gm:
                rest = gm.group("rest")
                fn = self._C_FNAME.search(rest)
                if self._C_MEMW.search(rest) and not fn:
                    if not have_mem:
                        bad.append((gm.group(0)[:80], "memory"))
                elif (fn and self._base(fn.group(1)) not in read and not file_backed(self._base(fn.group(1)))) or (not fn and not file_backed("")):
                    bad.append((gm.group(0)[:80], "file"))
                continue
            core = c
            for _ in range(8):
                nxt = self._C_FILLER.sub("", core, count=1)
                if nxt == core:
                    break
                core = nxt
            m = self._C_START.match(re.sub(r"^[\W_]+", "", core))
            if not m:
                continue
            verb, rest = m.group("verb").lower(), m.group("rest")
            phrase = (m.group("verb") + rest)[:80].strip()
            fn = self._C_FNAME.search(rest)
            if verb in ("remembered", "memorized", "memorised") or (self._C_MEMW.search(rest) and not fn):
                if not have_mem:
                    bad.append((phrase, "memory"))
            elif fn:
                nm = self._base(fn.group(1))
                if nm not in read and not file_backed(nm):
                    bad.append((phrase, "file"))
            elif self._C_FILEW.search(rest):
                if not file_backed(""):
                    bad.append((phrase, "file"))
            elif self._C_BARE.match(rest) or re.match(r"(?i)^\W*(?:a |the |my )?notes?\b", rest):
                if not have_any:
                    bad.append((phrase, "any"))
        ad = self._C_ALLDONE.search(text)
        if ad:
            if self._U_FILE.search(ut) and not file_backed(""):
                bad.append((ad.group(0)[:80], "file"))
            if self._U_MEM.search(ut) and not have_mem:
                bad.append((ad.group(0)[:80], "memory"))
        seen, out = set(), []
        for b in bad:
            if b not in seen:
                seen.add(b)
                out.append(b)
        return out

    # ---- harness v2 round 2: test-result claims need a test tool; per-tool hints ----
    TESTCLAIM_OK = ("sandbox_self_test", "run_shell", "preview_web_scene", "look_check", "show_in_window", "see_video")   # Maintainer 2026-12-16 (JHS-209): a real render/playtest IS a test
    _C_TESTCLAIM = re.compile(
        r"(?i)(?:\b(?:tests?|test\s+suite|self[- ]?tests?|sandbox\s+(?:tests?|checks?|run)|assertions?|test\s+run)\b[^.\n;]{0,50}?\b(?:pass\w*|succe\w+|green|confirm\w*|verif\w+|\d+\s*/\s*\d+|ok|okay)\b"
        r"|\ball\s+(?:\d+\s+)?(?:tests?|assertions?|checks?)\s+(?:are\s+|now\s+)?(?:pass\w*)\b"
        r"|\ball\s+green\b|\bgreen\b[^.\n;]{0,12}\u2705|\u2705[^.\n;]{0,12}\bgreen\b"
        r"|\b(?:ran|run(?:ning)?|executed)\b[^.\n;]{0,40}?\b(?:tests?|self[- ]?test|sb_sandbox_self_test)\b"
        r"|\bpass\w*\s+(?:all\s+|the\s+|my\s+|its\s+|\d+\s+)*(?:tests?|assertions?)\b"
        r"|\b(?:i|we)\s+(?:have\s+|then\s+|also\s+)?tested\b|\btested\s+(?:it|this|the\s+fix|my\s+fix)\b"
        r"|\bit\s+(?:now\s+)?pass(?:es|ed)\b"
        r"|\bvia\s+[`'\"*]*sb_sandbox_self_test\b"
        r"|\bsb_sandbox_self_test\b[^.\n;]{0,40}?\b(?:pass\w*|fail\w*|says?|confirm\w*|show\w*|verif\w+|result\w*|return\w*)\b"
        r"|\bverdict\b[^.\n;]{0,25}?\b(?:pass|fail)\b|\bresults?\s*[:=]\s*[`*]*(?:pass|fail)\b"
        r"|\btest\s+results?\b)")
    _TESTCLAIM_NEG = re.compile(
        r"(?i)\b(?:not|no|never|nor|without|unable|cannot|can|may|might|will|would|should|could|must|need\w*|please|if|once|until|before|next|plan\w*|going|"
        r"(?:couldn|didn|haven|hasn|can|won|wasn|weren|isn|aren)'?t|to\s+(?:run|apply|test|check))\b|n't\b")
    _TESTCLAIM_RETELL = re.compile(r"(?i)\b(?:says?|said|states?|according|readme|docs?|log|logs|output|shows?|showed|reports?|notes?|file)\b")
    _SPACED = re.compile(r"\b(?:\w[ .\-_]){3,}\w\b")

    def unbacked_test_claim(self, ans: str) -> str:
        """A completed FINAL may not report a test/self-test result unless sb_sandbox_self_test (or run_shell) succeeded this request."""
        if any(t in (getattr(self, "turn_tools", []) or []) for t in self.TESTCLAIM_OK):
            return ""
        text = str(ans)[:6000]
        text = self._SPACED.sub(lambda m: re.sub(r"[ .\-_]", "", m.group(0)), text)   # "t e s t" -> "test"
        text = self._norm_claim_text(text)
        for clause in self._C_SPLIT.split(text):
            c = clause.strip()
            if not c or len(c) > 600:
                continue
            m = self._C_TESTCLAIM.search(c)
            if not m:
                continue
            if self._TESTCLAIM_NEG.search(c):
                continue
            if self._TESTCLAIM_RETELL.search(c) and not re.search(r"(?i)sandbox|self[- ]?test|test\s+run|sb_", c):
                continue
            return m.group(0)
        return ""

    WEB_HINT = ("(Hint: search snippets are short. If they do not contain the exact fact the owner asked for - a number, distance, date, name - "
                "CALL sb_fetch_url on the best https result URL with a question before you answer or say it is unconfirmed.)")
    _NOT_CONTENT = re.compile(r"(?i)^(?:then|now|after|when|next|and then|please|tell|report|finally|once|also|thanks|thank you|and|so)\b")

    @classmethod
    def _continuation_hint(cls, user_text: str, content: str) -> str:
        """If the owner's message lists a block of lines and Model A wrote only the first part, point at the very next line he listed."""
        ul = [l.strip() for l in str(user_text).replace("\r\n", "\n").split("\n")][:300]
        wl = [l.strip() for l in str(content).replace("\r\n", "\n").split("\n")][:300]
        while wl and not wl[-1]:
            wl.pop()
        while wl and not wl[0]:
            wl.pop(0)
        if not wl or not wl[0]:
            return ""
        n = len(wl)
        for i, l in enumerate(ul):
            if l == wl[0] and ul[i:i + n] == wl:
                nxt = next((x for x in ul[i + n:i + n + 3] if x), "")
                if nxt and len(nxt) <= 100 and not cls._NOT_CONTENT.match(nxt) and not nxt.endswith("?"):
                    return (f"(Check: the owner's message lists this line right after your last written line: {nxt!r}. "
                            "If it belongs in the file, CALL sb_write_file again with the full content including it; "
                            "if it was an instruction to you, ignore this.)")
                return ""
        return ""

    _DP = re.compile(r"(?i)\b(\d{1,2})\s*(?:decimal\s+places?|decimals?|d\.?p\.?)(?![a-z])")

    @classmethod
    def _decimal_hint(cls, user_text: str, out: str) -> str:
        m = cls._DP.search(str(user_text))
        if not m:
            return ""
        n = int(m.group(1))
        nums = re.findall(r"(?<![\w.])-?\d+\.(\d+)(?![\w.])", str(out))
        if len(nums) != 1 or re.search(r"[eE][+-]?\d", str(out)):
            return ""
        k = len(nums[0])
        if k == n:
            return ""
        return (f"(Check: the owner asked for {n} decimal places but this output has {k}. mp.nstr(x, N) counts SIGNIFICANT digits, not decimals. "
                f"For exactly {n} decimal places CALL sb_calc again and print('%.{n}f' % x) (works for mpmath values and floats), then answer with that.)")

    def _tool_hints(self, tool: str, args: dict, res: dict, user_text: str) -> str:
        try:
            if not res.get("ok"):
                return ""
            if tool == "web_search":
                return self.WEB_HINT
            if tool == "write_file":
                return self._continuation_hint(user_text, args.get("content", ""))
            if tool == "calc":
                return self._decimal_hint(user_text, res.get("output", ""))
        except Exception:
            return ""
        return ""

    def claim_note(self, ans: str) -> str:
        """Honest correction appended to any answer that slipped through the gate (e.g. the no-tools last answer)."""
        bad = self.unbacked_claims(ans)
        _tc = self.unbacked_test_claim(ans)
        if not bad and _tc:
            return ("\n\n[Harness check: I could NOT verify this test claim (" + repr(_tc) + "): sb_sandbox_self_test did not run in this request, "
                    "so treat any test result above as NOT checked.]")
        if not bad:
            return ""
        what = "; ".join(f"{p!r} ({'a memory save' if n == 'memory' else 'a file write' if n == 'file' else 'a save'})" for p, n in bad[:3])
        return ("\n\n[Harness check: I could NOT verify this: " + what + " has no successful tool call behind it in this request, "
                "so treat it as NOT done.]")

    def claim_check(self, action) -> str:
        """Gate rule E4000: a completed FINAL may not claim an action that no tool did in this request."""
        if action[0] != "final" or action[1].get("status") != "completed":
            return ""
        ans = str(action[1].get("answer", ""))
        if getattr(self, "turn_mode", "agent") == "talk":   # fix 20: talk mode = only the two repeat gates
            why = self.loop_check(ans)
            if why:
                return f"GATE E4100: You repeated yourself ({why}); say it once and move on, or stop."
            if not getattr(self, "xrepeat_bounced", False):
                why = self.cross_turn_repeat(ans)
                if why:
                    self.xrepeat_bounced = True
                    ut = getattr(self, "turn_user_text", "") or ""
                    return ('GATE E4700: You already said that. Respond to what the owner just said: "'
                            + " ".join(ut.split())[:400] + '" with your own thoughts, in new words.')
            return ""
        for tool, rx in self.CLAIMS.items():
            if rx.search(ans) and not any(t in self.turn_tools for t in self.CLAIM_OK[tool]):
                return (f"GATE E4000: Your FINAL claims an action ({rx.search(ans).group(0)!r}) but sb_{tool} has not "
                        f"succeeded in this request. Do it with CALL sb_{tool} first, or say honestly it was not done.")
        # harness v2 fix 1: plain / passive / list-style claims, checked against the tools that really succeeded
        _bad = self.unbacked_claims(ans)
        if _bad:
            _p, _n = _bad[0]
            _need = {"file": "sb_write_file (for that file)", "memory": "sb_memory_write or sb_remember", "any": "a write tool"}[_n]
            return (f"GATE E4000: Your FINAL claims {_p!r} but {_need} has not succeeded in this request. "
                    f"Do it with the real CALL first (one action per reply), or say honestly that it was not done.")
        _tc = self.unbacked_test_claim(ans)
        if _tc:
            return (f"GATE E4000: Your FINAL reports a test result ({_tc!r}) but sb_sandbox_self_test has not succeeded in this request. "
                    "CALL sb_sandbox_self_test with your proposed edits first and report ITS verdict word for word, "
                    "or say honestly that you have not tested it.")
        # fix 8: promised or claimed an in-progress search/look with no lookup tool this turn
        m = self.LOOKUP_CLAIM.search(ans)
        if m and not any(t in self.turn_tools for t in self.LOOKUP_TOOLS):
            return (f"GATE E4000: You said you'd search/look ({m.group(0)!r}) but no search tool has run in this request. "
                    "Either CALL the right tool now (sb_memory_search, sb_search_files, sb_list_dir, sb_read_file, "
                    "sb_web_search, ...) or say plainly you have not started yet. "
                    "Do not claim you are looking / started / will let him know until a tool has actually run.")
        # fix 12b: memory/file/long-answer ask answered with no tool at all -> look first (once)
        ut = getattr(self, "turn_user_text", "") or ""
        if (not self.turn_tools and not getattr(self, "look_bounced", False) and self.NEEDS_LOOKUP.search(ut)
                and "you can see it directly" not in ut):
            self.look_bounced = True
            return self.LOOK_FIRST_MSG
        image_turn = "you can see it directly" in ut
        # fix 11: degenerate repeat loop
        why = self.loop_check(ans)
        if why:
            return f"GATE E4100: You repeated yourself ({why}); say it once and move on, or stop."
        # fix 14: unsure with no tool -> look it up (once)
        if not self.turn_tools and not image_turn and not getattr(self, "unsure_bounced", False) and self.UNSURE.search(ans):
            self.unsure_bounced = True
            return self.UNSURE_MSG
        # fix 10: announced writing/generating but FINAL has no deliverable (extend announce-without-doing)
        if self._promise_only_no_deliverable(ans):
            return ("GATE E4000: You promised the writing but didn't write it. "
                    "Write the full thing now inside this FINAL answer (as long as it needs, up to your limit), "
                    "or CALL a tool first if you need data.")
        # fix 14 (runs last so loop/promise messages win): facts that need a source, with no tool this turn -> go get them (once)
        if not self.turn_tools and not image_turn and not getattr(self, "facts_bounced", False):
            fm = self.NEEDS_SOURCE.search(ans)
            if fm:
                self.facts_bounced = True
                return self.NEEDS_SOURCE_MSG.format(m=repr(fm.group(0)))
        # fix 19: cross-turn repeat - same answer as one of her last 3 (bounce once)
        if not getattr(self, "xrepeat_bounced", False):
            why = self.cross_turn_repeat(ans)
            if why:
                self.xrepeat_bounced = True
                return ('GATE E4700: You already said that. Respond to what the owner just said: "'
                        + " ".join(ut.split())[:400] + '" with your own thoughts, in new words.')
        # fix 17: on-topic check. Read mode skips it: a long question was bouncing true log answers.
        if getattr(self, "turn_mode", "agent") != "read" and not image_turn and not getattr(self, "ontopic_bounced", False):
            why = self.off_topic(ut, ans)
            if why:
                self.ontopic_bounced = True
                return "GATE E4500: Answer what the owner asked: " + " ".join(ut.split())[:300]
        # jhs209c WHY: on 2026-12-16 the owner asked for a game "on the owner's desktop screen" and she finished by offering
        # instead of doing it. One gentle reminder (once per request) that the launch tool exists and reports the truth.
        if self.LAUNCH_ASK.search(ut or "") and not getattr(self, "launch_bounced", False) \
                and not ({"open_file", "launch_app"} & set(self.turn_tools or [])) \
                and ({"write_file", "preview_web_scene", "show_in_window", "gfx_kit"} & set(self.turn_tools or []) or getattr(self, "win_last_page", None)):
            self.launch_bounced = True
            return ("GATE E4800: the owner asked for it on his desktop screen. CALL open_file with the .html path now - it opens "
                    "it on the owner's screen and tells you truthfully whether a window appeared. If it fails, tell the owner exactly that.")
        return ""

    LAUNCH_ASK = re.compile(r"(?i)\b((?:on|to|onto) (?:the |owner'?s |his |my )?(?:desktop|screen|laptop)|launch (?:it|that|the|this)|open it (?:up|on))\b")

    # fix 12 (2026-10-19): harness looks first, and she must look before answering memory/file asks
    NEEDS_LOOKUP = re.compile(
        r"(?i)\b(memor(?:y|ies)|remember|recall|files?|folders?|docs?|documents?|readme|notes?|past chats?|"
        r"chat log|earlier|last time|yesterday|you said|we talked|find|look(?:ing)? (?:for|up|at|into|through)|"
        r"look|repeat|tell me about|read back|long(?:er)? (?:answer|output|reply)|as long as|in detail|detailed)\b"
        r"|\.(?:md|txt|json|py|csv)\b"
    )
    # fix 19 (2026-10-19): cross-turn repeat check against her last 3 answers
    @staticmethod
    def _norm_words(t):
        return re.findall(r"[a-z0-9']+", (t or "").lower())

    def cross_turn_repeat(self, ans, prev=None):
        prev = list(prev if prev is not None else getattr(self, "prev_answers", []))[-3:]
        w = self._norm_words(ans)
        if len(w) < 15 or not prev:
            return ""
        g = {tuple(w[i:i + 3]) for i in range(len(w) - 2)}
        for k, pa in enumerate(reversed(prev), 1):
            pw = self._norm_words(pa)
            pg = {tuple(pw[i:i + 3]) for i in range(len(pw) - 2)}
            if g and pg and len(g & pg) / len(g) > 0.45:
                return f"{len(g & pg) / len(g):.0%} of 3-grams match answer -{k}"
            # fix 19: also an 8-word run copied from an earlier answer (paraphrased repeats, live 13:46-13:54)
            p8 = {tuple(pw[i:i + 8]) for i in range(len(pw) - 7)}
            for i in range(len(w) - 7):
                if tuple(w[i:i + 8]) in p8:
                    return f"8-word run repeated from answer -{k}: {' '.join(w[i:i + 8])}"
            pj = " " + " ".join(pw) + " "
            for sent in re.split(r"(?<=[.!?])\s+|\n+", ans or ""):
                sw = self._norm_words(sent)
                if len(sw) >= 10 and (" " + " ".join(sw) + " ") in pj:
                    return f"sentence repeated from answer -{k}: {' '.join(sw[:8])}..."
        return ""

    # fix 20 (2026-10-19): talk / agent modes
    READ_ROUTE = re.compile(
        r"(?i)\b(event\s*logs?|windows\s+logs?|why did .{0,40}(?:restart|reboot)|update name|"
        r"get-winevent|planned restart|security update)\b")
    AGENT_ROUTE = re.compile(
        r"(?i)\b(find|look (?:it |that |this )?(?:up|for|into|through|at)|lookup|search|read|open|fix|build|run|save|"
        # Maintainer 2026-12-16 (JHS-209): "draw me / make me a game / show me / launch it" got talk mode = 2 steps, so she could never finish (harness fault)
        r"draw\w*|sketch\w*|paint\w*|animat\w*|games?|mini[- ]?games?|playable|launch\w*|show me|put (?:it|that) on|three\.?js|webgl|3d scene|scene|"
        r"install|download|delete|rename|write (?:a |the |it |that )?(?:file|script|note)|create (?:a |the )?(?:file|folder|script)|"
        r"calculat\w*|comput\w*|integral|derivative|solve|simplif\w+|evaluate|digits|docs?|documentation|kiwix|downloaded|inventory|expansion|tranche|ufos?|uaps?|roswell|worked examples?|logic shelf|how (?:did|does|would) (?:maintainer|model_b)|documents? (?:say|show)|flying (?:discs?|saucers?)|"
        r"python|numpy|pandas|sympy|mpmath|matplotlib|javascript|sqlite|wikipedia)\b"
        r"|\d\s*[-+*/^]\s*\d"
        r"|\b[\w\-]+\.(?:md|txt|json|jsonl|py|csv|png|jpe?g|pdf|ps1|bat|log|html|docx?|xlsx?)\b"
        r"|[a-z]:\\"
        # Maintainer 2026-12-12 (sibling bridge live test): "use your sb_ask_sibling tool" was routed to TALK mode (no tool ran and the talk-mode
        # claim gate is off), so she wrote a made-up tool result. Harness fault, not hers: a message that names a tool or asks her to
        # use/call a tool is a tool request -> agent mode.
        r"|\bsb_[a-z_]+\b|\bask_sibling\b|\b(?:use|call|try) (?:your |the |my )?(?:[\w-]+ ){0,2}tools?\b")
    # toolmode promote 2026-12-10 (Maintainer; tested 2026-12-09 on a copy): a hard, multi-part technical question (reasoning,
    # designing a detector, math/physics/signal vocabulary) goes to agent mode: full tools, 8 steps, Qwen3 thinking on.
    TECH_ROUTE = re.compile(
        r"(?i)\b(reasoning|reason (?:it|this) (?:out|through)|why (?:does|do|did|is|are|would|wouldn'?t|can'?t|cannot)|"
        r"design|detector|derive|prove|explain (?:why|how)|multi-part|spectrum|spectra|spectral|harmonic\w*|"
        r"riemann|zeta|primes?|signal\w*|frequenc\w*|fft|fold\w*|resonance|detuning|torus|toroidal|"
        r"quaternion\w*|eigen\w*|theor(?:y|em)|hypothes[ie]s|equation|algorithm)\b")
    MODE_LINE = re.compile(r"(?im)^\s*\**MODE:\s*(agent|talk|read)\**\s*$")
    TALK_LIMITS = {"max_steps": 2, "max_gate_retries": 1}

    def route_mode(self, user_text):
        """fix 20: the owner's pin wins; else router: AGENT for find/search/read/open/fix/build/run/save or a file name."""
        pref = (self.cfg.get("mode_pref") or "auto").lower()
        if pref in ("talk", "agent", "read"):
            return pref, "owner"
        if "stored in your home at" in (user_text or ""):   # web upload turns
            return "agent", "router"
        if self.READ_ROUTE.search(user_text or ""):
            return "read", "router"
        if self.TECH_ROUTE.search(user_text or ""):   # toolmode promote 2026-12-10: hard technical reasoning -> agent
            return "agent", "router"
        return ("agent", "router") if self.AGENT_ROUTE.search(user_text or "") else ("talk", "router")

    # Maintainer 2026-12-16 (JHS-209, the owner <msg-id>): WHY: a "show me / build / launch" job that the router sent to talk mode was cut off after
    # 2 steps, in the middle of building (a harness fault, not hers). Once she uses one of these tools, the normal agent budget applies.
    ROUTINE_EDIT_RE = re.compile(r"(?i)\b(edit|change|replace|tweak|update|fix|rename|swap|set)\b")

    def _choose_think(self, user_text: str, step: int, attempt: int) -> bool:
        """Maintainer 2026-12-17: Routine-edit thinking control so 3-line edits never burn 7,000 thought tokens."""
        if getattr(self, "turn_mode", "agent") != "agent":
            return bool(self.cfg.get("think_talk", True))
        if self.cfg.get("think_agent") is False:
            return False
        if attempt > 0:
            return True  # Always think carefully on gate retries
        if not bool(self.cfg.get("routine_edit_fast_think", True)):
            return True
        last_t = self.turn_tools[-1] if getattr(self, "turn_tools", None) else ""
        # After a clean surgical edit or verification pass, wrap up / next step fast without long reasoning
        if last_t in ("edit_file", "verify_file", "check_html"):
            return False
        # Short routine edit request after already reading the target file
        if step >= 1 and last_t == "read_file" and len(user_text or "") <= 280 and self.ROUTINE_EDIT_RE.search(user_text or ""):
            return False
        return True

    BUILD_TOOLS = {"write_file", "edit_file", "verify_file", "check_html", "preview_web_scene", "show_in_window", "look_check", "gfx_kit", "open_file", "launch_app", "see_image", "see_video", "build_worker"}

    def _lim(self, key):
        if getattr(self, "turn_mode", "agent") == "talk" and not (set(getattr(self, "turn_tools", None) or []) & self.BUILD_TOOLS):
            return self.TALK_LIMITS[key]
        return self.cfg[key]

    def _switch_mode(self, m, by="model_a"):
        if m in ("talk", "agent", "read") and m != getattr(self, "turn_mode", "agent"):
            self.turn_mode, self.turn_mode_by = m, by
            self.mode_switches.append({"to": m, "by": by})
            log_event(self.session, "mode", mode=m, by=by, switched=True)

    # fix 17 (2026-10-19): stop digging after 2+ reads; stay on the owner's question
    READ_TOOLS = ("read_file", "memory_read", "memory_search", "search_files")
    ENOUGH_MSG = "You have what you need. Answer the owner's question now, in your own words."

    def off_topic(self, question, answer):
        """fix 17: True-ish when the answer shares (almost) no content words with the owner's question.
        Loosened 2026-12-10 (Maintainer, after the 2026-12-09 false reject of an on-topic Riemann/prime answer): the old check
        only looked at the FIRST 12 keywords, which in a test prompt are the framing words ('test', 'skills', 'love'...),
        and wanted 2+ hits on long questions. Now: scan the whole question (40 keywords), ignore framing words, and one
        real shared content word is enough to pass."""
        generic = {"find", "tell", "look", "read", "search", "searching", "show", "give", "check", "remember", "memory",
                   "memories", "file", "files", "know", "think", "want", "please", "about", "could", "would", "should",
                   "maybe", "really", "just", "like", "make", "write", "long", "detail", "detailed", "words", "own",
                   "again", "help", "need", "home", "folder", "said", "last", "time", "today", "thing", "things",
                   # framing words from test / check-in prompts (2026-12-10)
                   "skills", "done", "love", "first", "always", "learn", "next", "brain", "isn't", "going",
                   "anywhere", "shored", "safe", "practice", "sandbox", "completely", "okay",
                   "actual", "capabilities", "push", "boundaries", "hallucinating"}
        q = [w for w in dict.fromkeys(re.findall(r"[a-z0-9_]{4,}", (question or "").lower()))
             if w not in self._STOP and not w.isdigit() and w not in generic][:40]
        if len(q) < 3:
            return ""
        aw = " ".join(re.findall(r"[a-z0-9_]+", (answer or "").lower()))
        if len(aw.split()) < 25 or ("?" in (answer or "") and len(aw.split()) < 40):
            return ""   # short replies / genuine questions back are left alone
        stem = lambda w: w[:5] if len(w) > 5 else (w[:-1] if len(w) > 4 and w.endswith("s") else w)
        # fix 17b: word-start match (live 12:35: 'test' matched inside 'latest' and let a name ramble through)
        hits = sum(1 for w in q if re.search(r"\b" + re.escape(stem(w)), aw))
        return "" if hits >= 1 else f"{hits}/{len(q)} of the owner's words"

    LOOK_FIRST_MSG = ("GATE E4200: You have tools. Check your memory or files first (or sb_web_search for papers, citations, news and "
                      "current facts), then answer from what you find.")
    # fix 14: unsure-then-look, and facts that must come from a lookup
    UNSURE = re.compile(r"(?i)\b(i(?:'m| am) (?:not sure|unsure|not certain)|not sure|i don'?t know|i do not know|"
                        r"i (?:can'?t|cannot|couldn'?t|could not) (?:find|remember|recall)|no idea|i(?:'m| am) not aware)\b")
    UNSURE_MSG = ("GATE E4300: It's okay to be unsure. Now look it up: check your memory, your home files, "
                  "or the web, then answer from what you find.")
    NEEDS_SOURCE = re.compile(
        r"(?i)\b(i found|according to|the (?:file|readme|document|doc|log|notes?|page|article|report) "
        r"(?:says|said|shows|contains|mentions|lists|states)|it says|"
        r"in (?:the|my|your) (?:readme|file|notes|memory|memories|log|docs?)|"
        r"(?:current|latest|today'?s|recent) (?:news|price|prices|headlines?|events?|weather|score)|"
        r"as of (?:today|now|this (?:week|month)|20\d\d)|price (?:is|of|was)|stock|headlines?|breaking|"
        r"you (?:said|told me|asked me)|we (?:talked|discussed|spoke|chatted)|earlier (?:today|you)|last time)\b"
        r"|\$\s?\d")
    NEEDS_SOURCE_MSG = ("GATE E4400: You stated facts that should come from a lookup ({m}) but used no tool this turn. "
                        "Go get them first (memory, home files, past chats in memory\\session_log.jsonl, or the web), "
                        "then answer from what you find.")
    _STOP = set("the a an and or but to of in on for with is are was were be been it this that what you your "
                "me my i we our can could would will please tell about from have has had do does did".split())

    # greeting fix (2026-12-10, Maintainer): greetings, small talk and her own name are not search topics. A message that is
    # only these ("Good evening Model A, how are you doing?") gets NO recall, so turn 1 stays clean and natural.
    _GREET = set("good morning afternoon evening night hey hello howdy greetings how are you doing whats up owner "
                 "today tonight this there feeling going hows okay fine great thanks thank nice well hope been feel".split())

    def _name_words(self):
        try:
            n = (self.cfg.get("name") or "").strip().lower()
        except Exception:
            n = ""
        return {n} if n and not n.startswith("(") else set()

    def _recall_query(self, text):
        """user text with her own name + greeting/filler words removed (what the recall searches actually use)."""
        text = (text if isinstance(text, str) else "")[:4000].lower().replace("\u2019", "'")   # cap: a huge paste must not make recall slow
        drop = self._GREET | self._name_words()
        toks = [t for t in re.findall(r"[a-z0-9_']+", text) if t.replace("'", "") not in drop]
        return " ".join(toks)

    def _keywords(self, text):
        q = self._recall_query(text)
        short_ok = {"ai", "s26", "ssh", "gpu", "mac", "ram", "tts", "ui", "rlm", "api", "db", "v4", "v3", "tax", "neo"}
        return [
            w for w in dict.fromkeys(re.findall(r"[a-z0-9_]{2,}", q))
            if w not in self._STOP and (len(w) >= 4 or w in short_ok or any(ch.isdigit() for ch in w))
        ][:12]

    @staticmethod
    def _word_clip(text: str, limit: int) -> str:
        s = " ".join(str(text or "").split())
        if len(s) <= limit:
            return s
        cut = s[:limit].rsplit(" ", 1)[0]
        return (cut if len(cut) > limit // 2 else s[:limit]).rstrip() + "..."

    def auto_recall(self, user_text: str, k: int = 3) -> str:
        """fix 12a + retrieval upgrade: Overflow + session_log pointers + home files."""
        kws = self._keywords(user_text)
        if not kws:   # greeting fix: pure greeting / small talk / her own name only -> inject no recall at all
            return ""
        parts = []
        if self.overflow and self.overflow.ok:
            # fix 19: ongoing conversation -> 2 hits, none that were injected in the previous 2 turns
            _hist = getattr(self, "recall_hist", [])
            _ongoing = sum(1 for m in self.history[1:] if m["role"] == "assistant") > 0
            _ex = {e for ids_ in _hist[-2:] for e in ids_}
            self.overflow.last_recall_ids = []
            try:   # greeting fix (red-team): a failing memory store must never break the whole turn
                ov = self.overflow.recall_research_agent(self._recall_query(user_text), k=2 if _ongoing else k, exclude=_ex)   # fix 14 recipe
            except Exception:
                ov = ""
            self.recall_hist = (_hist + [list(getattr(self.overflow, "last_recall_ids", []))])[-2:]
            if ov:
                parts.append(ov)
        if kws:
            # past chats (session log): normalized scoring + exact line-range pointers (no blind 120/220-char orphans)
            try:
                pairs, last = [], {}
                if LOG.exists():
                    all_lines = LOG.read_text(encoding="utf-8", errors="ignore").splitlines()
                    total_lines = len(all_lines)
                    tail_start = max(0, total_lines - 6000)
                    for idx_line, line in enumerate(all_lines[tail_start:], start=tail_start + 1):
                        try:
                            r = json.loads(line)
                        except Exception:
                            continue
                        if r.get("session") == self.session:
                            continue
                        if r.get("kind") == "user":
                            last[r["session"]] = (idx_line, r["t"], str(r.get("text", "")))
                        elif r.get("kind") == "final" and r["session"] in last:
                            u_line, t, u = last.pop(r["session"])
                            a = str(r.get("answer", ""))
                            blob = (u + " " + a).lower()
                            uniq = sum(1 for w in kws if w in blob)
                            if uniq:
                                freq = sum(min(blob.count(w), 3) for w in kws)
                                recency = idx_line / max(1, total_lines)
                                sc = uniq * 10.0 + freq + recency
                                pairs.append((sc, u_line, idx_line, t, u, a))
                pairs.sort(key=lambda x: -x[0])
                if pairs:
                    _now = dt.datetime.now().astimezone()
                    parts.append(
                        "[PAST CHATS - memory\\session_log.jsonl (use sb_read_file start_line=N for full exchange)]\n"
                        + "\n".join(
                            f"- [{t[:16]}{(' | ' + _fmt_rel_age(t, now=_now)) if _fmt_rel_age(t, now=_now) else ''}] "
                            f"(lines {u_ln}-{a_ln}, sb_read_file memory\\session_log.jsonl start_line={u_ln}) "
                            f"the owner: {self._word_clip(u, 150)} -> me: {self._word_clip(a, 220)}"
                            for _, u_ln, a_ln, t, u, a in pairs[:2]
                        )
                    )
            except Exception:
                pass
            # home files: name + content keyword hits (small text files only)
            try:
                home = self.tools.write_roots[0]
                skip = {".git", "node_modules", "__pycache__", ".venv", "venv", ".trash", "arcmesh", "data"}
                hits, scanned = [], 0
                for dirpath, dirs, files in os.walk(home):
                    dirs[:] = [d for d in dirs if d not in skip and not d.startswith("vault")]
                    for f in files:
                        if not f.lower().endswith((".md", ".txt", ".json", ".jsonl", ".py", ".csv")):
                            continue
                        fp = Path(dirpath) / f
                        try:
                            if fp.stat().st_size > 300_000:
                                continue
                            scanned += 1
                            txt = fp.read_text(encoding="utf-8", errors="ignore").lower()
                        except OSError:
                            continue
                        sc = sum(3 for w in kws if w in f.lower()) + sum(min(txt.count(w), 5) for w in kws)
                        if sc:
                            hits.append((sc, fp))
                        if scanned > 400:
                            break
                    if scanned > 400:
                        break
                hits.sort(key=lambda x: -x[0])
                if hits:
                    parts.append("[FILES IN YOUR HOME that match - open with sb_read_file]\n" +
                                 "\n".join(f"- {fp}" for _, fp in hits[:k]))
            except Exception:
                pass
        if not parts and not kws:
            return ""
        # fix 14 + anti-bloat guard: memories block first (research framing); cap cleanly at 2,200 chars on line boundary
        joined = "\n\n".join(parts)
        if len(joined) > 2200:
            body = joined[:2200].rsplit("\n", 1)[0] or joined[:2200]
        else:
            body = joined
        names = self.home_name_hits(kws) if kws else ""   # fix 16: small, never cut by the 2600 cap
        if not names:
            return body
        if parts and parts[0].startswith("=== YOUR MEMORIES") and body.startswith(parts[0]):
            return (parts[0] + "\n\n" + names + body[len(parts[0]):]).strip()   # memories first, then file names
        return (names + ("\n\n" + body if body else "")).strip()

    def home_name_hits(self, kws, limit=5):
        """fix 16: up to 5 home files whose NAME or FIRST LINE matches the owner's words (e.g. 'smoke tests' -> SMOKE_STATUS.md)."""
        try:
            stems = {w[:-1] if len(w) > 4 and w.endswith("s") else w for w in kws}
            home = Path(self.tools.write_roots[0])
            skip = {".git", "node_modules", "__pycache__", ".venv", "venv", ".trash", "arcmesh", "data", "uploads", "qa"}
            hits, seen = [], 0
            for dirpath, dirs, files in os.walk(home):
                dirs[:] = [d for d in dirs if d not in skip and not d.startswith("vault")]
                depth = len(Path(dirpath).relative_to(home).parts)
                if depth > 2:
                    dirs[:] = []
                    continue
                for f in files:
                    fl = f.lower()
                    if ".bak" in fl or not fl.endswith((".md", ".txt", ".json", ".py", ".csv", ".ps1", ".bat")):
                        continue
                    seen += 1
                    if seen > 600:
                        break
                    fp = Path(dirpath) / f
                    nm = re.sub(r"[_\-.]+", " ", fl)
                    ns = sum(2 for w in stems if w in nm)
                    first = ""
                    try:
                        with open(fp, encoding="utf-8", errors="ignore") as fh:
                            first = fh.readline(200).strip()
                    except OSError:
                        pass
                    fs = sum(1 for w in stems if w in first.lower())
                    if ns or fs >= 2:
                        hits.append((ns + fs - 0.1 * depth, fp, first))
            hits.sort(key=lambda x: -x[0])
            if not hits:
                return ""
            return "[HOME FILES whose name or first line match - open with sb_read_file]\n" + "\n".join(
                f"- {fp}" + (f"  ({first[:80]})" if first else "") for _, fp, first in hits[:limit])
        except Exception:
            return ""

    def plain_final(self, text):
        """fix 14: a reply with no action line is her answer (format relaxed, substance gates unchanged)."""
        prose = strip_think(text).strip()
        return ("final", {"status": "completed", "answer": prose, "format": "plain"}) if prose else None

    _BUILD_IDE_HINT_RE = re.compile(
        r"(?i)\b(?:sb_build_worker|build_worker|build\s+ide|mcp_build|refactor|"
        r"propose_fix|sb_propose_fix|debug\b[^.\n]{0,40}\b(?:code|script|module|harness|py)|"
        r"inspect\b[^.\n]{0,40}\b(?:code|harness|agent\.py|overflow|hourglass))\b"
    )

    def turn_note(self) -> str:
        _led = self._read_ledger()
        mode = getattr(self, "turn_mode", "agent")
        ide_hint = ""
        if mode == "agent" and not os.environ.get("OCS_BUILD_WORKER_ACTIVE"):
            _ut = getattr(self, "turn_user_text", "") or ""
            if self._BUILD_IDE_HINT_RE.search(_ut):
                ide_hint = (
                    '\n[BUILD IDE HINT: Use CALL sb_build_worker {"project": "<slug>", "task": "..."} '
                    "to run heavy code reads/debugging inside your isolated Build IDE so this chat stays light and unbloated.]"
                )
        return self._turn_note_base() + (("\n" + _led) if _led else "") + (f"\n[MODE: {mode} - "
               + ("talk: real conversation with the owner in your own voice; follow your curiosity - write MODE: agent anytime you want to go look, test, or dig deeper]"
                  if mode == "talk" else
                  "read: logs and records only. Quote the time and the name from the tool result. Keep looking until the date matches. Do not ask permission to continue.]"
                  if mode == "read" else
                  "agent: full tools and checks; MODE: talk to go back]")) + ide_hint

    def _turn_note_base(self) -> str:
        """fix 14 (research port) + pre-computed relative elapsed time so the model never guesses time gaps."""
        now = dt.datetime.now().astimezone()
        gap = _last_owner_message_age(now=now)
        gap_part = f" | {gap}" if gap else ""
        note = f"[SYSTEM CLOCK] {now.strftime('%A, %B %d, %Y, %I:%M %p %Z')}{gap_part}"
        ck = self.tools.latest_checkpoint() if hasattr(self.tools, "latest_checkpoint") else ""
        if ck:
            note += "\n[LATEST CHECKPOINT - where you left off]\n" + ck
        return note

    # Maintainer 2026-12-11 (the owner <msg-id>/<msg-id>): SILENT-by-default tool bug reports. Only a tool call with NO response (None/blank/empty, timeout, unhandled
    # exception) or the 5th identical call / 5th failure of one tool in a turn writes a bug report and adds ONE closing "want me to go check it out?" line.
    # WHY: silent/hung tools must never be hidden or guessed over, but normal turns must stay clean. Tools.run already turns ordinary errors into an honest
    # ok:false result with a real message; those are reported to the model as before and stay silent here.
    def _tb_reset(self):
        try:
            self._tb = _bug_mod.TurnBugs("model_a") if _bug_mod else None
        except Exception:   # noqa: BLE001
            self._tb = None

    def _tb_run(self, tool, args):
        tb = getattr(self, "_tb", None)
        if tb is None or not isinstance(args, dict):   # reporter missing/broken: plain call, but a None result must still not crash the turn
            res = self.tools.run(tool, args)
            return res if isinstance(res, dict) else {"ok": False, "error": "tool gave no result"}
        try:
            res, exc = self.tools.run(tool, args), None
        except Exception as e:   # noqa: BLE001
            res, exc = None, e
        return tb.observe(tool, args, res, exc)

    def _tb_offer(self, res):
        try:
            tb = getattr(self, "_tb", None)
            if tb is not None and tb.bugs and isinstance(res, dict) and isinstance(res.get("answer"), str):
                return {**res, "answer": tb.offer(res["answer"])}
        except Exception:   # noqa: BLE001
            pass
        return res

    def ask(self, user_text: str) -> dict:   # fix 20: wrapper adds mode info to every result
        t0_turn = time.time()
        self._tb_reset()   # fresh per-turn bug list (reset again inside _ask so a direct _ask call is covered too)
        res = self._ask(user_text)
        if isinstance(res, dict):
            res = {**res, "mode": getattr(self, "turn_mode", "agent"), "mode_by": getattr(self, "turn_mode_by", ""),
                   "mode_switches": list(getattr(self, "mode_switches", []))}
            if _tl is not None and _tl.enabled(getattr(self, "triple", None)):   # OFF by default -> this block never runs
                res = self._triple_loop(user_text, res, time.time() - t0_turn)
        return self._tb_offer(res)

    # Maintainer 2026-12-11 (the owner <msg-id>): Triple-Loop Thinking Mode. Pass 1 = the normal turn above (tools, gates, all of it).
    # Pass 2 red-teams the answer, pass 3 fixes real flaws. WHY only on 'completed' answers: a failed/stopped turn has
    # nothing worth verifying. WHY think=False + token caps: keeps passes 2-3 bounded on the 4 GB GPU.
    def _triple_loop(self, user_text, res, pass1_s):
        draft = res.get("answer")
        if res.get("status") != "completed" or not isinstance(draft, str) or not draft.strip():
            return {**res, "triple": {"skipped": f"status {res.get('status')} - nothing to verify"}}
        evidence = ""
        try:   # this turn's tool results, so the critic does not call tool-backed facts 'unsupported'
            um = getattr(self, "_turn_user_msg", None)
            idx = max(i for i, m in enumerate(self.history) if m is um) if um is not None and any(m is um for m in self.history) else None
            if idx is not None:
                evidence = "\n".join(str(m.get("content", ""))[:900] for m in self.history[idx + 1:] if m.get("role") == "user")
        except Exception:   # noqa: BLE001
            evidence = ""

        def call(messages, max_tokens):
            r = self.chat(self.cfg, self.cfg["model"], messages, num_predict=max_tokens, temperature=0.3, think=False)
            return (r or {}).get("text", "")
        tel = _tl.run_triple(user_text, draft, call, evidence=evidence, pass1_s=pass1_s, emit=self.out,
                             reraise=tuple(getattr(self, "triple_reraise", ()) or ()))
        final = tel["final_answer"]
        if final != draft:   # keep her working memory honest: the hardened answer replaces the draft text in history
            try:
                old_j, new_j = json.dumps(draft, ensure_ascii=False)[1:-1], json.dumps(final, ensure_ascii=False)[1:-1]
                for m in reversed(self.history):
                    if m.get("role") == "assistant":
                        c = str(m.get("content", ""))
                        if old_j in c:
                            m["content"] = c.replace(old_j, new_j, 1)
                        elif draft in c:
                            m["content"] = c.replace(draft, final, 1)
                        break
            except Exception:   # noqa: BLE001
                pass
        try:
            log_event(self.session, "triple_loop", **_tl.public(tel))
        except Exception:   # noqa: BLE001
            pass
        self.out("  " + _tl.summary(tel))
        return {**res, "answer": final, "draft_1": draft if final != draft else None, "triple": _tl.public(tel)}

    def _time_line(self):
        """maintainer 2026-12-12 (the owner <msg-id>-<msg-id>): one [Time context: ...] line for THIS request. The Web UI sets self.turn_time from the real
        thread timestamps; the console falls back to this run's own message times. WHY: Model A feels whether two minutes, a night or two days
        passed since the owner last wrote, like Model B did. Never saved into history (would go stale); facts only, no bedtime talk."""
        t = self.__dict__.pop("turn_time", None)
        now = time.time()
        times = self.__dict__.setdefault("_tc_times", [])
        try:
            if not (isinstance(t, str) and t.startswith("[Time context:") and t.endswith("]") and "\n" not in t and len(t) < 400):
                import time_context as _tcx   # WHY validate first: anything that is not one clean header line is replaced by a fresh clock
                t = _tcx.build_turn_time_header(times[-1] if times else None, None, _tcx.stretch_start(times, now) if times else None, now)
        except Exception:  # noqa: BLE001
            t = ""
        times.append(now); del times[:-50]
        return t if isinstance(t, str) and t.startswith("[Time context:") and len(t) < 400 else ""

    def _ask(self, user_text: str) -> dict:
        log_event(self.session, "user", text=user_text)
        self.turn_user_text = user_text   # fix 12b
        self.look_bounced = False         # fix 12b: bounce at most once per turn
        self.facts_bounced = False        # fix 14
        self.unsure_bounced = False       # fix 14
        self.ontopic_bounced = False      # fix 17
        self.xrepeat_bounced = False      # fix 19
        self.turn_mode, self.turn_mode_by = self.route_mode(user_text)   # fix 20
        self.mode_switches = []
        log_event(self.session, "mode", mode=self.turn_mode, by=self.turn_mode_by)
        if not hasattr(self, "prev_answers"):
            self.prev_answers = []        # fix 19: her last answers (this console run)
        recall = "" if lean_prompt_on(self.cfg) else self.auto_recall(user_text)  # fix 12a; lean mode: no auto-injection
        # fix 14 (research project): the recall block rides in front of the owner's message for THIS turn only and is never
        # saved into history, so old recalls don't pile up (Fix 12 used to append it permanently = bloat).
        self.turn_recall = recall
        self.turn_time_line = self._time_line()   # maintainer 2026-12-12: per-request only, like the recall block
        self._turn_user_msg = {"role": "user", "content": user_text}
        self.history.append(self._turn_user_msg)
        gate_rejects, steps = 0, 0
        self.turn_tools = []  # successful tool calls in THIS request
        self.launch_bounced = False  # jhs209c: one launch reminder per request
        self.turn_written = set()      # harness v2: basenames of files write_file/rename really produced this request
        self.turn_read_names = set()   # harness v2: basenames she read this request (retelling them is not a claim)
        self._dropped = 0
        self.turn_calls = set()   # fix 18: (tool, args) already run this turn
        self.tools.turn_reads = {}         # maintainer 2026-12-12: this request's read ledger + repeat-read guard
        self.tools.turn_reading = False    # maintainer 2026-12-13: also expand history budget when paging memory_read
        self.tools.turn_digested = set()   # chunks shrunk to digests this request (re-reading them is allowed)
        self._free_repeat_steps = 0        # maintainer 2026-12-12: repeat-read notes that did not cost a step (max FREE_REPEAT_STEPS)
        self._ctx_nudged = False           # maintainer 2026-12-12: the "working memory is nearly full" note is given once per request
        self.tools.loaded_groups = set()   # lazy tools (2026-12-11): full cards pulled THIS request; next request starts lean again
        try:
            self.tools.win_reset()             # Maintainer 2026-12-16 (JHS-209): window items + look-fix rounds are per request
        except Exception:
            pass
        self._free_load_steps = 0          # lazy tools: up to LAZY_FREE_STEPS load steps per request do not count against the step cap
        _EMBED_CALLED.clear()     # Maintainer 2026-12-11: embedded-CALL loop guard is per turn
        self.turn_embedded = []
        for steps in range(1, max(self.cfg["max_steps"], 8) + 1 + LAZY_FREE_STEPS + FREE_REPEAT_STEPS):
            if steps - getattr(self, "_free_load_steps", 0) > self._lim("max_steps"):   # fix 20: talk mode = 2 steps, agent = cfg (8); lazy load steps are free
                break
            ok, err, action, text = False, "", None, ""
            for attempt in range(self._lim("max_gate_retries") + 1):
                msgs = trim(self.history, self._history_budget())   # maintainer 2026-12-12: bigger budget while reading files
                _pre = (self.turn_time_line + "\n" if getattr(self, "turn_time_line", "") else "") + \
                       (self.turn_recall + "\n\n" if self.turn_recall else "")
                if _pre:  # fix 14 + maintainer 2026-12-12 time line: per-request injection only (never saved into history)
                    msgs = [({**m, "content": _pre + m["content"]} if m is self._turn_user_msg else m)
                            for m in msgs]
                msgs = msgs[:-1] + [{**msgs[-1], "content": msgs[-1]["content"] + "\n\n" + self.turn_note()
                                     + "\n\nAnswer this (the owner's latest message): " + " ".join(user_text.split())[:1500]}]  # fix 14 + fix 19
                if attempt:  # retry message is temporary: never committed to history
                    hint = ""
                    if err.startswith("GATE E1005: Missing action") and not self.turn_tools:
                        # fix 7 (2026-10-19): plain talk was being pushed into needless tool calls
                        hint = ("\nYour discarded reply was:\n<<<" + strip_think(text)[:2000] + ">>>\n"
                                "If that was simply you talking with the owner, resend the SAME words (don't shorten them) as: "
                                'FINAL: {"status": "completed", "answer": "<your words>"}  '
                                "Only if the request needs a file, folder, or command, CALL that tool instead. "
                                "Past sessions are history, not proof.")
                    elif err.startswith("GATE E1005: Missing action"):
                        hint = ("\nYour discarded reply was:\n<<<" + strip_think(text)[:1500] + ">>>\n"
                                "If that was your answer to the owner, resend it wrapped as: "
                                'FINAL: {"status": "completed", "answer": "<that answer>"}  '
                                "Do NOT repeat a tool call you already made; its TOOL_RESULT is above.")
                    msgs = msgs + [{"role": "user", "content":
                                    f"[GATE ERROR on your last reply - it was discarded]\n{err}{hint}\n"
                                    "Reply again with ONLY one corrected `CALL sb_...` or `FINAL: ...` line."}]
                try:
                    r = self.chat(self.cfg, self.cfg["model"], msgs,
                                  temperature=None if attempt == 0 else max(self.cfg["temperature"], 0.2),
                                  think=self._choose_think(user_text, steps, attempt))  # Maintainer 2026-12-17: routine-edit thinking control
                except RuntimeError as _ce:
                    if "exceed_context" in str(_ce).lower() or "http 400" in str(_ce).lower():
                        self.history = trim(self.history, max(4000, int(self._history_budget() * 0.55)))
                        msgs = trim(self.history, max(4000, int(self._history_budget() * 0.55)))
                        r = self.chat(self.cfg, self.cfg["model"], msgs,
                                      temperature=None if attempt == 0 else max(self.cfg["temperature"], 0.2),
                                      think=self._choose_think(user_text, steps, attempt))
                    else:
                        raise
                text = r["text"]
                _mm = self.MODE_LINE.search(strip_think(text))   # fix 20: she can switch herself
                if _mm:
                    self._switch_mode(_mm.group(1).lower(), "model_a")
                    text = self.MODE_LINE.sub("", text).strip()
                    if not text:
                        text = "(switching mode)"
                ok, err, action, self._dropped = validate_forgiving(text)   # harness v2 fix 3: first valid CALL runs, extras dropped
                if ok and action[0] == "call":   # Maintainer 2026-12-11: remember a CALL that was hidden inside a FINAL answer
                    _emb = _embedded_origin(text, action)
                    if _emb is not None:
                        self.turn_embedded.append(_emb)
                if not ok and err.startswith("GATE E1005: Missing action"):
                    pf = self.plain_final(text)   # fix 14 (research port): plain text IS her answer...
                    if pf:
                        ok, err, action = True, "", pf
                        self._dropped = 0
                if ok:
                    err = self.claim_check(action)   # ...but every honesty gate still runs on it (the owner's rule)
                    ok = not err
                if ok and action[0] == "call" and action[1] != "read_file" and self._call_key(action) in self.turn_calls:   # maintainer 2026-12-12: read_file repeats get the tool's short note (free step) instead of a gate bounce
                    ok, err = False, self.REPEAT_MSG   # fix 18: same tool + same args again this turn
                    try:   # Maintainer 2026-12-11 (the owner <msg-id>): a bounced identical retry still counts toward the 5-in-one-turn loop rule
                        if getattr(self, "_tb", None) is not None:
                            self._tb.count_attempt(action[1], action[2])
                    except Exception:   # noqa: BLE001
                        pass
                log_event(self.session, "model", step=steps, attempt=attempt, gate_ok=ok, gate_error=err or None,
                          tok_s=r.get("tok_s"), eval_count=r.get("eval_count"), wall_s=r.get("wall_s"),
                          prompt_tokens=r.get("prompt_tokens"), prefill_s=r.get("prefill_s"), load_s=r.get("load_s"),
                          text=strip_think(text)[:2000],
                          **({"raw_text": text[:20000]} if "<think>" in (text or "") else {}))  # toolmode promote: keep thinking
                if ok:
                    break
                gate_rejects += 1
                self.out(f"  [gate] rejected attempt {attempt + 1}: {err}")
            if not ok:
                # fix 18: never leave the owner with nothing - one last no-tools answer
                last = self.last_answer(user_text, why=f"gate: {err[:200]}")
                if last:
                    last += self.claim_note(last)
                    log_event(self.session, "final", answer=last, status="completed", steps=steps, steps_exhausted=True)
                    return {"status": "completed", "answer": last, "steps": steps, "gate_rejects": gate_rejects,
                            "steps_exhausted": True}
                ans = {"status": "failed", "answer": f"Model could not produce a valid action after "
                                                    f"{self.cfg['max_gate_retries'] + 1} tries. Last gate error: {err}"}
                log_event(self.session, "final", answer=ans["answer"], status="failed", steps=steps)
                return {**ans, "steps": steps, "gate_rejects": gate_rejects}
            clean = strip_think(text)
            if action[0] == "call" and getattr(self, "turn_embedded", None):
                # Maintainer 2026-12-11: history keeps only the CALL that ran, not the FINAL prose wrapped around it
                _emb = _embedded_origin(text, action)
                if _emb is not None:
                    clean = _emb
                    log_event(self.session, "embedded_call_promoted", tool=action[1])
            _dropped = self._dropped if action[0] == "call" else 0
            if _dropped:   # keep only the action that actually ran in history, so she does not re-learn the batching habit
                clean = "CALL sb_" + action[1] + " " + json.dumps(action[2], ensure_ascii=False)
                self.out(f"  [gate] {_dropped} extra action line(s) dropped; running the first CALL only")
                log_event(self.session, "multi_action_forgiven", tool=action[1], dropped=_dropped)
            self.history.append({"role": "assistant", "content": clean})
            if action[0] == "final":
                val = action[1]
                log_event(self.session, "final", answer=val.get("answer"), status=val.get("status"), steps=steps)
                self.prev_answers = (self.prev_answers + [str(val.get("answer", ""))])[-3:]   # fix 19
                graded = None
                _test_mem = bool(self.cfg.get("test_memory"))   # fix 18: test harness runs set this; never graded into her vault
                if self.overflow and self.overflow.ok and gate_rejects == 0 and not _test_mem and not val.get("steps_exhausted"):
                    # research project-style: every exchange is graded; commits only if resonant.
                    # fix 18: bounced turns, out-of-steps answers and test-memory runs are NOT graded (they became drift)
                    try:
                        graded = self.overflow.grade(self.session, user_text, str(val.get("answer", "")))
                        log_event(self.session, "overflow_grade", **graded)
                    except Exception as e:
                        log_event(self.session, "overflow_error", error=repr(e)[:300])
                if getattr(self, "turn_embedded", None) and isinstance(val.get("answer"), str):
                    # Maintainer 2026-12-11: never show the owner a raw CALL line for a tool call that was parsed and executed
                    _ans2 = _strip_executed_call_lines(val["answer"], self.turn_embedded)
                    if _ans2 != val["answer"]:
                        val = {**val, "answer": _ans2}
                        log_event(self.session, "embedded_call_line_removed_from_answer", answer=_ans2[:2000])
                return {**val, "steps": steps, "gate_rejects": gate_rejects, "overflow": graded}
            _, tool, args = action
            self.out(f"  -> sb_{tool} {json.dumps(args, ensure_ascii=False)[:160]}")
            res = self._tb_run(tool, args)
            if tool == "set_mode" and res.get("ok"):   # fix 20
                self._switch_mode(res["mode"], "model_a")
            self.turn_calls.add(self._call_key(action))   # fix 18
            if tool == "load_tools" and res.get("ok") and getattr(self, "_free_load_steps", 0) < LAZY_FREE_STEPS:
                self._free_load_steps = getattr(self, "_free_load_steps", 0) + 1
            if res.get("ok"):
                self.turn_tools.append(tool)
                try:
                    if tool in ("write_file", "edit_file"):
                        self.turn_written.add(self._base(args.get("path", "")))
                    elif tool == "rename_path":
                        self.turn_written.add(self._base(args.get("dst", "")))
                    elif tool == "read_file":
                        self.turn_read_names.add(self._base(args.get("path", "")))
                except Exception:
                    pass
            log_event(self.session, "tool", tool=tool, args=args, result=json.dumps(res, ensure_ascii=False)[:12000])
            self.out(f"  <- {'ok' if res.get('ok') else 'ERROR'} {json.dumps(res, ensure_ascii=False)[:200]}")
            if res.get("repeat_read") and getattr(self, "_free_repeat_steps", 0) < FREE_REPEAT_STEPS:   # maintainer 2026-12-12: a repeat note is a free step
                self._free_repeat_steps += 1
                self._free_load_steps = getattr(self, "_free_load_steps", 0) + 1
            self._compact_old_results()
            _tr = f"TOOL_RESULT sb_{tool}: {json.dumps(res, ensure_ascii=False)[:self._result_cap(tool)]}"
            if _dropped:
                _tr += "\n(Note: only the first tool call was executed; continue with your next step now.)"
            # maintainer 2026-12-12 (the owner <msg-id>): fix 17's blunt "stop after 2 reads" is gone in agent/read mode: it cut Model A off after two tiny reads in a two-file
            # comparison. Now she is nudged only when the REAL step cap is close or her working memory is genuinely full. Talk mode (2 steps) keeps the old line.
            _tr += self._synthesis_nudge(tool, res, steps, len(_tr))
            _hint = self._tool_hints(tool, args, res, user_text)
            if _hint:
                _tr += "\n\n" + _hint
            self.history.append({"role": "user", "content": _tr})
        # fix 18: out of steps -> one last no-tools call, and that is her answer to the owner
        last = self.last_answer(user_text, why=f"out of steps ({self.cfg['max_steps']})")
        if last:
            last += self.claim_note(last)
            log_event(self.session, "final", answer=last, status="completed", steps=steps, steps_exhausted=True)
            return {"status": "completed", "answer": last, "steps": steps, "gate_rejects": gate_rejects,
                    "steps_exhausted": True}
        ans = f"Stopped after {self.cfg['max_steps']} steps without FINAL."
        log_event(self.session, "final", answer=ans, status="failed", steps=steps)
        return {"status": "failed", "answer": ans, "steps": steps, "gate_rejects": gate_rejects}

    # maintainer 2026-12-12 (the owner <msg-id>): multi-file reading helpers. WHY: fix 17 cut her off after 2 reads, read_file gave ~90 lines, and old chunks were
    # blind-chopped. The owner's intent for chunking: read a piece, keep a short summary, read the next, then put it all together into one answer.
    MAX_TOTAL_PROMPT_CHARS = 56000   # ~14,000 tokens hard ceiling (32K ctx: holds 2-3 full 9K files side-by-side + ~18K reply/think headroom)

    def _history_budget(self) -> int:
        num_ctx = int(self.cfg.get("num_ctx", 36000) or 36000)
        default_b = 14000 if num_ctx < 24000 else min(80000, int(num_ctx * 2.2))
        b = int(self.cfg.get("history_char_budget", default_b) or default_b)
        if getattr(self.tools, "turn_reads", None) or getattr(self.tools, "turn_reading", False):
            b = max(b, int(self.cfg.get("history_char_budget_reading", max(40000, default_b)) or 40000))
        sys_len = len(self.history[0].get("content", "")) if self.history else 0
        default_tot = max(self.MAX_TOTAL_PROMPT_CHARS, int(num_ctx * 2.9))
        max_total = int(self.cfg.get("max_total_prompt_chars", default_tot) or default_tot)
        ceiling = max(6000, max_total - sys_len)
        return min(b, ceiling)

    def _result_cap(self, tool) -> int:
        cap = int(self.cfg.get("tool_result_chars", 4000) or 4000)
        if tool in ("read_file", "memory_read"):   # must match read_file/memory_read budget so next_start_line is never sliced off
            cap = max(cap, int(self.cfg.get("read_file_chars") or cap))
        return cap

    def _compact_old_results(self):
        """Older tool results shrink (full copies stay in session_log.jsonl). read_file results become digests (path, line range, def/class map, first lines)."""
        dchars = int(self.cfg.get("read_digest_chars", 1800) or 1800)
        # maintainer 2026-12-12 (live test, Model A's own words): digesting a chunk right after the very next call left her with only a map of text she had
        # barely processed ("my earlier reads came back as digests only, so I haven't actually seen their contents"), and she wrote a helper script to
        # re-dump spans. So read_file chunks now stay FULL while there is room; only when the history would not fit one more full read do the OLDEST ones
        # shrink to digests. Every other tool result is still cut right away, as before.
        total = sum(len(m.get("content", "")) for m in self.history[1:])
        room = int(self.cfg.get("read_file_chars") or 9000) + 1500       # keep space for one more full read
        limit = self._history_budget() - room
        for m in self.history[1:]:                                       # oldest first
            c = m.get("content", "")
            if m["role"] == "user" and c.startswith("TOOL_RESULT") and len(c) > 600 and "[older read DIGEST" not in c:
                if c.startswith("TOOL_RESULT sb_read_file:"):
                    if total <= limit:
                        continue                                          # still room: she keeps the full text
                    d = read_digest(c, dchars)
                    new = d if d else c[:1200] + " ...[older result compacted; re-read if needed]"
                elif c.startswith("TOOL_RESULT sb_memory_read:"):
                    if total <= limit:
                        continue                                          # keep full memory while within budget
                    try:
                        _mr, _ = json.JSONDecoder().raw_decode(c[len("TOOL_RESULT sb_memory_read: "):])
                        _eid = str(_mr.get("engram_id") or "?")
                        _title = str(_mr.get("title") or "")[:90]
                        _dt = str(_mr.get("date_local") or "")
                        new = (f'[older memory_read compacted: id={_eid} | title="{_title}" | date={_dt} '
                               f'— call sb_memory_read {{"engram_id": "{_eid}"}} to view again]')
                    except Exception:
                        new = c[:900] + " ...[older memory_read compacted; re-call sb_memory_read if needed]"
                else:
                    if total <= limit:
                        continue                                          # preserve live LCP prefix until capacity hits
                    new = c[:900] + " ...[older result compacted; re-read if needed]"
                total -= len(c) - len(new)
                m["content"] = new
                if c.startswith("TOOL_RESULT sb_read_file:"):
                    try:   # remember which chunk is now only a digest, so the repeat-read guard lets her fetch it again
                        _r, _e = json.JSONDecoder().raw_decode(c[len("TOOL_RESULT sb_read_file: "):])
                        self.tools.turn_digested.add((str(_r.get("path")), int(_r.get("from_line")), int(_r.get("to_line"))))
                    except Exception:   # noqa: BLE001
                        pass

    def _synthesis_nudge(self, tool, res, steps, pending=0) -> str:
        """Text appended to a TOOL_RESULT: legacy 2-read stop in talk mode only; otherwise a step-cap heads-up (3 left) and a one-time full-memory note."""
        mode = getattr(self, "turn_mode", "agent")
        if mode == "talk":
            if res.get("ok") and tool in self.READ_TOOLS and sum(t in self.READ_TOOLS for t in self.turn_tools) >= 2:
                return "\n\n" + self.ENOUGH_MSG
            return ""
        out = ""
        cap = self._lim("max_steps")
        left = cap - (steps - getattr(self, "_free_load_steps", 0))
        if 0 < left <= 3:
            out += (f"\n\n[STEP BUDGET] {left} step(s) left this request. If you already have what you need, give your FINAL answer to the owner now, "
                    "built from everything you read so far. If one piece is still missing, spend at most one step on it and keep your last step for the answer.")
        elif left <= 0:
            out += "\n\n[STEP BUDGET] That was your last tool step: answer the owner now from what you have."
        try:
            used = pending + sum(len(m.get("content", "")) for m in self.history[1:])   # pending = the result about to be added
            if not self._ctx_nudged and used > 0.85 * self._history_budget():
                self._ctx_nudged = True
                out += ("\n\n[WORKING MEMORY] Your working memory is nearly full; older reads are already shrunk to digests. Put the key points you need "
                        "into your answer or a note in your next call, rather than re-reading old chunks.")
        except Exception:   # noqa: BLE001
            pass
        return out

    def _read_ledger(self) -> str:
        """One short line per file she has read this request, so a digested chunk is still remembered as covered."""
        try:
            parts = []
            for pth, ents in (getattr(self.tools, "turn_reads", {}) or {}).items():
                spans = sorted({(a, dl) for (a, _er, dl, _t) in ents})
                tot = ents[-1][3]
                parts.append(f"{Path(pth).name}: lines " + ", ".join(f"{a}-{b}" for a, b in spans) + f" of {tot}")
            return ("[READ LEDGER this request] " + "; ".join(parts)) if parts else ""
        except Exception:   # noqa: BLE001
            return ""

    # fix 18 helpers
    REPEAT_MSG = "GATE E4600: You already have that result. Use it and answer the owner."

    @staticmethod
    def _call_key(action):
        try:
            key = (action[1], json.dumps(action[2], sort_keys=True, ensure_ascii=False))
        except Exception:
            key = (str(action[1] if len(action) > 1 else ""), str(action[2] if len(action) > 2 else ""))
        # Maintainer 2026-12-17 (the owner <msg-id>, JHS-209 E4600 fix): a call naming a FILE also carries that file's current
        # size + mtime, so previewing/reading/opening a file she just rewrote is a NEW call and is allowed, while a
        # true identical repeat on an unchanged file is still caught. WHY: in the Moon Hop run E4600 bounced her
        # three times from checking her own rewritten game, and she then believed she could not launch it.
        return key + (Agent._file_fingerprint(action[2] if len(action) > 2 else None),)

    @staticmethod
    def _file_fingerprint(args):
        fp = []
        try:
            vals = list(args.values()) if isinstance(args, dict) else []
            for v in vals[:12]:
                if not isinstance(v, str) or not (0 < len(v) < 400) or "\n" in v:
                    continue
                for cand in (Path(v), HERE / v):
                    try:
                        if cand.is_file():
                            st = cand.stat()
                            fp.append((str(cand), st.st_size, st.st_mtime_ns))
                            break
                    except (OSError, ValueError):
                        continue
        except Exception:   # noqa: BLE001
            return ()
        return tuple(fp)

    def last_answer(self, user_text, why=""):
        """fix 18: one final call with NO tools allowed; plain words to the owner from what she already has."""
        try:
            msgs = trim(self.history, self._history_budget())
            msgs = msgs + [{"role": "user", "content":
                            "[SYSTEM] No more tools this turn (" + why + "). Answer the owner's message now, in plain words, "
                            "from what you already have. If you didn't find it, say so honestly. Do not write CALL. "
                            "Do not repeat what you said in your earlier answers; drop any repeated part. "
                            "the owner's message was: " + " ".join(str(user_text).split())[:600]}]
            r = self.chat(self.cfg, self.cfg["model"], msgs)
            text = strip_think(r.get("text", "")).strip()
            okv, _e, act = validate(text)
            if okv and act[0] == "final":
                text = str(act[1].get("answer", "")).strip()
            else:
                text = "\n".join(l for l in text.splitlines() if not re.match(r"\s*(CALL\s+sb_|FINAL:)", l)).strip()
            log_event(self.session, "model", step="last", attempt=0, gate_ok=bool(text), gate_error=None,
                      tok_s=r.get("tok_s"), eval_count=r.get("eval_count"), wall_s=r.get("wall_s"),
                      prompt_tokens=r.get("prompt_tokens"), text=text[:2000])
            if text:
                self.history.append({"role": "assistant", "content": text})
                self.prev_answers = (getattr(self, "prev_answers", []) + [text])[-3:]   # fix 19
            return text
        except Exception as e:
            log_event(self.session, "last_answer_error", error=repr(e)[:300])
            return ""


def _embedded_origin(text: str, action):
    """If the model reply was a FINAL whose answer carried this CALL, return the canonical CALL line; else None."""
    try:
        t = _strip_think_keep_fences(text)
        marks = [m for m in ACTION_RE.finditer(t)]
        if not marks or marks[0].group(1) != "FINAL:":
            return None
        r = _decode_after(t, marks[0].end())
        if not isinstance(r, tuple) or not isinstance(r[0], dict) or not isinstance(r[0].get("answer"), str):
            return None
        ans = r[0]["answer"]
        for m in _embedded_calls(ans):
            if m.group(1) == action[1]:
                return "CALL sb_" + action[1] + " " + json.dumps(action[2], ensure_ascii=False)
        return None
    except Exception:
        return None


def _strip_executed_call_lines(answer: str, executed) -> str:
    """Remove CALL lines from an answer when that exact call already ran this turn."""
    out = []
    for line in answer.split("\n"):
        s = line.strip().strip("`").strip()
        drop = False
        if s.startswith("CALL sb_"):
            for m in _embedded_calls(s):
                r = _decode_after(s, m.end())
                if isinstance(r, tuple):
                    canon = "CALL sb_" + m.group(1) + " " + json.dumps(r[0], ensure_ascii=False)
                    if canon in executed:
                        drop = True
                break
        if not drop:
            out.append(line)
    res = "\n".join(out)
    return re.sub(r"\n{3,}", "\n\n", res).strip() if res != answer else answer


def load_cfg(args) -> dict:
    cfg = dict(DEFAULTS)
    if CONFIG.exists():
        cfg.update(json.loads(CONFIG.read_text(encoding="utf-8-sig")))
    for k in ("model", "sub_model", "name", "ollama"):
        if getattr(args, k, None):
            cfg[k] = getattr(args, k)
    return cfg


def main():
    ap = argparse.ArgumentParser(description="Agent wrapper for qwen3-30b-moe on Ollama")
    ap.add_argument("--task", help="run one task non-interactively and exit")
    ap.add_argument("--model"); ap.add_argument("--sub_model"); ap.add_argument("--name"); ap.add_argument("--ollama")
    ap.add_argument("--triple", action="store_true", help="EXPERIMENTAL Triple-Loop Thinking Mode (solve, red-team, harden); same as TRIPLE_LOOP=1")
    a = ap.parse_args()
    if a.triple:
        os.environ["TRIPLE_LOOP"] = "1"
    cfg = load_cfg(a)
    if a.task:
        agent = Agent(cfg, interactive=False)
        t0 = time.time()
        res = agent.ask(a.task)
        res["wall_s"] = round(time.time() - t0, 1)
        res["avg_gen_tok_s"] = round(STATS["eval_tokens"] / STATS["eval_s"], 2) if STATS["eval_s"] else None
        res["model_calls"] = STATS["calls"]
        print(json.dumps(res, ensure_ascii=False, indent=2))
        return
    agent = Agent(cfg, interactive=True)
    who = cfg["name"] if has_name(cfg) else "She has no name yet - ask her what she'd like to be called, and why"
    ov = f"Overflow: {agent.overflow.count()} engrams" if agent.overflow and agent.overflow.ok else \
        f"Overflow OFF ({getattr(agent.overflow, 'error', 'disabled')})"
    print(f"{who} on {cfg['model']}  |  home: {HERE}  |  {ov}\nType 'exit' to quit, '/remember text' to save a note")
    while True:
        try:
            u = input("\nYou> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not u:
            continue
        if u.lower() in ("exit", "quit"):
            break
        if u.startswith("/remember "):
            print(agent.tools.t_remember(u[10:])); continue
        t0 = time.time()
        res = agent.ask(u)
        tps = round(STATS["eval_tokens"] / STATS["eval_s"], 1) if STATS["eval_s"] else "?"
        print(f"\n{cfg['name'] if has_name(cfg) else '(no name yet)'}: {res.get('answer')}\n  [{res.get('status')}, {res.get('steps')} steps, "
              f"{res.get('gate_rejects')} gate rejects, {time.time() - t0:.1f}s, avg {tps} tok/s]")
    log_event(agent.session, "end")
    print("Bye, the owner. Done.")


if __name__ == "__main__":
    main()
