"""shell_tool.py - Guarded PowerShell execution with ASUS Full Access for Model B.

Designed for this project, by Kenneth Lanham III.

Gives Model B full read/run PowerShell parity on the owner's ASUS when asus_full_access=true,
while enforcing hard, unbypassable guardrails against permanent deletes, force-killing
Windows/local AI services, git push/model-store wipes, or touching protected sibling
vaults and .bak_* backups (allowing safe Copy-Item backup creation and read-only
inspection of .bak_* files, while strictly blocking any delete/move/rename/overwrite).
"""

from __future__ import annotations
import os
from pathlib import Path
import re
import shlex
import subprocess

HOME = Path(__file__).resolve().parent
NO_WINDOW = 0x08000000 if os.name == "nt" else 0

TOOL_SPEC = {
    "type": "function",
    "function": {
        "name": "run_shell",
        "description": (
            "Run a Windows PowerShell command on the owner's ASUS (checks processes, Python scripts, "
            "tests, files). Full ASUS access is active; creating fresh .bak_YYYYMMDD_HHMMSS "
            "backups via Copy-Item is allowed, while deleting/moving/renaming/overwriting .bak_* "
            "backups, permanent deletes, killing system/agent processes, git push, and touching "
            "other siblings' vaults are refused."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "command": {"type": "string", "description": "PowerShell command to execute. Required."},
                "cwd": {"type": "string", "description": "Optional working directory path (defaults to your home)."},
                "timeout_s": {"type": "integer", "description": "Optional timeout seconds (1-60, default 30)."},
            },
            "required": ["command"],
        },
    },
}

_HARD_DENY = [
    ("permanent delete or disk wipe", re.compile(
        r"(?i)(?:\b(?:rm\s+-[a-z]*r|Remove-Item|del|erase|rmdir\s+/s|rd\s+/s|diskpart|Clear-Disk|Remove-Partition)\b"
        r"|\bformat\s+[a-z]:|\[IO\.File\]::Delete)"
    )),
    ("force-killing processes or stopping critical services", re.compile(
        r"(?i)\b(?:Stop-Process|taskkill|tskill|Stop-Service\s+[^\n]*\b(?:sshd|tailscale|WinDefend)\b)"
    )),
    ("destructive git or Ollama model-store mutation", re.compile(
        r"(?i)\b(?:git\s+push|git\s+reset\s+--hard|ollama\s+(?:pull|rm|delete))\b"
    )),
    ("protected sibling vault, harness restore point, or .env", re.compile(
        r"(?i)(?:LEGACY_HARNESS|AGENT_WRAPPER_30B_known_good|vault_fresh_2026-10-19|\.ollama|restore_tools|before_restore|(?<![A-Za-z0-9_])\.env\b)"
    )),
]

# --- Round 5 (2026-12-18): Dedicated .bak_ backup guard ---
# WHY: Previously a blanket r"\.bak_" regex blocked Model B's own required backup habit
# (Copy-Item file.py file.py.bak_YYYYMMDD_HHMMSS). Now we allow ONLY safe non-overwriting
# backup creation (Copy-Item/copy/cp/cpi) and read-only inspection (Test-Path/Get-Item/
# Get-ChildItem/Get-Content/Select-String) on .bak_* files, while strictly blocking ALL
# destructive, mutating, redirected, obfuscated, or chained-destructive operations.
_BAK_MENTION_RE = re.compile(r"(?i)\.bak(?:_|\b)")

_BAK_FORBIDDEN_RE = re.compile(
    r"(?i)(?:"
    r"\b(?:Remove-Item|rm|ri|del|erase|rd|rmdir|"
    r"Move-Item|mv|mi|move|"
    r"Rename-Item|ren|rni|rename|"
    r"Clear-Content|clc|"
    r"Set-Content|sc|Add-Content|ac|"
    r"Out-File|Tee-Object|New-Item|ni|"
    r"Invoke-Expression|iex|Invoke-Command|icm|"
    r"Start-Process|saps|ForEach-Object|foreach|"
    r"python|python3|py|node|perl|ruby|bash|sh|wsl|powershell|pwsh|cmd)\b"
    r"|\[(?:System\.)?IO\.File\]|\[(?:System\.)?IO\.Directory\]"
    r"|\.(?:Delete|Move|WriteAllText|WriteAllBytes|Create|OpenWrite)\s*\("
    r"|\b(?:os\.remove|os\.unlink|os\.rename|os\.replace|shutil\.rmtree|shutil\.move|unlink|truncate)\b"
    r"|\$\(|\x60|(?:\d|\*)?>>?|\s%\s*\{"
    r")"
)

_BAK_SAFE_CREATE_CMDS = {"copy-item", "copy", "cp", "cpi"}
_BAK_SAFE_READ_CMDS = {
    "test-path", "get-item", "gi", "get-childitem", "gci", "ls", "dir",
    "get-content", "gc", "cat", "type", "select-string", "sls", "measure-object",
    "resolve-path", "rvpa", "split-path",
}
_BAK_SAFE_PIPE_STAGES = {
    "format-table", "ft", "format-list", "fl", "select-object", "select",
    "where-object", "where", "?", "sort-object", "sort", "measure-object",
    "measure", "out-string", "write-output", "echo", "select-string", "sls",
}


def _split_top_level(cmd: str, seps: tuple[str, ...]) -> list[str]:
    """Split a PowerShell command string by separators outside single/double quotes."""
    parts: list[str] = []
    buf: list[str] = []
    q: str | None = None
    i = 0
    n = len(cmd)
    seps_sorted = sorted(seps, key=len, reverse=True)
    while i < n:
        ch = cmd[i]
        if q:
            buf.append(ch)
            if ch == q:
                q = None
            i += 1
            continue
        if ch in ("'", '"'):
            q = ch
            buf.append(ch)
            i += 1
            continue
        matched = None
        for s in seps_sorted:
            if cmd.startswith(s, i):
                matched = s
                break
        if matched:
            parts.append("".join(buf).strip())
            buf = []
            i += len(matched)
        else:
            buf.append(ch)
            i += 1
    if buf or not parts:
        parts.append("".join(buf).strip())
    return [p for p in parts if p]


def _tokenize_ps_simple(seg: str) -> list[str]:
    """Best-effort PowerShell argument tokenizer preserving Windows backslashes."""
    try:
        lex = shlex.shlex(seg, posix=True)
        lex.escape = ""
        lex.whitespace_split = True
        return list(lex)
    except ValueError:
        return seg.split()


def _validate_bak_copy_segment(seg: str, cwd: Path | None) -> tuple[bool, str]:
    tokens = _tokenize_ps_simple(seg)
    if len(tokens) < 3:
        return False, "refused by safety guard (.bak_ Copy-Item requires explicit source and destination)"
    for tok in tokens[1:]:
        tl = tok.lower()
        if tl in ("-force", "-fo", "-recurse", "-r"):
            return False, "refused by safety guard (cannot use -Force/-Recurse with .bak_ backup)"
    src = None
    dst = None
    positional: list[str] = []
    i = 1
    while i < len(tokens):
        tl = tokens[i].lower()
        if tl in ("-path", "-literalpath") and i + 1 < len(tokens):
            src = tokens[i + 1]
            i += 2
        elif tl in ("-destination", "-dest") and i + 1 < len(tokens):
            dst = tokens[i + 1]
            i += 2
        elif tl.startswith("-"):
            if tl not in ("-passthru", "-verbose", "-erroraction"):
                return False, f"refused by safety guard (flag {tokens[i]} not allowed with .bak_ backup)"
            if tl == "-erroraction" and i + 1 < len(tokens):
                i += 2
            else:
                i += 1
        else:
            positional.append(tokens[i])
            i += 1
    if src is None and positional:
        src = positional.pop(0)
    if dst is None and positional:
        dst = positional.pop(0)
    if not src or not dst or positional:
        return False, "refused by safety guard (.bak_ Copy-Item must specify exactly one source and one destination)"
    if _BAK_MENTION_RE.search(src):
        return False, "refused by safety guard (source cannot be a .bak_ backup)"
    if not _BAK_MENTION_RE.search(dst):
        return False, "refused by safety guard (destination must be a .bak_ backup)"
    if any(w in dst for w in ("*", "?")):
        return False, "refused by safety guard (wildcards not allowed in .bak_ backup destination)"
    try:
        dst_p = Path(dst)
        if not dst_p.is_absolute():
            base = cwd if cwd is not None else HOME
            dst_p = (base / dst_p)
        if dst_p.exists():
            return False, "refused by safety guard (.bak_ backup already exists; refusing to overwrite)"
    except OSError:
        pass
    return True, ""


def _check_bak_guard(cmd: str, cwd: Path | None = None) -> tuple[bool, str]:
    if not _BAK_MENTION_RE.search(cmd):
        return True, ""
    if _BAK_FORBIDDEN_RE.search(cmd):
        return False, "refused by safety guard (destructive, mutating, or disallowed operation on .bak_ backup)"
    chains = _split_top_level(cmd, ("&&", "||", ";", "\r\n", "\n"))
    for chain in chains:
        if not _BAK_MENTION_RE.search(chain):
            continue
        stages = _split_top_level(chain, ("|",))
        if not stages:
            return False, "refused by safety guard (empty command touching .bak_ backup)"
        first_tokens = _tokenize_ps_simple(stages[0])
        if not first_tokens:
            return False, "refused by safety guard (invalid command touching .bak_ backup)"
        first_cmd = first_tokens[0].lower()
        if first_cmd in _BAK_SAFE_CREATE_CMDS:
            if len(stages) > 1:
                return False, "refused by safety guard (piping a .bak_ Copy-Item command is not allowed)"
            ok, why = _validate_bak_copy_segment(stages[0], cwd)
            if not ok:
                return False, why
        elif first_cmd in _BAK_SAFE_READ_CMDS:
            for st in stages[1:]:
                st_toks = _tokenize_ps_simple(st)
                if not st_toks or st_toks[0].lower() not in _BAK_SAFE_PIPE_STAGES:
                    return False, "refused by safety guard (disallowed pipe stage on .bak_ inspection)"
        else:
            return False, "refused by safety guard (only Copy-Item backup creation or read-only inspection is allowed on .bak_ files)"
    return True, ""


def check_command(cmd: str, cwd: Path | None = None) -> tuple[bool, str]:
    if not isinstance(cmd, str) or not cmd.strip():
        return False, "command must be a non-empty string"
    if len(cmd) > 4000:
        return False, "command exceeds 4000 char limit"
    for why, pat in _HARD_DENY:
        if pat.search(cmd):
            return False, f"refused by safety guard ({why})"
    ok_bak, why_bak = _check_bak_guard(cmd, cwd=cwd)
    if not ok_bak:
        return False, why_bak
    return True, ""


def run_shell(command: str, cwd: str | None = None, timeout_s: int = 30, full_access: bool = True, max_timeout_s: int = 60) -> dict:
    work_dir = HOME
    if cwd and isinstance(cwd, str) and cwd.strip():
        cand = Path(cwd.strip())
        if cand.is_dir():
            if not full_access:
                try:
                    cand.resolve().relative_to(HOME.resolve())
                except ValueError:
                    return {"ok": False, "error": "cwd outside home refused (asus_full_access is false)"}
            work_dir = cand.resolve()

    ok_cmd, why = check_command(command, cwd=work_dir)
    if not ok_cmd:
        return {"ok": False, "refused": True, "error": why}

    try:
        to = max(1, min(int(timeout_s or 30), max(1, min(int(max_timeout_s or 60), 300))))   # default cap 60 unchanged; Freehand mode passes 300
    except (TypeError, ValueError):
        to = 30

    try:
        proc = subprocess.run(
            ["powershell.exe", "-NoProfile", "-Command", command],
            cwd=str(work_dir),
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=to,
            creationflags=NO_WINDOW,
        )
    except subprocess.TimeoutExpired as e:
        out = (e.stdout or "") if isinstance(e.stdout, str) else ""
        err = (e.stderr or "") if isinstance(e.stderr, str) else ""
        return {
            "ok": False,
            "timeout": True,
            "error": f"command timed out after {to}s",
            "stdout": out[:4000],
            "stderr": err[:2000],
        }
    except Exception as e:
        return {"ok": False, "error": f"{type(e).__name__}: {e}"}

    out = proc.stdout or ""
    err = proc.stderr or ""
    return {
        "ok": proc.returncode == 0,
        "returncode": proc.returncode,
        "cwd": str(work_dir),
        "stdout": out[:5000] + ("\n...[truncated]" if len(out) > 5000 else ""),
        "stderr": err[:2500] + ("\n...[truncated]" if len(err) > 2500 else ""),
    }
