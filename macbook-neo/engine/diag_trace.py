#!/usr/bin/env python3
"""
diag_trace.py - Unified READ-ONLY trace diagnostic for the OCS project.
JHS-262, 2026-12-17, written by Maintainer for the owner (Kenneth Lanham III).

One command tells you WHY a model failed, crashed, stalled or slowed down:
    python diag_trace.py            # human summary + root-cause hints
    python diag_trace.py --json     # structured JSON only
Auto-detects the machine: Galaxy S26 Ultra (Termux), ASUS (Windows), MacBook Neo (macOS).
Override with --platform s26|asus|neo.

SAFETY / WHY:
- Strictly read-only. It never starts, stops, restarts, signals or loads anything, so it is safe to run
  while a benchmark, promotion or live chat is in progress.
- Every probe has its own timeout and runs in parallel under one global deadline (<2 s target), so a dead
  or hung port can never make the tool hang.
- Log tails are read by seeking to the END of the file (max TAIL_BYTES), so a multi-GB log cannot OOM it.
- Output is scrubbed for secrets (keys, tokens, passwords, bearer headers, URL credentials).
- Standard library only (Termux python, Windows C:\\Python314, macOS python).
Designed for this project, by Kenneth Lanham III. Done.
"""
import argparse
import concurrent.futures as cf
import datetime as _dt
import glob
import json
import os
import re
import shutil
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request

VERSION = "1.0.0-jhs262"
GLOBAL_DEADLINE_S = 1.85      # WHY: root cause in <2 s; leaves ~0.15 s for formatting/printing
HTTP_TIMEOUT_S = 1.1         # WHY: live ASUS endpoints answered in 0.2-0.7 s under load; 0.7 s gave false timeouts. Dead ports are capped at 0.35 s by the TCP pre-check.
TAIL_LINES = 40
TAIL_BYTES = 64 * 1024        # WHY: bounded read from end of file -> huge logs are safe

# ---------------------------------------------------------------- secrets
_SECRET_PATTERNS = [
    (re.compile(r"(?i)\b(authorization)\s*[:=]\s*(?:bearer|basic)?\s*[^\s\"',;]+"), r"\1: [REDACTED]"),
    (re.compile(r"(?i)\b(bearer)\s+[A-Za-z0-9._\-+/=]{8,}"), r"\1 [REDACTED]"),
    (re.compile(r"(?i)([\"']?(?:api[_-]?key|apikey|access[_-]?token|refresh[_-]?token|auth[_-]?token|token|secret|client[_-]?secret|password|passwd|pwd|private[_-]?key)[\"']?\s*[:=]\s*)[\"']?[^\s\"',;&}]+"), r"\1[REDACTED]"),
    (re.compile(r"\b(?:sk|pk|rk)-[A-Za-z0-9_\-]{12,}"), "[REDACTED_KEY]"),
    (re.compile(r"\b(?:ghp|gho|ghu|ghs|ghr|github_pat)_[A-Za-z0-9_]{16,}"), "[REDACTED_KEY]"),
    (re.compile(r"\bAIza[0-9A-Za-z_\-]{20,}"), "[REDACTED_KEY]"),
    (re.compile(r"\bxox[abprs]-[A-Za-z0-9\-]{10,}"), "[REDACTED_KEY]"),
    (re.compile(r"\bhf_[A-Za-z0-9]{20,}"), "[REDACTED_KEY]"),
    (re.compile(r"\beyJ[A-Za-z0-9_\-]{8,}\.[A-Za-z0-9_\-]{8,}\.[A-Za-z0-9_\-]{4,}"), "[REDACTED_JWT]"),
    (re.compile(r"(://[^/\s:@]+:)[^/\s@]+@"), r"\1[REDACTED]@"),
    (re.compile(r"(?i)([?&](?:token|key|api_key|access_token|password)=)[^&\s\"']+"), r"\1[REDACTED]"),
]
_SECRET_KEY_RX = re.compile(r"(?i)(api[_-]?key|token|secret|password|passwd|private[_-]?key|authorization)")


def scrub(s):
    if s is None:
        return s
    if not isinstance(s, str):
        s = str(s)
    for rx, rep in _SECRET_PATTERNS:
        s = rx.sub(rep, s)
    return s


def scrub_obj(o):
    if isinstance(o, dict):
        out = {}
        for k, v in o.items():
            if isinstance(k, str) and _SECRET_KEY_RX.search(k) and isinstance(v, str) and v:
                out[k] = "[REDACTED]"
            else:
                out[k] = scrub_obj(v)
        return out
    if isinstance(o, list):
        return [scrub_obj(x) for x in o]
    if isinstance(o, str):
        return scrub(o)
    return o


# ---------------------------------------------------------------- helpers
def detect_platform():
    if os.environ.get("PREFIX", "").startswith("/data/data/com.termux") or os.path.isdir("/data/data/com.termux"):
        return "s26"
    if sys.platform.startswith("win"):
        return "asus"
    if sys.platform == "darwin":
        return "neo"
    return "linux"


def run(cmd, timeout=1.2):
    """Run a read-only command with a hard timeout. Never raises."""
    try:
        kw = {}
        if sys.platform.startswith("win"):
            kw["creationflags"] = 0x08000000  # CREATE_NO_WINDOW: no console flash
        p = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=timeout, **kw)
        return p.stdout.decode("utf-8", "replace")
    except subprocess.TimeoutExpired:
        return "__TIMEOUT__"
    except Exception as e:
        return "__ERROR__ %s: %s" % (type(e).__name__, e)


def http_get(url, timeout=HTTP_TIMEOUT_S, max_bytes=512 * 1024):
    t0 = time.time()
    # WHY: on the ASUS a CLOSED local port (Model A :8091 while Model B holds the GPU) takes ~2 s to be refused,
    # and urllib's timeout did not cut it short (red-team pass 1: 0.8-1.1 s per dead port). A non-blocking
    # TCP connect with select() caps the wait, so a dead port is reported in ~0.35 s.
    try:
        import socket as _s
        from urllib.parse import urlsplit
        u = urlsplit(url)
        cs = _s.socket(_s.AF_INET, _s.SOCK_STREAM)
        cs.setblocking(False)
        try:
            rc = cs.connect_ex((u.hostname, u.port or 80))
            if rc != 0:
                import select as _sel
                _, w, x = _sel.select([], [cs], [cs], 0.35)
                err = cs.getsockopt(_s.SOL_SOCKET, _s.SO_ERROR)
                if not w and not x:
                    # local port neither accepted nor refused within 350 ms = not serving
                    return {"ok": False, "state": "down", "error": "no TCP response within 350 ms (port closed or filtered)", "ms": round((time.time() - t0) * 1000)}
                if err != 0:
                    return {"ok": False, "state": "down", "error": "connect refused/failed (%d)" % err, "ms": round((time.time() - t0) * 1000)}
        finally:
            cs.close()
    except Exception:
        pass
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "diag_trace/" + VERSION})
        with urllib.request.urlopen(req, timeout=timeout) as r:
            raw = r.read(max_bytes)
            code = r.status
    except urllib.error.HTTPError as e:
        try:
            raw = e.read(max_bytes)
        except Exception:
            raw = b""
        code = e.code
    except (socket.timeout, TimeoutError):
        return {"ok": False, "state": "timeout", "ms": round((time.time() - t0) * 1000)}
    except urllib.error.URLError as e:
        reason = getattr(e, "reason", e)
        st = "timeout" if isinstance(reason, (socket.timeout, TimeoutError)) else "down"
        return {"ok": False, "state": st, "error": scrub(str(reason))[:160], "ms": round((time.time() - t0) * 1000)}
    except Exception as e:
        return {"ok": False, "state": "error", "error": type(e).__name__, "ms": round((time.time() - t0) * 1000)}
    txt = raw.decode("utf-8", "replace")
    out = {"ok": 200 <= code < 400, "state": "up" if 200 <= code < 500 else "error", "http": code,
           "ms": round((time.time() - t0) * 1000)}
    try:
        j = json.loads(txt)
        if isinstance(j, dict):
            out["json"] = scrub_obj({k: (v if not isinstance(v, (dict, list)) or len(json.dumps(v)) < 1500 else "<nested>") for k, v in j.items()})
        elif isinstance(j, list):
            out["json"] = scrub_obj(j[:8])
        else:
            out["json"] = scrub_obj(j)
    except Exception:
        out["body_head"] = scrub(re.sub(r"\s+", " ", txt[:160]))
    return out


def tail_lines(path, n=TAIL_LINES, max_bytes=TAIL_BYTES):
    """Last n lines, reading at most max_bytes from the END. Never loads the whole file."""
    try:
        st = os.stat(path)
    except FileNotFoundError:
        return {"path": path, "state": "missing"}
    except OSError as e:
        return {"path": path, "state": "unreadable", "error": type(e).__name__}
    info = {"path": path, "size": st.st_size,
            "mtime": _dt.datetime.fromtimestamp(st.st_mtime).strftime("%Y-%m-%d %H:%M:%S"),
            "age_s": round(time.time() - st.st_mtime)}
    if os.path.isdir(path):
        info["state"] = "is_directory"
        return info
    if st.st_size == 0:
        info.update(state="empty", lines=[])
        return info
    try:
        with open(path, "rb") as f:
            start = max(0, st.st_size - max_bytes)
            f.seek(start)
            data = f.read(max_bytes)
    except OSError as e:
        info.update(state="unreadable", error=type(e).__name__)
        return info
    # WHY: Model B's llama-server logs on the ASUS are UTF-16 (every other byte NUL); decode them properly.
    if data.startswith((b"\xff\xfe", b"\xfe\xff")) or data.count(b"\x00") > len(data) // 4:
        enc = "utf-16-be" if data.startswith(b"\xfe\xff") else "utf-16-le"
        if start % 2 == 1:
            data = data[1:]
        txt = data.decode(enc, "replace")
    else:
        txt = data.decode("utf-8", "replace")
    txt = txt.replace("\ufeff", "").replace("\r\n", "\n").replace("\r", "\n")
    lines = txt.split("\n")
    if start > 0 and lines:
        lines = lines[1:]
    lines = [scrub(l.rstrip())[:400] for l in lines if l.strip()]
    info.update(state="ok", lines=lines[-n:])
    return info


def newest(patterns):
    files = []
    for pat in patterns:
        try:
            files.extend(glob.glob(pat))
        except Exception:
            pass
    files = [f for f in files if os.path.isfile(f)]
    if not files:
        return None
    try:
        return max(files, key=os.path.getmtime)
    except Exception:
        return files[-1]


# WHY: bare "error" matched ordinary JSON tool output ("ok": false, "error": "file not found") in Model B's
# build log and produced noise findings (red-team pass 1). Match real failure signatures instead.
EXC_RX = re.compile(r"(?i)(traceback|\w*exception\b|^\s*(?:E|ERR|ERROR)\b|\b(?:cuda|runtime|fatal|memory) ?error\b|out of memory|\boom\b|killed|lowmemorykiller|\blmk\b|\bfatal\b|failed|abort|segfault|panic|timed out|throttl|cannot allocate|memoryerror|no space left|exited|TRIPPED)")


def exceptions_from(tails, limit=12):
    hits = []
    for name, t in tails.items():
        for l in (t.get("lines") or []):
            if EXC_RX.search(l):
                hits.append({"log": name, "line": l[:300]})
    return hits[-limit:]


def disk_free(path):
    try:
        u = shutil.disk_usage(path)
        return {"path": path, "total_gb": round(u.total / 2**30, 1), "free_gb": round(u.free / 2**30, 1),
                "used_pct": round(100.0 * u.used / u.total, 1) if u.total else None}
    except Exception as e:
        return {"path": path, "error": type(e).__name__}


def read_text(path, n=4096):
    try:
        with open(path, "rb") as f:
            return f.read(n).decode("utf-8", "replace")
    except Exception:
        return None

# ---------------------------------------------------------------- S26
def s26_mem():
    out = {}
    txt = read_text("/proc/meminfo", 8192) or ""
    for k in ("MemTotal", "MemFree", "MemAvailable", "SwapTotal", "SwapFree"):
        m = re.search(r"^%s:\s+(\d+)" % k, txt, re.M)
        if m:
            out[k.lower() + "_mb"] = round(int(m.group(1)) / 1024)
    if "swaptotal_mb" in out and "swapfree_mb" in out:
        out["swap_used_mb"] = out["swaptotal_mb"] - out["swapfree_mb"]
    return out


def s26_thermal():
    zones = []
    for z in sorted(glob.glob("/sys/class/thermal/thermal_zone*")):
        typ = (read_text(os.path.join(z, "type"), 128) or "").strip()
        val = (read_text(os.path.join(z, "temp"), 64) or "").strip()
        try:
            v = float(val)
        except ValueError:
            continue
        c = v / 1000.0 if abs(v) > 1000 else v
        # WHY: zones named *trip*/*limit*/*crit* hold the shutdown THRESHOLD (e.g. cpu-hw-trip-0 = 105 C),
        # not a live temperature; counting them gave a false "105 C throttling" alarm in red-team pass 1.
        if re.search(r"(?i)trip|limit|crit|thresh", typ):
            continue
        if -20 < c < 150:
            zones.append((typ, round(c, 1)))
    hot = sorted(zones, key=lambda x: -x[1])[:5]
    cpu = [c for t, c in zones if re.search(r"(?i)cpu|apc|soc", t)]
    batt = [c for t, c in zones if re.search(r"(?i)batt", t)]
    skin = [c for t, c in zones if re.search(r"(?i)skin|quiet", t)]
    return {"hottest": [{"zone": t, "c": c} for t, c in hot],
            "max_c": hot[0][1] if hot else None,
            "cpu_max_c": max(cpu) if cpu else None,
            "battery_c": max(batt) if batt else None,
            "skin_c": max(skin) if skin else None,
            "zones_read": len(zones)}


def s26_mount_for(path):
    """Filesystem type of the mount holding path (f2fs = native fast flash, fuse = slow shared storage)."""
    try:
        real = os.path.realpath(path)
    except Exception:
        real = path
    best = None
    for line in (read_text("/proc/mounts", 256 * 1024) or "").splitlines():
        parts = line.split()
        if len(parts) < 3:
            continue
        mp, fst = parts[1].replace("\\040", " "), parts[2]
        if real == mp or real.startswith(mp.rstrip("/") + "/"):
            if best is None or len(mp) > len(best[0]):
                best = (mp, fst)
    return {"path": path, "realpath": real, "mount": best[0] if best else None, "fstype": best[1] if best else None}


def proc_list(match_rx, limit=25):
    out = []
    rx = re.compile(match_rx, re.I)
    for d in glob.glob("/proc/[0-9]*"):
        cmd = read_text(os.path.join(d, "cmdline"), 2048)
        if not cmd:
            continue
        cmd = cmd.replace("\x00", " ").strip()
        if rx.search(cmd) and "diag_trace" not in cmd:
            rss = None
            st = read_text(os.path.join(d, "status"), 4096) or ""
            m = re.search(r"VmRSS:\s+(\d+)", st)
            if m:
                rss = round(int(m.group(1)) / 1024)
            out.append({"pid": int(os.path.basename(d)), "rss_mb": rss, "cmd": scrub(cmd)[:260]})
            if len(out) >= limit:
                break
    return out


def collect_s26(home):
    J = os.path.join(home, "agent_mobiinfer_20261212")
    L = os.path.join(J, "logs")
    probes = {
        "app_8093_diag": lambda: http_get("http://127.0.0.1:8093/diag"),
        "brain_8090_health": lambda: http_get("http://127.0.0.1:8090/health"),
        "ui_8092": lambda: http_get("http://127.0.0.1:8092/api/status"),
        "memory": s26_mem,
        "thermal": s26_thermal,
        "disk": lambda: disk_free(home),
        "procs": lambda: proc_list(r"mobi|llama|phone_ui|mobileui|watchdog|python"),
        "log_serve": lambda: tail_lines(os.path.join(L, "serve.log")),
        "log_phone_ui": lambda: tail_lines(os.path.join(L, "phone_ui.log")),
        "log_ui": lambda: tail_lines(os.path.join(L, "ui.log")),
        "log_brain_detached": lambda: tail_lines(os.path.join(L, "brain_detached.log"), 20),
        "log_watchdog": lambda: tail_lines(os.path.join(L, "watchdog.log"), 15),
    }
    return probes, J


def finish_s26(res, J):
    app = (res.get("app_8093_diag") or {}).get("json") or {}
    cands = []
    if isinstance(app, dict) and app.get("model_dir"):
        cands.append(str(app["model_dir"]))
    for c in (os.path.join(J, "model"), "/sdcard/MobileChatUI/model"):
        if c not in cands:
            cands.append(c)
    md = []
    for c in cands:
        try:
            exists = os.path.exists(c)
        except Exception:
            exists = False
        info = s26_mount_for(c)
        info["exists_or_visible"] = exists
        if exists:
            try:
                gg = glob.glob(os.path.join(os.path.realpath(c), "**", "*.gguf"), recursive=True)[:6]
                info["gguf_files"] = [os.path.basename(g) for g in gg]
            except Exception:
                pass
        md.append(info)
    res["model_storage"] = md


# ---------------------------------------------------------------- ASUS
def win_ram():
    try:
        import ctypes

        class MS(ctypes.Structure):
            _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                        ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                        ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                        ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                        ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]
        m = MS()
        m.dwLength = ctypes.sizeof(MS)
        ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
        return {"total_mb": round(m.ullTotalPhys / 2**20), "free_mb": round(m.ullAvailPhys / 2**20),
                "used_pct": m.dwMemoryLoad,
                "commit_total_mb": round(m.ullTotalPageFile / 2**20), "commit_free_mb": round(m.ullAvailPageFile / 2**20)}
    except Exception as e:
        return {"error": type(e).__name__}


def asus_gpu():
    txt = run(["nvidia-smi", "--query-gpu=name,memory.used,memory.free,memory.total,temperature.gpu,power.draw,utilization.gpu,pstate",
               "--format=csv,noheader,nounits"], timeout=1.3)
    out = {}
    if txt.startswith("__"):
        out["error"] = txt.strip()[:160]
        return out
    row = [x.strip() for x in txt.strip().splitlines()[0].split(",")] if txt.strip() else []
    keys = ["name", "vram_used_mib", "vram_free_mib", "vram_total_mib", "temp_c", "power_w", "util_pct", "pstate"]
    for k, v in zip(keys, row):
        try:
            out[k] = float(v) if k not in ("name", "pstate") else v
        except ValueError:
            out[k] = v
    apps = run(["nvidia-smi", "--query-compute-apps=pid,process_name,used_memory", "--format=csv,noheader,nounits"], timeout=1.0)
    if not apps.startswith("__"):
        out["gpu_processes"] = [scrub(l.strip()) for l in apps.splitlines() if l.strip()][:12]
    return out


def win_procs():
    """Native Win32 listing (NtQueryInformationProcess/ProcessCommandLineInformation).
    WHY: PowerShell Get-CimInstance took >1.6 s on the loaded ASUS and timed out (red-team pass 1); this takes ~30 ms."""
    try:
        import ctypes
        from ctypes import wintypes
        ntdll = ctypes.WinDLL("ntdll")
        k32 = ctypes.WinDLL("kernel32", use_last_error=True)
        psapi = ctypes.WinDLL("psapi")
        k32.OpenProcess.restype = wintypes.HANDLE
        k32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
        arr = (wintypes.DWORD * 8192)()
        need = wintypes.DWORD()
        psapi.EnumProcesses(ctypes.byref(arr), ctypes.sizeof(arr), ctypes.byref(need))
        rows = []
        for pid in list(arr)[:need.value // 4]:
            if not pid:
                continue
            h = k32.OpenProcess(0x1000, False, pid)  # PROCESS_QUERY_LIMITED_INFORMATION (read-only)
            if not h:
                continue
            try:
                buf = ctypes.create_unicode_buffer(1024)
                sz = wintypes.DWORD(1024)
                name = buf.value.rsplit("\\", 1)[-1] if k32.QueryFullProcessImageNameW(h, 0, buf, ctypes.byref(sz)) else ""
                if not re.search(r"(?i)llama|python", name):
                    continue
                cmd = ""
                rl = wintypes.ULONG(0)
                ntdll.NtQueryInformationProcess(h, 60, None, 0, ctypes.byref(rl))
                if rl.value:
                    b = ctypes.create_string_buffer(rl.value)
                    if ntdll.NtQueryInformationProcess(h, 60, b, rl.value, ctypes.byref(rl)) == 0:
                        ln = ctypes.c_ushort.from_buffer(b, 0).value
                        ptr = ctypes.c_void_p.from_buffer(b, 8).value or 0
                        off = ptr - ctypes.addressof(b)
                        if 0 <= off and off + ln <= len(b):
                            cmd = ctypes.wstring_at(ptr, ln // 2)
                rss = None
                try:
                    class PMC(ctypes.Structure):
                        _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD)] + [(n, ctypes.c_size_t) for n in (
                            "PeakWorkingSetSize", "WorkingSetSize", "q1", "q2", "q3", "q4", "PagefileUsage", "PeakPagefileUsage")]
                    pmc = PMC()
                    pmc.cb = ctypes.sizeof(PMC)
                    if psapi.GetProcessMemoryInfo(h, ctypes.byref(pmc), pmc.cb):
                        rss = round(pmc.WorkingSetSize / 2**20)
                except Exception:
                    pass
                rows.append({"pid": int(pid), "name": name, "rss_mb": rss, "cmd": scrub(cmd.strip())[:700]})
            finally:
                k32.CloseHandle(h)
        servers = [r for r in rows if "llama-server" in r["name"].lower() or re.search(r"--port\s+80\d\d", r["cmd"])]
        return {"model_servers": servers, "all": rows[:25]}
    except Exception as e:
        return {"error": "%s: %s" % (type(e).__name__, str(e)[:120])}


def collect_asus(home):
    W = os.path.join(home, "qwen4_abliterated_home")
    K = os.path.join(home, "AGENT_WRAPPER_30B_2026-10-18")
    probes = {
        "gpu": asus_gpu,
        "memory": win_ram,
        "model_a_8091_health": lambda: http_get("http://127.0.0.1:8091/health"),
        "model_b_8097_health": lambda: http_get("http://127.0.0.1:8097/health"),
        "model_b_8097_slots": lambda: http_get("http://127.0.0.1:8097/slots"),
        "model_a_8091_slots": lambda: http_get("http://127.0.0.1:8091/slots"),
        "ui_8092": lambda: http_get("http://127.0.0.1:8092/"),
        "disk": lambda: disk_free(home),
        "procs": win_procs,
        "log_model_b_server": lambda: tail_lines(newest([os.path.join(W, "logs", "llama_8097*.log")]) or os.path.join(W, "logs", "llama_8097.log")),
        "log_model_a_server": lambda: tail_lines(newest([os.path.join(K, "logs", "*8091*.log"), os.path.join(K, "logs", "llama*.log"),
                                                     os.path.join(home, "asus_qwen4_engine", "logs", "*8091*.log"),
                                                     os.path.join(home, "asus_qwen4_engine", "*8091*.log"), os.path.join(home, "*8091*.log"),
                                                     os.path.join(K, "logs", "switch_model_a_*.log")]) or os.path.join(K, "logs", "llama_8091.log")),
        "log_model_a_ui": lambda: tail_lines(newest([os.path.join(K, "logs", "model_a_webui_*.err.log")]) or os.path.join(K, "logs", "model_a_webui.err.log")),
        "log_model_b_agent": lambda: tail_lines(newest([os.path.join(W, "logs", "agent*.log"), os.path.join(W, "logs", "harness*.log"), os.path.join(W, "cyber_ninja_test", "*.log")]) or os.path.join(W, "logs", "agent.log"), 15),
        "log_freehand_bench": lambda: tail_lines(newest([os.path.join(W, "tests", "freehand_bench", "*.log")]) or os.path.join(W, "tests", "freehand_bench", "none.log"), 10),
    }
    return probes, None


# ---------------------------------------------------------------- NEO
def neo_vm():
    txt = run(["vm_stat"], timeout=0.8)
    out = {}
    if txt.startswith("__"):
        return {"error": txt.strip()[:120]}
    m = re.search(r"page size of (\d+)", txt)
    ps = int(m.group(1)) if m else 16384
    vals = {}
    for l in txt.splitlines():
        mm = re.match(r"(.+?):\s+(\d+)\.", l)
        if mm:
            vals[mm.group(1).strip().lower()] = int(mm.group(2))

    def mb(k):
        return round(vals.get(k, 0) * ps / 2**20)
    out["free_mb"] = mb("pages free") + mb("pages speculative")
    out["active_mb"] = mb("pages active")
    out["inactive_mb"] = mb("pages inactive")
    out["wired_mb"] = mb("pages wired down")
    out["compressed_mb"] = mb("pages occupied by compressor")
    t = run(["sysctl", "-n", "hw.memsize"], timeout=0.5).strip()
    out["total_mb"] = round(int(t) / 2**20) if t.isdigit() else None
    sw = run(["sysctl", "-n", "vm.swapusage"], timeout=0.5)
    ms = re.search(r"used = ([\d.]+)M", sw)
    mt = re.search(r"total = ([\d.]+)M", sw)
    if ms:
        out["swap_used_mb"] = float(ms.group(1))
    if mt:
        out["swap_total_mb"] = float(mt.group(1))
    return out


def neo_pressure():
    txt = run(["memory_pressure"], timeout=0.8)
    m = re.search(r"free percentage:\s*(\d+)%", txt)
    return {"memory_free_pct": int(m.group(1)) if m else None}


def neo_thermal():
    txt = run(["pmset", "-g", "therm"], timeout=0.8)
    out = {}
    for l in txt.splitlines():
        if "=" in l:
            k, v = [x.strip() for x in l.split("=", 1)]
            out[k] = v
    try:
        out["loadavg_1m"] = round(os.getloadavg()[0], 2)
        out["cpu_count"] = os.cpu_count()
    except Exception:
        pass
    return out


def neo_procs():
    txt = run(["ps", "-axo", "pid=,rss=,pcpu=,etime=,command="], timeout=0.8)
    if txt.startswith("__"):
        return {"error": txt.strip()[:120]}
    rows = []
    for l in txt.splitlines():
        p = l.split(None, 4)
        if len(p) == 5 and re.search(r"mlx|llama|neo_web_ui|flux|bench", p[4], re.I) and "diag_trace" not in p[4] and "/System/" not in p[4] and "zsh" not in p[4] and "bash" not in p[4]:
            rows.append({"pid": int(p[0]), "rss_mb": round(int(p[1]) / 1024), "cpu_pct": p[2], "elapsed": p[3], "cmd": scrub(p[4])[:500]})
    return rows[:20]


def collect_neo(home):
    L = os.path.join(home, "neo_obsidian_ui", "logs")
    probes = {
        "engine_8090_health": lambda: http_get("http://127.0.0.1:8090/health"),
        "ui_8092": lambda: http_get("http://127.0.0.1:8092/"),
        "memory": neo_vm,
        "pressure": neo_pressure,
        "thermal": neo_thermal,
        "disk": lambda: disk_free(home),
        "procs": neo_procs,
        "log_engine": lambda: tail_lines(os.path.join(L, "engine.log")),
        "log_ui": lambda: tail_lines(os.path.join(L, "ui.log")),
        "log_watchdog": lambda: tail_lines(os.path.join(L, "watchdog.log"), 15),
        "log_launcher": lambda: tail_lines(os.path.join(L, "launcher.log"), 15),
        "crash_reports": lambda: sorted(os.path.basename(x) for x in glob.glob(os.path.join(home, "Library", "Logs", "DiagnosticReports", "*.ips"))
                                        if re.search(r"(?i)python|mlx|llama", x))[-5:],
    }
    return probes, None

# ---------------------------------------------------------------- root cause
def diagnose(plat, res):
    f = []

    def add(sev, msg):
        f.append({"severity": sev, "finding": msg})

    def hp(key):
        v = res.get(key)
        return v if isinstance(v, dict) else {}

    names = {"s26": [("brain_8090_health", "Brain :8090"), ("ui_8092", "Phone UI :8092"), ("app_8093_diag", "Mobile chat UI app :8093")],
             "asus": [("model_a_8091_health", "Model A :8091"), ("model_b_8097_health", "Model B :8097"), ("ui_8092", "Model A/Model B UI :8092")],
             "neo": [("engine_8090_health", "MLX engine :8090"), ("ui_8092", "Neo UI :8092")]}.get(plat, [])
    for key, label in names:
        h = hp(key)
        if h.get("ok"):
            continue
        if h.get("state") == "probe_timeout":
            add("info", "%s check did not finish inside the deadline (machine busy) - state unknown, not proof of a crash." % label)
        elif h.get("state") in ("down", "timeout", "error"):
            if plat == "asus" and key == "model_a_8091_health" and hp("model_b_8097_health").get("ok"):
                add("info", "%s is not listening (%s) - normal while Model B holds the single 4 GB GPU; Model A is swapped out, not crashed." % (label, h.get("state")))
            elif plat == "asus" and key == "model_b_8097_health" and hp("model_a_8091_health").get("ok"):
                add("info", "%s is not listening (%s) - normal while Model A holds the GPU." % (label, h.get("state")))
            elif plat == "s26" and key == "app_8093_diag":
                add("warn", "%s not reachable (%s) - Mobile chat UI app closed or killed; Termux side may still serve :8090." % (label, h.get("state")))
            else:
                add("critical", "%s is %s - server not running, still loading, or hung." % (label, h.get("state")))
        elif h.get("http"):
            add("warn", "%s answered HTTP %s." % (label, h.get("http")))
    for key in ("brain_8090_health", "engine_8090_health"):
        bh = hp(key).get("json")
        if isinstance(bh, dict) and bh.get("loaded") is False:
            add("warn", "%s is up but reports loaded=false (model still loading or asleep)." % key)

    mem = res.get("memory") if isinstance(res.get("memory"), dict) else {}
    if plat == "s26":
        av = mem.get("memavailable_mb")
        if av is not None:
            if av < 700:
                add("critical", "Phone MemAvailable %d MB - Android low-memory killer may kill Termux/app (keep >2 GB)." % av)
            elif av < 1500:
                add("warn", "Phone MemAvailable %d MB is tight (keep >2 GB so Termux survives)." % av)
        if (mem.get("swap_used_mb") or 0) > 3000:
            add("warn", "Phone zram/swap heavily used (%d MB) - memory pressure slows decoding." % mem["swap_used_mb"])
        th = res.get("thermal") if isinstance(res.get("thermal"), dict) else {}
        mx = th.get("cpu_max_c") or th.get("max_c")
        if mx and mx >= 90:
            add("critical", "Phone CPU thermal zone %.1f C - thermal throttling/shutdown risk." % mx)
        elif mx and mx >= 75:
            add("warn", "Phone CPU thermal zone %.1f C - possible thermal throttling." % mx)
        app = hp("app_8093_diag").get("json") or {}
        if isinstance(app, dict):
            if app.get("storage_type") and app.get("storage_type") != "f2fs":
                add("warn", "Mobile chat UI app reports storage_type=%s - FUSE shared storage is much slower for expert reads than native f2fs." % app.get("storage_type"))
            if app.get("ram_warning"):
                add("warn", "Mobile chat UI app RAM warning: %s" % scrub(str(app["ram_warning"]))[:200])
            if str(app.get("engine_cpuset", "")).startswith("/") and "top" not in str(app.get("engine_cpuset")):
                add("info", "Mobile chat UI engine cpuset is %s (not top-app)." % app.get("engine_cpuset"))
    elif plat == "asus":
        g = res.get("gpu") if isinstance(res.get("gpu"), dict) else {}
        vf, vt = g.get("vram_free_mib"), g.get("vram_total_mib")
        if isinstance(vf, (int, float)) and vf < 150:
            add("warn", "GPU VRAM nearly full: %.0f MiB free of %.0f MiB - risk of spill to shared RAM (slow) or allocation failure." % (vf, vt or 0))
        if isinstance(g.get("temp_c"), (int, float)) and g["temp_c"] >= 85:
            add("warn", "GPU temperature %.0f C - thermal throttling likely." % g["temp_c"])
        if g.get("error"):
            add("warn", "nvidia-smi did not answer: %s" % g["error"])
        fr = mem.get("free_mb")
        if fr is not None and fr < 1500:
            add("warn", "Windows free RAM %d MB - MoE experts on CPU may page/thrash." % fr)
        for sk, lab in (("model_b_8097_slots", "Model B :8097"), ("model_a_8091_slots", "Model A :8091")):
            slots = hp(sk).get("json")
            if isinstance(slots, list) and any(isinstance(s, dict) and s.get("is_processing") for s in slots):
                add("info", "%s slot is processing a request right now (busy - or a long generation)." % lab)
    elif plat == "neo":
        sw = mem.get("swap_used_mb")
        if isinstance(sw, (int, float)) and sw > 1500:
            add("warn", "macOS swap used %.0f MB - unified memory pressure slows the MLX engine." % sw)
        prs = res.get("pressure") if isinstance(res.get("pressure"), dict) else {}
        pr = prs.get("memory_free_pct")
        if isinstance(pr, int) and pr < 15:
            add("warn", "macOS memory free percentage %d%% - memory pressure." % pr)
        procs = res.get("procs") if isinstance(res.get("procs"), list) else []
        for p in procs:
            if isinstance(p, dict) and p.get("rss_mb", 0) > 1200 and "mlx_lm_fast_server" not in p.get("cmd", ""):
                add("warn", "Another large process uses %d MB RSS on the 8 GB Neo: pid %d %s" % (p["rss_mb"], p["pid"], p["cmd"][:120]))
        th = res.get("thermal") if isinstance(res.get("thermal"), dict) else {}
        for k, v in th.items():
            if "warning" in k.lower() and isinstance(v, str) and not v.lower().startswith("no "):
                add("warn", "macOS thermal: %s = %s" % (k, v))
        la, cc = th.get("loadavg_1m"), th.get("cpu_count")
        if isinstance(la, (int, float)) and cc and la > 2 * cc:
            add("warn", "CPU load average %.2f on %d cores - CPU contention." % (la, cc))

    d = res.get("disk") if isinstance(res.get("disk"), dict) else {}
    if isinstance(d.get("free_gb"), (int, float)) and d["free_gb"] < 3:
        add("warn", "Disk free only %.1f GB." % d["free_gb"])

    for k, v in res.items():
        if isinstance(v, dict) and v.get("state") == "probe_timeout":
            add("info", "Probe %s did not finish inside the deadline." % k)

    # WHY: a failure logged hours ago must not read as a live crash when the brain answers healthy now
    # (red-team pass 1 on S26: serve.log held a 21:36 Termux load failure while the app engine on :8090 was healthy).
    healthy = any(hp(k).get("ok") for k in ("brain_8090_health", "engine_8090_health", "model_b_8097_health", "model_a_8091_health"))
    log_age = {k[4:]: v.get("age_s") for k, v in res.items() if k.startswith("log_") and isinstance(v, dict)}
    for e in (res.get("recent_exceptions") or [])[-6:]:
        ln = e["line"]
        sev = "warn"
        if re.search(r"(?i)out of memory|\boom\b|killed|lowmemorykiller|cuda error|fatal|segfault|failed to load|START failed", ln):
            sev = "critical"
        age = log_age.get(e["log"])
        stale = isinstance(age, (int, float)) and age > 600
        if sev == "warn" and stale and healthy:
            add("info", "Log %s: %s (from a log last written %d min ago; brain is healthy now)" % (e["log"], ln[:220], age // 60))
            continue
        note = ""
        if sev == "critical" and (stale or healthy):
            sev = "warn" if not stale else "info"
            note = " (from a log last written %s ago%s)" % (("%d min" % (age // 60)) if isinstance(age, (int, float)) else "?", "; brain is healthy now" if healthy else "")
        add(sev, "Log %s: %s%s" % (e["log"], ln[:220], note))

    order = {"critical": 0, "warn": 1, "info": 2}
    f.sort(key=lambda x: order.get(x["severity"], 3))
    if not f:
        verdict = "OK - no failure signals found."
    elif f[0]["severity"] == "critical":
        verdict = "PROBLEM - " + f[0]["finding"]
    elif f[0]["severity"] == "warn":
        verdict = "WARNING - " + f[0]["finding"]
    else:
        verdict = "OK (with notes) - " + f[0]["finding"]
    return verdict, f


# ---------------------------------------------------------------- main
def collect(plat=None, deadline=GLOBAL_DEADLINE_S):
    t0 = time.time()
    plat = plat or detect_platform()
    home = os.path.expanduser("~")
    if plat == "s26":
        probes, J = collect_s26(home)
    elif plat == "asus":
        probes, J = collect_asus(home)
    elif plat == "neo":
        probes, J = collect_neo(home)
    else:
        probes, J = {"disk": lambda: disk_free(home), "meminfo": lambda: (read_text("/proc/meminfo", 2048) or "").splitlines()[:5]}, None

    res = {}
    ex = cf.ThreadPoolExecutor(max_workers=max(4, len(probes)))
    futs = {ex.submit(fn): k for k, fn in probes.items()}
    remaining = max(0.05, deadline - (time.time() - t0))
    done, not_done = cf.wait(list(futs), timeout=remaining)
    for fu in done:
        k = futs[fu]
        try:
            res[k] = fu.result(timeout=0)
        except Exception as e:
            res[k] = {"error": "%s: %s" % (type(e).__name__, scrub(str(e))[:120])}
    for fu in not_done:
        res[futs[fu]] = {"state": "probe_timeout", "note": "did not finish inside the %.2fs deadline" % deadline}
        fu.cancel()
    ex.shutdown(wait=False, cancel_futures=True)

    if plat == "s26":
        try:
            finish_s26(res, J)
        except Exception as e:
            res["model_storage"] = {"error": type(e).__name__}

    logs = {k[4:]: v for k, v in res.items() if k.startswith("log_") and isinstance(v, dict)}
    res["recent_exceptions"] = exceptions_from(logs)
    verdict, findings = diagnose(plat, res)
    out = {
        "tool": "diag_trace.py", "version": VERSION, "read_only": True,
        "platform": plat, "host": socket.gethostname(),
        "time_local": _dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "verdict": verdict, "findings": findings,
    }
    out.update(res)
    out["elapsed_ms"] = round((time.time() - t0) * 1000)
    return scrub_obj(out)


def human(rep):
    L = []
    L.append("=== TRACE DIAGNOSTIC  %s  (%s)  %s  [%d ms] ===" % (rep.get("platform"), rep.get("host"), rep.get("time_local"), rep.get("elapsed_ms", 0)))
    L.append("VERDICT: " + str(rep.get("verdict")))
    for x in rep.get("findings") or []:
        L.append("  [%-8s] %s" % (x["severity"].upper(), x["finding"]))
    L.append("-- endpoints --")
    for k, v in rep.items():
        if isinstance(v, dict) and ("state" in v) and not k.startswith("log_"):
            j = v.get("json")
            extra = ""
            if isinstance(j, dict):
                extra = " " + json.dumps({kk: j[kk] for kk in list(j)[:8]}, ensure_ascii=False)[:300]
            elif isinstance(j, list):
                extra = " list[%d]" % len(j)
            L.append("  %-20s %s http=%s %sms%s" % (k, v.get("state"), v.get("http", "-"), v.get("ms", "-"), extra))
    for k in ("gpu", "memory", "pressure", "thermal", "disk"):
        if k in rep:
            L.append("-- %s -- %s" % (k, json.dumps(rep[k], ensure_ascii=False)[:500]))
    if isinstance(rep.get("model_storage"), list):
        for m in rep["model_storage"]:
            L.append("  model_storage: %s -> %s (%s) visible=%s %s" % (m.get("path"), m.get("realpath"), m.get("fstype"), m.get("exists_or_visible"), ",".join(m.get("gguf_files") or [])))
    pr = rep.get("procs")
    if pr:
        L.append("-- processes --")
        if isinstance(pr, dict):
            if pr.get("error"):
                L.append("  " + str(pr["error"]))
            rows = pr.get("model_servers", []) + [r for r in pr.get("all", []) if r not in pr.get("model_servers", [])]
        else:
            rows = pr
        for r in rows[:10]:
            L.append("  pid %-6s rss %-5s MB  %s" % (r.get("pid"), r.get("rss_mb"), r.get("cmd", "")[:230]))
    L.append("-- log tails (last lines) --")
    for k, v in rep.items():
        if k.startswith("log_") and isinstance(v, dict):
            L.append("  [%s] %s state=%s size=%s mtime=%s" % (k[4:], v.get("path"), v.get("state"), v.get("size"), v.get("mtime")))
            for l in (v.get("lines") or [])[-5:]:
                L.append("      " + l[:220])
    if rep.get("crash_reports"):
        L.append("-- crash reports -- " + ", ".join(rep["crash_reports"]))
    return "\n".join(L)


def main(argv=None):
    ap = argparse.ArgumentParser(description="Read-only multi-device trace diagnostic (S26 / ASUS / Neo)")
    ap.add_argument("--json", action="store_true", help="print JSON only")
    ap.add_argument("--full", action="store_true", help="human summary plus full JSON")
    ap.add_argument("--platform", choices=["s26", "asus", "neo"], default=None)
    ap.add_argument("--deadline", type=float, default=GLOBAL_DEADLINE_S)
    a = ap.parse_args(argv)
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    rep = collect(a.platform, max(0.3, min(a.deadline, 10)))
    if a.json:
        print(json.dumps(rep, ensure_ascii=False, indent=1))
    else:
        print(human(rep))
        if a.full:
            print(json.dumps(rep, ensure_ascii=False, indent=1))
    # WHY os._exit: a probe thread stuck in a syscall must never keep the process alive past the deadline.
    sys.stdout.flush()
    os._exit(0)


if __name__ == "__main__":
    main()
