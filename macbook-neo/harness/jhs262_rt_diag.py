#!/usr/bin/env python3
"""JHS-262 red-team pass 2 for diag_trace.py (read-only; uses only temp files and local dummy sockets).
Usage: python rt_diag.py <path-to-diag_trace.py> [api_diag_url]"""
import importlib.util, json, os, socket, subprocess, sys, tempfile, threading, time, urllib.request
from concurrent.futures import ThreadPoolExecutor

dp = sys.argv[1]
api = sys.argv[2] if len(sys.argv) > 2 else None
spec = importlib.util.spec_from_file_location("dt", dp)
dt = importlib.util.module_from_spec(spec); spec.loader.exec_module(dt)
plat = dt.detect_platform()
res = []
def check(name, ok, detail=""):
    res.append((name, bool(ok), detail))
    print(("PASS " if ok else "FAIL ") + name + (" :: " + str(detail) if detail else ""), flush=True)

T = tempfile.mkdtemp(prefix="jhs262_rt_")
# 1 missing / empty / directory / huge logs
m = dt.tail_lines(os.path.join(T, "nope.log")); check("missing log -> state missing", m.get("state") == "missing", m)
e = os.path.join(T, "empty.log"); open(e, "wb").close()
m = dt.tail_lines(e); check("empty log -> state empty", m.get("state") == "empty", m.get("state"))
m = dt.tail_lines(T); check("directory as log -> no crash", m.get("state") in ("is_directory", "unreadable"), m.get("state"))
huge = os.path.join(T, "huge.log")
with open(huge, "wb") as f:
    line = ("x" * 200 + " token=SUPERSECRETVALUE123 password: hunter2\n").encode()
    chunk = line * 5000
    for _ in range(10):
        f.write(chunk)   # ~1.1 GB
    f.write(b"LASTLINE_MARKER Authorization: Bearer abcdefghijklmnop\n")
size = os.path.getsize(huge)
t = time.time(); m = dt.tail_lines(huge); el = time.time() - t
check("huge log (%.1f GB) tail fast" % (size / 2**30), m.get("state") == "ok" and el < 0.5 and m["lines"][-1].startswith("LASTLINE_MARKER"), "%.3fs lines=%d" % (el, len(m.get("lines") or [])))
joined = "\n".join(m.get("lines") or [])
check("huge log secrets scrubbed", "SUPERSECRETVALUE123" not in joined and "hunter2" not in joined and "abcdefghijklmnop" not in joined, joined[-160:])
# utf-16 log
# (covered live on ASUS)

# 2 dead / hung ports
t = time.time(); r = dt.http_get("http://127.0.0.1:9/"); el = time.time() - t
check("closed port returns quickly (<1 s)", r.get("state") in ("down", "timeout") and el < 1.0, "%s %.3fs" % (r.get("state"), el))
# hung server: accepts TCP but never replies
srv = socket.socket(); srv.bind(("127.0.0.1", 0)); srv.listen(16); hp = srv.getsockname()[1]
held = []
def acceptor():
    while True:
        try:
            c, _ = srv.accept(); held.append(c)
        except OSError:
            return
th = threading.Thread(target=acceptor, daemon=True); th.start()
t = time.time(); r = dt.http_get("http://127.0.0.1:%d/health" % hp); el = time.time() - t
check("hung port (accepts, never replies) bounded <1.5 s", r.get("state") in ("timeout", "down", "error") and el < 1.5, "%s %.3fs" % (r.get("state"), el))
# blackhole address (non-routable) 
t = time.time(); r = dt.http_get("http://10.255.255.1:8090/health"); el = time.time() - t
check("blackhole IP bounded <1 s", el < 1.0, "%s %.3fs" % (r.get("state"), el))
srv.close()

# 3 CLI wall time incl. interpreter startup, 3 runs
walls = []
for _ in range(3):
    t = time.time(); p = subprocess.run([sys.executable, dp, "--json"], capture_output=True, timeout=20); walls.append(time.time() - t)
try:
    j = json.loads(p.stdout.decode("utf-8", "replace")); jok = True
except Exception as ex:
    j = {}; jok = False
check("CLI JSON valid", jok, "")
check("CLI wall time < 2 s (3 runs)", max(walls) < 2.0, " ".join("%.2fs" % w for w in walls))

# 4 concurrent CLI runs
def one(_):
    t = time.time(); p = subprocess.run([sys.executable, dp, "--json"], capture_output=True, timeout=20)
    try: json.loads(p.stdout.decode("utf-8", "replace")); ok = p.returncode == 0
    except Exception: ok = False
    return ok, time.time() - t
with ThreadPoolExecutor(6) as ex:
    outs = list(ex.map(one, range(6)))
check("6 concurrent CLI runs all valid JSON", all(o[0] for o in outs), "max %.2fs" % max(o[1] for o in outs))

# 5 concurrent /api/diag
if api:
    def hit(_):
        t = time.time()
        try:
            with urllib.request.urlopen(api, timeout=5) as rr:
                json.loads(rr.read().decode("utf-8")); return rr.status == 200, time.time() - t
        except Exception as ex:
            return False, time.time() - t
    with ThreadPoolExecutor(10) as ex:
        outs = list(ex.map(hit, range(10)))
    check("10 concurrent GET /api/diag all 200 + valid JSON", all(o[0] for o in outs), "max %.2fs" % max(o[1] for o in outs))
    # malformed query strings
    for q in ("?format=", "?format=%00%ff", "?" + "a=" * 2000, "?format=text&x=../../etc/passwd"):
        try:
            with urllib.request.urlopen(api + q, timeout=5) as rr:
                code = rr.status
        except urllib.error.HTTPError as ex:
            code = ex.code
        except Exception as ex:
            code = type(ex).__name__
        check("odd query %s handled" % q[:30], code == 200, code)

# 6 secret scrub unit checks
samples = ["api_key=abcd1234efgh", '"password": "s3cr3t!"', "Authorization: Bearer zzzzxxxxccccvvvv", "https://user:pw123@example.com/x",
           "sk-abcdefghijklmnop1234", "ghp_abcdefghijklmnopqrstuvwxyz1234", "AIzaSyA-1234567890abcdefghijklmnopqrs", "?token=abc123xyz",
           "hf_abcdefghijklmnopqrstuvwxyz", 'refresh_token=rrr333']
leaks = [s for s in samples if any(v in dt.scrub(s) for v in ("abcd1234efgh", "s3cr3t!", "zzzzxxxxccccvvvv", "pw123", "abcdefghijklmnop1234", "abcdefghijklmnopqrstuvwxyz1234", "1234567890abcdefghijklmnopqrs", "abc123xyz", "abcdefghijklmnopqrstuvwxyz", "rrr333"))]
check("secret patterns scrubbed (%d samples)" % len(samples), not leaks, leaks)
blob = json.dumps(j)
import re
susp = re.findall(r"(?i)(?:api[_-]?key|password|secret|bearer)\W{1,4}(?!\[REDACTED\])[A-Za-z0-9_\-]{8,}", blob)
check("live output has no secret-looking values", not susp, susp[:5])
check("live output has no home-dir credential files referenced", ".ssh" not in blob and "id_ed25519" not in blob, "")

# 7 read-only: diag must not change any log mtime/size
import glob
cands = []
home = os.path.expanduser("~")
for pat in ("agent_mobiinfer_20261212/logs/*.log", "neo_obsidian_ui/logs/*.log", "qwen4_abliterated_home/logs/*.log", "AGENT_WRAPPER_30B_2026-10-18/logs/*.log"):
    cands += glob.glob(os.path.join(home, pat))
before = {c: (os.path.getsize(c), os.path.getmtime(c)) for c in cands}
dt.collect(plat)
after = {c: (os.path.getsize(c), os.path.getmtime(c)) for c in cands}
changed = [c for c in cands if before[c] != after[c]]
check("read-only: no log file modified by collect() (%d checked)" % len(cands), not changed, [os.path.basename(c) for c in changed])

import shutil; shutil.rmtree(T, ignore_errors=True)
n_ok = sum(1 for r in res if r[1])
print("RESULT %s: %d/%d passed" % (plat, n_ok, len(res)))
