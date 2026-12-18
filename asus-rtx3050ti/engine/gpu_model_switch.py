"""gpu_model_switch.py - safe one-at-a-time GPU handoff between Model A (8091) and Uncle Model B (8097). Maintainer 2026-12-11.

Shared by the Web UI (model_a_web_ui.py) and the CLI fallback (switch_cli.py), so both use the SAME guards.
WHY one at a time: the ASUS RTX 3050 Ti has 4 GB and the box has ~16 GB RAM. Two 35B-A3B brains at once = swapping
and 3-5 tok/s (seen 2026-12-11); one alone on the GPU = ~19-21 tok/s.
Guards (each with its WHY):
  - a process-wide lock + a lock FILE: a double-click, a second phone, or the CLI can never start two switches
    (two llama-servers loading together can crash the box).
  - only llama-server processes whose command line has --port 8091 / --port 8097 are ever stopped: nothing else
    (ClearSpace 8095, the shim, Ollama, the Web UI itself) is touched.
  - never switch away from Uncle Model B while one of his mission drivers (asset_driver.py / model_b_driver.py) is
    running: that would kill a mission another worker is running.
  - Model A starts through HER OWN start_model_a_qwen4.ps1 (-NoAutoRevert) so her exact tested command line + shim are used.
  - Uncle Model B starts through his verified GPU wrapper (launch_llama_server.ps1 -Ngl 99 -cmoe -fa on -t 6 -c 32768).
"""
from __future__ import annotations
import http.client, json, os, subprocess, threading, time
from pathlib import Path

HERE = Path(__file__).resolve().parent
LOCK_FILE = HERE / "gpu_switch.lock"
STATE_FILE = HERE / "gpu_state.json"
NO_WINDOW = 0x08000000 if os.name == "nt" else 0
PORTS = {"model_a": 8091, "model_b": 8097}
NAMES = {"model_a": "Model A", "model_b": "Uncle Model B"}
MODEL_A_START = Path(r"C:\Users\<ASUS_USER>\model_a-experts-2026-12-04\wirein\start_model_a_qwen4.ps1")
MODEL_B_HOME = Path(os.environ.get("MODEL_B_HOME") or r"C:\Users\<ASUS_USER>\qwen4_abliterated_home")
MODEL_B_LAUNCH = MODEL_B_HOME / "launch_llama_server.ps1"
# LLAMA_EXE = r"C:\Users\<ASUS_USER>\model_a-experts-2026-12-04\bin-b12995\llama-server.exe"
# Developer 2026-12-14 (Kenneth, gated): Model B on Stage 5.5 exe (KV continuity/slot save-restore parity with Model A).
# Rollback: stage3 line below.
# LLAMA_EXE = r"C:\Users\<ASUS_USER>\asus_qwen4_engine\bin-asus-stage3\llama-server.exe"
# Round 9 sprint (Maintainer 2026-12-18): Model B on official b13435 (PR #33963 in-graph MoE cache). WHY: warm mean 21.96 -> ~27-28 tok/s, VRAM free 436-444 MiB. Rollback: restore the stage55 line below.
# LLAMA_EXE = r"C:\Users\<ASUS_USER>\asus_qwen4_engine\bin-asus-stage55\llama-server.exe"
LLAMA_EXE = r"C:\Users\<ASUS_USER>\asus_qwen4_engine\bin-asus-b13435\llama-server.exe"
# Model B speed tune (Maintainer 2026-12-11, A/B in C:\Users\<ASUS_USER>\agent_speed_tune_20261211\sweep_results.jsonl): his GGUF has MTP (nextn) heads
# that were unused; Model A-style flags + MTP draft 2 + q8_0 KV = ~+5-15% tok/s in paired runs, VRAM ~3.25 GB (was 3.08), same answers.
# Draft 3 was slower; -t 5 was slower. Previous line kept below for instant rollback.
# MODEL_B_ARGS = ["--mmproj", r"C:\Users\<ASUS_USER>\qwen4_test_2026-12-10\models\mmproj-Qwen4-35B-A3B-MXFP4_MOE_developer.gguf", "--no-mmproj-offload", "--image-max-tokens", "512", "-cmoe", "-ot", "per_layer_token_embd=CPU,token_embd.weight=CPU", "--load-mode", "mmap", "-fa", "on", "-np", "1", "-c", "16384"]
# Maintainer 2026-12-11 (the owner <msg-id>): 16384 -> 32768 so a 10-tool run (20,161 tokens) fits. WHY: it crashed with HTTP 400 at 16,384. Model A got the same
# window the same day for ~150 MiB extra VRAM and no speed loss. launch_llama_server.ps1 puts its own "-c 8192" BEFORE these ExtraArgs, so the
# LAST -c (this one) wins - keep exactly one "-c" in this list. Previous 16k line:
# MODEL_B_ARGS = ["-cmoe", "-ot", "per_layer_token_embd=CPU,token_embd.weight=CPU", "--load-mode", "mmap", "--lazy-mode", "on", "--moe-cache-mib", "0", "-fa", "on", "-np", "1", "-c", "16384", "-ctk", "q8_0", "-ctv", "q4_0", "-b", "2048", "-ub", "768", "--spec-type", "draft-mtp", "--spec-draft-n-max", "2", "--spec-draft-n-ubatch", "64"]
MODEL_B_CTX = 16384
# Previous safe MODEL_B_ARGS kept above/here for instant 1-line rollback:
# MODEL_B_ARGS = ["-cmoe", "-ot", "per_layer_token_embd=CPU,token_embd.weight=CPU", "--load-mode", "mmap", "--lazy-mode", "on", "--moe-cache-mib", "0", "-fa", "on", "-np", "1", "-c", str(MODEL_B_CTX), "-ctk", "q8_0", "-ctv", "q4_0", "-b", "2048", "-ub", "768", "--spec-type", "draft-mtp", "--spec-draft-n-max", "2", "--spec-draft-n-ubatch", "64"]
# Maintainer 2026-12-17: Promoted Model A C12 VRAM/MTP config + Stage 5.5 + full lossless k=8 (removed expert_used_count=int:6).
MODEL_B_ARGS = ["--mmproj", r"C:\Users\<ASUS_USER>\qwen4_test_2026-12-10\models\mmproj-Qwen4-35B-A3B-MXFP4_MOE_developer.gguf", "--no-mmproj-offload", "--image-max-tokens", "512", "-cmoe", "-ot", "per_layer_token_embd=CPU,token_embd.weight=CPU", "--load-mode", "dio", "--lazy-mode", "on",
                # Round 4 sprint (Maintainer 2026-12-18): Model B --moe-cache-mib 512 -> 768. WHY: steady warm mean decode 19.94 -> 22.09 tok/s (+10.8%),
                # 437 MiB free VRAM under 5,279-tok stress (>=350 floor). 832 gave no extra speed (21.75) with only 380 MiB free; --spec-draft-n-ubatch 96 regressed (18.98), so ubatch stays 64.
                # Rollback: restore "--moe-cache-mib", "512" or copy back gpu_model_switch.py.bak_20261218_003601.
"--moe-cache-mib", "768", "--moe-cache-cpu-share", "0.40", "--poll", "100", "--poll-batch", "1",
                "--prio", "2", "--prio-batch", "2", "-t", "6", "-tb", "12", "-fa", "on", "-np", "1", "-c", str(MODEL_B_CTX),
                "-ctk", "q8_0", "-ctv", "q4_0", "-b", "2048", "-ub", "512", "--cache-ram", "0", "--no-context-shift", "-ctxcp", "2", "-cms", "1024", "--repeat-penalty", "1.08", "--repeat-last-n", "256", "--presence-penalty", "0.2", "--min-p", "0.01", "--no-webui", "--metrics", "--slot-save-path", r"C:\Users\<ASUS_USER>\asus_qwen4_engine\slot_cache_model_b",
                "--spec-type", "draft-mtp", "--spec-draft-n-max", "3", "--spec-draft-n-ubatch", "64",
                "--spec-draft-prio", "2", "--spec-draft-poll", "1"]
LOAD_TIMEOUT = {"model_a": 480, "model_b": 360}
STALE_LOCK_S = 20 * 60


def _listening(port: int) -> bool:
    """WHY: on Windows a connect to a CLOSED localhost port is retried for ~2 s before 'refused', so every status poll
    paid ~2 s per resting brain. Something listening on 127.0.0.1 answers the TCP handshake in well under 300 ms."""
    import socket
    try:
        with socket.create_connection(("127.0.0.1", port), timeout=0.3):
            return True
    except OSError:
        return False


def health(port: int, timeout=3) -> str:
    if not _listening(port):
        return "down (not listening)"
    try:
        c = http.client.HTTPConnection("127.0.0.1", port, timeout=timeout)
        c.request("GET", "/health"); r = c.getresponse(); b = r.read(300).decode("utf-8", "ignore"); c.close()
        if r.status == 200:
            try:
                return json.loads(b).get("status", "ok")
            except ValueError:
                return "ok"
        return "loading" if r.status == 503 else f"http {r.status}"
    except Exception as e:
        return f"down ({type(e).__name__})"


def _ps(cmd: str, timeout=60) -> str:
    r = subprocess.run(["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-Command", cmd], capture_output=True,
                       timeout=timeout, creationflags=NO_WINDOW)
    return r.stdout.decode("utf-8", "ignore").strip()


def _ps_launch(cmd: str, timeout=60) -> int:
    """Run a PowerShell Start-Process line WITHOUT pipes.
    WHY: with capture_output the started brain (a grandchild) inherits the pipe handles, so subprocess.run never sees EOF
    and the switch hung forever on 2026-12-11 (Model A was up, the banner still said 'Loading'). No pipes = nothing to inherit."""
    p = subprocess.Popen(["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-Command", cmd],
                         stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                         creationflags=NO_WINDOW, close_fds=True)
    try:
        return p.wait(timeout)
    except subprocess.TimeoutExpired:
        return -1          # Start-Process itself is quick; if it is slow we still go on and watch /health


def _pid_alive(pid) -> bool:
    try:
        pid = int(pid)
    except (TypeError, ValueError):
        return False
    if os.name != "nt":
        try:
            os.kill(pid, 0); return True
        except OSError:
            return False
    try:     # WHY not os.kill(pid, 0) on Windows: signal 0 there is CTRL_C_EVENT
        return bool(_ps(f"if (Get-Process -Id {pid} -ErrorAction SilentlyContinue) {{ 'yes' }}", 15))
    except Exception:
        return True


_DRV = {"t": 0.0, "v": [], "busy": False}
_DRV_LOCK = threading.Lock()


def _scan_drivers() -> list:
    try:
        o = _ps("Get-CimInstance Win32_Process -Filter \"Name like 'python%'\" | ? { $_.CommandLine -match '(asset_driver|model_b_driver)\\.py' } | % { $_.ProcessId.ToString() + ' ' + ($_.CommandLine -replace '.*?((asset|model_b)_driver\\.py).*','$1') }", 30)
        v = [l.strip() for l in o.splitlines() if l.strip()]
    except Exception:
        v = []
    _DRV.update(t=time.time(), v=v)
    return v


def mission_drivers(mock=False, max_age=None) -> list:
    """Names of Uncle Model B mission drivers running right now (Windows only; mock/staging reads MOCK_DRIVERS).
    max_age=None -> fresh scan (use before any switch). max_age=N -> for status display: return the last scan if it is
    younger than N s, else refresh in the background and return the last value.
    WHY: one PowerShell process scan costs ~3-5 s on the ASUS; doing it on every 1.5 s status poll made /api/health take 5 s."""
    if mock or os.name != "nt":
        return [x for x in os.environ.get("MOCK_DRIVERS", "").split(",") if x]
    if max_age is None or not _DRV["t"]:
        return _scan_drivers()
    if time.time() - _DRV["t"] > max_age and not _DRV["busy"]:
        def bg():
            try: _scan_drivers()
            finally: _DRV["busy"] = False
        _DRV["busy"] = True
        threading.Thread(target=bg, daemon=True).start()
    return list(_DRV["v"])


class GpuSwitch:
    def __init__(self, mock=False, log=print):
        self.mock = mock
        self.log = log
        self.lock = threading.Lock()
        self.st = {"phase": "idle", "target": None, "step": "", "error": None, "started": None, "finished": None, "history": []}
        self._mock_active = os.environ.get("MOCK_GPU_ACTIVE", "model_a")
        self.busy_check = lambda: None       # the Web UI plugs in "is anyone mid-turn?"
        # WHY a separate lock file in mock: a staging copy must never block (or be blocked by) the live switcher
        self.lock_file = Path(os.environ.get("TMP", "/tmp")) / f"gpu_switch_mock_{os.getpid()}.lock" if mock else LOCK_FILE

    # -------------------------------------------------------------- read
    def port_health(self, member):
        if self.mock:
            return "ok" if self._mock_active == member else "down (mock)"
        return health(PORTS[member])

    def active(self):
        k, s = self.port_health("model_a"), self.port_health("model_b")
        if k == "ok" and s == "ok":
            return "both", k, s
        if k == "ok":
            return "model_a", k, s
        if s == "ok":
            return "model_b", k, s
        if "loading" in (k, s):
            return "loading", k, s
        return None, k, s

    def status(self):
        a, k, s = self.active()
        return {"active": a, "model_a_8091": k, "model_b_8097": s, "mock": self.mock, **{x: self.st[x] for x in ("phase", "target", "step", "error", "started", "finished")},
                "drivers": mission_drivers(self.mock, max_age=20), "lock_file": self.lock_file.exists()}

    # -------------------------------------------------------------- write
    def _take_file_lock(self):
        try:
            fd = os.open(str(self.lock_file), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            os.write(fd, json.dumps({"pid": os.getpid(), "t": time.time()}).encode()); os.close(fd); return True
        except FileExistsError:
            try:
                info = json.loads(self.lock_file.read_text() or "{}")
                # WHY pid check: a Web UI restart mid-switch left a lock file that blocked every switch after it
                if time.time() - float(info.get("t", 0)) > STALE_LOCK_S or (info.get("pid") != os.getpid() and not _pid_alive(info.get("pid"))):
                    self.lock_file.unlink(); return self._take_file_lock()
            except (ValueError, OSError):
                pass
            return False

    def _drop_file_lock(self):
        try:
            self.lock_file.unlink()
        except OSError:
            pass

    def request(self, target, wait=False):
        """Start a switch. Returns (ok, message). Never blocks unless wait=True (CLI)."""
        if target not in PORTS:
            return False, "unknown agent"
        if not self.lock.acquire(blocking=False):
            return False, f"Already switching the GPU to {NAMES.get(self.st['target'], '?')} - one moment."
        started = False
        try:
            busy = self.busy_check()
            if busy:
                return False, busy
            a, k, s = self.active()
            if a == target:
                return True, f"{NAMES[target]} is already ready on the GPU."
            other = "model_a" if target == "model_b" else "model_b"
            if other == "model_b" and (a in ("model_b", "both")):
                drv = mission_drivers(self.mock)
                if drv:
                    return False, f"Uncle Model B is in the middle of a mission ({', '.join(drv)[:120]}). Let it finish first."
            if not self._take_file_lock():
                return False, "Another switch (the CLI or another screen) is already running."
            self.st.update(phase="switching", target=target, step=f"Switching GPU to {NAMES[target]}â€¦", error=None,
                           started=time.time(), finished=None)
            started = True
            th = threading.Thread(target=self._run, args=(target,), daemon=True, name="gpu-switch")
            th.start()
            if wait:
                th.join()
                return self.st["error"] is None, self.st["error"] or f"{NAMES[target]} is ready on the GPU."
            return True, f"Switching GPU to {NAMES[target]}â€¦"
        finally:
            if not started:
                self.lock.release()

    def _run(self, target):
        other = "model_a" if target == "model_b" else "model_b"
        try:
            if self.mock:
                self._mock_run(target, other)
            else:
                self._real_run(target, other)
            self.st.update(phase="ready", step=f"{NAMES[target]} is ready on the GPU")
        except Exception as e:
            self.st.update(phase="error", error=f"{type(e).__name__}: {str(e)[:300]}", step="Switch failed")
            self.log(f"[gpu] switch to {target} failed: {e}")
        finally:
            self.st["finished"] = time.time()
            self.st["history"] = (self.st["history"] + [{"target": target, "ok": self.st["error"] is None, "error": self.st["error"],
                                                         "at": time.strftime("%Y-%m-%d %H:%M:%S"), "secs": round(self.st["finished"] - self.st["started"], 1)}])[-20:]
            try:
                (self.lock_file.with_suffix(".state.json") if self.mock else STATE_FILE).write_text(json.dumps(self.st, indent=1, default=str), encoding="utf-8")
            except OSError:
                pass
            self._drop_file_lock()
            self.lock.release()

    def _mock_run(self, target, other):
        dur = float(os.environ.get("MOCK_SWITCH_S", "2"))
        self.st["step"] = f"Resting {NAMES[other]} (saving her place)â€¦" if other == "model_a" else f"Resting {NAMES[other]}â€¦"
        time.sleep(dur / 2); self._mock_active = None
        self.st["step"] = f"Loading {NAMES[target]} onto the RTX 3050 Tiâ€¦"
        time.sleep(dur / 2)
        if os.environ.get("MOCK_SWITCH_FAIL") == "1":
            raise RuntimeError(f"mock: {NAMES[target]} did not become healthy")
        self._mock_active = target
        try:
            import ai_focus as _af
            _af.on_server_hot(target, mock=True)
        except Exception:
            pass

    def _save_model_a_slot_before_stop(self):
        if health(8091, 2) != 'ok':
            return
        import pathlib as _pl
        self.st['step'] = "Saving Model A's working neural KV memory before switch..."
        slot_dir = _pl.Path(r'C:\Users\<ASUS_USER>\asus_qwen4_engine\slot_cache')
        slot_dir.mkdir(parents=True, exist_ok=True)
        tmp_f = slot_dir / 'model_a_live.slot.tmp'
        fin_f = slot_dir / 'model_a_live.slot'
        meta_f = slot_dir / 'model_a_live.meta.json'
        try:
            tmp_f.unlink(missing_ok=True)
            c = http.client.HTTPConnection('127.0.0.1', 8091, timeout=45)
            c.request('POST', '/slots/0?action=save', body=json.dumps({'filename': 'model_a_live.slot.tmp'}).encode('utf-8'), headers={'Content-Type': 'application/json'})
            r = c.getresponse()
            raw = r.read()
            c.close()
            if r.status == 200 and tmp_f.exists() and 0 < tmp_f.stat().st_size <= 2 * 1024 * 1024 * 1024:
                sr = json.loads(raw.decode('utf-8'))
                tmp_f.replace(fin_f)
                cur_ctx = 36000
                try:
                    out = _ps("Get-CimInstance Win32_Process -Filter \"Name='llama-server.exe'\" | ? { $_.CommandLine -match '--port 8091\\b' } | % { $_.CommandLine }", 15)
                    import re as _re
                    m = _re.search(r'-c\s+(\d+)', out or '')
                    if m: cur_ctx = int(m.group(1))
                except Exception:
                    pass
                meta_f.write_text(json.dumps({'ctx': cur_ctx, 'n_tokens': sr.get('n_saved', 0), 'n_bytes': sr.get('n_written', 0), 'saved_at': time.strftime('%Y-%m-%dT%H:%M:%S')}), encoding='utf-8')
        except Exception:
            try: tmp_f.unlink(missing_ok=True)
            except Exception: pass

    def _save_model_b_slot_before_stop(self):
        """Stage 5.5 slot save for Model B (Developer 2026-12-14), mirroring Model A. Best-effort: never blocks a switch."""
        try:
            import http.client as _hc, json as _json, pathlib as _pl
            slot_dir = _pl.Path(r'C:\Users\<ASUS_USER>\asus_qwen4_engine\slot_cache_model_b')
            slot_dir.mkdir(parents=True, exist_ok=True)
            c = _hc.HTTPConnection('127.0.0.1', 8097, timeout=30)
            c.request('POST', '/slots/0?action=save', body=_json.dumps({'filename': 'model_b_live.slot'}).encode('utf-8'), headers={'Content-Type': 'application/json'})
            r = c.getresponse(); body = r.read().decode('utf-8', 'replace'); c.close()
            (slot_dir / 'model_b_live.meta.json').write_text(body[:2000], encoding='utf-8')
        except Exception:
            pass

    def _restore_model_b_slot(self):
        try:
            import http.client as _hc, json as _json, pathlib as _pl
            if not _pl.Path(r'C:\Users\<ASUS_USER>\asus_qwen4_engine\slot_cache_model_b\model_b_live.slot').exists():
                return
            c = _hc.HTTPConnection('127.0.0.1', 8097, timeout=60)
            c.request('POST', '/slots/0?action=restore', body=_json.dumps({'filename': 'model_b_live.slot'}).encode('utf-8'), headers={'Content-Type': 'application/json'})
            r = c.getresponse(); r.read(); c.close()
        except Exception:
            pass

    def _stop(self, member):
        port = PORTS[member]
        assert port in (8091, 8097)
        if member == 'model_a':
            self._save_model_a_slot_before_stop()
        if member == 'model_b':
            self._save_model_b_slot_before_stop()
        _ps(f"Get-CimInstance Win32_Process -Filter \"Name='llama-server.exe'\" | ? {{ $_.CommandLine -match '--port {port}\\b' }} | % {{ Stop-Process -Id $_.ProcessId -Force }}", 60)
        for _ in range(40):
            if health(port, 1).startswith("down"):
                return
            time.sleep(1)
        raise RuntimeError(f"port {port} still answering after stop")

    def _real_run(self, target, other):
        a, k, s = self.active()
        if a in (other, "both") or not self.port_health(other).startswith("down"):
            self.st["step"] = f"Resting {NAMES[other]} cleanly (her memory and files are untouched)â€¦" if other == "model_a" else f"Resting {NAMES[other]} cleanlyâ€¦"
            self._stop(other)
        time.sleep(2)   # WHY: give Windows a moment to hand the 4 GB of VRAM back before the next load
        self.st["step"] = f"Loading {NAMES[target]} onto the RTX 3050 Tiâ€¦ (about 1-3 minutes)"
        logs = HERE / "logs"; logs.mkdir(exist_ok=True)
        stamp = time.strftime("%Y%m%d_%H%M%S")
        if target == "model_a":
            if not MODEL_A_START.exists():
                raise RuntimeError(f"missing {MODEL_A_START}")
            # Maintainer 2026-12-17: start promoted Model A C12 (hybrid-A, moe-cache 512, -c 16384, -ub 512, MTP-3, -t 6).
            # WHY: start_model_a_qwen4.ps1 default profile model_a40b is NOT C12, and it exits "port 11435 still busy" when the shim is already listening,
            # which left BOTH brains down on the Model B -> Model A switch (measured 2026-12-17 19:18). The C12 cmd does not stop the shim.
            model_a_c12 = Path(r"C:\Users\<ASUS_USER>\agent_scratch_20261217\run_hybridA_8091.cmd")
            if not model_a_c12.exists():
                raise RuntimeError(f"missing {model_a_c12}")
            cmd = (f"Start-Process cmd.exe -WindowStyle Hidden -ArgumentList '/c','\"{model_a_c12}\"' "
                   f"-RedirectStandardOutput '{logs / ('switch_model_a_' + stamp + '.log')}' -RedirectStandardError '{logs / ('switch_model_a_' + stamp + '.err.log')}'")
        else:
            if not MODEL_B_LAUNCH.exists():
                raise RuntimeError(f"missing {MODEL_B_LAUNCH}")
            Path(r"C:\Users\<ASUS_USER>\asus_qwen4_engine\slot_cache_model_b").mkdir(parents=True, exist_ok=True)  # Developer 2026-12-14: --slot-save-path refuses a missing dir (server exits instantly; measured)
            extra = ",".join("'" + x + "'" for x in MODEL_B_ARGS)
            slog = MODEL_B_HOME / "logs" / f"llama_8097_localui_{stamp}.log"
            inner = (f"$env:LLAMA_MOE_CACHE_DIRECT_IO='1'; & '{MODEL_B_LAUNCH}' -Port 8097 -Ngl 99 -Threads 0 -LlamaServer '{LLAMA_EXE}' -ExtraArgs @({extra}) *> '{slog}'")
            script = logs / f"run_8097_from_ui_{stamp}.ps1"
            script.write_text("# written by the local web UI GPU switcher (Maintainer 2026-12-11); same args as run_8097_gpu_mission1_16k.ps1\n" + inner + "\n", encoding="utf-8")
            cmd = f"Start-Process powershell -WindowStyle Hidden -WorkingDirectory '{MODEL_B_HOME}' -ArgumentList '-NoProfile','-ExecutionPolicy','Bypass','-File','\"{script}\"'"
        _ps_launch(cmd, 60)
        port = PORTS[target]
        end = time.time() + LOAD_TIMEOUT[target]
        while time.time() < end:
            h = health(port, 3)
            if h == "ok":
                if target == "model_a":
                    self.st["step"] = "Model A's brain is up; waiting for her shimâ€¦"
                    for _ in range(40):
                        try:
                            c = http.client.HTTPConnection("127.0.0.1", 11435, timeout=2); c.request("GET", "/api/version"); c.getresponse().read(); c.close(); break
                        except Exception:
                            time.sleep(1)
                if target == "model_b":
                    self._restore_model_b_slot()
                try:
                    import ai_focus as _af
                    _af.on_server_hot(target, mock=False)
                except Exception:
                    pass
                return
            secs = int(LOAD_TIMEOUT[target] - (end - time.time()))
            self.st["step"] = f"Loading {NAMES[target]} onto the RTX 3050 Tiâ€¦ {secs}s ({h})"
            time.sleep(2)
        raise RuntimeError(f"{NAMES[target]} did not answer /health on {port} within {LOAD_TIMEOUT[target]}s - check logs")

