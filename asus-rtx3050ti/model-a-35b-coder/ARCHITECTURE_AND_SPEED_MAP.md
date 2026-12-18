# Model A (ASUS, :8091) - Architecture & Speed Map

Author: Kenneth Lanham III, 2026-12-17 ~9:25 PM ET. Read-only documentation: no server or GPU process was touched.
Every decision carries its WHY so Model A, the owner, or any AI picking up later can resume without hunting.

## 0. If you are stuck, re-read the prior work in this project FIRST (Kenneth Lanham III, 2026-12-17)
- This home: `C:\Users\<ASUS_USER>\AGENT_WRAPPER_30B_2026-10-18\` - `ARCHITECTURE_MAP.md` (Dec 10, older brain), `MODEL_A_FULL_SYSTEM_BREAKDOWN_2026-12-17.md`, `SYSTEM_AND_UI_REPAIR_MAP.md`, `memory\notes.md`, `memory\pinned_pointers.md`, `gpu_model_switch.py`.
- C12 launcher: `C:\Users\<ASUS_USER>\agent_scratch_20261217\run_hybridA_8091.cmd` (logs `hybridA_8091.err.log`).
- Engine notes: `C:\Users\<ASUS_USER>\asus_qwen4_engine\ASUS_ENGINE_MASTER_NOTES_2026-12-13.md` and `results\`.
- Dec 16 speed tune: `speed_20261216\bench_speed.py` and the "Speed tune to push toward 40 tok/s" section in `memory\notes.md`.
- Offline corpus: `C:\Users\<ASUS_USER>\local_master_corpus\` (`local_corpus.db`, 11,111 docs / 142,281 chunks): `python corpus_search.py "<query>" --limit 5`.
- `C:\Users\<ASUS_USER>\agent_playbooks\`, `C:\Users\<ASUS_USER>\agent_toolbox\`.
- WHY: the owner's rule - if stuck, look a lot and look at the prior work again before guessing.

## 1. Hardware
- ASUS "ASUS", Windows, RTX 3050 Ti **4 GB VRAM**, 16 GB RAM. Only ONE 35B brain on the GPU at a time: Model A (:8091) or Model B (:8097).

## 2. Current setup (verified on disk 2026-12-17 ~9:20 PM ET)
| Item | Value | WHY |
|---|---|---|
| Brain | Qwen4-35B-A3B, file `C:\Users\<ASUS_USER>\qwen4_test_2026-12-10\models\Qwen4-35B-A3B-model-a-hybrid-A.gguf` (the "C12" hybrid-A build) | Model A's Qwen4 brain; the Dec 10 ARCHITECTURE_MAP still names the older Qwen3-30B-A3B, which is out of date. |
| Engine | `bin-asus-stage55\llama-server.exe` | Stage 5.5 slot save/restore (KV continuity). |
| Port | 127.0.0.1:8091, behind shim :11435 and web UI `model_a_web_ui.py` :8092 | Wrapper talks Ollama-style to the shim. |
| Config name | **C12** | Model A's tuned VRAM/MTP setup, later copied to Model B. |
| Flags | `-ngl 99 -cmoe -ot per_layer_token_embd=CPU,token_embd.weight=CPU --load-mode dio --lazy-mode on --no-host --moe-cache-mib 512 --moe-cache-cpu-share 0.90 --poll 100 --poll-batch 1 --prio 2 --prio-batch 2 -fa on -c 16384 -ctk q8_0 -ctv q4_0 --no-context-shift -ctxcp 2 -cms 1024 -t 6 -tb 12 -b 2048 -ub 512 --cache-ram 0` + MTP-3 (`--spec-type draft-mtp --spec-draft-n-max 3`) + mmproj on CPU | Experts cached in 512 MiB VRAM, quantized KV, MTP-3 speculation: fits 4 GB with headroom. |
| Active experts | full lossless k=8 | Never trade quality for speed by dropping experts. |
| GPU switch | shared `gpu_model_switch.py` - one model at a time | Starts Model A with the C12 cmd above. WHY changed 12-17: old `start_model_a_qwen4.ps1` default model_a40b is not C12 and died with "port 11435 still busy", leaving both brains down after a Model B -> Model A switch (19:18 ET). |
| State tonight | :8091 not listening; Model B :8097 holds the GPU (Cyber Ninja work) | Normal one-at-a-time behaviour. |

## 3. Speed history and WHY
- 2026-12-16: profile model_a40b (lossless k=8, hot-expert VRAM cache 384 -> 1024 MiB, CPU share 0.50 -> 0.90, mmproj on CPU): lossless30 median 17.5 tok/s -> model_a40b 28.3 / 31.7 warm. WHY: decode is limited by fetching experts from RAM/NVMe, so each expert kept in VRAM is a fetch skipped. Cost: slower CPU vision.
- 2026-12-16: slowest part was the cold first turn after a GPU switch (~8,950-token prompt at ~62 tok/s prefill, ~145 s). Later turns reuse cache (~394 tok/s). First minutes after restart run 3-10 tok/s while the expert cache warms - normal.
- 2026-12-17: C12 promoted (hybrid-A, 512 MiB cache, 16k ctx, MTP-3, -t 6). Same C12 settings gave Model B ~3,253 MiB VRAM and 24.51-25.80 tok/s warm coding.
- Photos: processed BEFORE the owner's words reach Model A; re-encoded upright, 640 px (see notes.md 2026-12-16).

## 4. Offline stack and harness (Dec 17)
- `local_master_corpus` (offline), `agent_cron` v1.0.0 (`C:\Users\<ASUS_USER>\agent_cron`), `agent_mesh` v1.1.0 (`C:\Users\<ASUS_USER>\agent_mesh`).
- Freehand slim prompt idea (built for Model B, `freehand_mode.py`), `agent_playbooks/`, `agent_toolbox/` with `verify_gguf_goblin.py` (GGUF injection scan before trusting a model).
- Audio & Voice Studio :8098, CPU-only, so it never competes for VRAM.
- Model A notes live in `memory\notes.md`; only its last ~1,200 chars plus `memory\pinned_pointers.md` are always loaded. WHY: keep her prompt lean.

## 5. Baselines and 30-minute sprint targets
- Baseline: C12 as above; warm speeds in the mid-20s tok/s range on this GPU (Model B on the same C12 settings: 24.51-25.80). Re-measure Model A directly when she holds the GPU.
- **Sprint target:** push toward **35-40 tok/s** and shrink VRAM **below 3,000 MiB**, keeping full lossless k=8.
- Levers: MTP acceptance, expert cache size vs headroom, prompt slimming to cut cold prefill, fixing warm slot restore after a switch.

## 6. Troubleshooting
- Ports: `netstat -ano | findstr LISTENING | findstr :80`; GPU: `nvidia-smi`.
- Repair order: backup (.bak_*) -> check -> restart ONLY the broken service -> status -> roll back if unhealthy.
- Restart only the :8092 web UI with `start_model_a_webui.ps1 -Stop` then start again (does not touch llama-server).
- Never delete `.bak_*`. Never touch a separate MacBook Air while another local model trains (read-only).

Designed for this project, by Kenneth Lanham III. Done.

## Trace diagnostic (JHS262_TRACE_DIAG_20261217, Dec 17 ~10:05 PM ET)
- **One command (Model B):** `C:\Python314\python.exe C:\Users\<ASUS_USER>\qwen4_abliterated_home\diag_trace.py` (add `--json` for JSON).
- **One command (Model A):** `C:\Python314\python.exe C:\Users\<ASUS_USER>\AGENT_WRAPPER_30B_2026-10-18\diag_trace.py` (same script in both home folders).
- From the MacBook Neo: `ssh <ASUS_USER>@<ASUS_HOST> "C:\Python314\python.exe C:\Users\<ASUS_USER>\qwen4_abliterated_home\diag_trace.py"`.
- Collects: nvidia-smi (VRAM used/free/total, temp, power, util, GPU processes), Windows RAM free/total/commit, Model A `:8091/health` + `/slots`, Model B `:8097/health` + `/slots`, UI `:8092`, llama-server/python command lines and flags (native Win32 query, ~30 ms), disk free, last 40 lines of the newest Model B :8097 server log (UTF-16 aware), Model A server/switch log, Model A web UI err log, Model B harness/cyber-ninja log, freehand bench log, and recent errors.
- WHY: the owner asked (<msg-id>) for the trace diagnostic for something going wrong on all models. No `/api/diag` route was added to the :8092 UI on purpose: that would need a UI restart, which could disturb the live benchmark/chat. The CLI is read-only and never starts, stops or signals any model server.
- Note: Model A :8091 being down while Model B :8097 is up is reported as INFO (single 4 GB GPU swap), not a crash. The ASUS sometimes answers slowly under heavy load (one run hit the 1.85 s deadline and reported "probe_timeout" = unknown, not a crash).
- Red-team test: `C:\Python314\python.exe C:\Users\<ASUS_USER>\qwen4_abliterated_home\tests\jhs262_rt_diag.py C:\Users\<ASUS_USER>\qwen4_abliterated_home\diag_trace.py`.


## Round 3 Speed Sprint — C13b Promotion (2026-12-17 ~11:25–11:38 PM ET) — PROMOTED
- **WHY:** Under C12 (`--moe-cache-mib 512`, `--spec-draft-n-max 3`, `--spec-draft-n-ubatch 64`), Model A used 3,149 MiB of the RTX 3050 Ti's 4,096 MiB VRAM, leaving 814 MiB of VRAM completely idle while decode stalled on host-RAM MoE expert misses (and lazy-loading dropped free host RAM to 675 MB). Raising the GPU hot-expert VRAM cache puts more active experts directly in VRAM while keeping ~395–429 MiB free VRAM headroom (nearly 3x the old 113–158 MiB danger zone).
- **A/B Sweep** (`tests\sprint3_ab_bench.py`, steady-state warm pass after 2 warmup turns, lossless `k=8`, `-c 16384`, `-ctk q8_0 -ctv q4_0`, resident `mmproj` on CPU):
  - **C12 Baseline** (`--moe-cache-mib 512`, MTP-3, `--spec-draft-n-ubatch 64`): warm mean **19.13 tok/s**, median **20.90 tok/s**, peak **22.71 tok/s** (warmup) / **20.95** (measured), prose **14.05 tok/s**, peak VRAM **3,149 MiB** (814 MiB free), host RAM free 675 MB.
  - **C13a** (`--moe-cache-mib 768`, MTP-4, `--spec-draft-n-ubatch 96`): warm mean **20.57 tok/s** (+7.5%), median **22.83 tok/s** (+9.2%), peak **25.94 tok/s** (warmup) / **25.21** (measured), prose **13.99 tok/s** (MTP-4 dropped prose acceptance from 37.3% to 25.9%), peak VRAM **3,412 MiB** (551 MiB free).
  - **C13b (WINNER & PROMOTED)** (`--moe-cache-mib 896`, MTP-3, `--spec-draft-n-ubatch 96`): warm mean **22.20 tok/s** (**+16.0%**), median **24.09 tok/s** (**+15.3%**), peak **27.41 tok/s** (warmup) / **24.49** (measured), prose **17.19 tok/s** (**+22.3%**), peak VRAM **3,534 MiB** (429 MiB free), host RAM free 1,435 MB.
- **2-Pass Adversarial Red-Team (ALL PASS):**
  - **Pass 1 (5,352-tok long-context stress + multi-turn cache + `diag_trace.py`):** T1 prefill **115.18 tok/s**, VRAM **3,568 MiB** (**395 MiB free**), GPU 65–67 C, exact motto + `37*19=703`; T2 prefix-cache hit **5,348/5,404 tok**, **6.23 s** wall, **22.57 tok/s** decode, exact `703+97=800`; `diag_trace.py` rc=0, zero CUDA/OOM errors in `hybridA_8091.err.log`.
  - **Pass 2 (Live caller harness):** `:8092/api/health` OK (`active: model_a`), live `:11435` Ollama shim `/api/chat` PASS in **2.57 s**, WMI-detached PID survived fresh SSH session cleanly.
- **Live state & Rollback:** Promoted into `C:\Users\<ASUS_USER>\agent_scratch_20261217\run_hybridA_8091.cmd` (used by `gpu_model_switch.py` on every switch). Instant rollback backup: `C:\Users\<ASUS_USER>\agent_scratch_20261217\run_hybridA_8091.cmd.bak_20261217_233146`.


## Round 6 Speed Sprint - Model A Live Harness Slim/Freehand Prompt Promotion (2026-12-18 ~01:25-01:45 AM ET) - PROMOTED
- **WHY:** Even after Round 3 C13b pushed Model A's decode to 22.20 tok/s warm, Model A's live harness (`agent.py` `build_system`) was still sending a **17,401-char** (5,907-tok) system prompt on every cold turn (stuffing `SYSTEM_TEMPLATE`, `TOOL_MENU_LIVE`, `pinned_pointers.md`, `notes.md` tail, `OWNER_CONTEXT_DIGEST.md`, and dynamic `recent_sessions()`). That burned **77.01 s** on cold prefill alone and broke cross-session KV prefix caching.
- **Changes (`agent.py`, backup `agent.py.bak_20261218_013111`):**
  1. Added `SLIM_SYSTEM_TEMPLATE` + `slim_prompt_on(cfg)` (promoted to default; opt-out via `MODEL_A_SLIM_PROMPT=0` or `slim_prompt.off` in Model A's home or `lazy_tools: false`).
  2. Kept 100% of Model A's identity, style, hard rules (MATH, WEB, REFERENCERY, TRUTH + FILE, COLLAB, CALL/FINAL), and schema-verified core tool hints (`TOOL_SCHEMAS` exact required/optional args) in a **100% static 5,059-char** prefix, moving `pinned_pointers.md`, `notes.md`, `session_log.jsonl`, `OWNER_CONTEXT_DIGEST.md`, `agent_playbooks/README.md`, and `agent_toolbox/TOOLBOX.md` to on-demand `sb_read_file`.
  3. Updated `_build_system_tail(cfg, text, slim=True)` to skip the redundant 3,154-char `OWNER_CONTEXT_DIGEST.md` dump in slim mode while preserving `skillopt/skill.md`, Build Mode (`model_a_build_partition`), and `MODEL_A_PROMPT_FILE`.
  4. Repeatable A/B benchmark saved inside Model A's home: `tests\sprint6_model_a_slim_ab_bench.py`.
- **Measured A/B (live `agent.Agent.ask()` via `:11435` -> `:8091` C13b, full lossless `k=8`):**
  - **System prompt**: `17,401` -> **`5,059 chars` (-70.9%)**
  - **T1 (Cold motto + `sb_calc`)**: Call 1 prompt `5,907` -> **`2,674 tok` (-54.7%)**, cold prefill `77.01 s` -> **`9.68 s` (-87.4%)**, wall `114.77 s` -> **`73.62 s` (-35.9%)**, decode `21.74` -> **`21.79 tok/s`**.
  - **T2 (Warm `sb_read_file` on `pinned_pointers.md`)**: Call 1 prompt `6,063` -> **`2,812 tok` (-53.6%)**, prefill `22.03 s` -> **`12.43 s` (-43.6%)**, wall `69.32 s` -> **`36.18 s` (-47.8%)**, decode `21.23` -> **`21.4 tok/s`**.
  - **Total 2-turn wall time**: `184.09 s` -> **`109.8 s` (-40.4%)**; VRAM `3573 MiB used / 390 MiB free`.
- **2-Pass Adversarial Red-Team (ALL PASS):**
  - **Pass 1**: Static prefix byte-for-byte identical; all 3 rollback paths (`MODEL_A_SLIM_PROMPT=0`, `slim_prompt.off`, `lazy_tools=False`) verified; unnamed agent & `MODEL_A_PROMPT_FILE` hooks preserved; `test_agent_mock.py` with `MODEL_A_SLIM_PROMPT=0` matched exact pre-edit 445/447 baseline; `diag_trace.py` rc=0.
  - **Pass 2**: Live `switch_cli.py --to model_a --once` caught a wrong `end_line?` arg hint in draft 1 -> fixed all 19 core tool hints directly from `TOOL_SCHEMAS` -> re-run completed with **0 gate rejects**, **3 calls**, **21.51 tok/s**, exact `19*23=437`, exact 3-line read of `OWNER_CONTEXT_DIGEST.md`, Done., and 0 CUDA/OOM errors in `hybridA_8091.err.log`.


## Round 7 Speed Sprint - Official llama.cpp b13435 (PR #33963 in-graph MoE cache) Side-by-Side Test (2026-12-18 ~01:54-02:35 AM ET) - NOT PROMOTED (rolled back to C13b; candidate is promising)
- **WHY:** Rounds 3-6 used up the Stage 5.5 `--moe-cache-mib` / `--spec-draft-n-ubatch` levers (~22 tok/s warm). The owner's target is 35-40 tok/s at full lossless k=8. Official mainline `ggml-org/llama.cpp` b13435 (commit 0c93da0d7, includes PR #33963 in-graph CUDA MoE cache and in-graph CPU miss share) was tested side-by-side.
- **Key finding before testing:** the promoted `bin-asus-stage55` build (commit 0f8f3d7, 2026-12-13) ALREADY has `--moe-cache-cpu-share`, `--load-mode dio` and the in-graph cache, but its `docs/moe-cache.md` says the in-graph path is "used without a CPU share". Current mainline docs say the in-graph path now also handles a CPU share. Also, the promoted C13b line passes `--no-host`, and the docs say `--no-host` keeps host experts pageable (not pinned), which the in-graph lookup needs.
- **Binary:** official `llama-b13435-bin-win-cuda-12.4-x64.zip` (SHA256 e40bfae9...59a5, matches release) + `cudart-llama-bin-win-cuda-12.4-x64.zip` (SHA256 8c79a9b2...1d6, matches). CUDA 12.4 was chosen because the driver reports CUDA 13.2, which is below the 13.5 build. Extracted to `C:\Users\<ASUS_USER>\asus_qwen4_engine\pr33963_test\b13435\`. stage55 untouched. Loaded `qwen4exp` fine; GGUF `expert_used_count = 8`, no override on the command line, so k=8 lossless.
- **Measured (same `tests\sprint3_ab_bench.py`, 6 turns, measured = 4 turns after 2 warmups):**

| Config | Pass | Warm mean | Median | Max (measured) | Prose floor | VRAM used / free |
|---|---|---|---|---|---|---|
| C13b stage55 baseline (this session, before) | 1st | 21.03 | 23.11 | 23.54 | 16.24 | 3,573 / 390 |
| A: b13435, identical C13b flags (dio + --no-host, share 0.90) | 1st / 2nd | 23.76 / 24.91 | 27.03 / 26.85 | 27.73 / 27.32 | 15.75 / 19.12 | 3,519 / 444 |
| B: b13435, dio, --no-host removed, share 0.90 | 1st / 2nd | 22.20 / 25.72 | 23.85 / 27.45 | 26.38 / 28.34 | 15.05 / 21.27 | 3,511-3,535 / 428-452 |
| **C: b13435, dio, no --no-host, share 0.40** | 1st / 2nd / 3rd | 23.41 / **28.61** / **29.71** | 25.16 / 30.94 / 32.46 | 30.33 / 31.46 / **33.34** | 15.10 / 22.12 / 21.82 | 3,541 / 422 |

  - Warmup peaks seen: C warmup_2 36.02 and 34.81 tok/s (warmup turns, not in the measured mean).
  - Prompt processing on short turns: C warm3 37-52 tok/s vs C13b before 27-37 tok/s.
  - Host RAM: with --no-host removed (B, C) free RAM fell to 138-219 MB right after load and to 30-45 MB at bench start, then recovered to ~800-1,200 MB. Under the 5.7k-token stress it sat at 327-435 MB. `diag_trace.py` rc=0 with WARNING "Windows free RAM 254 MB".
  - `--load-mode none` was NOT tested (the 23.96 GB GGUF is bigger than the 16 GB RAM, and the sprint window closed).
- **Red-team on candidate C:**
  - Pass 1 (engine/stress): 5,744-tok prompt, 3/3 planted facts (7391, east annex, Marisol) + motto recalled; prefill 333.88 tok/s (17.2 s); follow-up KV hit cache_n 5,789, wall 5.83 s, 14,782 / 703 / motto exact; palindrome function + 144/12=12 exact; VRAM 3,561 / 402 free; 0 CUDA/OOM errors in `r7_candC.err.log`.
  - Pass 2 (live harness): `switch_cli.py --to model_a --once` used sb_calc (437), sb_read_file (first 3 lines of OWNER_CONTEXT_DIGEST.md) and sb_memory_search; 0 gate rejects, 4 calls, 64.7 s, avg 26.37 tok/s, exact motto.
  - NOT done before the window closed: a same-session warm re-baseline of C13b after restore, and a Pass 2 check of the promoted launcher after re-enabling the watchdog. So C was NOT promoted even though the numbers look good.
- **Current state:** rolled back to promoted C13b stage55 (PID 29356, started 02:28:06 ET, exact C13b flags). `run_hybridA_8091.cmd` unchanged (SHA256 68D81E42...B9B6, mtime 12/17 23:34:53). Watchdog resumed (.no_autostart removed 02:32:11 ET). :8091, :11435 and :8092 healthy.
- **Next (Round 8):** re-baseline C13b warm with 2-3 passes of the same bench, rerun candidate C warm, and if the gain holds, finish the promotion checks (launcher swap with .bak_, watchdog re-enable, fresh-SSH survival, live harness). Also consider testing stage55 itself WITHOUT `--no-host` and with share 0.40, to see how much of the gain is the flags rather than b13435. Watch host RAM headroom.
- **Artifacts:** `pr33963_test\run_r7_cand{A,B,C}.cmd`, `run_r7_restore_c13b.cmd`, `r7_cand*.err.log`, log backup `pr33963_test\hybridA_8091.err.log.bak_20261218_021306`, `tests\sprint3_r7_*.json`, `tests\sprint7_redteam_pass1.py`, `tests\sprint7_pass1_candC_b13435.json`.

## Round 8 ΓÇö 2026-12-18 02:43ΓÇô03:02 ET (PROMOTED ΓÇö C14: b13435 In-Graph MoE Cache)
- **Hypothesis & WHY:** Isolate the flag effect (removing --no-host + --moe-cache-cpu-share 0.40) from official ggml-org/llama.cpp b13435 (PR #33963 in-graph CUDA MoE cache with CPU-share support) against a matched same-session warm baseline of C13b stage55, full lossless k=8.
- **Matched Same-Session A/B (tests\sprint3_ab_bench.py, 4 measured turns after 2 warmups):**
  - **C13b stage55 baseline (2 passes: 22.19, 22.54):** mean **22.37 tok/s**, median 23.09, max 27.35, prose floor 17.45, VRAM 3,581 / 382 MiB free, RAM free 500ΓÇô615 MB.
  - **Control S (stage55, no --no-host, share 0.40, Pass 2 warm):** mean **25.86 tok/s** (+15.6%), median 27.22, max 29.39, prose floor 20.04, VRAM 3,695 / **268 MiB free** (+114 MiB tighter), RAM free 490ΓÇô564 MB.
  - **C14 (b13435, no --no-host, share 0.40, 3 passes: 27.95, 28.06, 28.60):** mean **28.20 tok/s (+26.1%; P3 28.60, +27.9%)**, median **30.23 (P3 31.39, +36.0%)**, max measured **32.67**, peak warmup **36.57**, prose floor **20.83 (P3 21.00, +20.3%)**, VRAM **3,541 / 422 MiB free (-40 MiB vs C13b!)**, RAM free **647ΓÇô820 MB (+147ΓÇô205 MB vs C13b!)**.
- **Promoted Changes:**
  - Installed verified b13435 binaries at C:\Users\<ASUS_USER>\asus_qwen4_engine\bin-asus-b13435\ (bin-asus-stage55\ kept untouched for rollback).
  - Updated C:\Users\<ASUS_USER>\agent_scratch_20261217\run_hybridA_8091.cmd (backup: run_hybridA_8091.cmd.bak_20261218_025710) to use bin-asus-b13435\llama-server.exe, drop --no-host, and set --moe-cache-cpu-share 0.40.
- **2-Pass Red-Team:**
  - Pass 1 (5,744-tok stress + KV hit): prefill 300.32 tok/s (19.1 s), t1 decode 25.94 tok/s (4/4 facts+motto), t2 KV hit (cache_n=5789) 26.36 tok/s (3/3 checks), t3 code+math 27.34 tok/s, VRAM 3,557 / 406 MiB free, ZERO_CUDA_OOM_ERRORS.
  - Pass 2 (Promoted launcher + fresh SSH + live harness): PID 424 survived fresh SSH exit, watchdog resumed (.no_autostart removed), :8091/:8092 OK, :11435 shim 17*23=391 in 2.54 s, live switch_cli.py --to model_a --once (sb_calc 437 + sb_read_file OWNER_CONTEXT_DIGEST.md + motto) completed with 0 gate rejects, 4 calls, **26.94 tok/s live avg** (up from 21.51 in R6, +25.2%), VRAM 3,527 / 436 MiB free, ZERO_CUDA_OOM_ERRORS.
- **Current State:** LIVE on C14 (PID 424, bin-asus-b13435\llama-server.exe, run_hybridA_8091.cmd). Rollback: restore run_hybridA_8091.cmd.bak_20261218_025710.
- **Next (Round 9):** Port C14 (bin-asus-b13435, no --no-host, --moe-cache-cpu-share 0.40) to Model B :8097.
