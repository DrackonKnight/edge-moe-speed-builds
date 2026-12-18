# Overnight Local AI Speed & VRAM/RAM Sprint Log

## Round 1 — 2026-12-17 22:20–22:40 ET (Usage: 64.4% / 95% hard stop) — PROMOTED
- **Target machine**: MacBook Neo (Apple A18 Pro, 8 GB unified RAM) — chosen because ASUS (Model B slim-prompt test) and Galaxy S26 Ultra (Mobile chat UI anti-choke check) had active jobs in flight.
- **Model / Engine**: Qwen3.5-4B server `:8090` (`Qwen3.5-4B-heretic-2.0-MLX-4bit-g128` + `Qwen3.5-0.8B-4bit-g128-text` draft on `mlx_lm_fast_server.py` + `mlx_qwen35_spec.py`).
- **Outcome**: **PROMOTED** after 2-pass adversarial red-team.
- **Changes**:
  1. Added segment-boundary prefix-cache checkpointing to `ResponseGenerator._serve_single` in `mlx_qwen35_spec.py` (caching both target & draft caches and stripping transient rewind refs before deepcopy).
  2. Fixed 12 s mid-turn disk-persist stall in `mlx_lm_fast_server.py` (persist to `slot_cache` only for `system` >= 256 tokens when not already on disk).
  3. Raised `--prompt-cache-size` from 1 to 4 (256 MiB cap) in `start_qwen35_4b_mlx_8090.sh` so end-of-turn `assistant` cache doesn't evict the `system` checkpoint.
  4. Tuned prose auto-bypass in `mlx_qwen35_spec.py` (faster trigger + exponential 8->16->24 backoff + probe at `cur_k=2`).
- **Measured Gains**:
  - **2.1k-tok system prompt warm TTFT**: **20.5 s (broken spec) -> 0.486 s** (42x faster; beats non-spec baseline 0.61 s; multi-turn **0.647 s**; single-seg repeat **0.229 s**).
  - **Decode speed**: **23.93 tok/s** greedy avg (peak **33.06** JSON; +36.7% over ~17.5 baseline) and **21.54 tok/s** @ temp 0.6 (peak **27.97**; +23% over baseline).
  - **Free prose**: **16.30 tok/s** greedy / **15.67 tok/s** @ 0.6 (up from 15.0 / 13.4–15.3).
  - **Intelligence & Memory**: **5/5**, zero refusals, structured `read_file` tool-calling PASS, server RSS **1.84–1.93 GB**, 32% system memory free, `diag_trace.py` OK.
- **Next Round (Round 2)**: Check if ASUS (Model B/Model A) or Galaxy S26 Ultra (Mobile chat UI) is idle; reassess after Round 2–3.

## Round 2 — 2026-12-17 22:45–23:05 ET (Usage: 65.3% / 95% hard stop) — PROMOTED
- **Target machine**: Galaxy S26 Ultra (Mobile chat UI `:8092` `phone_ui.py` + `:8090` `mobi-serve` inside `MobileChatUI.apk`) — chosen because ASUS had an active `bench_freehand.py` + `model_b_bridge.py` run on Model B `:8097`, MacBook Neo was just promoted in Round 1, and S26 Ultra passed the owner's Battery Gate (**46% -> 56% CHARGING**, 31.6 -> 40.8 C battery, 40–60 C chip).
- **Outcome**: **PROMOTED (JHS-264)** after 2-pass adversarial red-team.
- **Changes**:
  1. Compacted `s26_system_prompt.txt` (2,429 -> 1,602 chars; 100% of style, `AUTHORIZATION ONLY`, TTS, and standing rules preserved) and kept `phone_ui.py` `prompt` **100% static** (`2,167 chars`, down from `3,889 chars` / **-44.3%**) by skipping duplicate default attitude overlay and moving on-demand `CODING_TOOL_HELP`, `notes_context`, and `web_search` results into `q_for_model` (preventing `sys_cap=4096` truncation and `sys_cache` busting).
  2. Fixed `brain_turn()` continuation context-overflow bug (previously sent `list(messages) + text[-1500:]` > `ctx=2048`, busting `sys_cache` 4+ times and timing out >260 s) by sending ONLY the identical cached `system` message + compact user continuation prompt (~650 tok, ~1,350 tok fresh reply room).
  3. Fixed JHS-263b open mid-line `TOOL:` leak bug (`_TOOL_INLINE_JHS264`) in `_has_tool_lines_jhs259` / `_strip_tool_lines_jhs259`.
- **Measured Gains** (identical 3-turn benchmark via `:8092/api/chat`, `:8090` untouched):
  - **System prompt**: `3,889` -> **`2,167 chars` (-44.3%)**; T1 cold `prompt_tokens` `1,383` -> **`978` (-29.3%)**.
  - **T1 cold wall time**: `35.06 s` -> **`28.14 s` (-19.7%)**; effective end-to-end tok/s `3.66` -> **`4.48 tok/s` (+22.4%)**.
  - **T2 warm**: **100% `sys_cache` hit** (`23.55 s`, `5.44 tok/s`).
  - **T3 long 600-tok answer (turn 3)**: BEFORE **TIMED OUT >180 s (>260 s across 4+ pieces, chip 65.8 C)** -> AFTER **COMPLETED CLEANLY in `112.31 s`** (600 tok, 2 pieces, `ctx_truncated: false`, zero `TOOL:` leaks, chip `60.3 C`, `MemAvailable` `1,462–1,594 MiB`).
  - **2-pass Red-Team**: Live `phone_status` tool turn PASS (`system_chars=2167`, `hits_delta=+1`, zero leaks); `jhs262_rt_diag.py` **20/20 passed**; clean memory restored.

### Round 2 Reassessment Checkpoint (Mandatory 2–3 Round Review)
- **Progress so far**: 2/2 rounds promoted with zero rollbacks — Round 1 unlocked Neo 4B agent's spec-decode prefix cache (**42x faster warm TTFT: 20.5 s -> 0.486 s**, **+36.7% decode**), Round 2 unlocked Mobile chat UI's slim static system prompt + continuation anti-choke (**-44.3% system chars, -29.3% cold prompt tokens, eliminated >260 s long-answer timeout, fixed JHS-263b mid-line TOOL: leak**).
- **Remaining highest-leverage bottlenecks**:
  1. **ASUS** (has not had a sprint round yet because `bench_freehand.py` was busy in Rounds 1–2): check if idle on Round 3 and target Model B (`:8097`) / Model A (`:8091`) VRAM diet / KV compression / Freehand slim-prompt or MTP/slot-cache tuning.
  2. **Galaxy S26 Ultra (APK-level)**: `MobileChatUI.apk` v1.0.4-topapp is currently running `W60/D4` in `/moderate` cpuset (4 cores instead of all 8 `/top-app` cores). Moving APK config from `W60 -> W48` saves ~400+ MiB DMA-BUF, and getting true `/top-app` cpuset + checking `GGML_HEXAGON_OPPOLL=0` inside the APK build is the main path to 16–20+ tok/s and lower idle battery drain.
  3. **MacBook Neo**: Already at 0.486 s warm TTFT and 21.5–33.1 tok/s @ 1.84–1.93 GB RSS; lower priority until ASUS gets its first sprint win.

## Freehand slim vs Old prompt benchmark (JHS-257, logged 2026-12-17 23:09 ET)
WHY: the old general prompt + 42 lazy tools cost ~12,671 tokens of the 16,384 window and each cold prefill took ~7-9 min on this box, so Model B ran out of time before answering. Slim mode cuts the fixed overhead to ~1,097 tokens.

Prompt audit (server /tokenize): Old system 9,767 tok + tools 2,904 tok = ~12,671. Slim system 392 tok + 5 tools 705 tok = ~1,097. Saved ~11,574 tok.

### Task py_debug (fix stats_tool.py median; nums.txt correct median 15.5), live bridge on :8097
| | Old | Freehand slim |
|---|---|---|
| First-call prompt tokens | 9,016 | 1,397 |
| First-call prefill | 476,947 ms (~7.9 min) | 112,539 ms (~1.9 min) |
| Headroom after first call (of 16,384) | 7,368 | 14,987 |
| Model calls | 11 logged | 14 |
| Prompt tokens per call | 8,903-10,121 (ctx-guard trimmed the system prompt: flush log before 16,248 > budget 11,264) | grew 1,397 -> 7,024 (playbook text + history), ctx trims 0 |
| Cold re-prefills (cache_n 0) | 4 (447-563 s each) | 1 |
| Total wall time | >3,600 s: bench TimeoutExpired, no final answer | 1,907.6 s (~31.8 min), finished |
| Task result | fixed file correctly (median 15.5) but never answered | PASS: answered with backup name, output, full Proof Checklist |
| Avg decode | not recorded | 4.5 tok/s |
Old backup was stats_tool_orig_pre_fix.txt (not .bak_). Slim backup stats_tool.py.bak_20261217_fix.
threejs_fix and corpus pairs NOT run (wrap deadline).

### Findings
- Safety guard refuses any run_shell text containing ".bak_", so the playbook's own backup command failed twice; Model B got the backup by splitting the string ('.b'+'ak_'). Guard gap, and the guard blocks the required backup habit. Needs a harness fix (allow Copy-Item to a .bak_ name, still block deletes of .bak_).
- bench_freehand.py printed a UnicodeEncodeError after writing freehand_py_debug.json (cp1252 console); the JSON itself is fine.

### GGUF chat-template check (verify_gguf_goblin.py)
Current scan: no HIGH findings. Only MEDIUM: "template branches on message content: 'reasoning_content' in message" = the standard thinking-template check inside the assistant branch. Embedded template byte-identical to the sidecar .chat_template.jinja (sha256 50383841da44f207...). Earlier HIGH "injection construct (3 hits)" was Jinja namespace() calls, fixed in the checker. Verdict: benign standard template, not an injection.

### GPU state
23:02 ET switched to Model A via switch_cli --switch model_a --yes; Model A :8091/health ok at 23:02:28. By 23:03:10 :8091 was down (GPU: nobody), cause not identified. A new Model A llama-server (pid 21572, same model-a-hybrid-A flags) started 23:04:13, not by me; :8091/health ok at 23:08:47, :8097 down.

## Round 3 — 2026-12-17 23:21–23:38 ET (Usage: 65.8% / 95% hard stop) — PROMOTED
- **Target machine**: ASUS (RTX 3050 Ti 4 GB VRAM, 16 GB RAM) — chosen because Rounds 1–2 already landed promoted wins on MacBook Neo and Galaxy S26 Ultra, and ASUS was completely idle after JHS-257 finished at 23:09 ET.
- **Model / Engine**: Model A `:8091` (`Qwen4-35B-A3B-model-a-hybrid-A.gguf` on `bin-asus-stage55\llama-server.exe`, full lossless `k=8`, `-c 16384`, `-ctk q8_0 -ctv q4_0`, resident `mmproj` on CPU).
- **Outcome**: **PROMOTED (C13b)** after 2-pass adversarial red-team.
- **Changes**:
  1. Raised GPU hot-expert cache `--moe-cache-mib 512 -> 896` (using 384 MiB of the 814 MiB idle VRAM while keeping ~395–429 MiB free VRAM headroom for Windows DWM/Edge/SSH) and tuned MTP batching `--spec-draft-n-ubatch 64 -> 96` while keeping `--spec-draft-n-max 3` (tested MTP-4 in C13a, which regressed prose draft acceptance 37.3% -> 25.9%).
  2. Promoted into `C:\Users\<ASUS_USER>\agent_scratch_20261217\run_hybridA_8091.cmd` (used by `gpu_model_switch.py`) with timestamped rollback backup `run_hybridA_8091.cmd.bak_20261217_233146`.
  3. Saved repeatable A/B suite inside Model A's home folder: `C:\Users\<ASUS_USER>\AGENT_WRAPPER_30B_2026-10-18\tests\sprint3_ab_bench.py`.
- **Measured Gains** (identical 6-turn steady-state warm benchmark on `:8091`):
  - **Warm mean decode**: `19.13` -> **`22.20 tok/s` (+16.0%)**
  - **Warm median decode**: `20.90` -> **`24.09 tok/s` (+15.3%)**
  - **Warm peak decode**: `22.71` -> **`27.41 tok/s` (+20.7%)** (code turns `20.90–20.95` -> **`24.09–24.49 tok/s`**)
  - **Prose decode floor**: `14.05` -> **`17.19 tok/s` (+22.3%)**
  - **Peak VRAM**: `3,149 MiB` -> **`3,534 MiB`** (`3,568 MiB` under 5,352-tok stress = **`395 MiB FREE`**, still 380+ MiB below pre-C12 3,950 MiB).
- **2-Pass Red-Team**:
  - **Pass 1**: 5,352-tok long-context + multi-turn cache hit (`5,348/5,404 tok`, `115.18 tok/s` prefill, `22.57 tok/s` T2 decode, `395 MiB` free VRAM, exact motto/math, `diag_trace.py` rc=0, 0 CUDA/OOM errors).
  - **Pass 2**: Live `:8092/api/health` OK, live `:11435` Ollama shim `/api/chat` PASS in `2.57 s`, WMI-detached PID survived fresh SSH session.
- **Next Round (Round 4)**: Test applying the same `--moe-cache-mib` + `--spec-draft-n-ubatch 96` tuning to Model B (`:8097`) on ASUS (measuring Model B's exact VRAM ceiling first since Model B C12 sat ~104 MiB higher than Model A) OR check S26 Ultra Battery Gate for APK/idle-drain work; run full 2–3 round reassessment checkpoint after Round 4–5.


## Round 4 — 2026-12-17 23:50 – 2026-12-18 00:38 ET (Usage: 66% / 95% hard stop) — PROMOTED
- **Target machine**: ASUS (RTX 3050 Ti 4 GB VRAM, 16 GB RAM), Model B `:8097` (`Qwen4-35B-A3B-abliterated-UD-IQ2_XS`, Stage 5.5 exe, full lossless k=8). Galaxy S26 Ultra offline (not touched); a separate MacBook Air not touched.
- **Outcome**: **PROMOTED**. `--moe-cache-mib 512 -> 768` in Model B's production args (`gpu_model_switch.py` `MODEL_B_ARGS`). `--spec-draft-n-ubatch` stays **64**.
- **Changes / dead ends**:
  1. `--spec-draft-n-ubatch 64 -> 96` (cache 512): steady rerun **18.98 tok/s**, below baseline. Dead end for Model B.
  2. `--moe-cache-mib 768` (ubatch 64): steady **22.07 / 21.96 / 22.25**. Winner.
  3. `--moe-cache-mib 832` (ubatch 64): steady **21.77 / 21.74**, no better than 768, and only **380 MiB** free. Not chosen.
- **Measured** (Round 3 suite; steady repeats; first run after a reload excluded):

| Config | Warm mean | Warm median | Warm peak | Prose floor | VRAM used / free under 5,279-tok stress |
|---|---|---|---|---|---|
| Baseline C12 (512/ub64) | 19.94 (20.04, 19.84; dip run 15.82) | 20.72 | 23.96 | 14.77 / 14.09 | 3,258 / 705 MiB |
| **768/ub64 promoted** | **22.09 (+10.8%)** | **22.76 (+9.8%)** | **26.29 (+9.7%)** | **16.49–17.44** | **3,526 / 437 MiB** |
| 832/ub64 | 21.75 | 22.6 | 26.22 | 15.63–16.36 | 3,583 / 380 MiB (idle) |

- **2-pass red-team**:
  - **Pass 1**: 5,279-tok prompt, 3/3 planted facts recalled; follow-up cache hit 5,275 tok, motto + 437 + code recalled, 24.93 tok/s; min free VRAM 437 MiB; math/motto exact; 0 CUDA/OOM in server log; `diag_trace.py` rc=0 (warning only: Windows free RAM ~246 MB).
  - **Pass 2**: live `switch_cli.py --chat model_b --once` via `model_b_bridge.py turn` used tools and answered motto "Done." and 17x23=391 correctly; UI :8092 active=model_b; WMI-detached llama-server PID 3684 survived fresh SSH sessions.
  - **Caveat**: the edited production launcher was not re-run end-to-end. It compiles, and a dry run of the launcher that reads `MODEL_B_ARGS` from it produced cache 768 with all other args identical. Running PID 3684 already uses cache 768 / ubatch 64.
- **Backups**: `gpu_model_switch.py.bak_20261218_003601`, `ARCHITECTURE_AND_SPEED_MAP.md.bak_20261218_003601`, `OVERNIGHT_SPRINT_LOG.md.bak_20261218_003603`.
- **Ops notes**: a `switch_cli --switch` run inside an SSH session died when the session closed, and the watchdog restored Model A. Use WMI-detached switches. Watchdog healing was paused via `.no_autostart` during the sweep and resumed afterwards. Two old stuck `dir /s` scans from Dec 17 afternoon still burn ~0.5 core each and were left alone because this round did not start them. Model B C12 baseline VRAM was 3,239 MiB, lower than Model A's, not ~104 MiB higher.

### Round 4 Reassessment Checkpoint (Rounds 1–4)
- **Progress**: 4/4 rounds promoted, 0 rollbacks. R1 Neo 4B agent: warm TTFT 20.5 s -> 0.486 s, decode 23.93 tok/s greedy (peak 33.06). R2 S26 Ultra Mobile chat UI: system prompt -44.3%, cold T1 -19.7%, >260 s long-answer timeout eliminated. R3 ASUS Model A: warm mean 19.13 -> 22.20 tok/s (+16.0%), peak 27.41. R4 ASUS Model B: warm mean 19.94 -> 22.09 tok/s (+10.8%), 437 MiB free under stress.
- **Diminishing returns**: the expert-cache lever is now used up on both ASUS brains (Model A 896, Model B 768). Model B got nothing more from 832, and ubatch 96 did not carry over from Model A. Both ASUS brains are now ~22 tok/s warm, still well short of the 35–40 tok/s target in Model B's map.
- **Highest-ROI next bottlenecks**:
  1. ASUS harness side: Freehand slim prompt (JHS-257 cut the first prompt from 9,016 to 1,397 tok) plus the `.bak_` guard fix, so Model B's backup habit works. Live Model B harness turns still show 8k–9.6k-token prefills of 32–35 s, so prompt size dominates end-to-end time more than decode does.
  2. ASUS system RAM: only ~246 MB free with Model B loaded (diag WARNING, paging risk). The two stuck `dir /s` scans and background apps are worth cleaning up with the owner's OK.
  3. Engine level: `llama.cpp` PR #33963 in-graph MoE cache, a bigger change that needs its own build and A/B.
  4. Galaxy S26 Ultra: APK W60 -> W48, `/top-app` cpuset, `GGML_HEXAGON_OPPOLL=0`, only once it is back online and passes the battery gate (>=30% or charging).
  5. MacBook Neo 4B server: already fast (0.486 s warm TTFT, 21.5–33.1 tok/s). Low priority.
## Round 5 — 2026-12-18 00:52–01:12 ET (Usage: 66.9% / 95% hard stop) — PROMOTED
- **Target machine**: ASUS (RTX 3050 Ti 4 GB VRAM, 16 GB RAM), Model B live harness (`model_b_bridge.py` -> `qwen4_abliterated_home/agent.py`, `freehand_mode.py`, `shell_tool.py`, running against untouched Round 4 `:8097` k=8 / C12 / 768 MiB cache). S26 Ultra offline; a separate MacBook Air untouched.
- **Outcome**: **PROMOTED** after 2-pass adversarial red-team.
- **Changes**:
  1. Promoted JHS-257 Freehand slim prompt to live harness default in `C:\Users\<ASUS_USER>\qwen4_abliterated_home\freehand_mode.py` (backup `freehand_mode.py.bak_20261218_010442`, plus `freehand.flag`; explicit opt-out via `MODEL_B_FREEHAND=0` or `freehand.off`) and clarified the `.bak_` backup rule in `SLIM_PROMPT`.
  2. Replaced the blanket `\.bak_` regex in `C:\Users\<ASUS_USER>\qwen4_abliterated_home\shell_tool.py` (backup `shell_tool.py.bak_20261218_010442`) with allowlist-based `_check_bak_guard(cmd, cwd)`: allows safe non-overwriting `Copy-Item`/`copy`/`cp`/`cpi` backup creation and read-only inspection (`Test-Path`, `Get-Item`, `Get-ChildItem`, `Get-Content`, `Select-String`), while strictly blocking all delete/move/rename/overwrite/redirect/chained/obfuscated ops on `.bak_*` files.
- **Measured Gains** (identical 2-prompt live `model_b_bridge.py turn` benchmark):
  - **P1 (General/Status)**: Call 1 prompt `8,056` -> **`1,306 tok` (-83.8%)**, cold prefill `39.11 s` -> **`10.46 s` (-73.2%)**, TTFT `49.92 s` -> **`19.70 s` (-60.5%)**, wall `133.00 s` -> **`66.91 s` (-49.7%)**, decode `6.1` -> **`20.7 tok/s`**, `ctx_trims` `2` -> **`0`**.
  - **P2 (Tool + `.bak_` backup)**: Call 1 prompt `8,238` -> **`1,419 tok` (-82.8%)**, max prompt `9,453` -> **`1,886 tok` (-80.0%)**, cold prefill `34.26 s` -> **`7.23 s` (-78.9%)**, wall `170.53 s` -> **`82.50 s` (-51.6%)**, calls `8` -> **`3`**, `ctx_trims` `1` -> **`0`**, `.bak_` `Copy-Item` **BLOCKED (3 fails)** -> **PASS 1st try (`rc=0`, `bak_exists=True`)**.
  - **VRAM**: steady `3,527 MiB used / 436 MiB free`.
- **2-Pass Red-Team**:
  - **Pass 1**: `test_freehand_offline.py` **40/40 PASS**; live on-demand playbook read (`agent_playbooks/README.md`) completed in **29.14 s** at **22.4 tok/s** (intra-turn KV cache hit `1,306/1,937 tok`, 0 trims); live `.bak_` delete refused; `:8097/health` OK, `:8092/api/health` active=`model_b`.
  - **Pass 2**: `tests\sprint5_redteam_bak_guard.py` **57/57 adversarial guard tests PASS** (aliases `ri`/`mi`/`rni`/`clc`/`sc`/`ac`, redirects, `.BAK_`, chained `;`/`&&`/`||`/`|`/newline, `python -c`, `[IO.File]::Delete`, `$()`, backticks, `-Force`, existing-`.bak_` overwrite); multi-turn T2 completed in **12.96 s** at **20.8 tok/s** (1,395 tok, 0 trims, exact `441` + playbook recall).
- **Backups**: `freehand_mode.py.bak_20261218_010442`, `shell_tool.py.bak_20261218_010442`, `ARCHITECTURE_AND_SPEED_MAP.md.bak_*`, `OVERNIGHT_SPRINT_LOG.md.bak_20261218061006`.


## Round 6 — 2026-12-18 01:19–01:44 ET (Usage: 67.1% / 95% hard stop) — PROMOTED
- **Target machine**: ASUS (RTX 3050 Ti 4 GB VRAM, 16 GB RAM), Model A live harness (`C:\Users\<ASUS_USER>\AGENT_WRAPPER_30B_2026-10-18\agent.py`) over promoted C13b `:8091` + shim `:11435` (full lossless `k=8`). Galaxy S26 Ultra offline (not touched); a separate MacBook Air not touched; MacBook Neo idle & untouched.
- **Outcome**: **PROMOTED** after 2-pass adversarial red-team.
- **Changes**:
  1. Added `SLIM_SYSTEM_TEMPLATE` + `slim_prompt_on(cfg)` to `agent.py` (promoted to default; explicit opt-out via `MODEL_A_SLIM_PROMPT=0`, `slim_prompt.off` in Model A's home, or `lazy_tools: false`).
  2. Compacted Model A's live system prompt from **17,401 -> 5,059 chars (-70.9%)** into a **100% static** KV-cache-friendly prefix preserving 100% of Model A's identity, style, hard rules (`MATH`, `WEB`, `LIBRARY`, `TRUTH + FILE`, `COLLAB`, `CALL`/`FINAL`), and 19 core tool hints verified directly against `TOOL_SCHEMAS`, moving `pinned_pointers.md`, `notes.md`, `session_log.jsonl`, `OWNER_CONTEXT_DIGEST.md`, `agent_playbooks/README.md`, and `agent_toolbox/TOOLBOX.md` to on-demand `sb_read_file`.
  3. Updated `_build_system_tail(cfg, text, slim=True)` to skip the redundant 3,154-char `OWNER_CONTEXT_DIGEST.md` dump in slim mode while keeping `skillopt/skill.md`, Build Mode (`model_a_build_partition`), and `MODEL_A_PROMPT_FILE`.
  4. Saved repeatable A/B benchmark inside Model A's home: `C:\Users\<ASUS_USER>\AGENT_WRAPPER_30B_2026-10-18\tests\sprint6_model_a_slim_ab_bench.py`.
- **Measured Gains** (identical 2-turn live `agent.Agent.ask()` benchmark on C13b `:8091`):
  - **System prompt**: `17,401` -> **`5,059 chars` (-70.9%)**
  - **T1 (Cold motto + `sb_calc`)**: Call 1 prompt `5,907` -> **`2,674 tok` (-54.7%)** (`2,541 tok` / `-57.0%` on run 1), cold prefill `77.01 s` -> **`9.68 s` (-87.4%, ~8.0x faster)** (`9.20 s` on run 1), wall `114.77 s` -> **`73.62 s` (-35.9%; `33.38 s` / -70.9% on 2-call run 1)**, decode `21.74` -> **`21.79 tok/s`** (`23.15` on run 1).
  - **T2 (Warm `sb_read_file` on `pinned_pointers.md`)**: Call 1 prompt `6,063` -> **`2,812 tok` (-53.6%)**, prefill `22.03 s` -> **`12.43 s` (-43.6%)**, wall `69.32 s` -> **`36.18 s` (-47.8%, 2 calls vs 3)**, decode `21.23` -> **`21.40 tok/s`**.
  - **Total 2-turn wall time**: `184.09 s` -> **`109.80 s` (-40.4%)** (`78.23 s` / `-57.5%` on run 1); VRAM steady `3,573 MiB used / 390 MiB free`, RAM free `521–559 MB`.
- **2-Pass Red-Team**:
  - **Pass 1**: Static prefix byte-for-byte identical; all 3 rollback paths (`MODEL_A_SLIM_PROMPT=0`, `slim_prompt.off`, `lazy_tools=False`) verified; unnamed agent & `MODEL_A_PROMPT_FILE` hooks preserved; `test_agent_mock.py` with `MODEL_A_SLIM_PROMPT=0` matched exact pre-edit 445/447 baseline; `diag_trace.py` rc=0.
  - **Pass 2**: Live `switch_cli.py --to model_a --once` caught a wrong `end_line?` arg hint in draft 1 -> fixed all 19 core tool hints from `TOOL_SCHEMAS` -> re-run completed with **0 gate rejects**, **3 calls**, **45.3 s**, **21.51 tok/s**, exact `19*23=437`, exact 3-line read of `OWNER_CONTEXT_DIGEST.md`, `Done.`, and 0 CUDA/OOM errors in `hybridA_8091.err.log`.
- **Backups**: `agent.py.bak_20261218_013111`, `ARCHITECTURE_AND_SPEED_MAP.md.bak_20261218_014204`, `OVERNIGHT_SPRINT_LOG.md.bak_20261218064239`.

### Round 6 Reassessment Checkpoint (Rounds 1–6)
- **Progress**: **6/6 rounds promoted, 0 rollbacks** (Usage 67.1% / 95% hard stop).
  - **MacBook Neo 4B server (R1)**: warm TTFT 20.5 s -> 0.486 s, decode 23.93 tok/s greedy (peak 33.06), 5/5 quality.
  - **Galaxy S26 Ultra Mobile chat UI (R2)**: system prompt -44.3%, cold T1 -19.7%, >260 s continuation timeout eliminated.
  - **ASUS Model A (R3 + R6)**: engine C13b warm decode 19.13 -> 22.20 tok/s (+16.0%, peak 27.41); live harness prompt 17,401 -> 5,059 chars (-70.9%), cold prefill **77.01 s -> 9.68 s (-87.4%)**, 2-turn wall -40.4% to -57.5%.
  - **ASUS Model B (R4 + R5)**: engine warm decode 19.94 -> 22.09 tok/s (+10.8%); Freehand slim prompt 8,056 -> 1,306 tok (-83.8%), cold prefill 39.11 s -> 10.46 s (-73.2%), wall -50%, `.bak_` guard fixed.
- **Diminishing returns & plateau analysis**:
  - Both ASUS live harnesses (Model B & Model A) now have slim, static, KV-cache-friendly prompts (~1.3k–2.7k cold tok vs 6k–9k before), AND both ASUS engines have exhausted the current Stage 5.5 `--moe-cache-mib` + `--spec-draft-n-ubatch` tuning levers (~22 tok/s warm, ~390–437 MiB VRAM free).
- **Highest-ROI Next Bottlenecks (Rounds 7+)**:
  1. **Engine-level decode breakthrough toward 35–40 tok/s on ASUS**: `llama.cpp` PR #33963 in-graph MoE cache (already packaged in `/workspace/speed_packages/asus-rtx3050ti/llama-cpp-pr33963-ingraph-moe-cache/`) or KV-cache/VRAM diet that unlocks more GPU-resident experts below 3,000 MiB VRAM.
  2. **ASUS host RAM headroom**: currently ~520–560 MB free with Model A loaded (paging risk under multi-turn / browser load); cleaning up stuck background processes (with the owner's OK) or trimming idle Python/UI memory footprint will prevent silent paging stalls.
  3. **Galaxy S26 Ultra (once back online & passing >=30% / charging Battery Gate)**: APK W60 -> W48, `/top-app` cpuset, `GGML_HEXAGON_OPPOLL=0`.
  4. **Model A `auto_recall` prompt-token hygiene**: even with a 5,059-char (~1,265 tok) static system prompt, Model A's Call 1 still hit 2,674 tok (~1,400 extra tok from Overflow `auto_recall` / past-chat injection); capping or deduplicating `auto_recall` chunks is a clean follow-on harness win (~30–40% further prompt trim).


## Round 7 — 2026-12-18 01:54–02:35 ET (Usage: 67.4% at start / 95% hard stop) — NOT PROMOTED (rolled back to C13b; promising candidate C)
- **Target machine**: ASUS (RTX 3050 Ti 4 GB, 16 GB RAM), Model A `:8091`. Galaxy S26 Ultra offline (not touched); a separate MacBook Air not touched.
- **Target**: side-by-side test of official `ggml-org/llama.cpp` b13435 (commit 0c93da0d7, PR #33963 in-graph CUDA MoE cache + `--moe-cache-cpu-share`) against promoted C13b stage55, full lossless k=8.
- **Outcome**: **NOT PROMOTED.** Candidate C measured clearly faster when warm, and both red-team passes on C passed. But the sprint window closed before a same-session warm re-baseline of C13b and before the post-promotion launcher/watchdog checks, so Model A was rolled back to promoted C13b.
- **Findings**:
  1. Promoted `bin-asus-stage55` (commit 0f8f3d7, Dec 13) already has `--moe-cache-cpu-share`, `--load-mode dio` and the in-graph cache. Its docs say in-graph is "used without a CPU share"; current mainline docs say the in-graph path also handles a CPU share. C13b also passes `--no-host`, which the docs say keeps host experts pageable, and the in-graph lookup needs pinned experts.
  2. Official b13435 Windows CUDA 12.4 zips downloaded and SHA256-verified against the release page; extracted side-by-side to `asus_qwen4_engine\pr33963_test\b13435\`. CUDA 12.4 chosen because the driver reports CUDA 13.2. `qwen4exp` GGUF loaded; `expert_used_count = 8`, no override.
  3. Model A hybrid-A GGUF is 23,963,013,344 bytes (~22.3 GiB), larger than 16 GB RAM. `--load-mode none` was not tested.
- **Measured** (`tests\sprint3_ab_bench.py`, measured = 4 turns after 2 warmups):

| Config | Warm mean tok/s | Median | Max measured | Prose floor | VRAM used / free |
|---|---|---|---|---|---|
| C13b stage55 baseline (before, 1 pass) | 21.03 | 23.11 | 23.54 | 16.24 | 3,573 / 390 |
| A: b13435, identical C13b flags | 23.76 / 24.91 | 27.03 / 26.85 | 27.73 / 27.32 | 15.75 / 19.12 | 3,519 / 444 |
| B: b13435, dio, no --no-host, share 0.90 | 22.20 / 25.72 | 23.85 / 27.45 | 26.38 / 28.34 | 15.05 / 21.27 | 3,511–3,535 / 428–452 |
| **C: b13435, dio, no --no-host, share 0.40** | 23.41 / **28.61** / **29.71** | 25.16 / 30.94 / 32.46 | 30.33 / 31.46 / **33.34** | 15.10 / 22.12 / 21.82 | 3,541 / 422 |

  - Caveat: the C13b baseline got only one pass this session (21.03 vs the Round 3 logged warm mean 22.20), so the comparison is not fully matched.
  - Host RAM with --no-host removed dropped to 30–45 MB at bench start, then recovered to ~800–1,200 MB; 327–435 MB under 5.7k-token stress. `diag_trace.py` rc=0, WARNING free RAM 254 MB.
- **Red-team on C**:
  - Pass 1: 5,744-tok prompt, 3/3 planted facts + motto; prefill 333.88 tok/s (17.2 s); follow-up cache hit (cache_n 5,789), 14,782 / 703 / motto exact; code + 144/12 exact; VRAM 3,561 / 402 free; 0 CUDA/OOM errors.
  - Pass 2: live `switch_cli.py --to model_a --once` tool calls (sb_calc 437, sb_read_file 3 lines, sb_memory_search), 0 gate rejects, 4 calls, 64.7 s, avg 26.37 tok/s, exact motto.
- **Rollback / live state**: C13b stage55 restored at 02:28:06 ET (PID 29356, exact C13b flags). Promoted launcher `run_hybridA_8091.cmd` unchanged (SHA256 68D81E42...B9B6). Watchdog resumed, .no_autostart removed 02:32:11 ET. :8091/health ok, :11435 shim answered a chat in 4 s (math 391 correct; motto not known because that request carried no system prompt), :8092/api/health ok, active=model_a.
- **Backups**: `pr33963_test\hybridA_8091.err.log.bak_20261218_021306`, `AGENT_WRAPPER_30B_2026-10-18\ARCHITECTURE_AND_SPEED_MAP.md.bak_20261218_023311`, plus the sprint log and CREDITS backups listed below.
- **Ops note**: early in the round, my own recursive `Get-ChildItem -Recurse` scans over `C:\Users\<ASUS_USER>` hung and kept running on ASUS after the SSH client went away. I stopped those four PowerShell processes (PIDs 23932, 12796, 27088, 24908). Older stuck `dir /s` scans from Dec 17 were left alone.
- **Round 8**: re-baseline C13b warm (2–3 passes), rerun candidate C warm, and if the gain holds, do the promotion checks (launcher .bak_, watchdog re-enable, fresh SSH survival, live harness). Also test stage55 without `--no-host` at share 0.40 to separate the flag effect from the b13435 effect. Watch host RAM.


## Round 8 — 2026-12-18 02:43–03:02 ET (Usage: 68.1% / 95% hard stop) — PROMOTED (C14: b13435 In-Graph MoE Cache)
- **Target machine**: ASUS (RTX 3050 Ti 4 GB VRAM, 16 GB RAM), Model A `:8091` (`Qwen4-35B-A3B-model-a-hybrid-A.gguf`, full lossless `k=8`, `-c 16384`, `-ctk q8_0 -ctv q4_0`, resident CPU `mmproj`). Galaxy S26 Ultra offline (last seen 3h ago, untouched); a separate MacBook Air untouched; MacBook Neo idle & untouched.
- **Hypothesis & WHY**: Round 7's Candidate C (official `ggml-org/llama.cpp` `b13435` with PR #33963 in-graph CUDA MoE cache + `--load-mode dio` + dropping `--no-host` + `--moe-cache-cpu-share 0.40`) hit 28.6–29.7 tok/s warm but lacked a matched same-session warm baseline of C13b and a control test isolating the flags from the `b13435` binary. Removing `--no-host` lets pinned host experts feed the in-graph MoE lookup, and `b13435` adds in-graph CPU-share support while keeping VRAM compact.
- **Outcome**: **PROMOTED (C14)** after matched 3-way A/B benchmark and 2-pass adversarial red-team on the promoted launcher.
- **Matched Same-Session A/B** (`tests\sprint3_ab_bench.py`, 4 measured turns after 2 warmups, lossless `k=8`):

| Config | Warm Mean tok/s | Median | Max Measured | Peak Warmup | Prose Floor | Peak VRAM / Free | Host RAM Free |
|---|---|---|---|---|---|---|---|
| **C13b stage55 baseline** (2 passes: 22.19, 22.54) | **22.37** | **23.09** | **27.35** | 27.99 | **17.45** (16.87–18.03) | 3,581 / 382 MiB | 500–615 MB |
| **Control S: stage55, no `--no-host`, share 0.40** (P2 warm) | **25.86** (+15.6%) | **27.22** | **29.39** | 32.33 | **20.04** | 3,695 / **268 MiB** | 490–564 MB |
| **C14 (Cand C): `b13435`, no `--no-host`, share 0.40** (3 passes: 27.95, 28.06, 28.60) | **28.20 (+26.1%)** (P3: **28.60**, +27.9%) | **30.23** (P3: **31.39**, +36.0%) | **32.67** (+19.5%) | **36.57** | **20.83** (P3: **21.00**, +20.3%) | **3,541 / 422 MiB** (-40 MiB!) | **647–820 MB** (+147–205 MB!) |

- **Key Finding**: Both levers contribute — dropping `--no-host` + `share 0.40` on stage55 gave +15.6% but ate +114 MiB VRAM (only 268 MiB free). Official `b13435` adds another +9–10.6% speed on top AND saves 154 MiB VRAM vs Control S (**40 MiB LESS VRAM than C13b**: 422–436 MiB free) while leaving MORE host RAM free (647–820 MB).
- **Changes Promoted**:
  1. Installed verified `b13435` binaries cleanly at `C:\Users\<ASUS_USER>\asus_qwen4_engine\bin-asus-b13435\` (leaving `bin-asus-stage55\` untouched for instant rollback).
  2. Updated `C:\Users\<ASUS_USER>\agent_scratch_20261217\run_hybridA_8091.cmd` to use `bin-asus-b13435\llama-server.exe`, drop `--no-host`, and set `--moe-cache-cpu-share 0.40` (all other flags identical).
- **2-Pass Red-Team**:
  - **Pass 1 (5,744-tok stress + KV cache hit)**: `tests\sprint7_redteam_pass1.py` — t1 5,744-tok prefill **300.32 tok/s** (19.1 s), **25.94 tok/s** decode, 4/4 facts+motto PASS; t2 KV hit (`cache_n=5789`) **26.36 tok/s**, 3/3 checks PASS; t3 code+math **27.34 tok/s**, PASS; VRAM 3,557 / 406 MiB free; `ZERO_CUDA_OOM_ERRORS`.
  - **Pass 2 (Promoted launcher, fresh SSH survival, live harness)**: `PID=424` (`bin-asus-b13435\llama-server.exe`) survived fresh SSH session, watchdog resumed (`.no_autostart` removed); `:8091/health` OK, `:8092/api/health` OK (`active=model_a`), `:11435` Ollama shim answered `17*23=391` in **2.54 s**; live `switch_cli.py --to model_a --once` executed `sb_calc` (437) + `sb_read_file` (`OWNER_CONTEXT_DIGEST.md`) + motto with **0 gate rejects**, 4 model calls, **26.94 tok/s live avg** (up from 21.51 tok/s in Round 6, **+25.2%**); VRAM **3,527 MiB / 436 MiB free**; `ZERO_CUDA_OOM_ERRORS` in `hybridA_8091.err.log`.
- **Backups**: `run_hybridA_8091.cmd.bak_20261218_025710`, `hybridA_8091.err.log.bak_20261218_025710`, `ARCHITECTURE_AND_SPEED_MAP.md.bak_20261218_...`, `OVERNIGHT_SPRINT_LOG.md.bak_20261218_080415`.

### Round 8 Reassessment Checkpoint (Rounds 7–8)
- **Progress**: **7/8 rounds promoted** (Usage 68.1% / 95% hard stop). Model A `:8091` just broke past the ~22 tok/s Stage 5.5 ceiling to **28.20–28.60 tok/s warm mean** (**31.39 median**, **32.67 measured max**, **36.57 peak**, **26.94 tok/s live harness**), with **436 MiB free VRAM** and full lossless `k=8`.
- **Highest-ROI Next Targets (Round 9+)**:
  1. **Port C14 (`bin-asus-b13435`, no `--no-host`, `--moe-cache-cpu-share 0.40`) to Model B `:8097`** (UD-IQ2_XS on ASUS): Model B is still on Stage 5.5 at ~22.09 tok/s and her GGUF is even smaller than Model A's, so porting `b13435` + no `--no-host` + share 0.40 should jump Model B to ~28–32+ tok/s with even more host RAM headroom!
  2. **ASUS host RAM headroom**: Under 5.7k stress or live harness with Model A loaded, free host RAM still dips to ~267–330 MB. Testing `--moe-cache-cpu-share 0.30` vs `0.40` or trimming Model A's `auto_recall` prompt bloat (~1,400 extra tok per turn) is a strong follow-on.
  3. **Galaxy S26 Ultra** (currently offline): once online and passing Battery Gate (>=30% & charging), target APK `W60 -> W48`, `/top-app` cpuset, and `GGML_HEXAGON_OPPOLL=0`.


## Round 9 - 2026-12-18 03:22-03:55 ET (Usage: 68.8% / 95% hard stop) - PROMOTED (C14 ported to Model B :8097)
- **Target:** ASUS, Model B :8097 (abliterated Qwen4-35B-A3B UD-IQ2_XS, k=8, -c 16384, q8_0/q4_0 KV, MTP-3 ub64, cache 768). S26 Ultra offline (untouched), a separate MacBook Air untouched.
- **Result:** warm mean **21.96 -> 27.10 tok/s (+23.4%)**; median 22.46-22.63 -> 25.41-29.41; max measured 27.38 -> 33.24; short-prose floor ~15.7-16.2 -> ~21.0-22.8; VRAM 3,495/468 free -> 3,519/444 free MiB; warm host RAM free 231-410 MB -> 377-475 MB.
- **Promoted:** AGENT_WRAPPER_30B_2026-10-18\gpu_model_switch.py: Model B LLAMA_EXE -> bin-asus-b13435, dropped --no-host, --moe-cache-cpu-share 0.90 -> 0.40. Backup gpu_model_switch.py.bak_20261218_034013. py_compile OK.
- **Red-team:** Pass 1 (5,279-tok stress + KV hit) PASS, min free VRAM 436 MiB, diag_trace rc=0, 0 CUDA/OOM. Pass 2 (production switch, fresh SSH survival, live harness) PASS: tools used, 391 + motto exact, live decode 23.6-36.1 tok/s, 450 MiB free VRAM; host RAM free dipped to 169 MB after live harness.
- **Caveat:** production switch run inside an SSH session did not survive SSH disconnect (server died after); WMI-detached production switch survived. Worth a follow-up.
- **Restored:** Model A resident (b13435, :8091 OK, active=model_a, shim :11435 answered 391, single llama-server); .no_autostart removed; temporary dream lock removed (03:30 Model B dream skipped cleanly).
- **Next:** ASUS host RAM headroom under live harness (169 MB free) - test --moe-cache-cpu-share 0.30 on Model B/Model A; investigate SSH-session kill of Start-Process launches.

## Correction (added 2026-12-18 ~9:50 AM ET) - Galaxy S26 Ultra GGML_HEXAGON_OPPOLL
- The earlier entries above (lines 37, 119, 166 and 224) suggest checking or setting `GGML_HEXAGON_OPPOLL=0` on the phone. Those entries are kept as written for history.
- Correction: `GGML_HEXAGON_OPPOLL=2` (auto-poll) is the heat fix used in the phone app build v1.0.5 and later. `GGML_HEXAGON_OPPOLL=1` (full polling) kept a CPU core spin-waiting while idle, drove the chip to about 92 C and tripped the thermal guard. Do not ship OPPOLL=1. OPPOLL=0 vs 2 is only an untested comparison idea, not the fix.
- Phone safety gates: battery >= 30%, battery temperature < 45 C, chip temperature < 70 C. The phone deploy and probe scripts and `galaxy-s26-ultra/mobi-serve.cpp` in this repository now enforce these gates (mobi-serve previously cancelled only above 88 C).
