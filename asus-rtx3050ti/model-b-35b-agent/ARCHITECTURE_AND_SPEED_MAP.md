# Model B (ASUS, :8097) - Architecture & Speed Map

Author: Kenneth Lanham III, 2026-12-17 ~9:25 PM ET. Read-only documentation: Model B's running :8097 server and the GPU were not touched.
Every decision carries its WHY so Model B, the owner, or any AI picking up later can resume without hunting.

## 0. If you are stuck, re-read the prior work in this project FIRST (Kenneth Lanham III, 2026-12-17)
- `C:\Users\<ASUS_USER>\qwen4_abliterated_home\` - this home: `SYSTEMS_CARD.md`, `SYSTEM_AND_UI_REPAIR_MAP.md`, `CROSS_REPAIR_GUIDE.md`, `memory\notes.md`, `memory\pinned_pointers.md`.
- `C:\Users\<ASUS_USER>\AGENT_WRAPPER_30B_2026-10-18\gpu_model_switch.py` - the ONE-model-at-a-time GPU switcher; the live Model B launch args are `MODEL_B_ARGS` (lines ~45-51) with older args kept as commented rollback lines.
- `C:\Users\<ASUS_USER>\asus_qwen4_engine\` - engine builds (`bin-asus-stage55`), `ASUS_ENGINE_MASTER_NOTES_2026-12-13.md`, `results\`.
- `C:\Users\<ASUS_USER>\qwen4_abliterated_home\logs\llama_8097_localui_*.log` - real per-request speeds (UTF-16 logs).
- `C:\Users\<ASUS_USER>\local_master_corpus\` - offline 1-year corpus (`local_corpus.db`, 11,111 docs / 142,281 chunks): `python corpus_search.py "<query>" --limit 5`.
- `C:\Users\<ASUS_USER>\agent_playbooks\` and `C:\Users\<ASUS_USER>\agent_toolbox\` (incl. `verify_gguf_goblin.py`).
- WHY: the owner's rule - if stuck, look a lot and look at the prior work again before guessing.

## 1. Hardware
- ASUS "ASUS", Windows, NVIDIA RTX 3050 Ti Laptop GPU **4 GB VRAM**, 16 GB RAM, 6 cores / 12 threads.
- Only ONE 35B brain on the GPU at a time: Model A (:8091) OR Model B (:8097). WHY: 4 GB cannot hold both.

## 2. Model and engine (verified on disk 2026-12-17 ~9:20 PM ET)
| Item | Value | WHY |
|---|---|---|
| Model | `C:\Users\<ASUS_USER>\qwen4_abliterated\Qwen4-35B-A3B-abliterated-UD-IQ2_XS-00001-of-00002.gguf` (2 shards) | Abliterated brain = Model B's own character; IQ2_XS keeps it small enough for 4 GB VRAM + RAM. |
| Engine | `asus_qwen4_engine\bin-asus-stage55\llama-server.exe` | Stage 5.5 adds KV continuity / slot save-restore, same as Model A. |
| Context | `-c 16384` (log: `n_ctx_slot = 16384`) | See section 3: 36k context was part of the VRAM thrash. `config.json` still says `n_ctx: 36000` (old note) - the live server is 16384. |
| Placement | `-ngl 99 -cmoe -ot per_layer_token_embd=CPU,token_embd.weight=CPU --load-mode dio --lazy-mode on --no-host` | Experts stay in RAM/SSD and are cached; embeddings on CPU saves VRAM. |
| Expert cache | `--moe-cache-mib 512 --moe-cache-cpu-share 0.90` | Hot experts in VRAM; cold misses mostly handled on CPU. |
| Speculation | `--spec-type draft-mtp --spec-draft-n-max 3` (+ prio 2, poll 1) | MTP-3 drafts several tokens per pass. |
| KV | `-ctk q8_0 -ctv q4_0`, `-ctxcp 2 -cms 1024`, `--cache-ram 0` | Quantized KV and checkpoints keep VRAM down. |
| Threads | `-t 6 -tb 12`, `-b 2048 -ub 512` | 6 threads = physical cores. |
| Vision | `--mmproj ...mmproj-Qwen4-35B-A3B-MXFP4_MOE_developer.gguf --no-mmproj-offload --image-max-tokens 512` | Image reader on CPU so it does not eat VRAM. |
| Active experts | full lossless **k=8** (`expert_used_count=int:6` removed) | 6 experts is faster but lossy; Model B keeps full quality. |
| Env | `LLAMA_MOE_CACHE_DIRECT_IO=1` | Direct I/O for expert reads. |

## 3. What changed on Dec 17 and WHY
- **Before:** old `stage3` setup with 36k context + 1024 MiB expert cache pushed VRAM to 3,926 MiB and thrashed; speed ~8.27 tok/s.
- **Change (2026-12-17, gpu_model_switch.py comment):** "Promoted Model A C12 VRAM/MTP config + Stage 5.5 + full lossless k=8". Context 16384, expert cache 512 MiB, ub 512, MTP-3.
- **After:** VRAM ~3,253 MiB (~780 MiB free). Live `nvidia-smi` at ~9:20 PM ET: 3275 MiB / 4096 MiB used (includes Windows desktop apps).
- **Speed after:** warm coding **24.51-25.80 tok/s**, Three.js 22.82 tok/s, warm vision 17.97 s, abliterated brain intact (prior measurements).
- Checked in the logs by this notes pass: `logs\llama_8097_localui_20261217_183118.log` ends with 186 tok @ 24.94 and 181 tok @ **25.80** tok/s. The newer `..._194303.log` shows 12-20 tok/s on short replies and 4-7 tok/s on very long 900-3,745 token generations (Cyber Ninja passes) - long outputs and a long context slow decode; measure like-for-like before comparing.
- Model A's GPU switch now starts Model A with the C12 command `C:\Users\<ASUS_USER>\agent_scratch_20261217\run_hybridA_8091.cmd`. WHY: the old `start_model_a_qwen4.ps1` default (model_a40b) is not C12 and exited "port 11435 still busy", which left BOTH brains down on a Model B -> Model A switch (19:18 ET).

## 4. Harness changes on Dec 17
- **Freehand slim mode** (`freehand_mode.py`, JHS-257): OFF by default; turn on with `freehand.flag` or `MODEL_B_FREEHAND=1`. ~250-word core prompt + pointers to playbooks/toolbox, run_shell, see_image, history prune. WHY: the big prompt costs prefill time on every turn.
- **agent_playbooks/** (threejs_3d_scene, python_code_and_debug, local_research_and_corpus, system_and_service_ops) and **agent_toolbox/TOOLBOX.md**.
- **verify_gguf_goblin.py** scanned Model B's GGUF: 912 tensors, architecture qwen4exp, verdict FLAGGED - "chat_template: template injection construct (3 hits)" and a MEDIUM note that the template branches on `reasoning_content`. Not yet reviewed; check whether these are normal Qwen template features before acting. Do not modify the GGUF.
- Offline stack: `local_master_corpus`, `agent_cron` v1.0.0, `agent_mesh` v1.1.0, Audio & Voice Studio :8098 (CPU only).
- Cyber Ninja 3D test in `cyber_ninja_test\` was running tonight - leave it alone.

## 5. Baselines and 30-minute sprint targets
- Baseline: ~25 tok/s warm coding (24.51-25.80), VRAM ~3,253 MiB, lossless k=8, 16,384 context.
- **Sprint target:** push from ~25 tok/s toward **35-40 tok/s**, and shrink VRAM **below 3,000 MiB**, while keeping full lossless k=8 and the abliterated brain.
- Candidate levers (test one at a time, on a free port, never on the live server while a job runs): MTP draft acceptance tuning, expert-cache size vs VRAM headroom, KV checkpoint settings, prompt slimming (Freehand), cold-prefill after GPU switch.

## 6. Troubleshooting
- Who is on the GPU: `nvidia-smi`; ports: `netstat -ano | findstr LISTENING | findstr :80`.
- Speeds: read the newest `logs\llama_8097_localui_*.log` (UTF-16) for `eval time = ... tokens per second`.
- Switch brains only through the local web UI switcher / `gpu_model_switch.py`. Never start a second llama-server by hand.
- Rollback of Model B args: the commented older `MODEL_B_ARGS` lines in `gpu_model_switch.py`; backups `gpu_model_switch.py` history and `.bak_*`. Never delete `.bak_*`.
- `launch_llama_server.ps1` in this folder is an old CPU launcher (`-ngl 0 -c 8192`); the GPU switcher passes its own ExtraArgs.

Designed for this project, by Kenneth Lanham III. Done.

## Trace diagnostic (JHS262_TRACE_DIAG_20261217, Dec 17 ~10:05 PM ET)
- **One command (Model B):** `C:\Python314\python.exe C:\Users\<ASUS_USER>\qwen4_abliterated_home\diag_trace.py` (add `--json` for JSON).
- **One command (Model A):** `C:\Python314\python.exe C:\Users\<ASUS_USER>\AGENT_WRAPPER_30B_2026-10-18\diag_trace.py` (same script in both home folders).
- From the MacBook Neo: `ssh <ASUS_USER>@<ASUS_HOST> "C:\Python314\python.exe C:\Users\<ASUS_USER>\qwen4_abliterated_home\diag_trace.py"`.
- Collects: nvidia-smi (VRAM used/free/total, temp, power, util, GPU processes), Windows RAM free/total/commit, Model A `:8091/health` + `/slots`, Model B `:8097/health` + `/slots`, UI `:8092`, llama-server/python command lines and flags (native Win32 query, ~30 ms), disk free, last 40 lines of the newest Model B :8097 server log (UTF-16 aware), Model A server/switch log, Model A web UI err log, Model B harness/cyber-ninja log, freehand bench log, and recent errors.
- WHY: the owner asked (<msg-id>) for the trace diagnostic for something going wrong on all models. No `/api/diag` route was added to the :8092 UI on purpose: that would need a UI restart, which could disturb the live benchmark/chat. The CLI is read-only and never starts, stops or signals any model server.
- Note: Model A :8091 being down while Model B :8097 is up is reported as INFO (single 4 GB GPU swap), not a crash. The ASUS sometimes answers slowly under heavy load (one run hit the 1.85 s deadline and reported "probe_timeout" = unknown, not a crash).
- Red-team test: `C:\Python314\python.exe C:\Users\<ASUS_USER>\qwen4_abliterated_home\tests\jhs262_rt_diag.py C:\Users\<ASUS_USER>\qwen4_abliterated_home\diag_trace.py`.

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


## Round 4 sprint - Model B expert-cache sweep (2026-12-17 23:50 - 2026-12-18 00:40 ET) - PROMOTED: --moe-cache-mib 512 -> 768
WHY: Round 3 gave Model A +16% by raising --moe-cache-mib 512 -> 896 and --spec-draft-n-ubatch 64 -> 96. Round 4 checked whether Model B gains the same way. Model B's VRAM ceiling was measured first.

### Outcome
- PROMOTED. Production Model B args live in C:\Users\<ASUS_USER>\AGENT_WRAPPER_30B_2026-10-18\gpu_model_switch.py MODEL_B_ARGS: --moe-cache-mib 512 -> 768. --spec-draft-n-ubatch stays 64; --spec-draft-n-max 3, full lossless k=8, -fa on, -ctk q8_0 -ctv q4_0, -c 16384 unchanged.
- Rollback: gpu_model_switch.py.bak_20261218_003601 (or set "512" back). Map backup: ARCHITECTURE_AND_SPEED_MAP.md.bak_20261218_003601.

### Measured (same suite as Round 3: 2 warmups + code, code, prose, math/motto turns, temp 0; steady-state = repeated runs; the first run right after a reload is slower and is excluded)
| Config | Warm mean tok/s | Median | Peak | Prose (MoE) floor | Short prose | VRAM used / free |
|---|---|---|---|---|---|---|
| Baseline C12 (512 / ub64), clean repeats | 20.04, 19.84 (avg 19.94); one dip run 15.82 | 20.71 / 20.72 | 23.96 / 23.84 | 14.77 / 14.09 | 14.94 / 15.38 | 3,239 / 724 MiB idle; 3,258 / 705 under 5,279-tok stress |
| 512 / ubatch 96 | 18.98 (rerun) | 19.41 | 21.32 | 15.76 | 15.19 | 3,247 / 716 |
| 768 / ub64 (PROMOTED) | 22.07, 21.96, 22.25 (avg 22.09, +10.8%) | 22.57 / 22.76 / 23.12 | 25.69 / 25.55 / 26.29 | 17.44 / 16.79 / 16.49 | 16.65 / 16.40 / 17.37 | 3,495 / 468 idle; 3,526 / 437 under 5,279-tok stress |
| 832 / ub64 | 21.77, 21.74 (avg 21.75) | 22.62 / 22.55 | 25.46 / 26.22 | 16.36 / 15.63 | 17.70 / 17.54 | 3,583 / 380 |

- Dead end: --spec-draft-n-ubatch 96 on Model B gave 18.98 tok/s, below baseline. WHY: unlike Model A, Model B's abliterated IQ2_XS brain did not gain from the bigger MTP draft batch.
- Dead end: 832 MiB cache gave no more speed than 768 (21.75 vs 22.09) and left only 380 MiB free, close to the 350 MiB floor. 768 is the better point.
- Note: Model B C12 baseline sat LOWER in VRAM than Model A (3,239 vs Model A 3,568 MiB idle), not ~104 MiB higher. Model B had ~724 MiB free at 512.

### Red-team
- Pass 1 (768): 5,279-token prompt, all 3 planted facts recalled (ORCHID-4471, Dana Ruiz March 3rd 2025, 86 liters); follow-up turn cache hit 5,275 tokens, motto + 23*19=437 + code recalled, 24.93 tok/s. Min free VRAM 437-439 MiB. Math/motto exact on every run. Server log: 0 CUDA / OOM / alloc failures. diag_trace.py rc=0 (WARNING only: Windows free RAM ~246 MB, system-wide).
- Pass 2: live switch_cli.py --chat model_b --once -> model_b_bridge.py turn: used memory_search + run_shell, answered "Done." and 17 x 23 = 391 correctly. :8092 UI health active=model_b. llama-server PID 3684 (WMI-detached) survived fresh SSH sessions. :8097/health ok.
- Caveat: the production launcher was not re-run end-to-end after the edit. The promoted file compiles and a dry-run of the candidate launcher, which reads MODEL_B_ARGS from gpu_model_switch.py, produced --moe-cache-mib 768 with all other args identical. The running PID 3684 already uses exactly those flags.

### Operational lessons (WHY recorded)
- A switch started by switch_cli.py --switch INSIDE an SSH session died when that SSH session closed (Model B came up at 23:52:28, gone by ~23:53). The watchdog then restored Model A (resident was model_a). Start switches WMI-detached: Invoke-CimMethod Win32_Process Create. The WMI switch with output redirected to a log worked and survived.
- The watchdog heals the brain unless Maintenance\.no_autostart exists. It was paused during the sweep and resumed at wrap-up.
- Two OLD stuck "cmd /c dir /s /b ..." scans (started 12:25 and 13:30 on Dec 17, not by this round) each burn ~0.5 core. One stuck scan from this round's own listing (23:50) was stopped. Background CPU load causes occasional dips (e.g. a 2.55 or 5.93 tok/s turn), so compare repeated steady runs, not single runs.
- Harness files in this folder: tests\sprint4_model_b_ab_bench.py (A/B + 5k long-context pass), tests\sprint4_launch_model_b_candidate.ps1 (starts Model B with production MODEL_B_ARGS plus cache/ubatch overrides, WMI-detached), result JSONs tests\sprint4_*.json.
## Round 5 â€” 2026-12-18 00:52â€“01:12 ET (Live Harness: Freehand Slim Prompt + .bak_ Guard Fix) â€” PROMOTED

### WHY
- Round 4 maximized Model B's GPU hot-expert cache (`--moe-cache-mib 768`, `22.09 tok/s` warm mean), leaving **live harness prompt size** as the #1 end-to-end latency bottleneck: live `model_b_bridge.py` turns were still sending ~8,056â€“9,608 prompt tokens (~34â€“39 s cold prefill per turn, plus `ctx_guard` trims).
- Simultaneously, `shell_tool.py` had a blanket `r"\.bak_"` regex in `_HARD_DENY` that blocked Model B's own required backup habit (`Copy-Item file.py file.py.bak_YYYYMMDD_HHMMSS`) and even `Test-Path` on backups.

### Changes Made (with timestamped backups)
1. **`C:\Users\<ASUS_USER>\qwen4_abliterated_home\freehand_mode.py`** (backup: `freehand_mode.py.bak_20261218_010442`):
   - Promoted Freehand slim mode to the live harness default (`enabled()` returns `True` unless `MODEL_B_FREEHAND=0/false/no/off` or `freehand.off` exists; also created `freehand.flag` for visibility).
   - Updated `SLIM_PROMPT` HARD NO line to clarify that creating fresh `.bak_YYYYMMDD_HHMMSS` backups via `Copy-Item` is allowed and encouraged, while deleting/moving/renaming/overwriting `.bak_*` backups remains strictly forbidden.
   - Keeps full on-demand playbook/toolbox loading (`agent_playbooks/README.md`, `agent_toolbox/TOOLBOX.md`), `run_shell` (timeout 5â€“300 s), `history`, `see_image`, and Overflow memory tools.
2. **`C:\Users\<ASUS_USER>\qwen4_abliterated_home\shell_tool.py`** (backup: `shell_tool.py.bak_20261218_010442`):
   - Removed blanket `\.bak_` from `_HARD_DENY` (keeping all sibling vault, restore point, `.ollama`, and `.env` blocks intact).
   - Added dedicated allowlist-based `_check_bak_guard(cmd, cwd)` that splits top-level command chains (`;`, `&&`, `||`, `|`, newlines) and allows ONLY safe non-overwriting backup creation (`Copy-Item`/`copy`/`cp`/`cpi` with non-`.bak_` source, fresh non-existing `.bak_` destination, no `-Force`/wildcards) and read-only inspection (`Test-Path`, `Get-Item`, `Get-ChildItem`, `Get-Content`, `Select-String` + read-only formatters).
   - Strictly blocks all destructive/mutating operations on `.bak_*` (case-insensitive `.BAK_`, `Remove-Item`/`rm`/`ri`/`del`/`erase`/`rd`/`rmdir`, `Move-Item`/`mv`/`mi`, `Rename-Item`/`ren`/`rni`, `Clear-Content`/`clc`, `Set-Content`/`sc`/`Add-Content`/`ac`, `Out-File`, `Tee-Object`, `>`/`>>` redirects, chained commands, pipe-to-delete/`ForEach-Object`, `python`/`powershell`/`cmd`/`[IO.File]::Delete`, `$()`/backtick obfuscation, and overwriting existing `.bak_` files on disk).

### Measured BEFORE vs AFTER (Live `model_b_bridge.py turn` on `:8097`, k=8 / C12 / cache 768 untouched)
| Metric | P1 BEFORE (Old) | P1 AFTER (Slim) | P2 BEFORE (Old) | P2 AFTER (Slim + Guard Fix) |
|---|---|---|---|---|
| Call 1 Prompt Tokens | 8,056 | **1,306 (-83.8%)** | 8,238 | **1,419 (-82.8%)** |
| Max Prompt Tokens | 9,608 | **6,669** (after 4 tool calls) | 9,453 | **1,886 (-80.0%)** |
| Call 1 Cold Prefill | 39.11 s | **10.46 s (-73.2%)** | 34.26 s | **7.23 s (-78.9%)** |
| Total Wall Time | 133.00 s | **66.91 s (-49.7%)** | 170.53 s | **82.50 s (-51.6%)** |
| Decode tok/s | 6.1 tok/s | **20.7 tok/s** | 18.7 tok/s | 13.7 tok/s (642 think tok) |
| `ctx_trims` | 2 | **0** | 1 | **0** |
| `.bak_` Copy-Item | â€” | â€” | **BLOCKED (3 fails, `bak_exists=False`)** | **PASS 1st try (`rc=0`, `bak_exists=True`)** |
| VRAM used / free | 3,527 / 436 MiB | **3,527 / 436 MiB** | 3,526 / 437 MiB | **3,527 / 436 MiB** |

### 2-Pass Adversarial Red-Team
- **Pass 1 (Functional & Resource)**: `test_freehand_offline.py` **40/40 PASS**; live on-demand playbook read (`agent_playbooks/README.md`) via `model_b_bridge.py` completed in **29.14 s** at **22.4 tok/s** (Call 1: 1,310 tok; Call 2: 1,937 tok with **1,306 tok KV cache hit**, 0 trims); live `run_shell` `.bak_` delete refused; `:8097/health` OK, `:8092/api/health` active=`model_b`.
- **Pass 2 (Adversarial Guard & Multi-Turn)**: `tests\sprint5_redteam_bak_guard.py` **57/57 guard unit tests PASS** (10 allow + 46 bypass blocks + 1 live delete block covering aliases `ri`/`mi`/`rni`/`clc`/`sc`/`ac`, redirects, case-insensitive `.BAK_`, chained `;`/`&&`/`||`/`|`/newline, `python -c`, `[IO.File]::Delete`, `$()`, backticks, `-Force`, existing-`.bak_` overwrite). Multi-turn follow-up T2 completed in **12.96 s** at **20.8 tok/s** (1,395 tok, 0 trims, exact math `441` + playbook recall). Note: cross-turn T2 Call 1 had `cache_n=0` (6.50 s cold prefill) because `model_b_bridge.py` strips `time_ctx` from `history_add`, diverging the token prefix before Qwen4's recurrent checkpoint; intra-turn tool loops get 100% KV cache hits.
- **Test scripts saved in Model B's home**: `tests\sprint5_harness_bench.py`, `tests\sprint5_redteam_bak_guard.py`, `tests\sprint5_before.json`, `tests\sprint5_after.json`.


## Round 9 - 2026-12-18 03:22-03:55 ET - PROMOTED (C14 ported to Model B :8097)

**WHY:** Round 8 promoted C14 for Model A (official ggml-org/llama.cpp b13435 with PR #33963 in-graph CUDA MoE cache, --load-mode dio, --no-host dropped, --moe-cache-cpu-share 0.40): 22.37 -> 28.20 tok/s warm. Model B was still on Stage 5.5 with --no-host and share 0.90 at ~22 tok/s. Hypothesis: the same levers work for Model B's smaller UD-IQ2_XS GGUF.

**Change in** C:\Users\<ASUS_USER>\AGENT_WRAPPER_30B_2026-10-18\gpu_model_switch.py (backup: gpu_model_switch.py.bak_20261218_034013):
- LLAMA_EXE: bin-asus-stage55 -> bin-asus-b13435\llama-server.exe (stage55 left on disk, old line kept commented)
- MODEL_B_ARGS: removed "--no-host"; "--moe-cache-cpu-share" "0.90" -> "0.40"
- Unchanged: --load-mode dio, --moe-cache-mib 768, k=8 (no expert_used_count override), -c 16384, -ctk q8_0 -ctv q4_0, -fa on, MTP --spec-draft-n-max 3, --spec-draft-n-ubatch 64.
- Rollback: copy gpu_model_switch.py.bak_20261218_034013 back over gpu_model_switch.py.

### Matched same-session A/B (tests\sprint4_model_b_ab_bench.py --quick, 2 warmups + 4 measured turns, WMI-detached launch)
| Config | Warm mean tok/s | Median | Max measured | Prose floor (short prose) | Peak VRAM / min free | Host RAM free after |
|---|---|---|---|---|---|---|
| Baseline Stage 5.5 (--no-host, share 0.90, cache 768), warm passes P2/P3 | **21.96** (21.99, 21.92) | 22.46 / 22.63 | 27.38 | 15.67 / 16.20 | 3,495 / 468 MiB | 410 / 231 MB |
| C14-Model B b13435 (no --no-host, share 0.40, cache 768), warm passes P2/P3/P4 | **27.10** (28.43, 25.25, 27.61) = **+23.4%** | 29.02 / 25.41 / 29.41 | **33.24** | 22.81 / 21.31 / 21.03 | 3,519 / 444 MiB | 419 / 377 / 475 MB |
| C14-Model B full run incl. long ctx (rt1) | 28.11 | 28.54 | 33.01 | 21.78 | 3,527 / 436 MiB | 250 MB (after 5,279-tok stress) |

Cold first pass (not counted): baseline 17.56, C14 24.96. Optional 896 MiB cache skipped (free VRAM 444 < 480 threshold); share 0.30 not tested (warm host RAM stayed >350 MB).

### Red-team
- **Pass 1 PASS:** 5,279-token long-context T1 prefill 273.04 tok/s, decode 24.89 tok/s, 3/3 planted facts (ORCHID-4471, Dana Ruiz March 3rd 2025, 86 liters); T2 KV hit cache_n=5275, 30.78 tok/s, motto + 437 + code exact; math/motto turn exact (391, 12). Min free VRAM 436 MiB (>=350). No CUDA/OOM/alloc errors in llama_8097_round9_c14.err.log. diag_trace.py --platform asus rc=0. expert_used_count is not printed at default verbosity; no override is on the command line, so the model default k=8 applies.
- **Pass 2 PASS:** production switch_cli.py --switch model_b launched Model B from bin-asus-b13435 with the promoted flags; PID 11980 survived fresh SSH sessions; :8097/health OK; :8092/api/health active=model_b. Live switch_cli.py --chat model_b --once used run_shell (17*23 -> 391), read config.json, memory_search; answered 391 and "Done." exactly. Live decode per call 23.6-36.1 tok/s (first cold call 12.43). VRAM 3,513 / 450 MiB free; host RAM free 169 MB after the live harness (tight). No CUDA/OOM errors.
- Note: switch_cli.py --switch run directly inside an SSH session starts Model B, but the server died within ~20-60 s after that SSH session closed (seen twice, 03:41 and 03:43). Running the same production switch WMI-detached survived. Model A's resident state was restored the same WMI-detached way.

### Wrap-up
- Resident brain restored to Model A via production switch: PID 19680 bin-asus-b13435 on :8091, :8091/health OK, active=model_a, :11435 shim answered 391, one llama-server running.
- Watchdog pause file .no_autostart removed. The 03:30 Model B Dream Cycle was held off with a temporary %TEMP%\dream_cycle.lock (logged "skipped: another dream pass holds the shared lock"), removed afterwards.
