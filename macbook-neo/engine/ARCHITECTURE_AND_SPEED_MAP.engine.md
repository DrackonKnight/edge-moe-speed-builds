# Neo 4B agent / MacBook Neo :8090 engine - Architecture & Speed Map

Author: Kenneth Lanham III, 2026-12-17 ~9:25 PM ET. Read-only documentation: the running :8090 engine was not touched.
Every decision carries its WHY so the Neo 4B agent, the owner, or any AI picking up later can resume without hunting.

Note on paths: the Neo agent home is `~/neo_agent_home/`. The :8090 engine is shared by several Neo profiles (`~/neo_agent_home`, coder3d, qwen35_coder) through `~/neo_obsidian_ui/profiles.json`.

## 0. If you are stuck, re-read the prior work in this project FIRST (Kenneth Lanham III, 2026-12-17)
- `~/neo_agent_home/` (core.md, notes.md, memory/), `~/neo_agent_home/notes.md` and `ARCHITECTURE_MAP.md` (Dec 16 speed checks).
- `~/neo_mlx_engine/README.md` - how the heretic 4-bit model was converted and hash-verified on the Neo.
- `~/neo_obsidian_ui/` - `start_qwen35_4b_mlx_8090.sh`, `mlx_lm_fast_server.py`, `mlx_qwen35_spec.py`, `neo_vision.py`, `neo_web_ui.py`, `NOTES.md`, `logs/engine.log`.
- `~/NEO_ARCHITECTURE_MAP/00_START_HERE.md` - whole-Neo map (Dec 17 morning).
- `~/neo_moe_shootout_20261217/`, `~/neo_3stream_microtest_20261217/` - today's model comparisons.
- `~/local_master_corpus/` - offline 1-year corpus (11,111 docs / 142,281 chunks): `python3 ~/local_master_corpus/corpus_search.py "<query>" --limit 5`.
- WHY: the owner's rule - if stuck, look a lot and look at the prior work again before guessing.

## 1. Hardware
- MacBook Neo, Apple A18 Pro, **8 GB** unified memory. Only ONE model in RAM at a time. WHY: two models push weights into swap and roughly halve speed (Dec 16: FLUX left loaded dropped Neo 4B agent to ~11 tok/s).

## 2. Active engine on :8090 (verified from the live process, 21:18 ET)
| Item | Value | WHY |
|---|---|---|
| Target model | `~/neo_mlx_engine/Qwen3.5-4B-heretic-2.0-MLX-4bit-g128` (2.1 GB on disk) | Heretic 2.0 = the Neo's own brain; g128 variant. Earlier g64 build is 2.2 GB and stays on disk. |
| Draft model | `~/neo_mlx_engine/Qwen3.5-0.8B-4bit-g128-text` (407 MB on disk) | Small same-family model proposes tokens cheaply. |
| Server | `~/neo_obsidian_ui/mlx_lm_fast_server.py --draft-model ... --num-draft-tokens 5`, 127.0.0.1:8090 | Wrapper removes per-token logprob host sync, caps MLX Metal buffer cache at 128 MiB, persists slot cache. |
| Sampling | temp 0.6, top-p 0.8, top-k 20, min-p 0.01, max-tokens 1024, thinking off | Production chat settings. |
| Prompt cache | `--prompt-cache-size 1 --prompt-cache-bytes 268435456` (256 MiB; was 128 MiB before the 21:18 restart) | Keeps RAM bounded on 8 GB. |
| Vision | `neo_vision.py` uses `~/neo_mlx_engine/Qwen3.5-4B-4bit` (2.9 GB, 4-bit), on demand: stops :8090, looks, restarts :8090 | WHY: the earlier BF16 vision folder (~8.5 GB) caused out-of-memory on the 8 GB Neo. |
| Baseline before speculative decoding | ~2.46 GB steady RSS, 15.96-17.77 tok/s, 5/5 score (prior measurement) | Reference point for the speed push. |

## 3. Dec 17 speed breakthrough (in progress)
- `mlx_qwen35_spec.py`: "Exact O(1)-rewindable GatedDeltaNet checkpointing + Auto-Bypass Adaptive Speculative Decoding".
  - A custom Metal kernel `gated_delta_step_ckpt` saves the GatedDeltaNet recurrent state after every drafted token. WHY: Qwen3.5 is a hybrid model; its linear-attention state cannot be trimmed like a normal KV cache, so rejected draft tokens could not be undone cheaply. Checkpointing lets the cache rewind in O(1) via `ArraysCache.spec_trim`.
  - Adaptive draft length: grows up to 5 when all drafts are accepted, shrinks when few are, and bypasses drafting for 6 steps after 3 low-acceptance rounds. WHY: drafting costs time when the draft model disagrees (e.g. free prose), so auto-bypass avoids slowing those turns.
- Reported results: **28.44 tok/s coding**, **25.64 tok/s exact-match math**, peak RAM 3.26-3.34 GB (prior measurement earlier tonight).
- Honest check by this notes pass: a live :8090 5-test suite run 21:08-21:12 ET (terminal record on the Neo) scored **4/5** at temp 0.0 (avg 16.29 tok/s, peak 27.72) and 4/5 at temp 0.6 (avg 11.55); T4 math failed (had 2076, missing 12288). The engine was restarted at 21:13 and again at 21:18 ET. So the 28 tok/s gain is NOT yet confirmed on the live server across all five tests, and the math miss must be understood (model answer vs harness check) before calling it zero intelligence loss.
- Rollback: `MLX_DRAFT_MODEL=none start_qwen35_4b_mlx_8090.sh start`, or restore `start_qwen35_4b_mlx_8090.sh.bak_20261217_210740` / `mlx_lm_fast_server.py.bak_20261217_210740`.

## 4. Offline stack on the Neo
- `~/local_master_corpus/local_corpus.db` (11,111 docs / 142,281 chunks), `~/agent_cron/agent_cron.py` v1.0.0, `~/agent_mesh/agent_mesh.py` v1.1.0, `neo_web_ui.py` on :8092, `neo_watchdog.sh`.

## 5. 30-minute sprint targets
- Sustain **25-35+ tok/s** across coding, math AND prose, keep peak RAM **under 3.5 GB**, and keep **5/5** intelligence.
- Next: re-run the 5-test suite on the live :8090 with and without the draft model (same prompts, temp 0.0), check the T4 math miss, then tune the prose path where draft acceptance is low.

## 6. Troubleshooting
- Status: `bash ~/neo_obsidian_ui/start_qwen35_4b_mlx_8090.sh status`; log `~/neo_obsidian_ui/logs/engine.log`.
- Memory pressure: `memory_pressure`, check swap; make sure FLUX (:8144) or vision is not loaded next to :8090.
- Before any benchmark, stop other model servers so only one model touches RAM.
- Never delete `.bak_*`.

Designed for this project, by Kenneth Lanham III. Done.


## 7. Final verified result of the Dec 17 raw-speed push (2026-12-17 ~9:55 PM ET)
**Live on :8090 now: the verified NON-speculative baseline** - Qwen3.5-4B-heretic-2.0-MLX-4bit-g128 on mlx_lm_fast_server.py, prompt-cache-size 4 / 512 MiB, NO draft model. The speculative stack was tested on the live server and NOT promoted.

### Why 16-17 tok/s is near the hardware limit for single-token decode
- Apple A18 Pro, 5 GPU cores. Measured Metal bandwidth: 44.3 GB/s pure read, ~43.7 GB/s on a 4-bit matvec.
- Model weights in memory: 2.236 GB. Ceiling = 44.3 / 2.236 = ~19.8 tok/s for one token per weight read. Direct MLX reaches 18.6-18.9 tok/s = ~95% of that ceiling. WHY: decode is memory-bandwidth bound; nothing is "missing" in the single-token path.
- fold_app (PID 84098, ~/Desktop/fold_app, ~99% of one CPU core): costs only ~0.2 tok/s (18.63 vs 18.86). Left running and untouched.
- Wired-limit change: no gain (18.83 vs 18.86).

### Speculative decoding (0.8B draft) - what it did
- New: ~/neo_obsidian_ui/mlx_qwen35_spec.py adds a checkpointing Metal kernel so Qwen3.5's GatedDeltaNet state can be rewound after rejected draft tokens (stock mlx_lm refuses: ArraysCache not trimmable). Kernel matched step-by-step output exactly (max diff 0).
- Draft: ~/neo_mlx_engine/Qwen3.5-0.8B-4bit-g128-text (text-only, 400 MB). 3-bit/2-bit drafts rejected (acceptance collapsed).
- Live :8090 pure decode, greedy: T1 bugfix 37.1, T2 intervals 25.9, T3 JSON 32.9, T4 math 24.7, T5 fake flag 17.2, prose 15.0 tok/s. Avg over the 5 suite tests 27.6; with prose 25.5.
- Live :8090 pure decode, production temp 0.6 (2 reps): suite avg ~21.6-22.9, peak ~30.5; prose 13.4-15.3 (slower than baseline).
- Intelligence: 5/5 at temp 0.0 and both temp 0.6 reps, zero refusals. BUT greedy outputs were NOT identical to baseline on 3 of 5 prompts (prose, math wording, code2 wording) - answers stayed correct, but batched verification changes rounding slightly, so it is not bit-exact.
- Memory: phys_footprint peak 3.7-4.3 GB vs baseline peak ~3.0-3.9 GB. Fits, but tighter on 8 GB.

### Why it was NOT promoted
1. Prompt-prefix cache stopped working. Speculative decoding forces mlx_lm.server onto its sequential path, which never saves the system-prompt segment. A repeated ~2.1k-token prompt: speculative 20.1 s -> 20.5 s (no reuse); baseline 19-20 s cold -> 0.3-0.7 s warm. Real harness turns carry a ~2.5k-token system prompt, so every turn would pay ~20 s before the first token. WHY this matters: decode speed is only part of turn time.
2. Free prose got slower (15.0 vs 18.7 tok/s greedy).
3. Not bit-exact vs baseline.

### The 21:08-21:12 ET "4/5" math miss
- T4 at max_tokens=220 stops before printing 12288 (reproduced: 220 tokens, 2076 present, 12288 absent). With max_tokens=512 the greedy answer ends "2076 / 12288" correctly.
- At temp 0.6 the model sometimes makes its own arithmetic slip (e.g. 8192-2400-2678-1038 = 1976 -> 11264). Seen on the baseline too, so it is sampling variance, not speculative decoding.
- One later streamed-suite run on the baseline also missed T4, then passed on rerun; greedy answers are deterministic within one server.

### Live hands on the restored baseline
- search, shell (arm64), chained read->calc->write (2726), honest missing-file report: PASS.
- read_file of /tmp/neo_speed_hands/secret.txt: FAILED - the harness refused the /tmp path ("outside your Mac home folder"), read_file ok=False twice. The same read from ~/ passed. This is a harness path rule, not the engine.
- Vision swap (neo_vision.run_vision): PASS, and :8090 came back as the baseline.

### Kept fixes
- start_qwen35_4b_mlx_8090.sh restored from .bak_20261217_210740, plus one change: the "already running" pgrep now ignores ssh command lines that merely mention llama-server (they blocked every start). Spec-era version kept as .bak_20261217_214743.
- mlx_lm_fast_server.py restored from .bak_20261217_210740 (spec-era version kept as .bak_20261217_214743).
- neo_vision.py: model_procs() ignores ssh command lines (same false positive blocked vision). Backup .bak_20261217_212808.

### Next steps toward 25-35 tok/s without losing the prefix cache
- Make the sequential server path checkpoint the prompt/system segment (save cache at end of prompt) so speculative decoding keeps warm ~0.5 s turns.
- Or run speculative decoding only behind a wrapper that stores prefix checkpoints itself.
- Prose: draft acceptance is low there; keep auto-bypass, or skip drafting for open prose.

## Trace diagnostic (JHS262_TRACE_DIAG_20261217, Dec 17 ~10:05 PM ET)
- **One command:** `python3 ~/neo_agent_home/diag_trace.py` or `python3 ~/neo_mlx_engine/diag_trace.py` (same script in both folders; add `--json` for JSON).
- Collects: MLX engine `:8090/health`, UI `:8092`, memory (vm_stat, hw.memsize, swap), memory_pressure free %, load average, pmset thermal warnings, disk free, MLX/llama/UI/benchmark processes with RSS and command lines, last 40 lines of engine.log, ui.log, watchdog.log, launcher.log, recent Python/llama crash reports, and recent errors.
- WHY: the owner asked (<msg-id>) for the trace diagnostic for something going wrong on all models. Strictly read-only: it never restarts or loads :8090, so it is safe during verification/promotion runs.
- Project-wide: the same `diag_trace.py` auto-detects S26 (Termux), ASUS (Windows) and Neo (macOS). On the phone it is also `curl -s http://127.0.0.1:8092/api/diag`.
- Red-team test: `python3 ~/jhs262_stage/rt_diag.py ~/neo_agent_home/diag_trace.py`.

## 8. Sprint Round 1 PROMOTED: Speculative Decoding + Segment Prefix-Cache Checkpointing (2026-12-17 ~10:38 PM ET)
**Live on :8090 now (PROMOTED after 2-pass adversarial red-team):** `Qwen3.5-4B-heretic-2.0-MLX-4bit-g128` + `Qwen3.5-0.8B-4bit-g128-text` draft on `mlx_lm_fast_server.py` + upgraded `mlx_qwen35_spec.py`.

### What changed and WHY
1. **Segment prefix-cache checkpointing in `_serve_single` (`mlx_qwen35_spec.py`)**:
   - WHY: Stock `mlx_lm.server.ResponseGenerator._serve_single` discarded `segments`/`segment_types` from `_tokenize()`, so non-trimmable `ArraysCache` (GatedDeltaNet) models only ever cached `prompt + generated`, causing 0% prefix reuse (20.5 s every turn on a 2.1k-token system prompt).
   - FIX: Patched `_serve_single` to prefill and checkpoint `segments[:-1]` (system/context boundaries) and `prompt[:-1]` (for >=128-tok single-segment prompts) across BOTH `model_cache` and `draft_cache`, stripping transient `_batch_ckpt`/`_hist` refs before `copy.deepcopy` so `LRUPromptCache` never pins extra rewind tensors in RAM.
2. **Killed 12 s mid-turn disk-persist stall (`mlx_lm_fast_server.py`)**:
   - WHY: `_insert_with_persist` was spawning background `mx.save_safetensors` writes on EVERY turn (even 11-token user prompts), contending with MLX's internal lock and adding ~12.0 s to every TTFT.
   - FIX: Persist to `~/neo_agent_home/slot_cache` ONLY for `cache_type == "system"` with `>= 256` tokens when that hash file does not already exist on disk.
3. **Prompt cache slots (`start_qwen35_4b_mlx_8090.sh`)**:
   - Changed `--prompt-cache-size 1` -> `--prompt-cache-size 4 --prompt-cache-bytes 268435456` (256 MiB cap). WHY: size 1 caused the `assistant` insert at end-of-turn to immediately evict the `system` checkpoint.
4. **Tuned prose auto-bypass (`mlx_qwen35_spec.py`)**:
   - WHY: Earlier auto-bypass waited 3 wasted rounds at `cur_k >= 3` and only bypassed for 6 tokens before jumping back to `cur_k = 4`, slowing prose to 15.0 tok/s greedy / 13.4-15.3 @ 0.6.
   - FIX: Faster trigger (`n==0` adds +2 to `low_streak`, trigger at `>=2`), exponential backoff `8 -> 16 -> 24` tokens, probe at `cur_k=2`.

### Measured Before vs After (same MacBook Neo, single model in RAM, `~/neo_mlx_engine/bench_spec_prefix_20261217.py`)
| Metric | Non-Spec Baseline | Old Spec (unpromoted) | **New Spec + Prefix-Cache (PROMOTED)** |
|---|---|---|---|
| 5-test suite avg (temp 0.0) | ~17.5 tok/s | 25.5-27.6 tok/s | **23.93 tok/s** (peak **33.06** JSON, 23.80 bugfix, 22.64 intervals) |
| 5-test suite avg (temp 0.6) | ~17.5 tok/s | 21.6-22.9 tok/s | **21.54 tok/s** (peak **27.97** JSON, 22.25 bugfix, 20.33 intervals) |
| Free prose (temp 0.0 / 0.6) | 18.63 tok/s | 15.0 / 13.4-15.3 tok/s | **16.30 / 15.67 tok/s** |
| 2.1k-tok system prompt cold -> warm TTFT | 33.41 s -> 0.61 s | 20.1 s -> 20.5 s (BROKEN) | **21.24 s -> 0.486 s** (44x faster; multi-turn **0.647 s**; boot-restored **0.53 s**) |
| Single-segment long prompt repeat | — | no reuse | **3.54 s -> 0.229 s** (15x faster) |
| Intelligence & refusals | 5/5, 0 refusals | 5/5, 0 refusals | **5/5, 0 refusals** (tool-call `read_file` PASS, T4 `2076` & `12288` PASS) |
| Server RSS / RAM headroom | ~1.79 GB RSS | 3.7-4.3 GB footprint | **1.84-1.93 GB RSS**, 32% system memory free, zero swap thrash |

### Two-Pass Adversarial Red-Team Results
- **Pass 1 (Runtime, Prefix Cache, Edge Cases, RAM)**: PASS — fresh unseen 2.1k-tok system prompt cold 21.24 s -> warm 0.486 s -> multi-turn 0.647 s; single-seg repeat 3.54 s -> 0.229 s; `max_tokens=1`, `max_tokens=5`, `stop=['\n']`, client mid-stream disconnect + post-abort recovery all PASS; RSS 1.93 GB, 32% free.
- **Pass 2 (Live Harness, Tool Calling, Restart Recovery, `diag_trace.py`)**: PASS — OpenAI `tools` `read_file` structured `tool_calls` PASS; concise T4 math (`2076`, `12288`) PASS; `neo_web_ui :8092` HTTP 200; clean stop/start restart up in 3 s; `diag_trace.py` verdict `OK - no failure signals found.`.

### Backups & Instant Rollback
- Backups kept (never deleted): `mlx_qwen35_spec.py.bak_20261217_222500`, `mlx_lm_fast_server.py.bak_20261217_222500`, `start_qwen35_4b_mlx_8090.sh.bak_20261217_222500`.
- Instant rollback: `MLX_DRAFT_MODEL=none bash ~/neo_obsidian_ui/start_qwen35_4b_mlx_8090.sh start` (or restore `.bak_20261217_222500`).

