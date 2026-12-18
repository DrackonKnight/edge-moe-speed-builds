# MacBook Neo builds

## What this is

The MLX engine setup for a Qwen3.5-4B model on a MacBook Neo (Apple A18 Pro, 8 GB unified memory). A smaller Qwen3.5-0.8B model drafts tokens and the 4B model verifies them (speculative decoding). The main speed work fixed the prefix cache so a repeated system prompt is reused instead of reprocessed.

## Contents

- `engine/mlx_lm_fast_server.py` — thin wrapper around `mlx_lm.server`: removes a per-token synchronization, turns on speculative decoding when `--draft-model` is given, caps the MLX Metal buffer cache for 8 GB Macs, and saves slot caches in the background.
- `engine/mlx_qwen35_spec.py` — speculative decoding for Qwen3.5 hybrid models, with rewindable checkpoints and prefix-cache segment checkpointing.
- `engine/start_qwen35_4b_mlx_8090.sh` — start/stop/status script for port 8090. It refuses to start if another model server is already running.
- `engine/bench_spec_prefix_20261217.py` — benchmark for decode speed and warm time to first token.
- `engine/diag_trace.py` — read-only diagnostic for the local AI services.
- `engine/requirements_pinned.txt` — pinned Python package versions.
- `engine/ARCHITECTURE_AND_SPEED_MAP.engine.md`, `engine/ARCHITECTURE_AND_SPEED_MAP.agent_home.md` — notes on each change and why.
- `harness/jhs262_rt_diag.py` — red-team checks for the diagnostic.
- `NEO_4B_RAW_SPEED_REPORT.md` — earlier measurement of speculative decoding before the prefix-cache fix.
- `packages/` — a 3-stream NVMe/Metal prefetch micro-test and a deployment wrapper for the third-party `smol-metal` engine.

## How to run

1. Create a Python virtual environment and install the versions in `engine/requirements_pinned.txt`.
2. Get the 4B target model and 0.8B draft model (see [../MODELS.md](../MODELS.md)) and place them where the start script expects, or set `MLX_MODEL` and `MLX_DRAFT_MODEL`.
3. Run `./engine/start_qwen35_4b_mlx_8090.sh start`, then check `http://127.0.0.1:8090/health`. The start script expects the virtual environment at `$HOME/neo_mlx_engine/venv`; adjust `PY=` if yours is elsewhere.

## What to expect

- **21.54–33.06 tok/s** decode: 23.93 average greedy (peak 33.06 on JSON output), 21.54 average at temperature 0.6.
- Free-form prose: 16.30 tok/s greedy, 15.67 at temperature 0.6.
- Warm time to first token on a repeated 2.1k-token system prompt: 0.486 s (it was 20.5 s before the prefix-cache fix).
- Server memory about 1.84–1.93 GB.
