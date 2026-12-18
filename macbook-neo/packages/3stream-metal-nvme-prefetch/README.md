# MacBook Neo — 3-Stream Metal + Async NVMe Prefetch Micro-Test

- **Device:** `macbook-neo` (Apple A18 Pro, 8 GB Unified RAM, MLX 0.32.4)
- **Package Slug:** `3stream-metal-nvme-prefetch`
- **Status:** `verified` (Measured on live MacBook Neo on 2026-12-17)

## What Was Tried
Benchmarked 1-stream sequential vs 2-stream double-buffered vs **3-stream triple-buffered** execution (Stream 1: `mx.async_eval` Metal GPU compute, Stream 2: async NVMe `pread` into a 3-slot ring buffer, Stream 3: parallel CPU router/KV-page metadata prep) across 40 simulated MoE layers (4 MB, 8 MB, 16 MB/layer; batch=6 verify width) under both cold uncached NVMe (`F_NOCACHE=1`) and warm OS-cached (`F_NOCACHE=0`) regimes.

## Why
Before wiring a 3-slot ring buffer into a full disk-streamed 35B MoE engine on an 8 GB Mac, hard proof was needed that 3-stream actually beats 2-stream on the A18 Pro's unified memory and Apple Fabric NVMe without inflating Metal memory or altering numerical outputs.

## Exact Current State
- **Cold NVMe (`F_NOCACHE=1`):** **1.47x–1.62x** speedup over 1-stream (4 MB: `13.55 -> 21.77 tok/s`; 16 MB: `5.34 -> 8.08 tok/s`).
- **Warm / Balanced Cache (`F_NOCACHE=0`):** 3-stream beats 2-stream by **+26% to +44%** (4 MB: **55.41 tok/s at 100.0% overlap**, `1.36x` vs 2-stream; 8 MB: `19.33 tok/s`, `1.26x`; 16 MB: `10.07 tok/s`, `1.44x` where 2-stream regressed from buffer-reuse stalls).
- **Memory & Exactness:** Peak Metal `48.9 MB`, Peak RSS `177.9 MB`, `max_abs_diff = 0.00e+00`.
- **Neo Script Path:** `/Users/<NEO_USER>/neo_3stream_microtest_20261217/bench_3stream.py` (`results.json` preserved; `:8090` cleanly restored).

## How to Reproduce / Deploy
```bash
./reproduce.sh
```

## Credits & Attribution
- **Apple MLX Team (MIT):** https://github.com/ml-explore/mlx — `mx.async_eval` and Metal compute primitives.
- **arXiv:2610.34440 authors:** https://arxiv.org/abs/2610.34440 — Speculative MoE batch-amortization theory.
- **Project Modifications (Kenneth Lanham III):** Original `bench_3stream.py` benchmark, isolation protocol, and verified A18 Pro measurements.
