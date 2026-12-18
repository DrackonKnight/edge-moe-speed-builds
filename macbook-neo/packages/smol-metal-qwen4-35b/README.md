# MacBook Neo — Smol-Metal Zero-CPU NVMe-to-Metal Qwen4-35B-A3B Engine

- **Device:** `macbook-neo` (Apple A18 Pro, 8 GB Unified RAM, 5.33 GiB Metal working set, Apple Fabric NVMe SSD)
- **Package Slug:** `smol-metal-qwen4-35b`
- **Status:** `scaffolded` (Ready to clone, verify, and benchmark — MacBook Neo is clear)
- **Updated:** 2026-12-17

## What Was Tried
1. **Cross-ecosystem breakthrough hunt (2026-12-17):** Identified `hyperionaidev/smol-metal`, purpose-built for **Qwen4-35B-A3B (`qwen4exp`) on 8 GB Apple Silicon Macs**. On an 8 GB M1, it achieves **75.9 tok/s prefill** and **12.4 tok/s sustained decode (19.2–21.1 tok/s peak)** in just **1,208 MiB resident RAM** using Apple's native `MTLIOCommandQueue -> MTLSharedEvent -> GPU` NVMe-to-Metal streaming path.
2. **Hardware-verified 3-stream NVMe + Metal micro-test on the owner's actual MacBook Neo (2026-12-17):** Proved on the A18 Pro's Apple Fabric NVMe + Metal 4 GPU (`artifacts/3stream_microtest_summary.md`) that async NVMe prefetch overlapped with Metal compute delivers **1.47x–1.62x cold speedup** (`F_NOCACHE=1`) and **+26% to +44% over 2-stream** in OS-cached / balanced regimes (hitting **55.41 tok/s at 100% overlap** on 4 MB layers) in **< 49 MB Metal memory** with **bit-for-bit exactness (`max_abs_diff = 0.00e+00`)**.

## Why
- Naive `mmap` of an 18–22 GB Qwen4-35B-A3B GGUF on an 8 GB MacBook Neo triggers macOS Unified Memory VM pressure, evicting active Metal buffers and crashing decode below 2 tok/s in swap thrashing.
- `smol-metal` eliminates swap death completely without dropping active experts (keeps full **k = 8**):
  - Streams routed experts (~0.61–0.81 MB each) straight from NVMe to Metal GPU buffers via `MTLIOCommandQueue` with **zero CPU copy overhead**, backed by an Aged-LFU RAM+SSD `ExpertCache`.
  - Keeps Qwen4's **20.5B Engram/PLE table 100% on SSD (0 MiB wired RAM)** via 16 sparse `pread` lookups/token.
  - Runs the LM-head on P-cores (NEON/SDOT + Apple AMX) while E-cores service `IOPool`.
- Pairing `smol-metal`'s zero-CPU NVMe streaming with the verified **3-slot ring buffer + speculative verify (4–6 tokens)** is the cleanest path to **12–21+ tok/s** (and potentially **25+ tok/s** with MTP-3/suffix verify) on an 8 GB MacBook Neo.

## Exact Current State
- **MacBook Neo live server:** Resident `Qwen3.5-4B-heretic-2.0-MLX-4bit` on `127.0.0.1:8090` managed by `neo_watchdog.sh` (untouched and clean).
- **This package:** Fully scaffolded with `deploy_smol_metal_neo.sh` (safe `.vision_swap` pause/restore + single-model-at-a-time 8 GB RAM enforcement + upstream repo/commit/hash verification) and verified 3-stream A18 Pro artifacts in `artifacts/`.
- **Next resumable step:** Run `./deploy_smol_metal_neo.sh --model /path/to/Qwen4-35B-A3B.gguf` on the MacBook Neo to clone, inspect commit & license, build against local `llama.cpp`, run `smol-inspect` + `smol-check` (`--cache-mib 3584`), record real A18 Pro tok/s into `manifest.json`, and cleanly restore `:8090`.
- **Rollback:** Automatic via `trap` in `deploy_smol_metal_neo.sh` — removes `.vision_swap` so `neo_watchdog.sh` restores `:8090`. Zero modifications to existing live server files.

## How to Reproduce / Deploy
```bash
# 1. Copy this single package folder to the MacBook Neo (or pull packages/macbook-neo/smol-metal-qwen4-35b)
# 2. Run dry-run first to inspect paths, free RAM, and watchdog status without stopping :8090:
./deploy_smol_metal_neo.sh --dry-run --model /Users/<NEO_USER>/models/Qwen4-35B-A3B.gguf

# 3. Run full isolated build + benchmark (pauses :8090 cleanly via .vision_swap, verifies repo & GGUF hash, restores :8090 on exit):
./deploy_smol_metal_neo.sh --model /Users/<NEO_USER>/models/Qwen4-35B-A3B.gguf --llama-dir /Users/<NEO_USER>/llama.cpp --cache-mib 3584
```

## Credits & Attribution
- **hyperionaidev (`smol-metal`):** https://github.com/hyperionaidev/smol-metal — Upstream zero-CPU `MTLIOCommandQueue` Qwen4-35B-A3B engine, Aged-LFU `ExpertCache`, and zero-RAM Engram/PLE `pread` architecture.
- **ggml-org / `llama.cpp` contributors (MIT):** https://github.com/ggml-org/llama.cpp — GGUF format & local build dependency.
- **haihengh (`finchMoE`) & NeelM0906 (`Mference`):** https://github.com/haihengh/finchMoE & https://github.com/NeelM0906/Mference — Comparative Metal 4 NVMe-streamed MoE reference designs.
- **Apple MLX Team (MIT):** https://github.com/ml-explore/mlx — MLX framework used for the A18 Pro 3-stream micro-test.
- **Qwen Team (Alibaba Cloud):** https://github.com/QwenLM — Qwen4-35B-A3B architecture & weights.
- **Project Modifications (Kenneth Lanham III):** `deploy_smol_metal_neo.sh` (`.vision_swap` isolation, repo/hash verification, auto-rollback), A18 Pro 3-stream NVMe+Metal micro-test (`artifacts/`), and modular packaging.
