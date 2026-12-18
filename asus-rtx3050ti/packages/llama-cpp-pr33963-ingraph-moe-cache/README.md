# ASUS — Mainline llama.cpp PR #33963 In-Graph CUDA MoE Cache + CPU Miss Share

- **Device:** `asus-rtx3050ti` (Windows, 4 GB RTX 3050 Ti, 16 GB RAM, AVX2 CPU)
- **Package Slug:** `llama-cpp-pr33963-ingraph-moe-cache`
- **Status:** `blueprint` (Ready to build side-by-side as soon as Model B's active upgrade wraps)

## What Was Tried
Completed a deep December 2026 GitHub/PR audit identifying `ggml-org/llama.cpp` **PR #33963** (merged Dec 9, 2026, commit >= `ade310008` / b13220+) paired with **PR #30594**, `ucicelos/flashnext-hybrid`, and **PR #26283** (Suffix Decoding) as the highest-ROI zero-lobotomy upgrade over the current `stage55` baseline (`22.4–23.7 tok/s`).

## Why
- Older `--moe-cache-mib` splits CUDA graphs and forces a host round-trip sync on every MoE layer (40 syncs/token). PR #33963 moves cache lookup/slot assignment/copy **inside the CUDA graph** for ubatches <= 8 (covering MTP-3 verification).
- **Critical Gotcha (`docs/moe-cache.md`):** In-graph cache does NOT activate with `mmap` — must pass `--load-mode none` (or `dio`) so host experts live in pinned memory.
- Adding `--moe-cache-cpu-share` runs cache-miss experts on AVX2 CPU in parallel with GPU-resident experts (proven `22.5 -> 37.7 tok/s`, 1.7x on laptop GPU).

## Exact Current State
- **Blueprint ready, not yet built on ASUS** (waiting cleanly for Model B's live upgrade to finish so the work does not contend for GPU/CPU).
- **Target:** **28–38+ tok/s** at full `k = 8` active experts within the 3.2 GB VRAM safety ceiling.
- **Rollback:** Build strictly side-by-side as `llama-server-pr33963.exe`; existing promoted `stage55` binary stays untouched.

## How to Reproduce / Deploy
```powershell
.\reproduce.ps1
```

## Credits & Attribution
- **ggml-org / `llama.cpp` PR #33963 authors (MIT):** https://github.com/ggml-org/llama.cpp/pull/33963 — In-graph CUDA MoE expert cache.
- **ggml-org / `llama.cpp` PR #30594 authors (MIT):** https://github.com/ggml-org/llama.cpp/pull/30594 — Hybrid zero-upload + profiled MoE cache.
- **ucicelos (`flashnext-hybrid`):** https://github.com/ucicelos/flashnext-hybrid — Device-resident DeltaNet/PLE speculative rollback.
- **ggml-org / `llama.cpp` PR #26283 authors (MIT):** https://github.com/ggml-org/llama.cpp/pull/26283 — Model-free Suffix Decoding.
- **Project Modifications (Kenneth Lanham III):** ASUS 4 GB VRAM sweep blueprint and side-by-side test harness.
