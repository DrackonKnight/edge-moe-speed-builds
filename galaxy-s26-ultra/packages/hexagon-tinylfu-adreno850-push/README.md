# Galaxy S26 Ultra — Hexagon W-TinyLFU + Tier-2 RAM + Adreno 850 Tri-Processor Push

- **Device:** `galaxy-s26-ultra` (Snapdragon 8 Elite Gen 5: 2P @ 4.74 GHz + 6P @ 3.63 GHz Oryon, Hexagon v81 NPU, Adreno 850 GPU)
- **Package Slug:** `hexagon-tinylfu-adreno850-push`
- **Status:** `in-progress` (Active speed push building on promoted `W48_D4`)

## What Was Tried
1. Profiled live `W48_D4` decode on the S26 Ultra: found Android's `cpuset=/moderate` masks out both 4.74 GHz Prime cores (`cpu6-7`) and `cpu2-3` for detached Termux processes, and confirmed ~94% of decode time sits in target verify + MoE UFS misses + Hexagon HTP.
2. Discovered official MobiInfer v0.4.10 runtime knobs (`debug.mobiinfer.moe_evict=lfu`, `hex_opfusion`, `hmx_smallm_pipe`, `qwen4_ple_hoist`, `qwen4_ple_prefetch`, `q4_dsp_profile`).
3. Fed four proven GitHub architectures (`hexagon-qwen4`, `hexqwen`, `llama.cpp` PR #30181 Adreno 850 dp4a MoE kernels, PR #22301) directly into the live S26 speed run.

## Why
Mobile chat UI's Adreno 850 GPU sits idle during `mobi-serve` decode while pure LRU eviction lets one-hit experts evict hot experts out of the 48-slot DMA-BUF cache. Combining LFU/W-TinyLFU + Tier-2 LPDDR5X cache + overlapped `shared_expert` + 50/50 `lm_head` split + Adreno 850 concurrency targets **16–22+ tok/s** at full `k = 8`.

## Exact Current State
- **Active:** Building and profiling isolated test binary on S26 Ultra with `debug.mobiinfer.*` env bridge and ms-level HTP/IO profiling.
- **Rollback:** Live `:8090` (`W48_D4`) is completely untouched until a candidate beats `W48_D4` and passes 2 red-team passes.

## How to Reproduce / Deploy
```bash
./reproduce.sh
```

## Credits & Attribution
- **afsozer (`hexagon-qwen4`):** https://github.com/afsozer/hexagon-qwen4 — Zero-cost overlapped `shared_expert`, 50/50 row-split `lm_head`, 2-hit W-TinyLFU + Tier-2 RAM cache.
- **MrOplus (`hexqwen`):** https://github.com/MrOplus/hexqwen — Hexagon + Adreno heterogeneous routed-expert concurrency.
- **ggml-org / `llama.cpp` PR #30181 & PR #22301 authors (MIT):** https://github.com/ggml-org/llama.cpp/pull/30181 — Adreno 850 OpenCL dp4a & MxFP4 MoE kernels.
- **OpenBMB / MobiInfer Team:** Official MobiInfer v0.4.10 runtime knobs.
- **Project Modifications (Kenneth Lanham III):** S26 Ultra `cpuset=/moderate` discovery, isolated profiling harness, and live benchmarking.
