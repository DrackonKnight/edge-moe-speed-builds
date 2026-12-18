# ASUS — Model A C12 VRAM Diet & MTP-3 Promotion

- **Device:** `asus-rtx3050ti` (Windows, 4 GB RTX 3050 Ti, 16 GB RAM)
- **Package Slug:** `model-a-c12-vram-diet-mtp3`
- **Status:** `promoted` (Live on `:8091`, rollback preserved)

## What Was Tried
Audited 87 real logged Model A context checkpoints (`p50 = 6,000`), swept `--moe-cache-mib`, context budget, and MTP draft depth on `stage55` `llama-server.exe` running `Qwen4-35B-A3B-model-a-hybrid-A.gguf` with resident `mmproj` vision, and promoted the **C12** configuration (`--moe-cache-mib 512`, MTP-3).

## Why
The previous `:8091` config consumed **3,849–3,950 MiB** of the RTX 3050 Ti's 4,096 MiB VRAM, leaving only 113–158 MiB free for Windows DWM, Edge, and Model B SSH. Reclaiming ~700–800 MiB of VRAM headroom stabilizes the entire laptop while actually keeping warm tok/s strong and preserving full intelligence + resident vision.

## Exact Current State
- **Promoted & Live:** Peak VRAM **3,146–3,166 MiB** (~930+ MiB free VRAM headroom), warm decode **22.36–23.73 tok/s**, resident vision **5.01 s**, full `k = 8` active experts.
- **Rollback:** Original launcher backup preserved in Model A's `wirein` directory on ASUS.

## How to Reproduce / Deploy
```powershell
.\reproduce.ps1
```

## Credits & Attribution
- **ggml-org / `llama.cpp` contributors (MIT):** https://github.com/ggml-org/llama.cpp — `llama-server`, CUDA MoE cache, and MTP-3 speculative decoding.
- **Qwen Team (Alibaba Cloud):** https://github.com/QwenLM — Qwen4-35B-A3B model architecture.
- **Project Modifications (Kenneth Lanham III):** 87-checkpoint usage analysis, C12 sweep, vision verification, and rollback-safe deployment.
