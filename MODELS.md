# Models used by these builds

Model weights are not stored in this repository. This table records what each build runs and the identifying details on record. Where a value was not recorded, it says so; verify hashes yourself before loading any model.

| Build | Model file / folder | Source | Revision | SHA-256 |
|---|---|---|---|---|
| ASUS, Model A | `Qwen4-35B-A3B-model-a-hybrid-A.gguf` (23,963,013,344 bytes, about 22.3 GiB) | Project hybrid quantization of Qwen4-35B-A3B (Qwen Team, Alibaba Cloud, base model Apache-2.0) | not recorded | not recorded |
| ASUS, Model B | `Qwen4-35B-A3B-abliterated-UD-IQ2_XS-00001-of-00002.gguf` (split file, 2 parts) | Abliterated Qwen4-35B-A3B, UD-IQ2_XS quantization | not recorded | not recorded |
| ASUS, both | `mmproj-Qwen4-35B-A3B-MXFP4_MOE_developer.gguf` (vision projector, kept on CPU) | Local build | not recorded | not recorded |
| MacBook Neo | `Qwen3.5-4B-heretic-2.0-MLX-4bit-g128` (target) | Converted on the MacBook Neo from `p-e-w/Qwen3.5-4B-heretic-2.0` (Heretic 2.0 abliterated weights) with `mlx_lm convert`, 4-bit, group size 128 | source revision not recorded | local `model.safetensors`: `1a32a3f8cdddffe8b54b03cf3ee584619041b5850cc231fc7018b11caea6008d` (computed 2026-12-18) |
| MacBook Neo | `Qwen3.5-0.8B-4bit-g128-text` (draft) | Local MLX 4-bit conversion of Qwen3.5-0.8B (Qwen Team) | not recorded | local `model.safetensors`: `c34056bf6d70b5d3e124531c39e170b309164bc852bcff8f5a8b2fea2197e2b4` (computed 2026-12-18) |
| Galaxy S26 Ultra | MobiInfer / Hexagon model pack used by Mobile chat UI | See `galaxy-s26-ultra/packages/` and CREDITS.md (ModelScope `fengerhu1` Hexagon Q2_K pack) | not recorded | not recorded |

## Engine binaries

- ASUS: official `ggml-org/llama.cpp` release **b13435** (commit `0c93da0d7`), Windows CUDA 12.4 build. The notes record that the downloaded zips were SHA-256 checked against the release page. Download: https://github.com/ggml-org/llama.cpp/releases/tag/b13435
- MacBook Neo: `mlx==0.32.5`, `mlx-lm==0.32.2` (see `macbook-neo/engine/requirements_pinned.txt`).
