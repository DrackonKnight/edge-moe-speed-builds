# Models used by these builds

Model weights are not stored in this repository. This table records what each build runs and the identifying details on record. Where a value was not recorded, it says so; verify hashes yourself before loading any model.

| Build | Model file / folder | Source | Revision | SHA-256 |
|---|---|---|---|---|
| ASUS, Model A | `Qwen4-35B-A3B-Hybrid-IQ2_XXS-IQ3.gguf` (23,963,013,344 bytes, 22.32 GiB) | [DrackonKnight/Qwen4-35B-A3B-Hybrid-IQ2_XXS-IQ3-GGUF](https://huggingface.co/DrackonKnight/Qwen4-35B-A3B-Hybrid-IQ2_XXS-IQ3-GGUF) (hybrid 2-bit/3-bit quant, Apache-2.0 base) | main | see HF repo |
| ASUS, Model B | `Qwen4-35B-A3B-abliterated-surgical-hybrid.gguf` (`23.756 GB` single file; replaces 2-shard `24.474 GB` `UD-IQ2_XS`) | Local surgical hybrid requantization of abliterated Qwen4-35B-A3B (`-718 MB` disk, `+200 MiB` free VRAM; protects outer `L0–L5`/`L33–L40`, loud spikes `L10,L14,L22,L25`, all `ffn_down_exps`/`shexp`/`hc_*`, compresses 46 quiet middle `ffn_gate/up_exps` → `IQ2_XXS`, trims `output.weight` `Q6_K→Q5_K` & 30 `attn_qkv_gate` `Q5_K→Q4_K`) | 2026-12-20 | local build |
| ASUS, both | `mmproj-Qwen4-35B-A3B-MXFP4_MOE_developer.gguf` (vision projector, kept on CPU) | Local build | not recorded | not recorded |
| MacBook Neo | `Qwen3.5-4B-heretic-2.0-MLX-4bit-g128` (target) | Converted on the MacBook Neo from `p-e-w/Qwen3.5-4B-heretic-2.0` (Heretic 2.0 abliterated weights) with `mlx_lm convert`, 4-bit, group size 128 | source revision not recorded | local `model.safetensors`: `1a32a3f8cdddffe8b54b03cf3ee584619041b5850cc231fc7018b11caea6008d` (computed 2026-12-18) |
| MacBook Neo | `Qwen3.5-0.8B-4bit-g128-text` (draft) | Local MLX 4-bit conversion of Qwen3.5-0.8B (Qwen Team) | not recorded | local `model.safetensors`: `c34056bf6d70b5d3e124531c39e170b309164bc852bcff8f5a8b2fea2197e2b4` (computed 2026-12-18) |
| Galaxy S26 Ultra | MobiInfer / Hexagon model pack used by Mobile chat UI | See `galaxy-s26-ultra/packages/` and CREDITS.md (ModelScope `fengerhu1` Hexagon Q2_K pack) | not recorded | not recorded |

## Model A Hybrid 2-Bit / 3-Bit Quantization Recipe (`Qwen4-35B-A3B-hybrid-A`, 912 tensors, 23,963,013,344 bytes)

Derived from Unsloth's `UD-IQ2_XXS` base (`apache-2.0` upstream Qwen4-35B-A3B) with selective precision upgrades on down-projections, shared experts, hyper-connections, and attention layers so 4 GB VRAM + 16 GB RAM hosts keep 2-bit streaming speed without 2-bit reasoning collapse:

| Tensor Class | Quantization Mix (count) | Role |
|---|---|---|
| `ffn_down_exps.weight` | `IQ3_XXS` (29), `IQ2_XS` (9), `IQ2_S` (2), `Q4_K` (1) | Routed MoE down-projections (mostly 3-bit) |
| `ffn_gate_exps.weight` / `ffn_up_exps.weight` | `IQ2_XXS` (24), `IQ2_XS` (8), `IQ2_S` (8), `Q4_K` (1) each | Routed MoE gate/up projections |
| `ffn_{down,gate,up}_shexp.weight` | `Q8_0` (40), `Q4_K` (1) each | Always-active shared experts |
| `hc_{attn,ffn}_{up,down_inject}.weight` | `Q8_0` (40–41), `Q4_K` (1) | Hyper-connection stream projections |
| `attn_{q,k,v,output}.weight`, `ssm_out.weight` | `Q6_K` (10 / 30), `Q4_K` (1) | Attention & DeltaNet output projections |
| `attn_qkv_gate.weight`, `ssm_beta_alpha.weight` | `Q4_K` (30), `Q8_0` (30) | Attention/SSM gating |
| `indexer.{k,q}_proj.weight`, `ple_{key,value}.weight` | `BF16` (11 / 1) | Sparse attention indexer & PLE keys/values |
| `token_embd.weight`, `per_layer_token_embd.weight` | `IQ4_NL` (1 each, pinned CPU) | Token & per-layer embeddings |
| `output.weight` | `Q5_K` (1) | LM output head |
| Norms, routers, biases | `F32` (335), `F16` (1 `ple_conv1d`) | Full-precision routing & stability |

## Engine binaries

- ASUS: official `ggml-org/llama.cpp` release **b13435** (commit `0c93da0d7`), Windows CUDA 12.4 build. The notes record that the downloaded zips were SHA-256 checked against the release page. Download: https://github.com/ggml-org/llama.cpp/releases/tag/b13435
- MacBook Neo: `mlx==0.32.5`, `mlx-lm==0.32.2` (see `macbook-neo/engine/requirements_pinned.txt`).
