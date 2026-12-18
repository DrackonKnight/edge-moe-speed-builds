# Credits

The full attribution ledger is [shared/CREDITS.md](shared/CREDITS.md).

## Publication of this repository (2026-12-18)
- **ggml-org / llama.cpp contributors (MIT):** the ASUS launchers run the official llama.cpp `llama-server` release b13435. The binaries are not included here; get them from https://github.com/ggml-org/llama.cpp/releases/tag/b13435.
- **Apple MLX Team & mlx-lm contributors (MIT):** `macbook-neo/engine/mlx_lm_fast_server.py` and `mlx_qwen35_spec.py` wrap and patch `mlx_lm.server` and `mlx_lm.generate` from https://github.com/ml-explore/mlx-lm. They import mlx-lm rather than bundling it.
- **Qualcomm Hexagon SDK / FastRPC:** the IDL interface definitions used by `galaxy-s26-ultra/qwen4_s26u_engine` follow Qualcomm's FastRPC conventions.
- No GPL-licensed code is included in this repository. The GPL-3.0 Janas engine listed above was only scouted, not used or copied.
