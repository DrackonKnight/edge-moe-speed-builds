# neo_mlx_engine (2026-12-12)
Native MLX engine for Neo 4B agent on the MacBook Neo (A18 Pro, 8 GB).
- Qwen3.5-4B-heretic-2.0-MLX-4bit/ = p-e-w/Qwen3.5-4B-heretic-2.0 (official Heretic 2.0 bf16 safetensors), converted ON THE NEO with
  mlx_lm convert -q --q-bits 4 --q-group-size 64 (4.503 bits/weight, text-only, 2.37 GB).
  WHY self-converted: no community MLX 4-bit of Heretic 2.0 exists (TheCluster's builds are of coder3101's earlier Heretic, a different model).
  Source verification 2026-12-12: both safetensors shards + tokenizer.json SHA-256 == Hugging Face LFS oids == author's reproduce/SHA256SUMS.txt;
  chat_template.jinja byte-identical to the one embedded in the already-scanned GGUF; no .py/.pkl/.bin files; no URLs in configs.
- venv/ = mlx-lm env (versions in requirements_pinned.txt). Start/stop: ~/neo_obsidian_ui/start_qwen35_4b_mlx_8090.sh
