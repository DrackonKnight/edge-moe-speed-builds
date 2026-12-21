# Edge MoE Speed Builds

> **Work in progress — ongoing.** This code is actively being built and tested on live hardware; some bugs may exist. See `KNOWN_BUGS_20261218.md` for measured issues. Do not treat older launchers/settings as final.


This repository holds the launchers, engine wrappers, agent harnesses, benchmarks and measurement notes built to run large local AI models quickly on three everyday consumer devices: an ASUS laptop with a 4 GB graphics card, an 8 GB MacBook Neo, and a Galaxy S26 Ultra phone.

### Companion Repositories
- **C++17 Portable Neural KV Continuity (4 GB VRAM, 128K Context, In-Place FWHT):** [DrackonKnight/Omega-Continuity](https://github.com/DrackonKnight/Omega-Continuity)
- **Zero-Backprop Cross-Family KV Cache Transfer (Standalone Whitepaper + Benchmarks):** [DrackonKnight/zero-backprop-cross-family-kv](https://github.com/DrackonKnight/zero-backprop-cross-family-kv)
- **LLM ECU & Dyno (Telemetry, OBD-II Watchdog, Surgical MoE Quantization Showcase):** [DrackonKnight/llm-ecu-dyno](https://github.com/DrackonKnight/llm-ecu-dyno)
- **Model A Hybrid 2-Bit/3-Bit GGUF Weights (Hugging Face):** [DrackonKnight/Qwen4-35B-A3B-Hybrid-IQ2_XXS-IQ3-GGUF](https://huggingface.co/DrackonKnight/Qwen4-35B-A3B-Hybrid-IQ2_XXS-IQ3-GGUF)

## Start here

### Which folder matches which hardware

| Folder | Hardware | What runs there |
|---|---|---|
| [`asus-rtx3050ti/`](asus-rtx3050ti/) | ASUS laptop, Windows, NVIDIA RTX 3050 Ti Laptop GPU with 4 GB VRAM, 16 GB RAM, 6-core CPU | Two Qwen4-35B-A3B (35-billion-parameter Mixture-of-Experts) assistants, **Model A** and **Model B**, on `llama-server`. Only one of them is loaded at a time because they share the 4 GB GPU. |
| [`macbook-neo/`](macbook-neo/) | MacBook Neo, Apple A18 Pro, 8 GB unified memory | A Qwen3.5-4B model with a Qwen3.5-0.8B draft model, on Apple's MLX runtime, with speculative decoding. |
| [`galaxy-s26-ultra/`](galaxy-s26-ultra/) | Samsung Galaxy S26 Ultra, Snapdragon 8 Elite Gen 5, Hexagon NPU, 12 GB RAM | **Mobile chat UI**, the phone assistant (web chat UI plus the MobiInfer runtime), and a from-scratch C engine for Qwen4 on the phone's Hexagon chip. |
| [`shared/`](shared/) | All devices | The full overnight measurement log, the credits ledger, a scouting report, and the packaging scripts. |

Labels used in the files: **Model A** is the coding-oriented Qwen4-35B-A3B assistant on port 8091 and **Model B** is the agent-oriented abliterated Qwen4-35B-A3B assistant on port 8097, both on the ASUS laptop. **Mobile chat UI** is the phone's web chat interface. Code comments and notes refer to Kenneth Lanham III as *the owner*. Placeholders such as `<ASUS_USER>`, `<NEO_USER>`, `<ASUS_HOST>` and `<PHONE_HOST>` replace local account names and network addresses; put your own values there.

### 3-step quick start per device

Model weights are **not** included. See [MODELS.md](MODELS.md) for where each model comes from and its recorded SHA-256.

**ASUS laptop (Model A / Model B)**
1. Install the official `ggml-org/llama.cpp` release **b13435** (Windows CUDA 12.4 build) and download the Model A and Model B GGUF files listed in MODELS.md.
2. Edit the paths in `asus-rtx3050ti/model-a-35b-coder/run_hybridA_8091.cmd` (Model A) or `asus-rtx3050ti/model-b-35b-agent/tests/round9_launch_c14.cmd` (Model B) so they point to your llama-server and model files.
3. Start the launcher, check `http://127.0.0.1:8091/health` (Model A) or `:8097/health` (Model B), then measure with `asus-rtx3050ti/model-a-35b-coder/tests/sprint3_ab_bench.py` or `asus-rtx3050ti/model-b-35b-agent/tests/sprint4_model_b_ab_bench.py`.

**MacBook Neo**
1. Create a Python environment with the pinned versions in `macbook-neo/engine/requirements_pinned.txt` (MLX and mlx-lm).
2. Download or convert the Qwen3.5-4B target model and the Qwen3.5-0.8B draft model (see MODELS.md), and put the three engine files from `macbook-neo/engine/` together.
3. Run `start_qwen35_4b_mlx_8090.sh start`, check `http://127.0.0.1:8090/health`, and measure with `macbook-neo/engine/bench_spec_prefix_20261217.py`.

**Galaxy S26 Ultra**
1. Read `galaxy-s26-ultra/README.md`. The phone was offline when this repository was published, so the phone files are copies taken from the MacBook Neo and the build workspace, and the Android app (APK) project itself is not included.
2. For the chat UI, `galaxy-s26-ultra/phone_ui/phone_ui.py` serves the phone's web interface on port 8092 and talks to the model runtime on port 8090.
3. For the from-scratch Hexagon engine, build with `galaxy-s26-ultra/qwen4_s26u_engine/tools/build_s26u.sh` and run its tests with `python3 -m unittest discover -s tests`.

### Results (measured on the actual devices)

Every number below comes from the measurement log in [`shared/OVERNIGHT_SPRINT_LOG.md`](shared/OVERNIGHT_SPRINT_LOG.md). "Warm" means the measurement turns that follow two warm-up turns. Nothing here was measured on borrowed or rented hardware.

| Device | Model | Speed (tok/s) | Conditions |
|---|---|---|---|
| ASUS laptop, RTX 3050 Ti 4 GB, 16 GB RAM | Model A: Qwen4-35B-A3B "hybrid-A" GGUF (`23.963 GB` on disk), all 8 experts active per token (k=8) | **29.06 warm bare-engine mean** decode (**~23.5 median** sustained 12-turn growing history, `17.42–26.46` range); `292.7 tok/s` 5.7k-token prefill; zero WDDM spill | Promoted **C15** (`llama.cpp b13435`): `-ngl 99 -cmoe`, per-layer/token embeddings on CPU, `--load-mode dio --lazy-mode on`, `--moe-cache-mib 960 --moe-cache-cpu-share 0.40`, `16,384` ctx, `q8_0/q4_0` KV, MTP-3 (`--spec-draft-n-max 3 --spec-draft-n-ubatch 96`), `--no-mmproj-offload`, strict thinking-off. `~362–441 MiB` VRAM free (`~1,731 MiB` dense + `960 MiB` hot-expert shelf + `~132 MiB` KV + `~674 MiB` workspace). |
| ASUS laptop, RTX 3050 Ti 4 GB, 16 GB RAM | Model B: abliterated Qwen4-35B-A3B **ECU-Guided Surgical Hybrid** GGUF (`23.756 GB` single file, `-718 MB` vs. 2-shard `UD-IQ2_XS`), k=8 | **29.32–30.12 full-harness mean** decode (**39.31 peak** across 48 consecutive tool-calling turns up to 12.6k ctx); **270.5–307.8 tok/s** mean prefill (`334.4` peak); **`89.31%` KV prefix reuse** (up from `16.4%`) | Promoted **2026-12-20** (`llama.cpp b13435`): `--moe-cache-mib 832 --spec-draft-n-ubatch 96`, surgical precision map (protected outer `L0–L5`/`L33–L40`, loud spikes `L10,L14,L22,L25`, all `ffn_down_exps`/`shexp`/`hc_*`; compressed 46 quiet middle `ffn_gate/up_exps` to `IQ2_XXS`), static prefix-cache head, strict thinking-off. **`377 MiB` boot / `295 MiB` post-stress VRAM free** (zero OOMs, zero crashes). |
| MacBook Neo, A18 Pro, 8 GB | Qwen3.5-4B (Heretic 2.0, MLX 4-bit) + Qwen3.5-0.8B draft model | **21.54–33.06** decode: 23.93 average greedy (peak 33.06 on JSON output), 21.54 average at temperature 0.6 (peak 27.97) | Speculative decoding with prefix-cache checkpointing, MLX. Server memory 1.84–1.93 GB. Free-form prose is slower: 16.30 greedy / 15.67 at temperature 0.6. Warm time to first token on a repeated 2.1k-token system prompt: 0.486 s. Quality check 5/5. |
| Galaxy S26 Ultra | Mobile chat UI chat (model runtime on the phone) | **4.48 end to end**, first (cold) turn; 5.44 on the warm second turn | End-to-end speed through the phone web UI (`:8092/api/chat`), including prompt processing and UI overhead, so it is lower than raw decode speed. Up from 3.66 cold (+22.4%) after slimming the system prompt. A long 600-token answer completed in 112.31 s where it previously timed out. |

Earlier steps for Model A and Model B, and the settings that were tried and rejected, are in the log and in each model's `ARCHITECTURE_AND_SPEED_MAP.md`.

### Glossary

| Term | Meaning |
|---|---|
| **tok/s** | Tokens per second. A token is a piece of a word. Decode tok/s is how fast the model writes its answer. |
| **End-to-end tok/s** | Answer tokens divided by the whole wall-clock time of a chat turn, including prompt processing and UI overhead. |
| **Warm / cold** | Warm: the model and its caches are already loaded from earlier turns. Cold: the first turn, which also has to process the prompt from scratch. |
| **TTFT** | Time to first token: how long until the answer starts. |
| **Prefill** | Processing the input prompt before generating the answer. |
| **MoE** | Mixture of Experts. The model has many expert sub-networks but uses only a few per token. Qwen4-35B-A3B has 35B parameters in total but activates about 3B per token. |
| **k=8** | The number of experts used per token. Keeping all 8 keeps full quality; it is not reduced for speed. |
| **MoE expert cache (`--moe-cache-mib`)** | A GPU memory cache of the most-used experts, so they do not have to be fetched from system RAM each time. |
| **`--moe-cache-cpu-share`** | Fraction of expert-cache misses handled by the CPU in parallel with the GPU. |
| **MTP** | Multi-Token Prediction. The model drafts a few next tokens and checks them in one pass (a form of speculative decoding). |
| **Speculative decoding** | A small, fast draft model (or draft head) guesses upcoming tokens and the main model verifies them, producing the same kind of output faster when guesses are accepted. |
| **ubatch / `--spec-draft-n-ubatch`** | Micro-batch size: how many tokens are processed together in one GPU pass. |
| **KV cache** | Stored attention keys and values from earlier tokens, so they are not recomputed. `q8_0`/`q4_0` are compressed formats that save memory. |
| **Prefix cache** | Reusing the KV cache of a prompt prefix (such as the system prompt) on later turns. |
| **Context (`-c`)** | Maximum number of tokens the model can keep in view at once. |
| **GGUF** | The model file format used by llama.cpp. **MLX** is Apple's machine-learning runtime for Apple Silicon. |
| **Quantization (4-bit, IQ2_XS, etc.)** | Storing model weights with fewer bits to save memory, with some loss of precision. |
| **VRAM / RAM** | Graphics-card memory / system memory. |
| **Harness** | The program around the model that builds its prompt, gives it tools, and manages memory and safety checks. |
| **Red-team pass** | A deliberate attempt to break a change (long prompts, bad inputs, restarts) before accepting it. |
| **"Round 1" to "Round 9"** | The numbered sessions of the overnight speed work on December 17–18, 2026, recorded in the log. |
| **"C12", "C14", "C15"** | Labels for specific launch configurations of the ASUS models. **C15** (`960 MiB` Model A / `832 MiB` Model B, `16,384` ctx, MTP-3, strict thinking-off, reactive hot-expert cache with no speculative prefetch) is the current promoted configuration as of 2026-12-19. |
| **`.bak_YYYYMMDD_HHMMSS`** | A timestamped backup made before editing a file. Backup files are not included in this repository. |

## Repository layout

```text
asus-rtx3050ti/
  model-a-35b-coder/  Model A's launcher, agent harness, config, speed map, benchmarks
  model-b-35b-agent/  Model B's agent harness, Freehand slim-prompt mode, shell safety guard, playbooks, benchmarks
  engine/     gpu_model_switch.py: switches the single GPU between Model A and Model B
  packages/   earlier per-device speed packages (VRAM diet; llama.cpp PR #33963 plan)
macbook-neo/
  engine/     MLX server wrapper, speculative decoding + prefix cache, start script, benchmarks, speed maps
  harness/    diagnostic red-team script
  packages/   Neo speed packages (3-stream NVMe/Metal prefetch test; smol-metal deployment wrapper)
galaxy-s26-ultra/
  phone_ui/   Mobile chat UI web chat UI source (snapshot from the MacBook Neo)
  mobi-serve.cpp  env bridge exposing MobiInfer runtime knobs
  qwen4_s26u_engine/  from-scratch C11 + Hexagon engine source, tools and tests
  packages/   phone tuning packages
shared/       measurement log, credits, scout report, packaging pipeline
```

## What is not included

- Model weights (GGUF, safetensors). See [MODELS.md](MODELS.md).
- Upstream binaries such as llama.cpp builds. Download them from the upstream projects credited in [CREDITS.md](CREDITS.md).
- Backup files, chat histories, memories, personal data, and secrets. Local account names and network addresses are replaced with placeholders.

## License

The original work in this repository is released under the **PolyForm Noncommercial License 1.0.0** (see [LICENSE](LICENSE)). You may read, study, and use it for personal, research and other non-commercial purposes. Commercial use requires written permission. Kenneth Lanham III keeps all rights, including the right to sell or commercially license this work himself. Third-party code keeps its own upstream license; see [CREDITS.md](CREDITS.md).

## Authorship record

[MANIFEST.sha256](MANIFEST.sha256) lists the SHA-256 of every file in this repository as published on December 18, 2026.
