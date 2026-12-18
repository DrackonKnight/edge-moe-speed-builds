# Master Credits & Attribution Ledger

> **Standing Attribution Policy (Kenneth Lanham III, 2026-12-17):** Every open-source author, repository, pull request, research paper, and contributor whose code, weights, or ideas are used, adapted, or mixed with original code MUST receive explicit, visible credit here and inside every individual package (`README.md` + `manifest.json`). Never ship uncredited work, and always clearly distinguish upstream contributions from this project's own modifications.

---

## 1. Upstream Open-Source Projects, PRs & Research

| Project / Author | Repository / Link | License | What Is Used / Adapted | Used In Packages |
|---|---|---|---|---|
| **hyperionaidev (`smol-metal`)** | https://github.com/hyperionaidev/smol-metal | Upstream repo license (verify at clone) | Native Apple Silicon Qwen4-35B-A3B engine using `MTLIOCommandQueue -> MTLSharedEvent -> GPU`, Aged-LFU RAM+SSD `ExpertCache`, zero-RAM Engram/PLE `pread`, 4-P-core NEON/SDOT + AMX LM-head | `macbook-neo/smol-metal-qwen4-35b` |
| **ggml-org / Georgi Gerganov & `llama.cpp` contributors** | https://github.com/ggml-org/llama.cpp | MIT | Core `llama-server` / `ggml` inference engine, CUDA/Metal/OpenCL backends, `docs/moe-cache.md`, MTP speculative decoding | `asus-rtx3050ti/*`, `macbook-neo/smol-metal-qwen4-35b`, `galaxy-s26-ultra/*` |
| **`llama.cpp` PR #33963 authors** | https://github.com/ggml-org/llama.cpp/pull/33963 | MIT | In-graph CUDA MoE expert cache (`ggml_internal_cache_assign/fill/book`) eliminating per-layer host syncs for ubatches <= 8 + parallel `--moe-cache-cpu-share` | `asus-rtx3050ti/llama-cpp-pr33963-ingraph-moe-cache` |
| **`llama.cpp` PR #30594 authors** | https://github.com/ggml-org/llama.cpp/pull/30594 | MIT | Hybrid zero-upload + profiled MoE cache (`--moe-cache-profile`, `--moe-cache-hybrid` CUDA mailbox) | `asus-rtx3050ti/llama-cpp-pr33963-ingraph-moe-cache` |
| **`llama.cpp` PR #30181 (`wanghqc` / Qualcomm)** | https://github.com/ggml-org/llama.cpp/pull/30181 (commit `a99f6ebd`) | MIT | Adreno 840/850 OpenCL float4 two-rows-per-lane dp4a MoE GEMM/GEMV kernels (`GGML_OPENCL_ADRENO_E17_QUIRKS`) | `galaxy-s26-ultra/hexagon-tinylfu-adreno850-push` |
| **`llama.cpp` PR #22301 authors** | https://github.com/ggml-org/llama.cpp/pull/22301 | MIT | Adreno MoE MxFP4 kernel design & mobile GPU MoE benchmarks | `galaxy-s26-ultra/hexagon-tinylfu-adreno850-push` |
| **`llama.cpp` PR #26283 authors** | https://github.com/ggml-org/llama.cpp/pull/26283 | MIT | Model-free Suffix Decoding (`--spec-type suffix`) for zero-VRAM speculative draft acceleration on coding/agentic loops | `asus-rtx3050ti/llama-cpp-pr33963-ingraph-moe-cache` |
| **Alpaslan Fatih Sozer (`afsozer/hexagon-qwen4`)** | https://github.com/afsozer/hexagon-qwen4 (commit `36a88451`) | MIT | Bare-metal LLVM Hexagon v79 HVX-128B Qwen4-35B-A3B engine: zero-cost overlapped `shared_expert`, 50/50 row-split `lm_head`, 2-hit W-TinyLFU + elastic Tier-2 host-RAM cache, DFlash2/MTP (`src/qwen4_engine.c`, `src/qwen4_skel.c`) | `galaxy-s26-ultra/hexagon-tinylfu-adreno850-push` |
| **DivByZero (`MrOplus/hexqwen`)** | https://github.com/MrOplus/hexqwen (commit `6f9a7b0b`) | Upstream repo (no LICENSE file in repo) | Heterogeneous Snapdragon CPU + Hexagon NPU + Adreno Vulkan GPU routed-expert concurrency architecture (`gpu/shaders/*.comp`, `npu/`, `src/expert_cache.c`) and mobile MTP flash-miss analysis | `galaxy-s26-ultra/hexagon-tinylfu-adreno850-push` |
| **ucicelos (`flashnext-hybrid`)** | https://github.com/ucicelos/flashnext-hybrid | Upstream repo license (verify at clone) | Discovery and fix for device-resident DeltaNet/PLE speculative rollback (eliminating ~125 MB PCIe state copy per draft cycle) | `asus-rtx3050ti/llama-cpp-pr33963-ingraph-moe-cache`, `galaxy-s26-ultra/hexagon-tinylfu-adreno850-push` |
| **haihengh (`finchMoE`)** | https://github.com/haihengh/finchMoE | Upstream repo license (verify at clone) | Swift + Metal 4 NVMe-streamed MoE reference design for 8 GB Apple Silicon Macs | `macbook-neo/smol-metal-qwen4-35b` |
| **NeelM0906 (`Mference`)** | https://github.com/NeelM0906/Mference | Upstream repo license (verify at clone) | Swift + Metal 4 mobile/Mac MoE streaming reference implementation | `macbook-neo/smol-metal-qwen4-35b` |
| **OpenBMB / MobiInfer team** | MobiInfer v0.4.10 (`libmobiinfer.so`, `MiniCPM47Runtime`) | Upstream runtime license | Official Snapdragon Hexagon HTP runtime & `debug.mobiinfer.*` / cache-slot / draft-depth knobs used by `mobi-serve` | `galaxy-s26-ultra/mobile-ui-w48-d4-tuning`, `galaxy-s26-ultra/hexagon-tinylfu-adreno850-push` |
| **Qwen Team (Alibaba Cloud)** | https://github.com/QwenLM | Apache-2.0 / Qwen License | Qwen4-35B-A3B and Qwen3.5 model architectures & weights | All packages |
| **Apple MLX Team** | https://github.com/ml-explore/mlx & `mlx-lm` | MIT | Apple Silicon unified-memory MLX framework, `mx.async_eval`, and Metal compute primitives | `macbook-neo/3stream-metal-nvme-prefetch`, `macbook-neo/smol-metal-qwen4-35b` |
| **arXiv:2610.34440 authors** | https://arxiv.org/abs/2610.34440 | Academic research paper | *Speculative Decoding for MoE: Expert Bytes, Kernel Bandwidth and Best Draft Length* — theory behind batch-amortizing expert loads across 4–6 verify tokens | `macbook-neo/3stream-metal-nvme-prefetch`, `asus-rtx3050ti/llama-cpp-pr33963-ingraph-moe-cache` |
| **Jake Van Clief** | "This Video Was Edited by a Folder (Any AI Can Run It)" | Conceptual workflow credit | Unix-style, filesystem-first staged handoff folder methodology adapted for the per-device packaging pipeline | Root pipeline (`pipeline/`) |

| **Shanghai Jiao Tong University IPADS-SAI (`Mobiinfer-Android` v0.4.10)** | https://github.com/IPADS-SAI/Mobiinfer-Android | Upstream repo license | Official MobiInfer Android runtime (`libmobiinfer.so`, `libllama.so`, `libggml-hexagon.so`, `libggml-htp-v81.so`, `libggml-vulkan.so`), Fast-LES-v6 + Hexagon v81 HTP + DFlash2 speculative decoding | `galaxy-s26-ultra/*` |
| **ModelScope `fengerhu1` (Qwen4-35B-A3B Hexagon Q2_K Pack)** | https://modelscope.cn/models/fengerhu1/Qwen4-35B-A3B-gguf-hexagon-q2k | Apache-2.0 | Fast-LES-v6 dense trunk (`qwen4-les-hexagon.gguf`), all-expert Q2_K imatrix `hexagon-tiled-v1` external weights, and aligned DFlash2 Q4_0 draft model | `galaxy-s26-ultra/*` |

---

| **Google Android SDK Build-Tools 35.0.0 & Android Platform 35** | https://developer.android.com/studio | Apache-2.0 | `aapt2`, `d8`, `zipalign`, `apksigner`, `android.jar` used to build and sign `MobileChatUI.apk` (`com.example.mobileui`) | `galaxy-s26-ultra/mobile-app-topapp-apk` |

## 2. Kenneth Lanham III / Project Modifications (Clearly Distinguished)

All work below is original integration by Kenneth Lanham III, benchmarking, tuning, or scripting layered on top of (never claiming authorship of) the upstream projects above:

- **Kenneth Lanham III:**
  - **Per-Device Modular Packaging Pipeline (`pipeline/*.py`):** Self-contained folder scaffolding, automated schema/secret/attribution validation, and isolated single-package GitHub & Google Drive publisher.
  - **MacBook Neo 3-Stream Metal + NVMe Prefetch Micro-Test (`bench_3stream.py`):** Original 3-slot ring buffer + `F_NOCACHE` / warm-cache benchmark on Apple A18 Pro proving 1.47x–1.62x cold speedup and +26%–44% warm 3-stream advantage over 2-stream with bit-for-bit exactness.
  - **MacBook Neo Safe Deployment Wrapper (`deploy_smol_metal_neo.sh`):** Safe `.vision_swap` watchdog pause/restore wrapper enforcing single-model-at-a-time isolation on 8 GB RAM and upstream repo/hash verification before execution.
  - **ASUS Model A C12 VRAM Diet & MTP-3 Promotion:** Real-usage checkpoint audit (87 checkpoints), VRAM budget sweep (`--moe-cache-mib 512`, `-c 12288`, MTP-3), and rollback-safe deployment.
  - **Galaxy S26 Ultra Mobile chat UI `W48_D4` Tuning & Zero-Patch Env Bridge:** DMA-BUF allocation map, non-invasive env bridge in `mobi-serve.cpp` exposing official `MiniCPM47Runtime` knobs, 9-config sweep, and 2-pass red-team verification.

---

  - **Galaxy S26 Ultra `MobileChatUI.apk` (`/top-app` Prime Core Unlock + Auto-PiP):** Single-UID native Android wrapper (`com.example.mobileui`) hosting `libmobiserve.so` (`extractNativeLibs="true"`) + dark-Obsidian fullscreen WebView (`:8092`) + automatic Picture-in-Picture telemetry HUD + `EngineForegroundService` (`specialUse`, `PARTIAL_WAKE_LOCK`, ADPF `PerformanceHintManager`, thermal/RAM guard, safe `:8090` handoff).

---

## 3. How to Add a New Credit
1. Add the upstream project/PR/author to **Section 1** of this `CREDITS.md`.
2. Add the same entry to the package's `manifest.json` under `"credits": [...]`.
3. Document it in the package's `README.md` under `## Credits & Attribution`.
4. Run `python3 pipeline/validate_package.py --all` to verify attribution passes before pushing.

## MacBook Neo Qwen3.5-4B Optimization & Vision Verification (2026-12-17)
- **Qwen Team (Alibaba Cloud)** — `Qwen3.5-4B` and `Qwen3.5-0.8B` hybrid Gated DeltaNet + Full Attention multimodal architecture, weights, and tokenizer (`https://huggingface.co/Qwen/Qwen3.5-4B`, `https://huggingface.co/Qwen/Qwen3.5-0.8B`).
- **Heretic 2.0 Abliteration Authors** — `Qwen3.5-4B-heretic-2.0` abliterated weights used as the project's refusal-free Neo base model.
- **Apple MLX Team & `mlx-lm` Contributors** — `mlx 0.32.5` and `mlx-lm 0.32.2` Metal inference kernels, `mlx_lm.convert` affine/mixed-bit/`mxfp4` quantization, quantized KV cache, and speculative decoding (`https://github.com/ml-explore/mlx`, `https://github.com/ml-explore/mlx-lm`).
- **Blaizzy & `mlx-vlm` Contributors** — `mlx-vlm` Apple Silicon multimodal vision-language runtime powering on-demand photo vision on Neo (`https://github.com/Blaizzy/mlx-vlm`).
- **`mlx-community` Contributors** — `mlx-community/Qwen3.5-0.8B-4bit` MLX 4-bit conversion tested as a speculative decoding draft candidate (`https://huggingface.co/mlx-community/Qwen3.5-0.8B-4bit`, commit `da28692b5f139cb0ec58a356b437486b7dac7462`).

## Model B Freehand Slim Prompt + Agent Playbooks / Toolbox (2026-12-17)
- **Microsoft Freehand (lean agent harness design)** — the bash-plus-editable-history agent loop idea: one shell tool with model-chosen timeouts and a file-backed conversation history the model can inspect and prune. Adapted (not copied) for Model B's `freehand_mode.py`.
- **Jake Van Clief** — folder-first, Unix-style AI workflow architecture ("This Video Was Edited by a Folder"): staged folders driven by a root Markdown index. Adapted for `C:\Users\<ASUS_USER>\agent_playbooks\README.md`.
- **Thomas Smith** — the one-agent + playbook + toolbox + proof-checklist pattern. Adapted for the agent playbooks (each ending in a Proof Checklist) and `agent_toolbox\TOOLBOX.md`.
- **Junk GPU Lab** — idea credit for the GGUF "goblin" tensor-by-tensor + chat-template diff check, implemented from scratch (stdlib) as `agent_toolbox\verify_gguf_goblin.py`; GGUF layout follows the public ggml GGUF specification (llama.cpp authors).
- **ggml / llama.cpp authors** — GGUF format and llama-server `/slots`, timings and `/tokenize` interfaces used for measurement.

- **Round 7 (2026-12-18):** tested the official `ggml-org/llama.cpp` release **b13435** (commit 0c93da0d7, Windows CUDA 12.4 prebuilt, SHA256-verified) side-by-side for Model A on ASUS; includes PR #33963 in-graph MoE cache (already credited above). Not promoted yet.


## Qwen4-35B-A3B Flash-Split Scout (2026-12-18, scouting only, nothing downloaded or loaded)
- **Shin Megami Boson (LookAtMyQuant)**: quantization compiler and MLX / CUDA / Swift runtimes, and the Qwen4-35B-A3B tiered builds including the 3.5 GB peak-RAM mobile flash splits with stock/balanced/fast router modes, the 51.9 MB 4-bit drafter and the 373.6 MB native MTP head (https://github.com/ShinMegamiBoson/lookatmyquant, MIT; models https://huggingface.co/shinmegamiboson). Scouted from the video the owner shared on 2026-12-18; findings in QWEN4_FLASH_SPLIT_SCOUT_20261218.md.
- **Maurizio "camauri" Cammalleri (Janas / Janas-LLM)**: pure-C CPU/Vulkan/Metal MoE inference engine with the JNS format, NVMe expert streaming and MTP drafts; publishes SHA-256 fingerprints for its Qwen4 JNS files (https://github.com/prabanta-dev/janas, GPL-3.0-or-later; models https://huggingface.co/prabanta-dev, weights Apache-2.0). Its lamq2jns converter builds on LookAtMyQuant packs.
- **Qwen Team (Alibaba Cloud)**: base model Qwen/Qwen4-35B-A3B (Apache-2.0) behind both projects' builds.
- **ggml-org and unsloth**: the Qwen4-35B-A3B GGUF quantizations (Q4_K_M, UD-IQ1_M) that Janas converts to JNS.
- **primaryobjects**: community Windows 11 patch notes for LookAtMyQuant's CUDA Qwen4 loader (os.pread missing on Windows), GitHub issue #23; upstream added portable reads in 0.8.7.
