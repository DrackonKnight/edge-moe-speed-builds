# ASUS laptop builds (Model A and Model B)

## What this is

Launchers, agent harnesses, benchmarks and notes for running two Qwen4-35B-A3B Mixture-of-Experts models on an ASUS laptop with an NVIDIA RTX 3050 Ti Laptop GPU (4 GB VRAM) and 16 GB RAM. **Model A** and **Model B** are the labels used here for the two assistants. They use different quantizations of the same model family and share one GPU, so only one is loaded at a time. The inference engine is `llama-server` from `ggml-org/llama.cpp`, release b13435.

## Contents

- `model-a-35b-coder/run_hybridA_8091.cmd` — current Model A launcher (port 8091), configuration "C14".
- `model-a-35b-coder/run_hybridA_8091_c13b.cmd` — previous Model A launcher, kept as a rollback.
- `model-a-35b-coder/start_model_a_hybridA_detached.ps1` — older helper that writes a launcher file and starts it detached through WMI. It contains an **older** configuration (stage55 build, `--no-host`), not the current one.
- `model-a-35b-coder/agent.py`, `model-a-35b-coder/config.json` — Model A's agent harness and its configuration.
- `model-a-35b-coder/tests/` — `sprint3_ab_bench.py` (decode A/B benchmark), `sprint6_model_a_slim_ab_bench.py` (harness prompt A/B), `sprint7_redteam_pass1.py` (long-prompt stress test).
- `model-b-35b-agent/agent.py`, `model-b-35b-agent/freehand_mode.py` — Model B's agent harness and its "Freehand" slim-prompt mode, which cut the first prompt from about 8,056 to 1,306 tokens.
- `model-b-35b-agent/shell_tool.py` — shell tool with a guard that allows creating timestamped backups but blocks deleting, moving or overwriting them.
- `model-b-35b-agent/launch_llama_server.ps1` — older Model B server launcher that refuses to start while other services hold the GPU.
- `model-b-35b-agent/tests/` — Model B benchmarks, the backup-guard red-team test, and the launch scripts used for the current Model B configuration.
- `model-b-35b-agent/agent_playbooks/`, `model-b-35b-agent/agent_toolbox/`, `model-b-35b-agent/freehand_tests/` — on-demand playbooks, a GGUF model-file checker, and Freehand tests.
- `engine/gpu_model_switch.py` — switches the GPU between Model A and Model B and holds Model B's production server arguments.
- `packages/` — earlier speed packages: the Model A VRAM diet and a plan for the llama.cpp in-graph MoE cache (PR #33963).
- `model-a-35b-coder/ARCHITECTURE_AND_SPEED_MAP.md`, `model-b-35b-agent/ARCHITECTURE_AND_SPEED_MAP.md` — per-model notes on every change and why it was made.

## How to run

1. Download the official llama.cpp **b13435** Windows CUDA 12.4 release from https://github.com/ggml-org/llama.cpp/releases and the model files in [../MODELS.md](../MODELS.md).
2. Replace `<ASUS_USER>` in the launch scripts with your Windows account folder name, and point the `-m` and `--mmproj` paths at your model files.
3. Start Model A with `model-a-35b-coder\run_hybridA_8091.cmd`, or start Model B detached with `model-b-35b-agent\tests\round9_wmi_launch.ps1` pointing at `round9_launch_c14.cmd`. Starting detached matters: in these tests a server started inside an SSH session died when that session closed.

The harness files expect their own home-folder layout (memory, playbooks and tools folders). They are published as the working source; some helper modules they import are not part of this repository.

## What to expect

- Model A: **28.20 tok/s warm mean** decode (k=8, 16,384-token context), up from 22.37 in the same session.
- Model B: **27.10 tok/s warm mean** decode (k=8), up from 21.96.
- About 420–450 MiB of the 4 GB VRAM stays free. Free system RAM can drop to a few hundred MB while a model is loaded.
