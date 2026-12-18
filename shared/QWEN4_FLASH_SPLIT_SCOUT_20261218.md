# Qwen4-35B-A3B Flash-Split Scout (2026-12-18, ~4:20 AM ET)

Scouting only. Nothing was downloaded, installed, loaded, stopped or restarted. All machine checks were light and read-only. a separate MacBook Air was not touched.
Trigger: the YouTube video the owner shared (https://youtu.be/IkCeyjlgGSM). Names below are the real ones; the video's auto-captions spelled them "Look at My Quant" and "Janus LLM".

## 1. Who they really are

### LookAtMyQuant (captions: "Look at My Quant")
- Repo: https://github.com/ShinMegamiBoson/lookatmyquant
- Site: https://lookatmyquant.com (Qwen4 build chooser: https://lookatmyquant.com/qwen4/)
- Models: https://huggingface.co/shinmegamiboson (17 Qwen4 repos)
- Author: Shin Megami Boson (GitHub user created 2024-12-10). License: MIT (code). The HF model cards carry no license field; the weights come from Qwen/Qwen4-35B-A3B (Apache-2.0).
- Repo created 2026-10-31. 1,382 stars, 97 forks, 17 open issues. Last push 2026-12-17 11:24 PM ET. Package version 0.8.7.
- Real and legit: consistent repos, hundreds of thousands of HF downloads (3.5-10.6GB split: ~119.8k downloads, 506 likes), active maintenance, credits its own upstream ideas (Kintsugi, aci-cpp).

Platforms:
- Apple Silicon: Python MLX runtime (runtime_mlx), fully supported. This is the Neo's path.
- NVIDIA CUDA: runtime_cuda. The native engine needs Ampere (SM 80) or newer; the RTX 3050 Ti is SM 86, so it qualifies on paper.
- Windows CUDA: NOT officially supported. Issue #23 (opened 2026-12-11) showed 0.7.0 crashing on Windows because os.pread does not exist there. A community patch got it running on an RTX 6 GB card, but the reporter later said "it didn't work". Version 0.8.7 (2026-12-16) added a portable pread fallback in runtime_cuda/file_io.py. So Windows may work now, but it is unproven.
- iOS/macOS Swift (runtime_swift): supports Inkling-2-Mini only, NOT Qwen4.
- Android/Termux: not supported (Android appears nowhere in the repo).

Builds and sizes (HF API, exact bytes):
| Build | Disk | Peak RAM/VRAM | Notes |
|---|---:|---:|---|
| 3.5-10.6GB split (earlier) | 18,557,081,022 B = 18.56 GB | 3.5 GB | 15.62 GB cold flash part; stock router 85.17%, fast 74.90% (263-item suite) |
| 3.5-17.1GB split (current) | 19,929,169,786 B = 19.93 GB | 3.50 GB | stock 83.50%, fast 71.99% (xhigh 3-task avg); M5 Max 9.8 tok/s stock |
| 5.3-13.5GB split (earlier) | 21.88 GB | 5.3 GB | |
| 5.3-17.5GB split (current) | 22.09 GB | 5.30 GB | M5 Max 10.3 tok/s stock |
| 11.4GB (earlier) | 18.45 GB | 11.4 GB | in memory |
| 11.8GB (current) | 19.77 GB | 11.85 GB | M5 Max 43.5 tok/s |
| 14.0 / 14.7 / 18.6 / 19.1 GB | 21.9-26.5 GB | same as name | in memory |
| 4-bit drafter | 51.9 MB | | |
| native MTP head | 373.6 MB | | |
| n-gram table | compact 6.88 GB (in each compact repo), full bf16 40.96 GB (shared repo) | 0 extra RAM | |

Video numbers checked: 15.62 GB flash, 85.17% stock vs 74.90% fast, and the 51.9 MB drafter all match the EARLIER 3.5-10.6GB card. The "about 20 GB full-table" figure does not match: FullTable editions are 51-60 GB on disk. The current 3.5 split is 19.93 GB on disk.
Hashes: Hugging Face publishes SHA-256 for every LFS (large) file, 88 of 140 files in the split repos. Small JSON/text files are git-hashed. There is no signed checksum manifest.
Chat template: the 3.5-10.6GB repo ships chat_template.jinja (11,897 bytes), a standard Qwen4 template (im_start/im_end, reasoning-effort line, tools block). I read it and found no injected instructions. Qwen's own repo has no chat_template.jinja file to diff against, so this is a read-through, not a byte diff. Re-check before any load.

### Janas (captions: "Janus LLM")
- Repo: https://github.com/prabanta-dev/janas
- Models: https://huggingface.co/prabanta-dev (Qwen4-35B-A3B-JNS, -LookAtMyQuant-JNS, -UD-IQ1_M-JNS, -GSQ-RCO-JNS)
- Author: Maurizio "camauri" Cammalleri (org "Prabanta", created 2026-09-08). License: GPL-3.0-or-later for the engine; converted model files keep Apache-2.0.
- 794 stars, 85 forks, 40 open issues. Last push 2026-12-16 2:53 AM ET. Latest tag v2026.12.16.
- Real and legit. SECURITY FLAG: the README warns that a look-alike site, joaniberian9588.github.io, offers a Windows "Janas" download that is malware. Download only from github.com/prabanta-dev/janas releases.

Platforms: Linux x86-64 and aarch64, Windows 10/11 x86-64 and ARM64, macOS 14+ Apple Silicon (Metal). GPU path is Vulkan (and Metal on Mac). Android/Termux is not listed or supported (it might build as Linux aarch64, but that is untested and unsupported).
Hashes: YES, published SHA-256 on each model card. Examples:
- qwen4-35b-a3b-gq4km.jns 32.90 GB c59db03ae920a349ddc801af5176e737d44d96e6f3659ad63fab181b886a20dc
- qwen4-35b-a3b-gq4km-mtp-q8.jns 0.93 GB 03a192fc68b4f222f50a3fe57b1835b94953f7fe51978946a4d3dcb16b55bf11 (the "930 MB 8-bit MTP block")
- qwen4-35b-a3b-lamq-14.7.jns 21.74 GB 1bc63923a14e4c12e236c8627009b9855aa07bc96538882e1d08bb8d35fa901b
- qwen4-35b-a3b-unsloth-iq1m.jns 21.86 GB b619e18bb335b476e30e23ce4d56ff981a38917c018a2c72505883c9a8d01ca3
Speed claim checked: the author's HF forum post (2026-12-10) says Qwen4-35B-A3B Q4_K_M with MTP drafts runs 29.8 tok/s, 19.7 without, on the CPU alone of a Core Ultra 9 185H with 32 GB. The model card's 6 Dec figure is 23.3 tok/s. So 29.8 is real but is the best draft-assisted number on a 32 GB laptop.
Other Janas Qwen4 numbers (same laptop, CPU only): LookAtMyQuant 14.7/19.1 GB packs 12-13 tok/s with MTP; unsloth UD-IQ1_M 23.4 tok/s, 32.3 with MTP drafts, in 10.8 GB memory.
Behavior warning: Janas "fills the free memory with its expert cache" and reads with O_DIRECT; its README says it can push a low-headroom machine into swap.

## 2. Measured storage and RAM (read-only, 2026-12-18 ~4:18 AM ET)

| Machine | Free storage | RAM | Notes |
|---|---|---|---|
| MacBook Neo (A18 Pro, macOS 27.2.1) | 18,912,710,656 B = 18.9 GB (18 GiB) free on / | 8 GB unified (hw.memsize 8,589,934,592); 33% free | HF cache ~/.cache/huggingface is 14 GB (models/blobs; leave it). The 4B mlx server is running on :8090. Only Python 3.15 installed; neo_mlx_engine venv has mlx 0.32.5, mlx-lm 0.32.2. |
| ASUS (Windows 11 Home) | C: 15.7 GB free of 453 GB. G: 14.9 GB is the Google Drive virtual drive, not local disk. One 512 GB NVMe. | 15.73 GB total, 2.04 GB free | llama-server (b13435) running, 4,065 MB working set. GPU 3,513 / 4,096 MiB used, 450 MiB free. CPU is an Intel Core i5-11400H, 6 cores / 12 threads (not 8 cores). Python 3.14 and 3.12; CUDA 13.2 toolkit present. |
| Galaxy S26 Ultra | not measured | not measured | ssh port 8022 timed out; phone offline. |

## 3. Fit verdict per machine

### MacBook Neo: POSSIBLE, but only the earlier 3.5 GB split, and only barely on disk
- WHY RAM: 8 GB unified. Only the 3.5 GB peak split fits with room for macOS. The 5.3 GB split is tight; 11.4 GB and up do not fit in memory.
- WHY disk: the current 3.5-17.1GB split is 19.93 GB and does NOT fit in 18.9 GB free. The earlier 3.5-10.6GB split is 18.56 GB and fits with about 0.36 GB to spare, which is too thin for macOS swap and caches. It needs roughly 2-3 GB more free first, and freeing space is the owner's call (never touch models, memories, photos, backups).
- WHY runtime: MLX on Apple Silicon is the project's first-class path.
- Speed: the M5 Max gets 9.8 tok/s stock on the current split. The A18 Pro has a weaker GPU and less memory bandwidth, and the split reads ~141 MB from flash per token in stock mode, so expect roughly 3-7 tok/s. That is slower than the Neo's current 4B at 21-24 tok/s. The gain would be intelligence (35B-A3B vs 4B), not speed. Stock router only.
- Janas on the Neo: its smallest Qwen4 JNS files are 21.7-21.9 GB, larger than 18.9 GB free, and Janas wants to fill free RAM. Not a fit now.

### ASUS: NOT NOW (disk), maybe later (Windows CUDA unproven; Janas needs ~22 GB+)
- WHY disk: 15.7 GB free on C:. The smallest LookAtMyQuant Qwen4 repo is 18.45 GB; the smallest Janas Qwen4 JNS is 21.7 GB. Nothing fits without freeing about 4-8 GB.
- WHY LookAtMyQuant: CUDA path exists and SM 86 qualifies, but Windows support was broken in 0.7.0 and the 0.8.7 fix is unproven. The 3.5 GB split would lean on 16 GB system RAM and NVMe reads; the 4 GB VRAM cannot hold even the split's hot set plus runtime comfortably. Speed on a laptop NVMe with a 4 GB card is unknown; the H100 managed only ~3 tok/s on the split, which is not comparable but shows flash streaming is slow.
- WHY Janas: Windows x86-64 is supported. Q4_K_M JNS (33.8 GB with MTP) does not fit disk. UD-IQ1_M JNS (21.86 GB + 0.5 GB MTP) wants 10.8 GB memory, and only ~2 GB RAM is free with llama-server running, so it would need the current server stopped and a capped --cache. On a 6-core i5-11400H expect well below the Core Ultra 9's 23-32 tok/s, likely in the teens or lower. It is unlikely to beat Model A/Model B at 27-28 tok/s warm on llama.cpp b13435 with k=8, but it could be tested once disk allows.
- Also: Janas is GPL-3.0. Fine to run and study; if modified Janas code is ever distributed, GPL terms apply.

### Galaxy S26 Ultra: NO supported path today
- Neither project supports Android/Termux. LookAtMyQuant's Swift runtime is iOS only and Inkling only. Storage unknown because the phone was offline. The phone already runs the 35B through mobi-serve at about 4.5-7 tok/s end to end. Revisit only if a project adds Android, and only with the battery gate honored.

## 4. Recommended first test (needs the owner's approval)
Machine: MacBook Neo. Build: LookAtMyQuant earlier mobile split shinmegamiboson/Qwen4-35B-A3B-LookAtMyQuant-3.5-10.6GB (18.56 GB, smallest disk total of the 3.5 GB splits), router mode stock only.
Precondition: at least ~21.5 GB free on the Neo (model 18.56 GB + venv ~0.5-1 GB + 2 GB headroom). Today there is 18.9 GB, so the owner decides what, if anything, can be cleared. Never clear models, projects, memories, photos or backups.
Steps:
1. Re-measure: df -h / and check memory_pressure. Confirm the sprint routine is not using the Neo.
2. Make a NEW venv (do not modify neo_mlx_engine/venv): python3 -m venv ~/lamq_scout/venv && ~/lamq_scout/venv/bin/pip install "lookatmyquant==0.8.7" (pin the version; record the resolved commit).
3. Download metadata only first: config, manifest, tokenizer files, chat_template.jinja. Inspect the template for injected text.
4. Download the full repo at the pinned revision ce78139216fcda3969520ac059ec0f1364ce27b1 into ~/lamq_scout/model.
5. Verify: every LFS file's SHA-256 against the HF API blob hashes (88 files); total bytes = 18,557,081,022.
6. Before loading: stop the 4B server on :8090 cleanly so only one model touches the 8 GB RAM (standing rule), and note how to restart it.
7. Load with stock router: lamq generate <local dir> --router-mode stock --no-mtp -p "What is 17 times 23? Show the steps." --stats. Watch peak memory and swap.
8. Benchmark greedy and temp 0.6 on prose, math and code; run the project's 5-question quality check; compare with the 4B baseline (21-24 tok/s).
9. Two-pass red-team: memory pressure, long answer, long chat (20+ messages), crash/restart behavior.
10. Restart the 4B server afterwards. Keep it as the rollback. Promote nothing without the owner.
Rollback: delete only ~/lamq_scout if the test fails; nothing else changes.

## 5. Open questions
- Phone storage and whether it comes back online.
- Whether LookAtMyQuant 0.8.7 really runs on Windows CUDA (ASUS).
- What can safely be cleared on the Neo and ASUS; the owner decides.
