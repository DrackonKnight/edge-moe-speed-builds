# `qwen4_s26u_engine` — Bare-Metal C11 + Hexagon v81 Engine for Galaxy S26 Ultra

Custom, zero-dependency (`no llama.cpp`, `no QNN`) C11 + Qualcomm **Hexagon v81 CDSP (`8 MB VTCM` / `128B HVX`)** inference engine built from scratch for `Qwen/Qwen4-35B-A3B` on **Samsung Galaxy S26 Ultra (`SM8850`, 12 GB RAM, UFS 4.1)**.

## Memory & Storage Budgets (12 GB S26 Ultra + 20 GB Free Disk)

Android typically occupies `5–6 GB` RAM on the S26 Ultra. Every default is tuned to stay safely under Android LMKD and fit inside your `20 GB` disk clearance:

- **Resident RAM (`~5.08 GB` total, `<= 5.15 GB` hard cap):**
  - Hot-expert zero-copy `rpcmem` DMA-BUF LRU cache: `--expert-cache-mb 3584` (`3.50 GB`)
  - Resident non-routed backbone (`lm_head`, 30 `linear_attn`, 10 `self_attn` + indexer, `shared_expert`, routers, hyper-connections): `~1.30 GB` (`embed_tokens` streamed via `O_DIRECT`)
  - INT4 KV cache + DeltaNet FP32 states + scratch: `~0.28 GB`
- **Phone Storage (`~17.65 GB` total with default `Q1_G64`, `< 20 GB`):**
  - `qwen4_s26u.bin` (`--routed-quant q1_g64`, 1.25 bpw): `~6.77 GB` (or `--routed-quant q2_g128` 2.25 bpw: `~10.90 GB`)
  - `engram_int4.bin` (`--engram-quant q4_g128`, 160M rows × 128 dims): `~10.88 GB` (`0 MB` RAM via `O_DIRECT` UFS reads)

## 1. Stage 0 — Hardware Probe (`probe_v81`)

Verifies `DSPRPC_CONTROL_UNSIGNED_MODULE`, `8 MB VTCM` acquisition, HVX-128B dot product, UFS `O_DIRECT` random 4 KB read latency, RAM, and disk space before downloading 35B+ weights:

```bash
./tools/run_probe_s26u.sh --ssh   # over Tailscale SSH (<PHONE_HOST>:8022)
# or ./tools/run_probe_s26u.sh     # over USB ADB
```

## 2. Streaming Shard-by-Shard Repacker

Streams `Qwen/Qwen4-35B-A3B-FP8` one shard at a time (deletes each temp shard immediately after packing so Mac Neo stays well within 8 GB RAM / 117 GB disk):

```bash
python3 tools/repack_qwen4.py \
  --hf-repo Qwen/Qwen4-35B-A3B-FP8 \
  --out-dir weights \
  --routed-quant q1_g64 \
  --other-quant q4_g64 \
  --engram-quant q4_g128
```

## 3. Deploy & Launch Local Chat UI (`http://127.0.0.1:8080`)

```bash
./tools/deploy_s26u.sh weights/qwen4_s26u.bin weights/engram_int4.bin weights/tokenizer.qw4 --ssh
```

## 4. Build & Verify Locally

```bash
./tools/build_macos.sh
./tools/build_probe_v81.sh
./tools/build_s26u.sh
python3 -m unittest discover -s tests -v
```
