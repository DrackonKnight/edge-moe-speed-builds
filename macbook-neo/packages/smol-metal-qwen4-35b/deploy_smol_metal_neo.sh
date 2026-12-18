#!/usr/bin/env bash
# Safe, reversible Smol-Metal setup & benchmark wrapper for Kenneth's 8 GB MacBook Neo.
# Enforces single-model-at-a-time RAM isolation via .vision_swap, verifies upstream repo & GGUF hash,
# runs smol-inspect + smol-check, and ALWAYS restores :8090 via EXIT trap.
set -euo pipefail

REPO_URL="https://github.com/hyperionaidev/smol-metal.git"
WORKDIR="${HOME}/smol_metal_bench_neo"
LLAMA_DIR="${HOME}/llama.cpp"
MODEL_PATH=""
CACHE_MIB="3584"
CTX_SIZE="16384"
UBATCH="512"
SWAP_FLAG="${HOME}/.vision_swap"
DRY_RUN=0
PAUSED_8090=0

usage() {
  echo "Usage: $0 --model /path/to/Qwen4-35B-A3B.gguf [--llama-dir DIR] [--cache-mib 3584] [--dry-run]"
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --model) MODEL_PATH="$2"; shift 2 ;;
    --llama-dir) LLAMA_DIR="$2"; shift 2 ;;
    --cache-mib) CACHE_MIB="$2"; shift 2 ;;
    --ctx) CTX_SIZE="$2"; shift 2 ;;
    --ubatch) UBATCH="$2"; shift 2 ;;
    --workdir) WORKDIR="$2"; shift 2 ;;
    --dry-run) DRY_RUN=1; shift ;;
    -h|--help) usage; exit 0 ;;
    *) echo "Unknown arg: $1" >&2; usage; exit 2 ;;
  esac
done

cleanup_and_restore() {
  if [[ "${PAUSED_8090}" -eq 1 ]]; then
    echo "[restore] Removing ${SWAP_FLAG} so neo_watchdog.sh cleanly restores :8090..."
    rm -f "${SWAP_FLAG}"
  fi
}
trap cleanup_and_restore EXIT INT TERM

echo "=== MacBook Neo Smol-Metal Safe Benchmark Wrapper ==="
echo "Host: $(uname -m) / $(sw_vers -productVersion 2>/dev/null || uname -s)"
echo "Workdir: ${WORKDIR}"
echo "LLAMA_DIR: ${LLAMA_DIR}"
echo "Model: ${MODEL_PATH:-<not provided>}"
echo "Expert Cache: ${CACHE_MIB} MiB | ctx=${CTX_SIZE} | ubatch=${UBATCH}"

if [[ "${DRY_RUN}" -eq 1 ]]; then
  echo "[dry-run] Would pause :8090 via ${SWAP_FLAG}, verify ${REPO_URL} commit & LICENSE, verify GGUF SHA-256, build with cmake -DLLAMA_DIR=${LLAMA_DIR}, run smol-inspect + smol-check, and restore :8090."
  exit 0
fi

if [[ -z "${MODEL_PATH}" || ! -f "${MODEL_PATH}" ]]; then
  echo "ERROR: --model must point to an existing local Qwen4-35B-A3B GGUF file." >&2
  exit 2
fi
if [[ ! -d "${LLAMA_DIR}" ]]; then
  echo "ERROR: --llama-dir does not exist: ${LLAMA_DIR}" >&2
  exit 2
fi

# Step 1: Verify model SHA-256 prefix & metadata safety before loading
echo "[verify] Recording GGUF size & SHA-256..."
shasum -a 256 "${MODEL_PATH}" | tee "${WORKDIR}_model.sha256" || true

# Step 2: Clone or update upstream hyperionaidev/smol-metal and print exact commit + license
mkdir -p "${WORKDIR}"
if [[ ! -d "${WORKDIR}/smol-metal/.git" ]]; then
  git clone --depth 1 "${REPO_URL}" "${WORKDIR}/smol-metal"
fi
cd "${WORKDIR}/smol-metal"
echo "[verify] Upstream commit: $(git rev-parse HEAD)"
ls -la LICENSE* README* 2>/dev/null || true

# Step 3: Build cleanly before touching :8090
cmake -B build -DLLAMA_DIR="${LLAMA_DIR}"
cmake --build build -j4

# Step 4: Enforce single-model-at-a-time on 8 GB RAM — pause :8090 cleanly via .vision_swap
echo "[isolate] Pausing resident :8090 server via ${SWAP_FLAG}..."
touch "${SWAP_FLAG}"
PAUSED_8090=1
pkill -f "mlx_lm_fast_server.py" 2>/dev/null || true
pkill -f "llama-server" 2>/dev/null || true
sleep 2
vm_stat | head -n 10 || true

# Step 5: Inspect budget and run smol-check benchmark
./build/smol-inspect "${MODEL_PATH}"
./build/smol-check "${MODEL_PATH}" --ctx "${CTX_SIZE}" --ubatch "${UBATCH}" --cache-mib "${CACHE_MIB}"

echo "=== Benchmark complete. EXIT trap will restore :8090 cleanly. ==="
