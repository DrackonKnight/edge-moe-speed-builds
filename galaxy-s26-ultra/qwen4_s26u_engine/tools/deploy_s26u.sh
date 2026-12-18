#!/usr/bin/env bash
set -euo pipefail
ROOT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
MODEL_BIN="${1:-$ROOT_DIR/weights/qwen4_s26u.bin}"
ENGRAM_BIN="${2:-$ROOT_DIR/weights/engram_int4.bin}"
TOK_BIN="${3:-$ROOT_DIR/weights/tokenizer.qw4}"
MODE="${4:-auto}"
EXPERT_CACHE_MB="${EXPERT_CACHE_MB:-512}"
SSH_HOST="${S26U_SSH:-<PHONE_HOST>}"
SSH_PORT="${S26U_SSH_PORT:-8022}"
SSH_OPTS="-o StrictHostKeyChecking=accept-new -p $SSH_PORT"

if [ "$MODE" = "--ssh" ] || { [ "$MODE" = "auto" ] && ! adb devices | grep -qE "\tdevice$"; }; then
  echo ">>> Deploying Qwen4 Hexagon v81 engine via Tailscale SSH ($SSH_HOST:$SSH_PORT)..."
  ssh $SSH_OPTS "$SSH_HOST" "mkdir -p ~/qwen4"
  scp -P "$SSH_PORT" "$ROOT_DIR/build/android/qwen4_s26u" "$ROOT_DIR/build/android/libqwen4_npu_skel.so" "$SSH_HOST:~/qwen4/"
  [ -f "$MODEL_BIN" ] && scp -P "$SSH_PORT" "$MODEL_BIN" "$SSH_HOST:~/qwen4/qwen4_s26u.bin"
  [ -f "$ENGRAM_BIN" ] && scp -P "$SSH_PORT" "$ENGRAM_BIN" "$SSH_HOST:~/qwen4/engram_int4.bin"
  [ -f "$TOK_BIN" ] && scp -P "$SSH_PORT" "$TOK_BIN" "$SSH_HOST:~/qwen4/tokenizer.qw4"
  echo ">>> Starting local server at http://127.0.0.1:8080 on S26 Ultra..."
  ssh $SSH_OPTS "$SSH_HOST" "chmod +x ~/qwen4/qwen4_s26u && \
    ADSP_REFERENCERY_PATH=\"\$HOME/qwen4;/vendor/dsp/cdsp;/vendor/lib/rfsa/dsp/sdk\" \
    LD_REFERENCERY_PATH=\"\$HOME/qwen4:/system/lib64:/vendor/lib64\" \
    ~/qwen4/qwen4_s26u --model ~/qwen4/qwen4_s26u.bin --engram ~/qwen4/engram_int4.bin --tokenizer ~/qwen4/tokenizer.qw4 --backend v81 --expert-cache-mb $EXPERT_CACHE_MB --mtp --serve 127.0.0.1:8080"
else
  echo ">>> Deploying Qwen4 Hexagon v81 engine via ADB..."
  adb wait-for-device
  adb shell "mkdir -p /data/local/tmp/qwen4"
  adb push "$ROOT_DIR/build/android/qwen4_s26u" "$ROOT_DIR/build/android/libqwen4_npu_skel.so" /data/local/tmp/qwen4/
  [ -f "$MODEL_BIN" ] && adb push "$MODEL_BIN" /data/local/tmp/qwen4/qwen4_s26u.bin
  [ -f "$ENGRAM_BIN" ] && adb push "$ENGRAM_BIN" /data/local/tmp/qwen4/engram_int4.bin
  [ -f "$TOK_BIN" ] && adb push "$TOK_BIN" /data/local/tmp/qwen4/tokenizer.qw4
  adb shell "chmod +x /data/local/tmp/qwen4/qwen4_s26u && \
    ADSP_REFERENCERY_PATH='/data/local/tmp/qwen4;/vendor/dsp/cdsp;/vendor/lib/rfsa/dsp/sdk' \
    LD_REFERENCERY_PATH='/data/local/tmp/qwen4:/system/lib64:/vendor/lib64' \
    /data/local/tmp/qwen4/qwen4_s26u --model /data/local/tmp/qwen4/qwen4_s26u.bin --engram /data/local/tmp/qwen4/engram_int4.bin --tokenizer /data/local/tmp/qwen4/tokenizer.qw4 --backend v81 --expert-cache-mb $EXPERT_CACHE_MB --mtp --serve 127.0.0.1:8080"
fi
