#!/usr/bin/env bash
set -euo pipefail
ROOT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
MODE="${1:-auto}"
SSH_HOST="${S26U_SSH:-<PHONE_HOST>}"
SSH_PORT="${S26U_SSH_PORT:-8022}"
SSH_OPTS="-o StrictHostKeyChecking=accept-new -p $SSH_PORT"

if [ "$MODE" = "--ssh" ] || { [ "$MODE" = "auto" ] && ! adb devices | grep -qE "\tdevice$"; }; then
  echo ">>> Running Stage 0 Hexagon v81 probe via Tailscale SSH ($SSH_HOST:$SSH_PORT)..."
  ssh $SSH_OPTS "$SSH_HOST" "mkdir -p ~/qwen4"
  scp -P "$SSH_PORT" "$ROOT_DIR/build/android/probe_v81" "$ROOT_DIR/build/android/libprobe_v81_skel.so" "$SSH_HOST:~/qwen4/"
  ssh $SSH_OPTS "$SSH_HOST" "chmod +x ~/qwen4/probe_v81 && \
    ADSP_REFERENCERY_PATH=\"\$HOME/qwen4;/vendor/dsp/cdsp;/vendor/lib/rfsa/dsp/sdk\" \
    LD_REFERENCERY_PATH=\"\$HOME/qwen4:/system/lib64:/vendor/lib64\" \
    ~/qwen4/probe_v81 \"\$HOME/qwen4\""
else
  echo ">>> Running Stage 0 Hexagon v81 probe via ADB..."
  adb wait-for-device
  adb devices -l
  adb shell "mkdir -p /data/local/tmp/qwen4"
  adb push "$ROOT_DIR/build/android/probe_v81" "$ROOT_DIR/build/android/libprobe_v81_skel.so" /data/local/tmp/qwen4/
  adb shell "chmod +x /data/local/tmp/qwen4/probe_v81 && \
    ADSP_REFERENCERY_PATH='/data/local/tmp/qwen4;/vendor/dsp/cdsp;/vendor/lib/rfsa/dsp/sdk' \
    LD_REFERENCERY_PATH='/data/local/tmp/qwen4:/system/lib64:/vendor/lib64' \
    /data/local/tmp/qwen4/probe_v81 /data/local/tmp/qwen4"
fi
