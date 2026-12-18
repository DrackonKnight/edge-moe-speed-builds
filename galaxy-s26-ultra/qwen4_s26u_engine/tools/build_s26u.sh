#!/usr/bin/env bash
set -euo pipefail
ROOT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
source "$ROOT_DIR/tools/toolchain_env.sh"

mkdir -p "$ROOT_DIR/build/android/gen_npu"
python3 "$ROOT_DIR/tools/embed_html.py"
python3 "$ROOT_DIR/tools/gen_fastrpc_idl.py" \
  "$ROOT_DIR/src/idl/qwen4_npu.idl" \
  "$ROOT_DIR/build/android/gen_npu"

docker run --rm --platform linux/amd64 \
  -v "$ROOT_DIR:/work" \
  "$SNAPDRAGON_IMAGE" bash -c '
set -euo pipefail
HEX_CC="/opt/hexagon/6.7.0.0/tools/HEXAGON_Tools/21.0.04/Tools/bin/hexagon-clang"
HEX_READELF="/opt/hexagon/6.7.0.0/tools/HEXAGON_Tools/21.0.04/Tools/bin/hexagon-readelf"
AND_CC="/opt/android-ndk-r29/toolchains/llvm/prebuilt/linux-x86_64/bin/aarch64-linux-android35-clang"
AND_READELF="/opt/android-ndk-r29/toolchains/llvm/prebuilt/linux-x86_64/bin/llvm-readelf"
CDSPRPC_DIR="/opt/hexagon/6.7.0.0/ipc/fastrpc/remote/ship/android_aarch64"

"$HEX_CC" -mv81 -mhvx -mhvx-length=128B -O3 -fPIC -shared -Wall -Wextra \
  -I/work/build/android/gen_npu \
  -I/work/src/host \
  -I/opt/hexagon/6.7.0.0/incs \
  -I/opt/hexagon/6.7.0.0/incs/stddef \
  /work/src/dsp/qwen4_v81_dsp.c \
  /work/build/android/gen_npu/qwen4_npu_skel.c \
  -lm \
  -o /work/build/android/libqwen4_npu_skel.so

"$AND_CC" -std=c11 -O3 -march=armv8.2-a+dotprod -fPIE -pie -Wall -Wextra -DQW4_WITH_HEXAGON_V81 \
  -I/work/build/android/gen_npu \
  -I/work/src/host \
  -I/opt/hexagon/6.7.0.0/incs \
  -I/opt/hexagon/6.7.0.0/incs/stddef \
  /work/src/host/main.c \
  /work/src/host/qwen4_engine.c \
  /work/src/host/qwen4_math.c \
  /work/src/host/engram_ufs.c \
  /work/src/host/tokenizer_qwen4.c \
  /work/src/host/http_server.c \
  /work/build/android/gen_npu/qwen4_npu_stub.c \
  -L"$CDSPRPC_DIR" -lcdsprpc -pthread -lm \
  -o /work/build/android/qwen4_s26u

echo "=== ELF & SYMBOL CHECK ==="
"$AND_READELF" -h /work/build/android/qwen4_s26u | grep -E "Class|Machine"
"$AND_READELF" -h /work/build/android/libqwen4_npu_skel.so | grep -E "Class|Machine"
"$HEX_READELF" -Ws /work/build/android/libqwen4_npu_skel.so | grep "qwen4_npu_skel_handle_invoke"
'

ls -lh "$ROOT_DIR/build/android/qwen4_s26u" "$ROOT_DIR/build/android/libqwen4_npu_skel.so"
