#!/usr/bin/env bash
set -euo pipefail
ROOT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
source "$ROOT_DIR/tools/toolchain_env.sh"

mkdir -p "$ROOT_DIR/build/android/gen_probe"
python3 "$ROOT_DIR/tools/gen_fastrpc_idl.py" \
  "$ROOT_DIR/src/idl/probe_v81.idl" \
  "$ROOT_DIR/build/android/gen_probe"

docker run --rm --platform linux/amd64 \
  -v "$ROOT_DIR:/work" \
  "$SNAPDRAGON_IMAGE" bash -c '
set -euo pipefail
HEX_CC="/opt/hexagon/6.7.0.0/tools/HEXAGON_Tools/21.0.04/Tools/bin/hexagon-clang"
HEX_READELF="/opt/hexagon/6.7.0.0/tools/HEXAGON_Tools/21.0.04/Tools/bin/hexagon-readelf"
AND_CC="/opt/android-ndk-r29/toolchains/llvm/prebuilt/linux-x86_64/bin/aarch64-linux-android35-clang"
AND_READELF="/opt/android-ndk-r29/toolchains/llvm/prebuilt/linux-x86_64/bin/llvm-readelf"
CDSPRPC_DIR="/opt/hexagon/6.7.0.0/ipc/fastrpc/remote/ship/android_aarch64"

"$HEX_CC" -mv81 -mhvx -mhvx-length=128B -O3 -fPIC -shared \
  -I/work/build/android/gen_probe \
  -I/opt/hexagon/6.7.0.0/incs \
  -I/opt/hexagon/6.7.0.0/incs/stddef \
  /work/src/dsp/probe_v81_skel.c \
  /work/build/android/gen_probe/probe_v81_skel.c \
  -o /work/build/android/libprobe_v81_skel.so

"$AND_CC" -O3 -fPIE -pie \
  -I/work/build/android/gen_probe \
  -I/opt/hexagon/6.7.0.0/incs \
  -I/opt/hexagon/6.7.0.0/incs/stddef \
  /work/src/host/probe_v81_host.c \
  /work/build/android/gen_probe/probe_v81_stub.c \
  -L"$CDSPRPC_DIR" -lcdsprpc -lm \
  -o /work/build/android/probe_v81

echo "=== ELF CHECK ==="
"$AND_READELF" -h /work/build/android/probe_v81 | grep -E "Class|Machine"
"$AND_READELF" -h /work/build/android/libprobe_v81_skel.so | grep -E "Class|Machine"
"$HEX_READELF" -Ws /work/build/android/libprobe_v81_skel.so | grep "probe_v81_skel_handle_invoke"
'

ls -lh "$ROOT_DIR/build/android/probe_v81" "$ROOT_DIR/build/android/libprobe_v81_skel.so"
