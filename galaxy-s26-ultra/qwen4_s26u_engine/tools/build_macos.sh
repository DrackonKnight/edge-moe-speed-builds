#!/usr/bin/env bash
set -euo pipefail
ROOT_DIR="$(cd "$(dirname "$0")/.." && pwd)"

mkdir -p "$ROOT_DIR/build/macos"
python3 "$ROOT_DIR/tools/embed_html.py"

clang -O3 -fobjc-arc -DQW4_WITH_METAL -Wall -Wextra -Werror \
  -I"$ROOT_DIR/src/host" \
  -c "$ROOT_DIR/src/host/metal_backend.m" \
  -o "$ROOT_DIR/build/macos/metal_backend.o"

clang -std=c11 -O3 -mcpu=native -DQW4_WITH_METAL -Wall -Wextra -Werror \
  -I"$ROOT_DIR/src/host" \
  "$ROOT_DIR/src/host/main.c" \
  "$ROOT_DIR/src/host/qwen4_engine.c" \
  "$ROOT_DIR/src/host/qwen4_math.c" \
  "$ROOT_DIR/src/host/engram_ufs.c" \
  "$ROOT_DIR/src/host/tokenizer_qwen4.c" \
  "$ROOT_DIR/src/host/http_server.c" \
  "$ROOT_DIR/build/macos/metal_backend.o" \
  -framework Metal -framework Foundation \
  -pthread -lm \
  -o "$ROOT_DIR/build/macos/qwen4_s26u"

clang -std=c11 -O3 -mcpu=native -shared -fPIC -Wall -Wextra -Werror \
  -I"$ROOT_DIR/src/host" \
  "$ROOT_DIR/tools/quant_helper.c" \
  "$ROOT_DIR/src/host/qwen4_math.c" \
  -pthread -lm \
  -o "$ROOT_DIR/build/macos/libquant_helper.dylib"

ls -lh "$ROOT_DIR/build/macos/qwen4_s26u" "$ROOT_DIR/build/macos/libquant_helper.dylib"
