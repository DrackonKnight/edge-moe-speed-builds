#!/usr/bin/env bash
# Verified toolchain paths inside ghcr.io/snapdragon-toolchain/arm64-android:v0.8
export SNAPDRAGON_IMAGE="ghcr.io/snapdragon-toolchain/arm64-android:v0.8"
export HEXAGON_SDK_ROOT="/opt/hexagon/6.7.0.0"
export HEXAGON_TOOLS_ROOT="/opt/hexagon/6.7.0.0/tools/HEXAGON_Tools/21.0.04"
export HEXAGON_CLANG="/opt/hexagon/6.7.0.0/tools/HEXAGON_Tools/21.0.04/Tools/bin/hexagon-clang"
export QAIC="/opt/hexagon/6.7.0.0/ipc/fastrpc/qaic/bin/qaic"
export ANDROID_NDK_ROOT="/opt/android-ndk-r29"
export ANDROID_CLANG="/opt/android-ndk-r29/toolchains/llvm/prebuilt/linux-x86_64/bin/aarch64-linux-android35-clang"
export CDSPRPC_LIBDIR="/opt/hexagon/6.7.0.0/ipc/fastrpc/remote/ship/android_aarch64"
