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

phone_gate() {
  # Phone safety gate (owner's fixed rules, 2026-12-18). Runs ON the phone. Fails CLOSED: any value that
  # cannot be read, or is not a plain number, refuses the start. Limits: battery >= 30%, battery < 45 C, chip < 70 C.
  _lvl=""; _bt=""; _chip=""; _why=""
  if [ -r /sys/class/power_supply/battery/capacity ]; then _lvl=$(cat /sys/class/power_supply/battery/capacity 2>/dev/null); fi
  if [ -r /sys/class/power_supply/battery/temp ]; then _bt=$(cat /sys/class/power_supply/battery/temp 2>/dev/null); fi
  if [ -z "$_lvl" ] || [ -z "$_bt" ]; then
    # Termux cannot read /sys/class/power_supply (permission denied); the phone's own adb shell (uid 2000) can.
    _d=""
    if command -v dumpsys >/dev/null 2>&1; then _d=$(dumpsys battery 2>/dev/null)
    elif command -v adb >/dev/null 2>&1; then _d=$(adb -s 127.0.0.1:5555 shell dumpsys battery 2>/dev/null | tr -d '\r'); fi
    [ -z "$_lvl" ] && _lvl=$(printf '%s\n' "$_d" | awk '/^[[:space:]]*level:/ {print $2; exit}')
    [ -z "$_bt" ] && _bt=$(printf '%s\n' "$_d" | awk '/^[[:space:]]*temperature:/ {print $2; exit}')
  fi
  for _z in /sys/class/thermal/thermal_zone*; do
    [ -r "$_z/type" ] && [ -r "$_z/temp" ] || continue
    case "$(cat "$_z/type" 2>/dev/null)" in
      cpu*|gpuss*|nsph*|qmx*) _t=$(cat "$_z/temp" 2>/dev/null)
        case "$_t" in ''|*[!0-9]*) continue;; esac
        [ -z "$_chip" ] || [ "$_t" -gt "$_chip" ] && _chip=$_t;;
    esac
  done
  [ -z "$_chip" ] && [ -r /sys/class/thermal/thermal_zone0/temp ] && _chip=$(cat /sys/class/thermal/thermal_zone0/temp 2>/dev/null)
  case "$_bt" in [0-9]*) [ "$_bt" -gt 1000 ] && _bt=$((_bt / 100));; esac   # some kernels report millidegrees
  case "$_lvl" in ''|*[!0-9]*) _why="$_why battery level unreadable;";; *) [ "$_lvl" -lt 30 ] && _why="$_why battery ${_lvl}% < 30%;";; esac
  case "$_bt" in ''|*[!0-9]*) _why="$_why battery temperature unreadable;";; *) [ "$_bt" -ge 450 ] && _why="$_why battery $((_bt / 10)).$((_bt % 10)) C >= 45 C;";; esac
  case "$_chip" in ''|*[!0-9]*) _why="$_why chip temperature unreadable;";; *) [ "$_chip" -ge 70000 ] && _why="$_why chip $((_chip / 1000)) C >= 70 C;";; esac
  if [ -n "$_why" ]; then echo "PHONE GATE REFUSED START:${_why} (need battery >= 30%, battery < 45 C, chip < 70 C)" >&2; return 3; fi
  echo "phone gate OK: battery ${_lvl}%, battery $((_bt / 10)).$((_bt % 10)) C, chip $((_chip / 1000)) C"
  return 0
}
# Gate over USB adb (adb shell uid can read battery); refuse before pushing anything.
adb_gate() {
  adb wait-for-device
  adb shell "phone_gate() {
  # Phone safety gate (owner's fixed rules, 2026-12-18). Runs ON the phone. Fails CLOSED: any value that
  # cannot be read, or is not a plain number, refuses the start. Limits: battery >= 30%, battery < 45 C, chip < 70 C.
  _lvl=\"\"; _bt=\"\"; _chip=\"\"; _why=\"\"
  if [ -r /sys/class/power_supply/battery/capacity ]; then _lvl=\$(cat /sys/class/power_supply/battery/capacity 2>/dev/null); fi
  if [ -r /sys/class/power_supply/battery/temp ]; then _bt=\$(cat /sys/class/power_supply/battery/temp 2>/dev/null); fi
  if [ -z \"\$_lvl\" ] || [ -z \"\$_bt\" ]; then
    # Termux cannot read /sys/class/power_supply (permission denied); the phone's own adb shell (uid 2000) can.
    _d=\"\"
    if command -v dumpsys >/dev/null 2>&1; then _d=\$(dumpsys battery 2>/dev/null)
    elif command -v adb >/dev/null 2>&1; then _d=\$(adb -s 127.0.0.1:5555 shell dumpsys battery 2>/dev/null | tr -d '\\r'); fi
    [ -z \"\$_lvl\" ] && _lvl=\$(printf '%s\\n' \"\$_d\" | awk '/^[[:space:]]*level:/ {print \$2; exit}')
    [ -z \"\$_bt\" ] && _bt=\$(printf '%s\\n' \"\$_d\" | awk '/^[[:space:]]*temperature:/ {print \$2; exit}')
  fi
  for _z in /sys/class/thermal/thermal_zone*; do
    [ -r \"\$_z/type\" ] && [ -r \"\$_z/temp\" ] || continue
    case \"\$(cat \"\$_z/type\" 2>/dev/null)\" in
      cpu*|gpuss*|nsph*|qmx*) _t=\$(cat \"\$_z/temp\" 2>/dev/null)
        case \"\$_t\" in ''|*[!0-9]*) continue;; esac
        [ -z \"\$_chip\" ] || [ \"\$_t\" -gt \"\$_chip\" ] && _chip=\$_t;;
    esac
  done
  [ -z \"\$_chip\" ] && [ -r /sys/class/thermal/thermal_zone0/temp ] && _chip=\$(cat /sys/class/thermal/thermal_zone0/temp 2>/dev/null)
  case \"\$_bt\" in [0-9]*) [ \"\$_bt\" -gt 1000 ] && _bt=\$((_bt / 100));; esac   # some kernels report millidegrees
  case \"\$_lvl\" in ''|*[!0-9]*) _why=\"\$_why battery level unreadable;\";; *) [ \"\$_lvl\" -lt 30 ] && _why=\"\$_why battery \${_lvl}% < 30%;\";; esac
  case \"\$_bt\" in ''|*[!0-9]*) _why=\"\$_why battery temperature unreadable;\";; *) [ \"\$_bt\" -ge 450 ] && _why=\"\$_why battery \$((_bt / 10)).\$((_bt % 10)) C >= 45 C;\";; esac
  case \"\$_chip\" in ''|*[!0-9]*) _why=\"\$_why chip temperature unreadable;\";; *) [ \"\$_chip\" -ge 70000 ] && _why=\"\$_why chip \$((_chip / 1000)) C >= 70 C;\";; esac
  if [ -n \"\$_why\" ]; then echo \"PHONE GATE REFUSED START:\${_why} (need battery >= 30%, battery < 45 C, chip < 70 C)\" >&2; return 3; fi
  echo \"phone gate OK: battery \${_lvl}%, battery \$((_bt / 10)).\$((_bt % 10)) C, chip \$((_chip / 1000)) C\"
  return 0
}
phone_gate"
}

if [ "$MODE" = "--ssh" ] || { [ "$MODE" = "auto" ] && ! adb devices | grep -qE "\tdevice$"; }; then
  echo ">>> Deploying Qwen4 Hexagon v81 engine via Tailscale SSH ($SSH_HOST:$SSH_PORT)..."
  ssh $SSH_OPTS "$SSH_HOST" "mkdir -p ~/qwen4"
  scp -P "$SSH_PORT" "$ROOT_DIR/build/android/qwen4_s26u" "$ROOT_DIR/build/android/libqwen4_npu_skel.so" "$SSH_HOST:~/qwen4/"
  [ -f "$MODEL_BIN" ] && scp -P "$SSH_PORT" "$MODEL_BIN" "$SSH_HOST:~/qwen4/qwen4_s26u.bin"
  [ -f "$ENGRAM_BIN" ] && scp -P "$SSH_PORT" "$ENGRAM_BIN" "$SSH_HOST:~/qwen4/engram_int4.bin"
  [ -f "$TOK_BIN" ] && scp -P "$SSH_PORT" "$TOK_BIN" "$SSH_HOST:~/qwen4/tokenizer.qw4"
  echo ">>> Starting local server at http://127.0.0.1:8080 on S26 Ultra..."
  ssh $SSH_OPTS "$SSH_HOST" "phone_gate() {
  # Phone safety gate (owner's fixed rules, 2026-12-18). Runs ON the phone. Fails CLOSED: any value that
  # cannot be read, or is not a plain number, refuses the start. Limits: battery >= 30%, battery < 45 C, chip < 70 C.
  _lvl=\"\"; _bt=\"\"; _chip=\"\"; _why=\"\"
  if [ -r /sys/class/power_supply/battery/capacity ]; then _lvl=\$(cat /sys/class/power_supply/battery/capacity 2>/dev/null); fi
  if [ -r /sys/class/power_supply/battery/temp ]; then _bt=\$(cat /sys/class/power_supply/battery/temp 2>/dev/null); fi
  if [ -z \"\$_lvl\" ] || [ -z \"\$_bt\" ]; then
    # Termux cannot read /sys/class/power_supply (permission denied); the phone's own adb shell (uid 2000) can.
    _d=\"\"
    if command -v dumpsys >/dev/null 2>&1; then _d=\$(dumpsys battery 2>/dev/null)
    elif command -v adb >/dev/null 2>&1; then _d=\$(adb -s 127.0.0.1:5555 shell dumpsys battery 2>/dev/null | tr -d '\\r'); fi
    [ -z \"\$_lvl\" ] && _lvl=\$(printf '%s\\n' \"\$_d\" | awk '/^[[:space:]]*level:/ {print \$2; exit}')
    [ -z \"\$_bt\" ] && _bt=\$(printf '%s\\n' \"\$_d\" | awk '/^[[:space:]]*temperature:/ {print \$2; exit}')
  fi
  for _z in /sys/class/thermal/thermal_zone*; do
    [ -r \"\$_z/type\" ] && [ -r \"\$_z/temp\" ] || continue
    case \"\$(cat \"\$_z/type\" 2>/dev/null)\" in
      cpu*|gpuss*|nsph*|qmx*) _t=\$(cat \"\$_z/temp\" 2>/dev/null)
        case \"\$_t\" in ''|*[!0-9]*) continue;; esac
        [ -z \"\$_chip\" ] || [ \"\$_t\" -gt \"\$_chip\" ] && _chip=\$_t;;
    esac
  done
  [ -z \"\$_chip\" ] && [ -r /sys/class/thermal/thermal_zone0/temp ] && _chip=\$(cat /sys/class/thermal/thermal_zone0/temp 2>/dev/null)
  case \"\$_bt\" in [0-9]*) [ \"\$_bt\" -gt 1000 ] && _bt=\$((_bt / 100));; esac   # some kernels report millidegrees
  case \"\$_lvl\" in ''|*[!0-9]*) _why=\"\$_why battery level unreadable;\";; *) [ \"\$_lvl\" -lt 30 ] && _why=\"\$_why battery \${_lvl}% < 30%;\";; esac
  case \"\$_bt\" in ''|*[!0-9]*) _why=\"\$_why battery temperature unreadable;\";; *) [ \"\$_bt\" -ge 450 ] && _why=\"\$_why battery \$((_bt / 10)).\$((_bt % 10)) C >= 45 C;\";; esac
  case \"\$_chip\" in ''|*[!0-9]*) _why=\"\$_why chip temperature unreadable;\";; *) [ \"\$_chip\" -ge 70000 ] && _why=\"\$_why chip \$((_chip / 1000)) C >= 70 C;\";; esac
  if [ -n \"\$_why\" ]; then echo \"PHONE GATE REFUSED START:\${_why} (need battery >= 30%, battery < 45 C, chip < 70 C)\" >&2; return 3; fi
  echo \"phone gate OK: battery \${_lvl}%, battery \$((_bt / 10)).\$((_bt % 10)) C, chip \$((_chip / 1000)) C\"
  return 0
}
phone_gate && chmod +x ~/qwen4/qwen4_s26u && \
    ADSP_LIBRARY_PATH=\"\$HOME/qwen4;/vendor/dsp/cdsp;/vendor/lib/rfsa/dsp/sdk\" \
    LD_LIBRARY_PATH=\"\$HOME/qwen4:/system/lib64:/vendor/lib64\" \
    ~/qwen4/qwen4_s26u --model ~/qwen4/qwen4_s26u.bin --engram ~/qwen4/engram_int4.bin --tokenizer ~/qwen4/tokenizer.qw4 --backend v81 --expert-cache-mb $EXPERT_CACHE_MB --mtp --serve 127.0.0.1:8080"
else
  echo ">>> Deploying Qwen4 Hexagon v81 engine via ADB..."
  adb_gate || { echo "Not deploying: phone safety gate refused." >&2; exit 3; }
  adb wait-for-device
  adb shell "mkdir -p /data/local/tmp/qwen4"
  adb push "$ROOT_DIR/build/android/qwen4_s26u" "$ROOT_DIR/build/android/libqwen4_npu_skel.so" /data/local/tmp/qwen4/
  [ -f "$MODEL_BIN" ] && adb push "$MODEL_BIN" /data/local/tmp/qwen4/qwen4_s26u.bin
  [ -f "$ENGRAM_BIN" ] && adb push "$ENGRAM_BIN" /data/local/tmp/qwen4/engram_int4.bin
  [ -f "$TOK_BIN" ] && adb push "$TOK_BIN" /data/local/tmp/qwen4/tokenizer.qw4
  adb shell "phone_gate() {
  # Phone safety gate (owner's fixed rules, 2026-12-18). Runs ON the phone. Fails CLOSED: any value that
  # cannot be read, or is not a plain number, refuses the start. Limits: battery >= 30%, battery < 45 C, chip < 70 C.
  _lvl=\"\"; _bt=\"\"; _chip=\"\"; _why=\"\"
  if [ -r /sys/class/power_supply/battery/capacity ]; then _lvl=\$(cat /sys/class/power_supply/battery/capacity 2>/dev/null); fi
  if [ -r /sys/class/power_supply/battery/temp ]; then _bt=\$(cat /sys/class/power_supply/battery/temp 2>/dev/null); fi
  if [ -z \"\$_lvl\" ] || [ -z \"\$_bt\" ]; then
    # Termux cannot read /sys/class/power_supply (permission denied); the phone's own adb shell (uid 2000) can.
    _d=\"\"
    if command -v dumpsys >/dev/null 2>&1; then _d=\$(dumpsys battery 2>/dev/null)
    elif command -v adb >/dev/null 2>&1; then _d=\$(adb -s 127.0.0.1:5555 shell dumpsys battery 2>/dev/null | tr -d '\\r'); fi
    [ -z \"\$_lvl\" ] && _lvl=\$(printf '%s\\n' \"\$_d\" | awk '/^[[:space:]]*level:/ {print \$2; exit}')
    [ -z \"\$_bt\" ] && _bt=\$(printf '%s\\n' \"\$_d\" | awk '/^[[:space:]]*temperature:/ {print \$2; exit}')
  fi
  for _z in /sys/class/thermal/thermal_zone*; do
    [ -r \"\$_z/type\" ] && [ -r \"\$_z/temp\" ] || continue
    case \"\$(cat \"\$_z/type\" 2>/dev/null)\" in
      cpu*|gpuss*|nsph*|qmx*) _t=\$(cat \"\$_z/temp\" 2>/dev/null)
        case \"\$_t\" in ''|*[!0-9]*) continue;; esac
        [ -z \"\$_chip\" ] || [ \"\$_t\" -gt \"\$_chip\" ] && _chip=\$_t;;
    esac
  done
  [ -z \"\$_chip\" ] && [ -r /sys/class/thermal/thermal_zone0/temp ] && _chip=\$(cat /sys/class/thermal/thermal_zone0/temp 2>/dev/null)
  case \"\$_bt\" in [0-9]*) [ \"\$_bt\" -gt 1000 ] && _bt=\$((_bt / 100));; esac   # some kernels report millidegrees
  case \"\$_lvl\" in ''|*[!0-9]*) _why=\"\$_why battery level unreadable;\";; *) [ \"\$_lvl\" -lt 30 ] && _why=\"\$_why battery \${_lvl}% < 30%;\";; esac
  case \"\$_bt\" in ''|*[!0-9]*) _why=\"\$_why battery temperature unreadable;\";; *) [ \"\$_bt\" -ge 450 ] && _why=\"\$_why battery \$((_bt / 10)).\$((_bt % 10)) C >= 45 C;\";; esac
  case \"\$_chip\" in ''|*[!0-9]*) _why=\"\$_why chip temperature unreadable;\";; *) [ \"\$_chip\" -ge 70000 ] && _why=\"\$_why chip \$((_chip / 1000)) C >= 70 C;\";; esac
  if [ -n \"\$_why\" ]; then echo \"PHONE GATE REFUSED START:\${_why} (need battery >= 30%, battery < 45 C, chip < 70 C)\" >&2; return 3; fi
  echo \"phone gate OK: battery \${_lvl}%, battery \$((_bt / 10)).\$((_bt % 10)) C, chip \$((_chip / 1000)) C\"
  return 0
}
phone_gate && chmod +x /data/local/tmp/qwen4/qwen4_s26u && \
    ADSP_LIBRARY_PATH='/data/local/tmp/qwen4;/vendor/dsp/cdsp;/vendor/lib/rfsa/dsp/sdk' \
    LD_LIBRARY_PATH='/data/local/tmp/qwen4:/system/lib64:/vendor/lib64' \
    /data/local/tmp/qwen4/qwen4_s26u --model /data/local/tmp/qwen4/qwen4_s26u.bin --engram /data/local/tmp/qwen4/engram_int4.bin --tokenizer /data/local/tmp/qwen4/tokenizer.qw4 --backend v81 --expert-cache-mb $EXPERT_CACHE_MB --mtp --serve 127.0.0.1:8080"
fi
