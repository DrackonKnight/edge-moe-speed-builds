#!/bin/bash
# start_qwen35_4b_mlx_8090.sh - NATIVE MLX engine: Qwen3.5-4B-heretic-2.0 (4-bit-g128) + Qwen3.5-0.8B-4bit-g128-text
# Exact O(1)-rewindable GatedDeltaNet speculative decoding + segment prefix-cache checkpointing on :8090.
# Rollback: MLX_DRAFT_MODEL=none start_qwen35_4b_mlx_8090.sh start (or restore .bak_*)
ENG="$HOME/neo_mlx_engine"; UI_DIR="$HOME/neo_obsidian_ui"; LOG="$UI_DIR/logs"; mkdir -p "$LOG"
PY="$ENG/venv/bin/python"
[ -z "$MLX_MODEL" ] && MLX_MODEL="$ENG/Qwen3.5-4B-heretic-2.0-MLX-4bit-g128"
[ -z "$MLX_DRAFT_MODEL" ] && MLX_DRAFT_MODEL="$ENG/Qwen3.5-0.8B-4bit-g128-text"
[ -z "$MLX_NUM_DRAFT" ] && MLX_NUM_DRAFT="5"
case "$1" in
  start)
    if curl -s -m 2 http://127.0.0.1:8090/health >/dev/null; then echo "already up on 8090"; exit 0; fi
    if pgrep -f "flux2klein/server.py" >/dev/null; then echo "REFUSING: FLUX.2 Klein server is running."; exit 1; fi
    if pgrep -f "(^|/)llama-server |mlx_lm(_fast_server.py| server)" >/dev/null; then echo "REFUSING: a llama-server or mlx_lm process is already running:"; pgrep -fl "llama-server|mlx_lm" | cut -c1-120; exit 1; fi
    if [ "$MLX_DRAFT_MODEL" != "none" ] && [ -d "$MLX_DRAFT_MODEL" ]; then
      nohup "$PY" "$(dirname "$0")/mlx_lm_fast_server.py" --model "$MLX_MODEL" --draft-model "$MLX_DRAFT_MODEL" --num-draft-tokens "$MLX_NUM_DRAFT" --host 127.0.0.1 --port 8090 --chat-template-args '{"enable_thinking":false}' --temp 0.6 --top-p 0.8 --top-k 20 --min-p 0.01 --max-tokens 1024 --prompt-cache-size 4 --prompt-cache-bytes 268435456 --prefill-step-size 1024 --decode-concurrency 1 --prompt-concurrency 1 >"$LOG/engine.log" 2>&1 &
    else
      nohup "$PY" "$(dirname "$0")/mlx_lm_fast_server.py" --model "$MLX_MODEL" --host 127.0.0.1 --port 8090 --chat-template-args '{"enable_thinking":false}' --temp 0.6 --top-p 0.8 --top-k 20 --min-p 0.01 --max-tokens 1024 --prompt-cache-size 4 --prompt-cache-bytes 268435456 --prefill-step-size 1024 --decode-concurrency 1 --prompt-concurrency 1 >"$LOG/engine.log" 2>&1 &
    fi
    echo $! > "$LOG/engine.pid"
    for i in $(seq 1 120); do
      [ "$(curl -s -m 2 -o /dev/null -w '%{http_code}' http://127.0.0.1:8090/health)" = 200 ] && { echo "MLX Qwen3.5-4B + 0.8B SpecDec (prefix-cache) up on 8090 (pid $(cat $LOG/engine.pid)) after $i s"; exit 0; }
      sleep 1
    done
    echo "did not come up; see $LOG/engine.log"; exit 1;;
  stop)
    [ -f "$LOG/engine.pid" ] && kill "$(cat $LOG/engine.pid)" 2>/dev/null
    sleep 2
    pkill -f "mlx_lm_fast_server.py .*--port 8090" 2>/dev/null || true
    pkill -f "mlx_lm server .*--port 8090" 2>/dev/null || true
    sleep 1; rm -f "$LOG/engine.pid"; echo stopped;;
  status)
    curl -s -m 3 http://127.0.0.1:8090/health; echo; pgrep -fl "llama-server|mlx_lm" | cut -c1-120;;
  *) echo "usage: $0 start|stop|status";;
esac
