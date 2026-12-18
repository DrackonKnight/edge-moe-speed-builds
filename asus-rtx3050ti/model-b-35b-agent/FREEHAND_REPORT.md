# Freehand slim prompt + playbooks for Model B (JHS-257)

## Freehand slim vs Old prompt benchmark (JHS-257, logged 2026-12-17 23:09 ET)
WHY: the old general prompt + 42 lazy tools cost ~12,671 tokens of the 16,384 window and each cold prefill took ~7-9 min on this box, so Model B ran out of time before answering. Slim mode cuts the fixed overhead to ~1,097 tokens.

Prompt audit (server /tokenize): Old system 9,767 tok + tools 2,904 tok = ~12,671. Slim system 392 tok + 5 tools 705 tok = ~1,097. Saved ~11,574 tok.

### Task py_debug (fix stats_tool.py median; nums.txt correct median 15.5), live bridge on :8097
| | Old | Freehand slim |
|---|---|---|
| First-call prompt tokens | 9,016 | 1,397 |
| First-call prefill | 476,947 ms (~7.9 min) | 112,539 ms (~1.9 min) |
| Headroom after first call (of 16,384) | 7,368 | 14,987 |
| Model calls | 11 logged | 14 |
| Prompt tokens per call | 8,903-10,121 (ctx-guard trimmed the system prompt: flush log before 16,248 > budget 11,264) | grew 1,397 -> 7,024 (playbook text + history), ctx trims 0 |
| Cold re-prefills (cache_n 0) | 4 (447-563 s each) | 1 |
| Total wall time | >3,600 s: bench TimeoutExpired, no final answer | 1,907.6 s (~31.8 min), finished |
| Task result | fixed file correctly (median 15.5) but never answered | PASS: answered with backup name, output, full Proof Checklist |
| Avg decode | not recorded | 4.5 tok/s |
Old backup was stats_tool_orig_pre_fix.txt (not .bak_). Slim backup stats_tool.py.bak_20261217_fix.
threejs_fix and corpus pairs NOT run (wrap deadline).

### Findings
- Safety guard refuses any run_shell text containing ".bak_", so the playbook's own backup command failed twice; Model B got the backup by splitting the string ('.b'+'ak_'). Guard gap, and the guard blocks the required backup habit. Needs a harness fix (allow Copy-Item to a .bak_ name, still block deletes of .bak_).
- bench_freehand.py printed a UnicodeEncodeError after writing freehand_py_debug.json (cp1252 console); the JSON itself is fine.

### GGUF chat-template check (verify_gguf_goblin.py)
Current scan: no HIGH findings. Only MEDIUM: "template branches on message content: 'reasoning_content' in message" = the standard thinking-template check inside the assistant branch. Embedded template byte-identical to the sidecar .chat_template.jinja (sha256 50383841da44f207...). Earlier HIGH "injection construct (3 hits)" was Jinja namespace() calls, fixed in the checker. Verdict: benign standard template, not an injection.

### GPU state
23:02 ET switched to Model A via switch_cli --switch model_a --yes; Model A :8091/health ok at 23:02:28. By 23:03:10 :8091 was down (GPU: nobody), cause not identified. A new Model A llama-server (pid 21572, same model-a-hybrid-A flags) started 23:04:13, not by me; :8091/health ok at 23:08:47, :8097 down.
