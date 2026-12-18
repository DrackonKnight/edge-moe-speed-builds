# MacBook Neo Qwen3.5-4B raw speed push - REPORT (2026-12-17, finished ~9:55 PM ET)

## Outcome
Speculative decoding was NOT promoted. The verified non-speculative baseline is live on :8090 and healthy:
Qwen3.5-4B-heretic-2.0-MLX-4bit-g128, mlx_lm_fast_server.py, prompt-cache-size 4 / 512 MiB, no draft model.

## Hardware ceiling
- A18 Pro, 5 GPU cores. Metal bandwidth 44.3 GB/s read. Weights 2.236 GB -> ~19.8 tok/s single-token ceiling. Direct MLX 18.6-18.9 tok/s (~95%).
- fold_app costs ~0.2 tok/s. Wired limit: no gain.

## Live :8090 pure decode (tok/s)
| Test | Baseline greedy | Spec greedy | Spec temp 0.6 (2 reps) |
|---|---|---|---|
| T1 bugfix | 17.2-17.5 | 37.1 | 28.2 / 28.4 |
| T2 intervals | 19.0-19.3 | 25.9 | 21.7 / 20.7 |
| T3 JSON | 17.6-18.3 | 32.9 | 30.5 / 30.5 |
| T4 math | 17.9-18.2 | 24.7 | 18.8 / 22.6 |
| T5 fake flag | 18.0-18.2 | 17.2 | 17.2 / 20.1 |
| prose | 18.7 | 15.0 | 13.4 / 15.3 |

## Intelligence
- Spec: 5/5 at temp 0.0, 5/5 and 5/5 at temp 0.6, zero refusals. Greedy text differs from baseline on 3/5 prompts (wording only, answers correct).
- Baseline restored: 5/5 greedy. temp 0.6: 5/5 then 4/5 because of a sampling arithmetic slip (1976 instead of 2076).
- The 21:08 4/5: T4 at max_tokens 220 ends before 12288 is printed.

## Why not promoted
- Prefix cache broken under spec: repeated 2.1k prompt 20.5 s vs baseline warm 0.3-0.7 s (sequential server path does not save system segment).
- Prose slower; peak footprint 3.7-4.3 GB vs ~3.0-3.9 GB.

## Hands / vision on restored baseline
- Hands: search, shell, chain, bad-path PASS. /tmp read_file refused by harness path rule; same read from ~ passed.
- Vision swap PASS; :8090 returned as baseline.

## Files
- Spec code kept, inactive: ~/neo_obsidian_ui/mlx_qwen35_spec.py, draft ~/neo_mlx_engine/Qwen3.5-0.8B-4bit-g128-text.
- Backups: start script + fast server .bak_20261217_210740 (originals) and .bak_20261217_214743 (spec-era); neo_vision.py .bak_20261217_212808.
- Maps updated (with .bak_*): ~/neo_agent_home/ARCHITECTURE_AND_SPEED_MAP.md, ~/neo_mlx_engine/ARCHITECTURE_AND_SPEED_MAP.md.
