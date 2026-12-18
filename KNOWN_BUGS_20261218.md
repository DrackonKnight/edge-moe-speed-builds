# Known stale-code bugs — measured 2026-12-18

## Pocket Jaz / Jazz 2 APK (source NOT in this repo)
Live trace: permanent `PocketJaz::EngineWakeLock` (acquired in onCreate, no timeout, released only onDestroy), monitor loop `Thread.sleep(1500)` calling publishSnapshot -> updateNotification every 1.5 s, plugged-in discharge ~1.1 A at 42%. Fixes required in APK source before republishing: throttle notification to on-change/>=30 s, acquire wakelock with timeout / release when idle, exponential backoff on failed fetch. Do not ship older APK code as current.

## Asus launchers in this repo
`--poll 100 --poll-batch 1` spin measured ~8.3 cores on Wraith seat 2026-12-18; test lower poll after current runs, gate tok/s before promoting. Duplicate `-c 8192` before later `-c 16384` removed from round9 launchers in this commit (later value was winning).

## Phone web UI
Status poll now backs off 4 s -> 60 s on fetch failure instead of fixed-interval hunting.
