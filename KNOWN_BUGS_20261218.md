# Known Issues & Resolved Diagnostics (Updated 2026-12-20)

## Mobile Companion APK (source NOT in this repo)
Live trace (2026-12-18): permanent `EngineWakeLock` (acquired in `onCreate`, no timeout, released only in `onDestroy`), monitor loop `Thread.sleep(1500)` calling `publishSnapshot -> updateNotification` every 1.5 s, plugged-in discharge ~1.1 A at 42%. Fixes required in APK source before republishing: throttle notification to on-change / >=30 s, acquire wakelock with timeout / release when idle, exponential backoff on failed fetch. Do not ship older APK builds as current.

## ASUS RTX 3050 Ti Launchers
- **Poll-spin re-measurement (resolved 2026-12-19):** An initial 2026-12-18 trace attributed ~8.3 cores to `--poll 100 --poll-batch 1` on the Model B seat. Follow-up A-B-A testing (`2026-12-19`) measured `--poll 100` idle cost at **0.002 cores** and showed `--poll 0` with `moe=1024 / share=0.90` regressed mean throughput (`0.727×` ratio); `--poll 100` is retained.
- **Duplicate context flag (fixed 2026-12-18):** Duplicate `-c 8192` preceding `-c 16384` removed from Round 9 launchers.
- **Expert prefetching vs. reactive hot-cache (clarified 2026-12-19):** No speculative expert prefetching runs in the promoted C15 `b13435` launchers. Earlier 3-bit lookahead tests (OpenBMB 1-hop LES and HC-aware multi-hop cascading) achieved high prediction precision (`98.91%` 1-hop, `92.92%` 2-hop, `87.31%` 3-hop at confidence margin >=0.5) but saturated the Intel 670p QLC NVMe (`113.7k` vs `89.3k` IOs) and trailed the reactive cache (`9.08–9.84` vs `11.17 tok/s`). Live engines use reactive VRAM hot-expert caching (`--moe-cache-mib 960` Model A / `832` Model B) plus on-demand Direct I/O (`--load-mode dio --lazy-mode on`) and MTP-3 token drafting.

## Phone Web UI
Status poll now backs off `4 s -> 60 s` on fetch failure instead of fixed-interval polling.
