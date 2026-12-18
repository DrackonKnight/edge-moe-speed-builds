# Galaxy S26 Ultra — Mobile chat UI W48_D4 Hexagon DMA-BUF & Speculative Draft Tuning

- **Device:** `galaxy-s26-ultra` (Android 16 / Termux, Snapdragon 8 Elite Gen 5 / Hexagon v81 NPU)
- **Package Slug:** `mobile-ui-w48-d4-tuning`
- **Status:** `promoted` (Live on `:8090` / `:8092`, passed 2 full red-team passes)

## What Was Tried
Mapped the exact 4,744.4 MiB Hexagon DMA-BUF allocation inside `mobi-serve` (`MobiInfer` v0.4.10), added a zero-patch env bridge in `mobi-serve.cpp` exposing official `MiniCPM47Runtime` knobs, benchmarked 9 configurations across cache slots and DFlash2 draft depth, and promoted the strictly dominant winner **`W48_D4`** (`MOBI_CACHE_SLOTS=48`, `MOBI_DRAFT_N_MAX=4`).

## Why
At `budget=5200` with 64 cache slots, Hexagon DMA-BUF consumed 4,744.4 MiB, starving Android RAM, pushing swap up, and driving peak thermals to 83.3 °C. Trimming redundant MoE cache slots from 64 -> 48 while raising DFlash2 draft depth to 4 gave massive RAM + thermal relief *and* faster wall-clock decode.

## Exact Current State
- **Promoted & Live:** **-664 MiB** Hexagon DMA-BUF (`4,080.4 MiB`), **+512 MiB** higher minimum `MemAvailable` (`1,655 MiB`), **-12 °C** cooler (`71.3 °C` peak), **23.6% faster** 4-turn wall time (`82.1 s`), hitting **11.16–12.97 tok/s** with **>56% draft acceptance**.
- **Verified:** Passed 2 full red-team passes + live Oracle mode turn on `:8092` at 67 °C before resetting cleanly to default.
- **Rollback:** Instant rollback saved on Galaxy S26 Ultra.

## How to Reproduce / Deploy
```bash
./reproduce.sh
```

## Credits & Attribution
- **OpenBMB / MobiInfer Team:** MobiInfer v0.4.10 (`libmobiinfer.so`, `MiniCPM47Runtime`) — Official Hexagon HTP runtime and configuration knobs.
- **Qwen Team (Alibaba Cloud):** https://github.com/QwenLM — Qwen4-35B-A3B model.
- **Project Modifications (Kenneth Lanham III):** DMA-BUF forensic map, `mobi-serve.cpp` env bridge, 9-config sweep, and 2-pass red-team verification.
