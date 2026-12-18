# Verified MacBook Neo 3-Stream Metal + NVMe Micro-Test Summary (2026-12-17)

- **Hardware:** Apple A18 Pro, 5-core Metal 4 GPU, 8 GB Unified RAM, Apple Fabric NVMe SSD, MLX 0.32.4
- **Isolation:** Paused `:8090` via `.vision_swap`, ran 40-layer simulated MoE decode (4/8/16 MB per layer), restored `:8090` cleanly.
- **Peak Metal Memory:** `48.9 MB` (<1% of 5.33 GiB limit) | **Peak RSS:** `177.9 MB` | **Max Diff:** `0.00e+00` (bit-for-bit identical).

| Regime | Block/Layer | 1-Stream | 2-Stream | 3-Stream | 3 vs 1 | 3 vs 2 |
|---|---:|---:|---:|---:|---:|---:|
| Cold NVMe (`F_NOCACHE=1`) | 4 MB | 13.55 tok/s | 21.98 tok/s | 21.77 tok/s | **1.61x** | 0.99x |
| Cold NVMe (`F_NOCACHE=1`) | 8 MB | 10.31 tok/s | 15.36 tok/s | 14.58 tok/s | **1.42x** | 0.95x |
| Cold NVMe (`F_NOCACHE=1`) | 16 MB | 5.34 tok/s | 7.86 tok/s | 8.08 tok/s | **1.51x** | **1.03x** |
| Warm Cache (`F_NOCACHE=0`) | 4 MB | 33.07 tok/s | 40.81 tok/s | **55.41 tok/s** | **1.68x** | **1.36x (100% overlap)** |
| Warm Cache (`F_NOCACHE=0`) | 8 MB | 10.09 tok/s | 15.28 tok/s | **19.33 tok/s** | **1.92x** | **1.26x** |
| Warm Cache (`F_NOCACHE=0`) | 16 MB | 8.52 tok/s | 7.01 tok/s | **10.07 tok/s** | **1.18x** | **1.44x** |
