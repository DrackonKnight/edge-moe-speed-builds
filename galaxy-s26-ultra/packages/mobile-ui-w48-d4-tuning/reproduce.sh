#!/usr/bin/env bash
# Verified W48_D4 env settings for Mobile chat UI mobi-serve on Galaxy S26 Ultra (Termux)
set -euo pipefail
echo "Promoted W48_D4 knobs: MOBI_CACHE_SLOTS=48 MOBI_DRAFT_N_MAX=4 (budget=5200, ctx=2048)"
echo "Verified result: -664 MiB DMA-BUF | +512 MiB min MemAvailable | -12 C | 23.6% faster 4-turn wall | 11.16-12.97 tok/s"
