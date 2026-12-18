# Verified C12 launch verification helper for ASUS (:8091)
$ErrorActionPreference = "Stop"
Write-Host "Model A C12 promoted config: --moe-cache-mib 512, MTP-3, full k=8, resident mmproj."
Write-Host "Expected: 3,146-3,166 MiB peak VRAM | 22.36-23.73 tok/s warm | 5.01s vision."
nvidia-smi --query-gpu=memory.used,memory.free,temperature.gpu --format=csv,noheader
