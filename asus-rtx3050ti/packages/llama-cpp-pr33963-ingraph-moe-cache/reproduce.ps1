# Side-by-side blueprint runner for llama.cpp PR #33963 on ASUS
$ErrorActionPreference = "Stop"
Write-Host "Build ggml-org/llama.cpp >= b13220 (commit ade310008+) into a side-by-side folder, then sweep:"
Write-Host "  --load-mode none --lazy-mode on -ot per_layer_token_embd=CPU -ngl 99 --cpu-moe --moe-cache-mib 768 --moe-cache-cpu-share {0.0,0.25,0.40,0.60} --backend-sampling --spec-type draft-mtp --spec-draft-n-max 3 -fa on -ctk q8_0 -ctv q4_0 --prio 2 --poll 100"
