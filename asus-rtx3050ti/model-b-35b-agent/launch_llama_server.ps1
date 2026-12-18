# Starts HIS OWN llama-server on 127.0.0.1:8097. Run only when Model A's work and the 8096 eval are finished.
# WHY the checks: Model A's brain uses the GPU and ~16 GB RAM is shared; two heavy models at once can crash the box.
param([int]$Port = 8097, [int]$Ngl = 0, [string]$LlamaServer = "C:\Users\<ASUS_USER>\asus_qwen4_engine\bin-asus-stage55\llama-server.exe", [int]$Threads = 0, [string[]]$ExtraArgs = @())
# $Threads: 0 = llama.cpp default. WHY (2026-12-11): the ASUS has 6 cores and Model A already uses -t 6; -Threads 4 (the vetted deep-eval setting) leaves her headroom.
$extra = @(); if ($Threads -gt 0) { $extra = @("-t", $Threads, "--cache-ram", "0") }
$busy = 8091,8092,8096,11435 | ForEach-Object { Get-NetTCPConnection -State Listen -LocalPort $_ -ErrorAction SilentlyContinue } | Where-Object { $_ }
if ($Port -in 8091,8092,8096,11435) { throw "port $Port belongs to another local service" }
if ($busy.LocalPort -contains 8096) { throw "8096 (JHS-93 deep eval) is running; wait for it to finish" }
$cfg = Get-Content "$PSScriptRoot\config.json" -Raw | ConvertFrom-Json
& $LlamaServer -m $cfg.model --host 127.0.0.1 --port $Port -ngl $Ngl -c 8192 --jinja @extra @ExtraArgs


