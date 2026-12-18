$ErrorActionPreference = 'Stop'
$log = 'C:\Users\<ASUS_USER>\agent_scratch_20261217\hybridA_8091.log'
$err = 'C:\Users\<ASUS_USER>\agent_scratch_20261217\hybridA_8091.err.log'
$bat = 'C:\Users\<ASUS_USER>\agent_scratch_20261217\run_hybridA_8091.cmd'
$old = @(Get-CimInstance Win32_Process -Filter "Name='llama-server.exe'" | Where-Object { $_.CommandLine -match '--port 8091' })
foreach ($p in $old) { Stop-Process -Id $p.ProcessId -Force -ErrorAction SilentlyContinue }
for ($i=0; $i -lt 25; $i++) { if (-not (Get-NetTCPConnection -LocalPort 8091 -State Listen -ErrorAction SilentlyContinue)) { break }; Start-Sleep -Seconds 1 }
$cmdLine = '@echo off' + [Environment]::NewLine + '"C:\Users\<ASUS_USER>\asus_qwen4_engine\bin-asus-stage55\llama-server.exe" -m "C:\Users\<ASUS_USER>\qwen4_test_2026-12-10\models\Qwen4-35B-A3B-model-a-hybrid-A.gguf" -ngl 99 -cmoe -ot per_layer_token_embd=CPU,token_embd.weight=CPU --load-mode dio --lazy-mode on --no-host --spec-type draft-mtp --spec-draft-n-max 2 --spec-draft-n-ubatch 64 --spec-draft-prio 2 --spec-draft-poll 1 --mmproj "C:\Users\<ASUS_USER>\qwen4_test_2026-12-10\models\mmproj-Qwen4-35B-A3B-MXFP4_MOE_developer.gguf" --no-mmproj-offload --image-max-tokens 512 --moe-cache-mib 1024 --moe-cache-cpu-share 0.90 --poll 100 --poll-batch 1 --prio 2 --prio-batch 2 -fa on -c 36000 -ctk q8_0 -ctv q4_0 --no-context-shift -ctxcp 2 -cms 1024 -t 8 -tb 12 -b 2048 -ub 1024 --cache-ram 0 --repeat-penalty 1.08 --repeat-last-n 256 --presence-penalty 0.2 --min-p 0.01 --host 127.0.0.1 --port 8091 -np 1 --no-webui --metrics --jinja --slot-save-path "C:\Users\<ASUS_USER>\asus_qwen4_engine\slot_cache" 1>"C:\Users\<ASUS_USER>\agent_scratch_20261217\hybridA_8091.log" 2>"C:\Users\<ASUS_USER>\agent_scratch_20261217\hybridA_8091.err.log"'
Set-Content -Path $bat -Value $cmdLine -Encoding ASCII
$res = Invoke-CimMethod -ClassName Win32_Process -MethodName Create -Arguments @{ CommandLine = ('cmd.exe /c ' + $bat) }
Write-Host ('WMI_RETURN: ' + $res.ReturnValue + ' PID: ' + $res.ProcessId)
$ready = $false; $elapsed = 0
for ($i=0; $i -lt 180; $i++) { $elapsed = $i; try { $h = Invoke-RestMethod -Uri 'http://127.0.0.1:8091/health' -TimeoutSec 2; if ($h.status -eq 'ok') { $ready = $true; break } } catch {}; Start-Sleep -Seconds 1 }
Write-Host ('READY: ' + $ready + ' elapsed: ' + $elapsed + 's')
Write-Host ('GPU_AFTER_LOAD: ' + (& nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader))
