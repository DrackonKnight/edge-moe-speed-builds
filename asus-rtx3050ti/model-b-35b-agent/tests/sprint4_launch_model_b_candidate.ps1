# sprint4_launch_model_b_candidate.ps1 - Round 4 Model B (:8097) candidate launcher. Maintainer 2026-12-17.
# Starts Model B with the EXACT production MODEL_B_ARGS that gpu_model_switch.py uses (read from gpu_model_switch.py at run time),
# overriding only --moe-cache-mib and --spec-draft-n-ubatch. WHY: sweep candidates without editing production until promotion.
# Launch it WMI-detached (Invoke-CimMethod Win32_Process Create) so the SSH session ending cannot kill Model B.
param([int]$Cache = 512, [int]$Ubatch = 64, [string]$Label = 'cand', [switch]$DryRun)
$src = Get-Content 'C:\Users\<ASUS_USER>\AGENT_WRAPPER_30B_2026-10-18\gpu_model_switch.py' -Raw
$m = [regex]::Match($src, '(?ms)^MODEL_B_ARGS\s*=\s*\[(.*?)\]')
if (-not $m.Success) { throw 'MODEL_B_ARGS not found' }
$body = $m.Groups[1].Value
$items = @()
foreach ($t in [regex]::Matches($body, 'r?"((?:[^"\\]|\\.)*)"|str\(MODEL_B_CTX\)')) {
  if ($t.Value -eq 'str(MODEL_B_CTX)') {
    $c = [regex]::Match($src, '(?m)^MODEL_B_CTX\s*=\s*(\d+)'); $items += $c.Groups[1].Value
  } else { $items += $t.Groups[1].Value }
}
for ($i = 0; $i -lt $items.Count - 1; $i++) {
  if ($items[$i] -eq '--moe-cache-mib') { $items[$i+1] = "$Cache" }
  if ($items[$i] -eq '--spec-draft-n-ubatch') { $items[$i+1] = "$Ubatch" }
}
$stamp = Get-Date -Format 'yyyyMMdd_HHmmss'
$log = "C:\Users\<ASUS_USER>\qwen4_abliterated_home\logs\llama_8097_sprint4_${Label}_$stamp.log"
$argline = ($items | ForEach-Object { "'" + $_ + "'" }) -join ','
$inner = "`$env:LLAMA_MOE_CACHE_DIRECT_IO='1'; & 'C:\Users\<ASUS_USER>\qwen4_abliterated_home\launch_llama_server.ps1' -Port 8097 -Ngl 99 -Threads 0 -LlamaServer 'C:\Users\<ASUS_USER>\asus_qwen4_engine\bin-asus-stage55\llama-server.exe' -ExtraArgs @($argline) *> '$log'"
"ARGS($($items.Count)): $argline"
if ($DryRun) { exit 0 }
$script = "C:\Users\<ASUS_USER>\qwen4_abliterated_home\tests\sprint4_run_${Label}_$stamp.ps1"
Set-Content -Path $script -Value ("# Round 4 candidate $Label cache=$Cache ubatch=$Ubatch (Maintainer)`r`n" + $inner + "`r`n") -Encoding UTF8
Get-CimInstance Win32_Process -Filter "Name='llama-server.exe'" | Where-Object { $_.CommandLine -match '--port 8097\b' } | ForEach-Object { Stop-Process -Id $_.ProcessId -Force }
for ($i=0; $i -lt 40; $i++) { if (-not (Get-NetTCPConnection -LocalPort 8097 -State Listen -ErrorAction SilentlyContinue)) { break }; Start-Sleep 1 }
Start-Sleep 2
if (Get-CimInstance Win32_Process -Filter "Name='llama-server.exe'" | Where-Object { $_.CommandLine -match '--port 8091\b' }) { throw 'Model A :8091 is running; refusing to load two brains' }
Set-Location 'C:\Users\<ASUS_USER>\qwen4_abliterated_home'
& powershell -NoProfile -ExecutionPolicy Bypass -File $script
