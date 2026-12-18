# round9_wmi_launch.ps1 - launch a Round 9 Model B cmd WMI-detached (Maintainer 2026-12-18)
param([string]$Cmd)
if (Get-CimInstance Win32_Process -Filter "Name='llama-server.exe'") { throw 'a llama-server is running; stop it first (single-model rule)' }
$r = Invoke-CimMethod -ClassName Win32_Process -MethodName Create -Arguments @{ CommandLine = "cmd.exe /c $Cmd"; CurrentDirectory = 'C:\Users\<ASUS_USER>\qwen4_abliterated_home' }
"ReturnValue=$($r.ReturnValue) PID=$($r.ProcessId)"
