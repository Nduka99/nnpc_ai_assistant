<#
Stops PetroKnowledge's live demo processes cleanly to free the laptop GPU:
its watchdog, its own cloudflared binary, petroknowledge serve (port 8091),
and its four llama-server processes (ports 8080, 8082, 8084, 8085).
Postgres and any other project's tunnels or containers are left untouched.

Run from the repository root:  powershell -ExecutionPolicy Bypass -File scripts/stop-demo.ps1
#>
$ErrorActionPreference = "SilentlyContinue"
$Root = Split-Path -Parent $PSScriptRoot
$Tunnel = Join-Path $Root "tools\cloudflared\cloudflared.exe"

# 1. Stop the watchdog script first so it does not restart anything below.
Get-CimInstance Win32_Process |
    Where-Object { $_.CommandLine -like "*scripts*start-demo.ps1*" -and $_.ProcessId -ne $PID } |
    ForEach-Object { Stop-Process -Id $_.ProcessId -Force }

# 2. Stop only this repository's own cloudflared binary.
Get-Process cloudflared |
    Where-Object { $_.Path -eq $Tunnel } |
    ForEach-Object { Stop-Process -Id $_.Id -Force }

# 3. Stop the FastAPI app on 8091 and the four PetroKnowledge model servers.
foreach ($port in @(8091, 8080, 8082, 8084, 8085)) {
    Get-NetTCPConnection -LocalPort $port -State Listen |
        Select-Object -ExpandProperty OwningProcess -Unique |
        ForEach-Object { Stop-Process -Id $_ -Force }
}

Write-Output "PetroKnowledge demo stopped (GPU freed; Postgres and other tunnels untouched)."
