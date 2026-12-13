# Launches the Gnani AI Voice Claim server and creates a public HTTPS shareable link via Cloudflare Tunnel.
$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot

$cloudflared = "C:\Program Files (x86)\cloudflared\cloudflared.exe"
if (-not (Test-Path $cloudflared)) {
    $cmd = Get-Command cloudflared -ErrorAction SilentlyContinue
    if ($cmd) { $cloudflared = $cmd.Source }
    else { throw "cloudflared not found. Install with: winget install --id Cloudflare.cloudflared" }
}

Write-Host "Starting FastAPI server on http://localhost:8000 ..."
$server = Start-Process -FilePath ".\.venv\Scripts\python.exe" -ArgumentList "-m uvicorn app.main:app --host 0.0.0.0 --port 8000" -PassThru -NoNewWindow

try {
    Start-Sleep -Seconds 2
    Write-Host "Creating public HTTPS shareable link..."
    & $cloudflared tunnel --no-autoupdate --url http://localhost:8000
} finally {
    if ($server -and -not $server.HasExited) {
        Stop-Process -Id $server.Id -Force
    }
}
