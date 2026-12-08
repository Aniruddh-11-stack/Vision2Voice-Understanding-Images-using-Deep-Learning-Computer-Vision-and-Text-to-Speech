# Starts Vision2Voice Part 2 (Live + Offline voice agent).  Usage:  .\part2\run_part2.ps1
# Put your Gemini key in part2\.env as   GEMINI_API_KEY=...   (that file is git-ignored), or set it in the shell.
$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
$py = Join-Path $root ".venv\Scripts\python.exe"
if (-not (Test-Path $py)) { throw "No .venv found in $root. See part2\README.md for setup." }

$envFile = Join-Path $PSScriptRoot ".env"
if (Test-Path $envFile) {
  Get-Content $envFile | Where-Object { $_ -match '^\s*([A-Z_][A-Z0-9_]*)\s*=\s*(.*)\s*$' } | ForEach-Object {
    [Environment]::SetEnvironmentVariable($Matches[1], $Matches[2].Trim('"'), "Process")
  }
}
if (-not $env:GEMINI_API_KEY -and -not $env:GOOGLE_API_KEY) { Write-Host "No GEMINI_API_KEY: Live mode is off, Offline mode works." -ForegroundColor Yellow }

$env:HF_HUB_DISABLE_SYMLINKS_WARNING = "1"
$env:PYTORCH_CUDA_ALLOC_CONF = "expandable_segments:True"
Set-Location (Join-Path $PSScriptRoot "backend")
& $py -m uvicorn server:app --host 127.0.0.1 --port 8010
