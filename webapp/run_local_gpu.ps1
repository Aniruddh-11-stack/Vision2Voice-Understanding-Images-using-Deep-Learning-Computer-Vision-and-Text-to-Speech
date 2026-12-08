# Starts the Vision2Voice web app on this machine's GPU.  Usage:  .\webapp\run_local_gpu.ps1
$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
$py = Join-Path $root ".venv\Scripts\python.exe"
if (-not (Test-Path $py)) { throw "No .venv found in $root. Create it first (see webapp\backend\requirements-local-gpu.txt)." }

$env:KERAS_BACKEND = "torch"        # Keras on PyTorch/CUDA
$env:SPEECH_BACKEND = "local"       # NLLB + MMS-TTS on this machine, no Google calls
$env:HF_HUB_DISABLE_SYMLINKS_WARNING = "1"
$env:PYTORCH_CUDA_ALLOC_CONF = "expandable_segments:True"  # helps on 4 GB cards

& $py -c "import torch; print('CUDA:', torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else '')"
Set-Location (Join-Path $PSScriptRoot "backend")
& $py -m uvicorn app:app --host 127.0.0.1 --port 8000
