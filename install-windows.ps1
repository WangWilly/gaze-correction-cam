# Installs gaze correction for video files on Windows.
#
# Run from this folder in PowerShell:
#   powershell -ExecutionPolicy Bypass -File .\install-windows.ps1
#
# What it does:
#   1. Finds Python 3.12 (installs it with winget if missing)
#   2. Creates a virtual environment in .venv and installs the dependencies
#   3. Downloads the gaze model weights and the MediaPipe face model

$ErrorActionPreference = "Stop"
Set-Location -Path $PSScriptRoot

function Find-Python312 {
    try { & py -3.12 -c "import sys" 2>$null; if ($LASTEXITCODE -eq 0) { return @("py", "-3.12") } } catch {}
    $candidates = @(
        "$env:LOCALAPPDATA\Programs\Python\Python312\python.exe",
        "C:\Program Files\Python312\python.exe"
    )
    foreach ($c in $candidates) { if (Test-Path $c) { return @($c) } }
    return $null
}

Write-Host "== Checking for Python 3.12 ==" -ForegroundColor Cyan
$py = Find-Python312
if (-not $py) {
    Write-Host "Python 3.12 not found; installing it with winget..."
    winget install --id Python.Python.3.12 -e --source winget --accept-package-agreements --accept-source-agreements
    $py = Find-Python312
    if (-not $py) { throw "Python 3.12 install did not complete. Install it from python.org, then run this script again." }
}
Write-Host "Using: $($py -join ' ')"

Write-Host "== Creating virtual environment (.venv) ==" -ForegroundColor Cyan
if (-not (Test-Path ".venv\Scripts\python.exe")) {
    if ($py.Count -gt 1) { & $py[0] $py[1] -m venv .venv } else { & $py[0] -m venv .venv }
}
$venvPy = Join-Path $PSScriptRoot ".venv\Scripts\python.exe"

Write-Host "== Installing dependencies (TensorFlow is large; this takes a few minutes) ==" -ForegroundColor Cyan
& $venvPy -m pip install --upgrade pip
& $venvPy -m pip install -r requirements-windows.txt
if ($LASTEXITCODE -ne 0) { throw "pip install failed" }

Write-Host "== Downloading model files ==" -ForegroundColor Cyan
$ProgressPreference = "SilentlyContinue"   # makes Invoke-WebRequest much faster
if (-not (Test-Path "weights\warping_model\flx\12\L\checkpoint")) {
    Invoke-WebRequest "https://github.com/WangWilly/gaze-correction-cam/releases/download/v0.1.1/weights.zip" -OutFile "weights.zip"
    Expand-Archive "weights.zip" -DestinationPath "." -Force
    Remove-Item "weights.zip"
}
New-Item -ItemType Directory -Force -Path "models" | Out-Null
if (-not (Test-Path "models\face_landmarker.task")) {
    Invoke-WebRequest "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task" -OutFile "models\face_landmarker.task"
}

Write-Host "== Checking the install ==" -ForegroundColor Cyan
& $venvPy -c "import tensorflow, mediapipe, cv2, imageio_ffmpeg; print('tensorflow', tensorflow.__version__, '| mediapipe', mediapipe.__version__, '| opencv', cv2.__version__)"
if ($LASTEXITCODE -ne 0) { throw "Import check failed" }

Write-Host ""
Write-Host "Installed. To fix eye contact in a video:" -ForegroundColor Green
Write-Host "  .\fix-eye-contact.bat ""C:\path\to\video.mp4"""
