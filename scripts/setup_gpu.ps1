# Switch this machine from CPU-only PyTorch to CUDA PyTorch.
#
# Usage:
#   powershell -ExecutionPolicy Bypass -File scripts/setup_gpu.ps1
#   powershell -ExecutionPolicy Bypass -File scripts/setup_gpu.ps1 -Cuda cu121 -Torch 2.5.1 -Torchvision 0.20.1
#
# Default is the CUDA 12.6 wheel matching the installed torch version.
# If your GPU is Pascal (sm_61, e.g. Quadro P2000) and the new wheel reports
# "no kernel image is available", re-run with the cu121 fallback shown below.

param(
    [string]$Cuda = "cu126",
    [string]$Torch = "",
    [string]$Torchvision = ""
)

$ErrorActionPreference = "Stop"
Write-Host "=== Current state ===" -ForegroundColor Cyan
python scripts/check_gpu.py
$before = $LASTEXITCODE

Write-Host "`n=== Installing CUDA PyTorch ($Cuda) ===" -ForegroundColor Cyan
$pkgs = @("torch", "torchvision")
if ($Torch)       { $pkgs[0] = "torch==$Torch" }
if ($Torchvision) { $pkgs[1] = "torchvision==$Torchvision" }

python -m pip install --upgrade @pkgs --index-url "https://download.pytorch.org/whl/$Cuda"

Write-Host "`n=== Verifying ===" -ForegroundColor Cyan
python scripts/check_gpu.py
if ($LASTEXITCODE -ne 0) {
    Write-Host "`nInstall finished but the GPU is still not usable." -ForegroundColor Yellow
    Write-Host "Pascal (sm_61) fallback:" -ForegroundColor Yellow
    Write-Host "  powershell -ExecutionPolicy Bypass -File scripts/setup_gpu.ps1 -Cuda cu121 -Torch 2.5.1 -Torchvision 0.20.1" -ForegroundColor Yellow
    exit 1
}

Write-Host "`nDone. Next full run:" -ForegroundColor Green
Write-Host "  python -m src.train --device 0 --imgsz 640 --batch 8 --epochs 80 --tag yolo11n_gpu"
Write-Host "  python -m src.evaluate --weights models/yolo11n_gpu_best.pt --tag yolo11n_gpu --device 0 --imgsz 640"
