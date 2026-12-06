"""Check whether PyTorch can actually use the GPU on this machine.

Usage:
    python scripts/check_gpu.py

Exit code 0 = GPU usable for training.
Exit code 1 = CPU-only build or an incompatible GPU/arch.
"""

from __future__ import annotations

import sys

import torch


def main() -> int:
    print(f"torch {torch.__version__}  (CUDA build: {torch.version.cuda})")

    if not torch.cuda.is_available():
        print("\nCUDA is NOT available.")
        if torch.version.cuda is None:
            print("This is a CPU-only PyTorch build. Install the CUDA build:")
            print('  python -m pip install torch torchvision --index-url '
                  'https://download.pytorch.org/whl/cu126')
            print("or run:  powershell -ExecutionPolicy Bypass -File scripts/setup_gpu.ps1")
        else:
            print("A CUDA build is present but no device was found. Check the driver "
                  "with `nvidia-smi`.")
        return 1

    idx = torch.cuda.current_device()
    props = torch.cuda.get_device_properties(idx)
    cap = f"{props.major}.{props.minor}"
    print(f"GPU: {props.name}  |  capability sm_{props.major}{props.minor}  |  "
          f"{props.total_memory / 1024**3:.1f} GB  |  {props.multi_processor_count} SMs")

    try:
        a = torch.randn(512, 512, device="cuda")
        b = a @ a
        torch.cuda.synchronize()
        print(f"matmul ok, checksum = {b.sum().item():.3f}")
    except RuntimeError as exc:
        print(f"\nGPU found but a kernel failed: {exc}")
        if "no kernel image" in str(exc):
            print("This PyTorch build dropped support for your GPU architecture "
                  f"(sm_{props.major}{props.minor}, e.g. Pascal).")
            print("Use the older CUDA 12.1 stack instead:")
            print("  python -m pip install torch==2.5.1 torchvision==0.20.1 "
                  "--index-url https://download.pytorch.org/whl/cu121")
        return 1

    print("\nGPU is usable. Train with:  python -m src.train --device 0 --imgsz 640 --batch 8")
    if props.total_memory < 6 * 1024**3:
        print("Small VRAM detected: start with --batch 8 at 640, or --batch 16 at 480.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
