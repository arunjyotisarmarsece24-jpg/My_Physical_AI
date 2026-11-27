"""
Hardware, AI/ML, Physics & Camera Compatibility Diagnostic Tool.

Run on local Windows/Linux PC or inside Google Colab GPU to verify:
- CPU, RAM, NVIDIA GPU (nvidia-smi)
- PyTorch CUDA vs CPU wheel status
- OpenCV + Webcam / Virtual Camera
- MuJoCo & Gymnasium physics stack
"""

from __future__ import annotations

import importlib
import importlib.metadata
import os
import platform
import shutil
import subprocess
import sys


def check_package(name: str) -> tuple[bool, str]:
    dist_map = {"cv2": "opencv-python"}
    try:
        mod = importlib.import_module(name)
        try:
            ver = importlib.metadata.version(dist_map.get(name, name))
        except importlib.metadata.PackageNotFoundError:
            ver = str(getattr(mod, "__version__", "installed"))
        return True, ver
    except Exception as exc:
        return False, f"unavailable ({type(exc).__name__})"


def main() -> int:
    print("=" * 72)
    print("MY_PHYSICAL_AI // HARDWARE, AI/ML & COLAB COMPATIBILITY CHECK")
    print("=" * 72)
    print(f"OS / Python : {platform.system()} {platform.release()} | Python {sys.version.split()[0]}")
    print(f"CPU Threads : {os.cpu_count()}")
    in_colab = "COLAB_GPU" in os.environ or "google.colab" in sys.modules
    print(f"Environment : {'Google Colab' if in_colab else 'Local PC'}")

    # Check nvidia-smi
    if shutil.which("nvidia-smi"):
        try:
            out = subprocess.check_output(
                ["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"],
                text=True,
                timeout=5,
            ).strip()
            print(f"NVIDIA GPU  : {out}")
        except Exception:
            print("NVIDIA GPU  : nvidia-smi present (query failed)")
    else:
        print("NVIDIA GPU  : Not detected via nvidia-smi")

    print("\n--- Core AI / ML / Vision / Physics Packages ---")
    pkgs = ["numpy", "scipy", "cv2", "torch", "torchvision", "ultralytics", "flask", "matplotlib", "mujoco", "gymnasium"]
    for pkg in pkgs:
        ok, info = check_package(pkg)
        mark = "[OK]" if ok else "[--]"
        print(f"  {mark} {pkg:<14}: {info}")

    ok_torch, _ = check_package("torch")
    if ok_torch:
        import torch
        print(f"\nPyTorch CUDA Available : {torch.cuda.is_available()}")
        if torch.cuda.is_available():
            print(f"Active CUDA Device     : {torch.cuda.get_device_name(0)}")
        elif shutil.which("nvidia-smi"):
            print(
                "[TIP] NVIDIA GPU detected, but CPU-only PyTorch is installed.\n"
                "      To unlock RTX GPU acceleration locally, run:\n"
                "      pip install --upgrade torch torchvision --index-url https://download.pytorch.org/whl/cu124"
            )

    print("\n--- Online Physical AI Studio Readiness ---")
    ok_cv, _ = check_package("cv2")
    ok_flask, _ = check_package("flask")
    if ok_cv and ok_flask and ok_torch:
        print("  [READY] Run: python 05_nvidia_style_physical_ai_studio/app_online.py")
    else:
        print("  [ACTION] Install missing packages: pip install -r requirements.txt")

    print("=" * 72)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
