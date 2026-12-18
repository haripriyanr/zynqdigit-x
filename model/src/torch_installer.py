#!/usr/bin/env python3
"""
Install or verify PyTorch with the best available backend.

Priority:
1) NVIDIA CUDA (Windows/Linux)
2) AMD ROCm (Linux)
3) MPS (macOS)
4) CPU fallback
"""

from __future__ import annotations

import argparse
import platform
import re
import shutil
import subprocess
import sys
from dataclasses import dataclass


CUDA_INDEX = {
    "cu130": "https://download.pytorch.org/whl/cu130",
    "cu128": "https://download.pytorch.org/whl/cu128",
    "cu126": "https://download.pytorch.org/whl/cu126",
    "cu124": "https://download.pytorch.org/whl/cu124",
    "cu121": "https://download.pytorch.org/whl/cu121",
    "cu118": "https://download.pytorch.org/whl/cu118",
}

ROCM_INDEX = {
    "rocm7.2": "https://download.pytorch.org/whl/rocm7.2",
    "rocm6.3": "https://download.pytorch.org/whl/rocm6.3",
    "rocm6.2": "https://download.pytorch.org/whl/rocm6.2",
    "rocm6.1": "https://download.pytorch.org/whl/rocm6.1",
}

CPU_INDEX = "https://download.pytorch.org/whl/cpu"


@dataclass
class InstallPlan:
    backend: str
    index_url: str | None
    reason: str


def run_capture(cmd: list[str]) -> tuple[int, str]:
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        output = (proc.stdout or "") + (proc.stderr or "")
        return proc.returncode, output.strip()
    except Exception:
        return 1, ""


def has_cmd(name: str) -> bool:
    return shutil.which(name) is not None


def parse_cuda_version_from_smi() -> str | None:
    if not has_cmd("nvidia-smi"):
        return None

    code, out = run_capture(["nvidia-smi"])
    if code != 0:
        return None

    match = re.search(r"CUDA Version:\s*(\d+\.\d+)", out)
    return match.group(1) if match else None


def choose_latest_compatible_cuda_tag(cuda_ver: str | None) -> str:
    available_tags = sorted(CUDA_INDEX.keys(), key=lambda tag: int(tag[2:]), reverse=True)

    if not cuda_ver:
        return available_tags[0]

    try:
        major, minor = cuda_ver.split(".")
        version_key = int(major) * 10 + int(minor)
    except Exception:
        return available_tags[0]

    for tag in available_tags:
        tag_num = int(tag[2:])
        if tag_num <= version_key:
            return tag

    return available_tags[-1]


def detect_amd_linux() -> bool:
    if platform.system() != "Linux":
        return False

    if has_cmd("rocm-smi") or has_cmd("rocminfo"):
        return True

    if has_cmd("lspci"):
        code, out = run_capture(["lspci"])
        if code == 0 and re.search(r"(AMD|Advanced Micro Devices|Radeon)", out, re.IGNORECASE):
            return True

    return False


def choose_rocm_tag() -> str:
    return "rocm7.2"


def detect_plan(force_backend: str | None, cpu_only: bool) -> InstallPlan:
    system = platform.system()

    if cpu_only:
        return InstallPlan("cpu", CPU_INDEX, "CPU-only flag requested")

    if force_backend:
        if force_backend == "cuda":
            tag = choose_latest_compatible_cuda_tag(parse_cuda_version_from_smi())
            return InstallPlan("cuda", CUDA_INDEX[tag], f"Forced CUDA ({tag})")
        if force_backend == "rocm":
            tag = choose_rocm_tag()
            return InstallPlan("rocm", ROCM_INDEX[tag], f"Forced ROCm ({tag})")
        if force_backend == "mps":
            return InstallPlan("mps", None, "Forced MPS")
        return InstallPlan("cpu", CPU_INDEX, "Forced CPU")

    if has_cmd("nvidia-smi"):
        cuda_ver = parse_cuda_version_from_smi()
        cuda_tag = choose_latest_compatible_cuda_tag(cuda_ver)
        detail = f"CUDA {cuda_ver}" if cuda_ver else "nvidia-smi available"
        return InstallPlan("cuda", CUDA_INDEX[cuda_tag], f"NVIDIA GPU detected ({detail})")

    if system == "Linux" and detect_amd_linux():
        rocm_tag = choose_rocm_tag()
        return InstallPlan("rocm", ROCM_INDEX[rocm_tag], f"AMD GPU detected ({rocm_tag})")

    if system == "Darwin":
        return InstallPlan("mps", None, "macOS detected (MPS backend)")

    return InstallPlan("cpu", CPU_INDEX, "No GPU backend detected")


def install_torch(plan: InstallPlan) -> int:
    print(f"[INFO] Backend plan: {plan.backend} ({plan.reason})")

    uv_cmd = shutil.which("uv") or "uv"
    base_cmd = [
        uv_cmd,
        "pip",
        "install",
        "--python",
        sys.executable,
        "--upgrade",
    ]

    if plan.index_url:
        base_cmd.extend(["--index-url", plan.index_url])

    cmd = base_cmd + ["torch", "torchvision", "torchaudio"]
    print("[INFO] Installing torch packages...")
    print("[INFO] Command:", " ".join(cmd))

    code = subprocess.call(cmd)
    if code != 0:
        print("[ERROR] Failed to install PyTorch packages for selected backend.")
    return code


def verify_backend() -> int:
    try:
        import torch
    except ImportError:
        print("[ERROR] PyTorch is not installed in this environment.")
        return 1
    except Exception as exc:
        print(f"[ERROR] Failed to import torch: {exc}")
        return 1

    print(f"[INFO] PyTorch version: {torch.__version__}")
    accelerators: list[str] = []

    if torch.cuda.is_available():
        try:
            accelerators.append(f"CUDA ({torch.cuda.get_device_name(0)})")
        except Exception:
            accelerators.append("CUDA")

    if "+rocm" in torch.__version__.lower():
        accelerators.append("ROCm")

    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        accelerators.append("MPS")

    if accelerators:
        print(f"[SUCCESS] Hardware acceleration detected: {', '.join(accelerators)}")
    else:
        print("[INFO] Running on CPU backend.")

    return 0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Detect and install best PyTorch backend")
    parser.add_argument("--verify", action="store_true", help="Verify existing torch installation")
    parser.add_argument("--cpu-only", action="store_true", help="Force CPU backend")
    parser.add_argument(
        "--force-backend",
        choices=["cuda", "rocm", "mps", "cpu"],
        help="Force a specific backend",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()

    if args.verify:
        return verify_backend()

    plan = detect_plan(args.force_backend, args.cpu_only)
    install_code = install_torch(plan)
    if install_code != 0:
        return install_code

    return verify_backend()


if __name__ == "__main__":
    raise SystemExit(main())
