#!/usr/bin/env python3
"""
Installation script for the N-Body Simulation Framework (n-body-knows-the-trouble).

Installs all required CPU, rendering, and GPU (PyTorch CUDA + Numba CUDA)
dependencies, automatically detecting the local NVIDIA GPU / CUDA driver version
and verifying that both PyTorch and Numba CUDA kernels execute on the GPU.

Usage:
    python install.py                  # Auto-detect conda/venv & GPU
    python install.py --mode conda     # Create/update conda env 'nbody'
    python install.py --mode venv      # Create/update local .venv
    python install.py --mode current   # Install into current Python environment
    python install.py --cpu-only       # Skip GPU/CUDA packages
"""

from __future__ import annotations

import argparse
import os
import platform
import re
import shutil
import subprocess
import sys
from pathlib import Path

REPO_DIR = Path(__file__).resolve().parent
ENV_YML = REPO_DIR / "environment.yml"
DEFAULT_ENV_NAME = "nbody"
DEFAULT_PYTHON_VERSION = "3.12"

CORE_PIP_PACKAGES = [
    "numpy>=1.26,<2.4",
    "scipy>=1.12",
    "matplotlib>=3.8",
    "psutil>=5.9",
    "numba>=0.60",
]

# Mapping from minimum supported CUDA driver version (major, minor) to
# PyTorch wheel tag and numba-cuda extra.
CUDA_WHEEL_MATRIX: list[tuple[tuple[int, int], str, str]] = [
    ((12, 8), "cu128", "cu12"),
    ((12, 6), "cu126", "cu12"),
    ((12, 4), "cu124", "cu12"),
    ((12, 1), "cu121", "cu12"),
    ((11, 8), "cu118", "cu11"),
]


def print_header(title: str) -> None:
    bar = "=" * 70
    print(f"\n{bar}\n {title}\n{bar}")


def run_cmd(
    cmd: list[str],
    *,
    check: bool = True,
    capture: bool = False,
    env: dict[str, str] | None = None,
) -> subprocess.CompletedProcess[str]:
    print(f"$ {' '.join(cmd)}")
    return subprocess.run(
        cmd,
        check=check,
        text=True,
        capture_output=capture,
        env=env,
    )


def detect_nvidia_gpu() -> tuple[bool, str | None, tuple[int, int] | None]:
    """
    Detect an NVIDIA GPU and the max CUDA version supported by the driver.

    Returns:
        (has_gpu, gpu_name, cuda_version_tuple)
    """
    nvidia_smi = shutil.which("nvidia-smi")
    if not nvidia_smi:
        return False, None, None

    try:
        res = subprocess.run(
            [nvidia_smi],
            check=True,
            text=True,
            capture_output=True,
        )
    except (subprocess.SubprocessError, OSError):
        return False, None, None

    output = res.stdout
    cuda_ver: tuple[int, int] | None = None
    match = re.search(r"CUDA Version:\s*(\d+)\.(\d+)", output)
    if match:
        cuda_ver = (int(match.group(1)), int(match.group(2)))

    gpu_name: str | None = None
    try:
        name_res = subprocess.run(
            [nvidia_smi, "--query-gpu=name", "--format=csv,noheader"],
            check=True,
            text=True,
            capture_output=True,
        )
        lines = [line.strip() for line in name_res.stdout.splitlines() if line.strip()]
        if lines:
            gpu_name = ", ".join(lines)
    except (subprocess.SubprocessError, OSError):
        pass

    return True, gpu_name, cuda_ver


def select_cuda_tags(
    driver_cuda: tuple[int, int] | None,
    override: str | None = None,
) -> tuple[str, str]:
    """
    Choose compatible (pytorch_cuda_tag, numba_cuda_extra) for the detected driver.
    """
    if override:
        tag = override.lower().strip()
        if not tag.startswith("cu"):
            tag = f"cu{tag.replace('.', '')}"
        numba_extra = "cu11" if tag.startswith("cu11") else "cu12"
        return tag, numba_extra

    if driver_cuda is None:
        return "cu126", "cu12"

    for min_ver, torch_tag, numba_extra in CUDA_WHEEL_MATRIX:
        if driver_cuda >= min_ver:
            return torch_tag, numba_extra

    # Fallback for older CUDA 11 drivers
    return "cu118", "cu11"


def find_conda() -> str | None:
    for candidate in ("mamba", "conda"):
        path = shutil.which(candidate)
        if path:
            return path
    return None


def conda_env_exists(conda_exe: str, env_name: str) -> bool:
    res = subprocess.run(
        [conda_exe, "env", "list"],
        check=True,
        text=True,
        capture_output=True,
    )
    for line in res.stdout.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        first_token = stripped.split()[0]
        if first_token == env_name:
            return True
    return False


def get_conda_python(conda_exe: str, env_name: str) -> Path:
    res = subprocess.run(
        [conda_exe, "run", "-n", env_name, "python", "-c", "import sys; print(sys.executable)"],
        check=True,
        text=True,
        capture_output=True,
    )
    lines = [line.strip() for line in res.stdout.splitlines() if line.strip()]
    return Path(lines[-1])


def setup_conda_env(conda_exe: str, env_name: str) -> Path:
    print_header(f"Setting up Conda environment '{env_name}'")
    if conda_env_exists(conda_exe, env_name):
        print(f"Conda environment '{env_name}' already exists; updating from {ENV_YML.name}...")
        if ENV_YML.exists():
            run_cmd([conda_exe, "env", "update", "-n", env_name, "-f", str(ENV_YML)])
    else:
        if ENV_YML.exists():
            print(f"Creating conda environment '{env_name}' from {ENV_YML.name}...")
            run_cmd([conda_exe, "env", "create", "-n", env_name, "-f", str(ENV_YML)])
        else:
            print(f"Creating conda environment '{env_name}' with Python {DEFAULT_PYTHON_VERSION}...")
            run_cmd([
                conda_exe,
                "create",
                "-y",
                "-n",
                env_name,
                f"python={DEFAULT_PYTHON_VERSION}",
                "pip",
                "ffmpeg",
            ])

    return get_conda_python(conda_exe, env_name)


def setup_venv(venv_dir: Path) -> Path:
    print_header(f"Setting up virtual environment at '{venv_dir}'")
    if not venv_dir.exists():
        run_cmd([sys.executable, "-m", "venv", str(venv_dir)])
    else:
        print(f"Virtual environment already exists at '{venv_dir}'.")

    if platform.system() == "Windows":
        return venv_dir / "Scripts" / "python.exe"
    return venv_dir / "bin" / "python"


def install_python_packages(
    target_python: Path,
    *,
    install_gpu: bool,
    torch_cuda_tag: str | None,
    numba_cuda_extra: str | None,
) -> None:
    print_header("Installing Python dependencies")
    pip_base = [str(target_python), "-m", "pip"]

    run_cmd([*pip_base, "install", "--upgrade", "pip", "setuptools", "wheel"])
    run_cmd([*pip_base, "install", *CORE_PIP_PACKAGES])

    if install_gpu and torch_cuda_tag and numba_cuda_extra:
        print_header(f"Installing GPU / CUDA libraries (PyTorch {torch_cuda_tag}, numba-cuda[{numba_cuda_extra}])")
        # 1. PyTorch with CUDA support
        torch_index = f"https://download.pytorch.org/whl/{torch_cuda_tag}"
        run_cmd([*pip_base, "install", "torch", "--index-url", torch_index])

        # 2. Numba CUDA + bundled NVIDIA CUDA runtime/NVRTC/NVVM libraries
        # Using numba-cuda[cu12] (or cu11) ensures libNVVM, NVRTC, and cudart
        # are available even when nvcc / system CUDA toolkit is not installed.
        cuda_extra_pkgs = [f"numba-cuda[{numba_cuda_extra}]"]
        if numba_cuda_extra == "cu12":
            cuda_extra_pkgs.extend([
                "cuda-bindings>=12.9.8,<13",
                "nvidia-cuda-nvrtc-cu12",
                "nvidia-cuda-runtime-cu12",
                "nvidia-cuda-nvcc-cu12",
                "nvidia-nvjitlink-cu12",
            ])
        elif numba_cuda_extra == "cu11":
            cuda_extra_pkgs.extend([
                "nvidia-cuda-nvrtc-cu11",
                "nvidia-cuda-runtime-cu11",
            ])
        run_cmd([*pip_base, "install", *cuda_extra_pkgs])
    else:
        print_header("Installing CPU-only PyTorch")
        run_cmd([*pip_base, "install", "torch"])


def check_ffmpeg(target_python: Path) -> None:
    env_bin = target_python.parent
    ffmpeg_path = shutil.which("ffmpeg", path=f"{env_bin}{os.pathsep}{os.environ.get('PATH', '')}")
    if ffmpeg_path:
        print(f"[OK] ffmpeg found at: {ffmpeg_path}")
    else:
        print(
            "[WARNING] ffmpeg was not found on PATH. Video rendering (renderers.py) requires ffmpeg.\n"
            "          Install it via your package manager (e.g. 'sudo apt install ffmpeg' or 'conda install -c conda-forge ffmpeg')."
        )


def verify_installation(target_python: Path, *, expect_gpu: bool) -> bool:
    print_header("Verifying installation")
    verify_code = r"""
import sys
import numpy as np
import scipy
import matplotlib
import psutil
import numba as nb

print(f"Python     : {sys.version.split()[0]}")
print(f"NumPy      : {np.__version__}")
print(f"SciPy      : {scipy.__version__}")
print(f"Matplotlib : {matplotlib.__version__}")
print(f"psutil     : {psutil.__version__}")
print(f"Numba      : {nb.__version__}")

# 1. Verify Numba CPU JIT
@nb.njit
def _cpu_add(a, b):
    return a + b

assert _cpu_add(2, 3) == 5, "Numba CPU JIT check failed"
print("[OK] Numba CPU JIT works")

# 2. Verify PyTorch
import torch
print(f"PyTorch    : {torch.__version__} (CUDA build: {torch.version.cuda})")
torch_cuda_ok = torch.cuda.is_available()
if torch_cuda_ok:
    dev_name = torch.cuda.get_device_name(0)
    x = torch.tensor([1.0, 2.0, 3.0], device="cuda:0")
    y = (x * 2.0).sum().item()
    assert abs(y - 12.0) < 1e-6, f"Unexpected PyTorch CUDA result: {y}"
    print(f"[OK] PyTorch CUDA works on {dev_name}")
else:
    print("[INFO] PyTorch CUDA is NOT available")

# 3. Verify Numba CUDA
from numba import cuda
numba_cuda_ok = False
if cuda.is_available():
    try:
        @cuda.jit
        def _gpu_scale(arr):
            idx = cuda.grid(1)
            if idx < arr.size:
                arr[idx] *= 2.0

        host_arr = np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float32)
        dev_arr = cuda.to_device(host_arr)
        _gpu_scale[1, 32](dev_arr)
        result = dev_arr.copy_to_host()
        assert np.allclose(result, [2.0, 4.0, 6.0, 8.0]), f"Unexpected Numba CUDA result: {result}"
        numba_cuda_ok = True
        print(f"[OK] Numba CUDA kernel execution works on {cuda.get_current_device().name.decode() if isinstance(cuda.get_current_device().name, bytes) else cuda.get_current_device().name}")
    except Exception as exc:
        print(f"[FAIL] Numba CUDA kernel execution failed: {exc}")
else:
    print("[INFO] Numba CUDA is NOT available")

expect_gpu = bool(int(sys.argv[1]))
if expect_gpu and not (torch_cuda_ok and numba_cuda_ok):
    sys.exit(1)
"""
    env = os.environ.copy()
    # Ensure conda/venv bin dir is on PATH for shared library lookup if needed
    env["PATH"] = f"{target_python.parent}{os.pathsep}{env.get('PATH', '')}"
    res = subprocess.run(
        [str(target_python), "-c", verify_code, "1" if expect_gpu else "0"],
        env=env,
        text=True,
    )
    check_ffmpeg(target_python)
    return res.returncode == 0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Install dependencies (including GPU/CUDA support) for n-body-knows-the-trouble."
    )
    parser.add_argument(
        "--mode",
        choices=("auto", "conda", "venv", "current"),
        default="auto",
        help="Environment strategy (default: auto - uses conda if available, else .venv).",
    )
    parser.add_argument(
        "--env-name",
        default=DEFAULT_ENV_NAME,
        help=f"Conda environment name (default: {DEFAULT_ENV_NAME}).",
    )
    parser.add_argument(
        "--venv-dir",
        type=Path,
        default=REPO_DIR / ".venv",
        help="Path for virtual environment when using --mode venv (default: ./.venv).",
    )
    parser.add_argument(
        "--cpu-only",
        action="store_true",
        help="Install CPU-only packages even if an NVIDIA GPU is detected.",
    )
    parser.add_argument(
        "--cuda-version",
        default=None,
        help="Override CUDA wheel tag (e.g. cu128, cu126, cu124, cu121, cu118).",
    )
    parser.add_argument(
        "--skip-verify",
        action="store_true",
        help="Skip post-installation verification checks.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()

    print_header("N-Body Simulation Installer (n-body-knows-the-trouble)")

    # 1. Detect GPU / CUDA
    has_gpu, gpu_name, driver_cuda = detect_nvidia_gpu()
    install_gpu = (not args.cpu_only) and (has_gpu or args.cuda_version is not None)
    torch_cuda_tag: str | None = None
    numba_cuda_extra: str | None = None

    if install_gpu:
        torch_cuda_tag, numba_cuda_extra = select_cuda_tags(driver_cuda, args.cuda_version)
        cuda_str = f"{driver_cuda[0]}.{driver_cuda[1]}" if driver_cuda else "override/default"
        print(f"GPU detected     : {gpu_name or 'NVIDIA GPU'} (driver CUDA {cuda_str})")
        print(f"Selected targets : PyTorch {torch_cuda_tag}, numba-cuda[{numba_cuda_extra}]")
    elif args.cpu_only:
        print("GPU install      : Skipped (--cpu-only)")
    else:
        print("GPU detected     : None (nvidia-smi not found); installing CPU-only stack.")

    # 2. Choose environment strategy
    conda_exe = find_conda()
    mode = args.mode
    if mode == "auto":
        mode = "conda" if conda_exe else "venv"

    if mode == "conda":
        if not conda_exe:
            print("ERROR: --mode conda requested, but neither 'conda' nor 'mamba' was found on PATH.", file=sys.stderr)
            return 1
        target_python = setup_conda_env(conda_exe, args.env_name)
    elif mode == "venv":
        target_python = setup_venv(args.venv_dir)
    else:
        target_python = Path(sys.executable)
        print(f"Using current Python environment: {target_python}")

    # 3. Install Python & GPU packages
    install_python_packages(
        target_python,
        install_gpu=install_gpu,
        torch_cuda_tag=torch_cuda_tag,
        numba_cuda_extra=numba_cuda_extra,
    )

    # 4. Verify installation
    ok = True
    if not args.skip_verify:
        ok = verify_installation(target_python, expect_gpu=install_gpu)

    print_header("Installation Complete" if ok else "Installation Completed with Warnings/Errors")
    if mode == "conda":
        print(f"Activate your environment with:\n  conda activate {args.env_name}")
    elif mode == "venv":
        activate_hint = (
            f"{args.venv_dir}\\Scripts\\activate"
            if platform.system() == "Windows"
            else f"source {args.venv_dir}/bin/activate"
        )
        print(f"Activate your environment with:\n  {activate_hint}")

    print("\nQuick GPU test commands:")
    print("  python main.py --processor gpu-pytorch-naive --n-bodies 200 --dt 0.05 --n-timesteps 50")
    print("  python main.py --processor gpu-pytorch-upper-triangle --n-bodies 200 --dt 0.05 --n-timesteps 50")
    print("  python main.py --processor gpu-numba --n-bodies 200 --dt 0.05 --n-timesteps 50")

    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
