#!/usr/bin/env python3
"""
DelftBlue-compliant Conda environment installer for n-body-knows-the-trouble.

Follows TU Delft DHPC (DelftBlue) documentation best practices:
  * Discovers ``conda`` / ``mamba`` on PATH or via Lmod ``module load``
    (``2024r1`` / ``miniconda3`` / ``miniforge3``) without running ``conda init``
    or modifying ``~/.bashrc``.
  * Optionally bootstraps Miniforge3 on the fly if no conda binary exists.
  * Redirects package caches (``CONDA_PKGS_DIRS`` and ``PIP_CACHE_DIR``) to
    ``/scratch/$USER/...`` when running on DelftBlue (avoiding /home quota
    exhaustion and BeeGFS small-file contention), or to a git-ignored local
    cache directory otherwise.
  * Installs all required packages on the fly into a local prefix
    (default: ``./.conda_env``, excluded from git via ``.gitignore``) or a
    user-specified ``--prefix`` / ``--name``.

Usage examples
--------------
# Standard local install (auto-detects GPU vs CPU and DelftBlue scratch)
python install.py

# On a DelftBlue login node (no GPU on login node, install CUDA 12.1 stack)
python install.py --cuda 12.1

# CPU-only install (no CUDA packages)
python install.py --cpu-only

# Preview all commands without modifying the system
python install.py --cuda 12.1 --dry-run
"""

from __future__ import annotations

import argparse
import os
import platform
import shutil
import subprocess
import sys
import urllib.request
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parent
DEFAULT_PREFIX = REPO_ROOT / ".conda_env"
DEFAULT_LOCAL_CACHE = REPO_ROOT / ".conda_cache"
DEFAULT_LOCAL_MINIFORGE = REPO_ROOT / ".miniforge3"
MINIFORGE_URL = (
    "https://github.com/conda-forge/miniforge/releases/latest/download/"
    "Miniforge3-Linux-x86_64.sh"
)

CORE_CONDA_PACKAGES = [
    "numpy>=1.26",
    "scipy>=1.12",
    "matplotlib>=3.8",
    "psutil>=5.9",
    "ffmpeg",
    "numba",
    "pip",
]


def is_delftblue() -> bool:
    """Heuristically detect whether we are running on TU Delft's DelftBlue cluster."""
    user = os.environ.get("USER", "")
    hostname = platform.node().lower()
    scratch_user = Path(f"/scratch/{user}") if user else None
    return (
        "delftblue" in hostname
        or (hostname.startswith("login") and scratch_user is not None and scratch_user.exists())
        or (scratch_user is not None and scratch_user.is_dir() and os.access(scratch_user, os.W_OK))
        or "SLURM_CLUSTER_NAME" in os.environ
    )


def has_nvidia_gpu() -> bool:
    """Return True if an NVIDIA GPU is visible via nvidia-smi."""
    if shutil.which("nvidia-smi") is None:
        return False
    res = subprocess.run(
        ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    return res.returncode == 0 and bool(res.stdout.strip())


def find_conda_executable() -> tuple[str | None, str | None]:
    """
    Locate ``conda`` (or ``mamba``) either directly on PATH or via DelftBlue Lmod modules.

    Returns
    -------
    (conda_bin, module_preamble)
        ``conda_bin`` is the resolved executable path (or None if unavailable).
        ``module_preamble`` is a bash snippet to load DelftBlue modules if needed.
    """
    for candidate in ("mamba", "conda"):
        found = shutil.which(candidate)
        if found:
            return found, None

    # Check common DelftBlue / user installations
    user = os.environ.get("USER", "")
    for base in (
        DEFAULT_LOCAL_MINIFORGE,
        Path(f"/scratch/{user}/.miniforge3") if user else None,
        Path.home() / "miniforge3",
        Path.home() / "miniconda3",
    ):
        if base is None:
            continue
        for exe in (base / "bin" / "mamba", base / "bin" / "conda"):
            if exe.is_file() and os.access(exe, os.X_OK):
                return str(exe), None

    # Try Lmod module load (DelftBlue: module load 2024r1 miniconda3 / miniforge3)
    for preamble in (
        "module load 2024r1 miniconda3",
        "module load 2024r1 miniforge3",
        "module load miniconda3",
        "module load miniforge3",
    ):
        probe = subprocess.run(
            ["bash", "-lc", f"{preamble} >/dev/null 2>&1 && command -v conda"],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        if probe.returncode == 0 and probe.stdout.strip():
            return probe.stdout.strip().splitlines()[-1], preamble

    return None, None


def bootstrap_miniforge(target_dir: Path, *, dry_run: bool = False) -> str:
    """
    Download and install Miniforge3 on the fly into ``target_dir`` without
    modifying ``~/.bashrc`` (no ``conda init``, compliant with DelftBlue docs).
    """
    if platform.system() != "Linux" or platform.machine() not in ("x86_64", "amd64"):
        raise RuntimeError(
            f"Automatic Miniforge bootstrap only supports Linux x86_64, got {platform.system()} {platform.machine()}."
        )

    installer_path = target_dir.parent / "Miniforge3-Linux-x86_64.sh"
    print(f"[bootstrap] No conda found; downloading Miniforge3 to {installer_path} ...")
    if dry_run:
        print(f"  [dry-run] download {MINIFORGE_URL} -> {installer_path}")
        print(f"  [dry-run] bash {installer_path} -b -p {target_dir}")
        return str(target_dir / "bin" / "conda")

    target_dir.parent.mkdir(parents=True, exist_ok=True)
    urllib.request.urlretrieve(MINIFORGE_URL, installer_path)
    try:
        subprocess.run(
            ["bash", str(installer_path), "-b", "-u", "-p", str(target_dir)],
            check=True,
        )
    finally:
        if installer_path.exists():
            installer_path.unlink()

    conda_bin = target_dir / "bin" / "conda"
    if not conda_bin.exists():
        raise RuntimeError(f"Miniforge installation failed: {conda_bin} not found.")
    return str(conda_bin)


def resolve_cache_dirs(cache_dir: Path | None) -> tuple[Path, Path]:
    """
    Determine CONDA_PKGS_DIRS and PIP_CACHE_DIR.

    On DelftBlue, redirects caches to ``/scratch/$USER`` to avoid exhausting the
    ``/home`` quota and straining BeeGFS with small package files.
    """
    if cache_dir is not None:
        base = cache_dir
    elif is_delftblue():
        user = os.environ.get("USER", "user")
        base = Path(f"/scratch/{user}/.nbody_cache")
    else:
        base = DEFAULT_LOCAL_CACHE

    return base / "conda_pkgs", base / "pip_cache"


def run_cmd(
    cmd: list[str],
    *,
    env: dict[str, str],
    module_preamble: str | None = None,
    dry_run: bool = False,
) -> None:
    """Execute a command (optionally inside a module-loaded bash shell) or print in dry-run."""
    printable = " ".join(cmd)
    if module_preamble:
        printable = f"{module_preamble} && {printable}"
    print(f"+ {printable}")
    if dry_run:
        return

    if module_preamble:
        quoted = subprocess.list2cmdline(cmd) if os.name == "nt" else " ".join(
            f"'{c}'" if any(ch in c for ch in " <>|&;$()*?[]{}!~'\"") else c for c in cmd
        )
        subprocess.run(
            ["bash", "-lc", f"{module_preamble} && {quoted}"],
            env=env,
            check=True,
        )
    else:
        subprocess.run(cmd, env=env, check=True)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Install all n-body-knows-the-trouble dependencies into a local Conda environment (DelftBlue compliant).",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    target_group = parser.add_mutually_exclusive_group()
    target_group.add_argument(
        "--prefix",
        type=Path,
        default=DEFAULT_PREFIX,
        help=f"Local conda environment prefix path (default: {DEFAULT_PREFIX}).",
    )
    target_group.add_argument(
        "--name",
        type=str,
        default=None,
        help="Named conda environment instead of a local --prefix path.",
    )
    parser.add_argument(
        "--python",
        type=str,
        default="3.12",
        help="Python version to install in the environment (default: 3.12).",
    )
    parser.add_argument(
        "--cuda",
        type=str,
        default="auto",
        help="CUDA version for PyTorch & numba-cuda ('auto', '12.1', '12.4', '11.8', or 'cpu'). Default: 'auto'.",
    )
    parser.add_argument(
        "--cpu-only",
        action="store_true",
        help="Force CPU-only installation (alias for --cuda cpu).",
    )
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=None,
        help="Override directory for CONDA_PKGS_DIRS and PIP_CACHE_DIR (default: /scratch/$USER/.nbody_cache on DelftBlue, else ./.conda_cache).",
    )
    parser.add_argument(
        "--bootstrap-conda",
        action="store_true",
        help="Download and install Miniforge3 on the fly if conda is not found.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Recreate the target environment if it already exists.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print installation steps and commands without executing them.",
    )
    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()

    delftblue = is_delftblue()
    cuda_mode = "cpu" if args.cpu_only else args.cuda.lower()
    if cuda_mode == "auto":
        if has_nvidia_gpu():
            cuda_mode = "12.1"
            print("[detect] NVIDIA GPU detected -> selecting CUDA 12.1 packages.")
        else:
            cuda_mode = "cpu"
            print("[detect] No NVIDIA GPU detected on this node -> selecting CPU-only packages.")
            if delftblue:
                print(
                    "[hint] On a DelftBlue login node (which has no GPU), pass '--cuda 12.1' "
                    "to install GPU-ready PyTorch and numba-cuda for compute nodes."
                )

    conda_bin, module_preamble = find_conda_executable()
    if conda_bin is None:
        if args.bootstrap_conda:
            user = os.environ.get("USER", "user")
            bootstrap_dir = (
                Path(f"/scratch/{user}/.miniforge3") if delftblue else DEFAULT_LOCAL_MINIFORGE
            )
            conda_bin = bootstrap_miniforge(bootstrap_dir, dry_run=args.dry_run)
        else:
            print(
                "Error: No conda/mamba executable found on PATH or via Lmod modules "
                "(miniconda3/miniforge3).\n"
                "On DelftBlue run 'module load 2024r1 miniconda3' first, or pass --bootstrap-conda.",
                file=sys.stderr,
            )
            return 1

    pkgs_dir, pip_cache_dir = resolve_cache_dirs(args.cache_dir)
    if not args.dry_run:
        pkgs_dir.mkdir(parents=True, exist_ok=True)
        pip_cache_dir.mkdir(parents=True, exist_ok=True)

    env = os.environ.copy()
    env["CONDA_PKGS_DIRS"] = str(pkgs_dir)
    env["PIP_CACHE_DIR"] = str(pip_cache_dir)
    env["CONDA_NO_PLUGINS"] = env.get("CONDA_NO_PLUGINS", "false")

    env_flags = ["-n", args.name] if args.name else ["-p", str(args.prefix.resolve())]

    print("=" * 72)
    print(" n-body-knows-the-trouble Conda Installer")
    print("=" * 72)
    print(f" Environment mode : {'DelftBlue HPC' if delftblue else 'Local workstation'}")
    print(f" Conda executable : {conda_bin}")
    if module_preamble:
        print(f" Module preamble  : {module_preamble}")
    print(f" Target env       : {args.name if args.name else args.prefix.resolve()}")
    print(f" CONDA_PKGS_DIRS  : {pkgs_dir}")
    print(f" PIP_CACHE_DIR    : {pip_cache_dir}")
    print(f" Compute target   : {'CPU-only' if cuda_mode == 'cpu' else f'CUDA {cuda_mode}'}")
    print(" conda init       : skipped (DelftBlue best practice)")
    print("=" * 72)

    if args.force and not args.name and args.prefix.exists():
        print(f"[clean] Removing existing prefix {args.prefix} (--force)")
        if not args.dry_run:
            shutil.rmtree(args.prefix)

    # 1. Create environment with core conda-forge dependencies
    env_exists = (not args.name) and args.prefix.exists()
    if not env_exists:
        create_cmd = [
            conda_bin,
            "create",
            "-y",
            *env_flags,
            "-c",
            "conda-forge",
            "--override-channels",
            f"python={args.python}",
            *CORE_CONDA_PACKAGES,
        ]
        run_cmd(create_cmd, env=env, module_preamble=module_preamble, dry_run=args.dry_run)
    else:
        print(f"[env] Existing environment found at {args.prefix}; updating packages.")
        update_cmd = [
            conda_bin,
            "install",
            "-y",
            *env_flags,
            "-c",
            "conda-forge",
            "--override-channels",
            *CORE_CONDA_PACKAGES,
        ]
        run_cmd(update_cmd, env=env, module_preamble=module_preamble, dry_run=args.dry_run)

    # 2. Install PyTorch + CUDA / Numba-CUDA (or CPU-only PyTorch)
    if cuda_mode == "cpu":
        pytorch_cmd = [
            conda_bin,
            "install",
            "-y",
            *env_flags,
            "-c",
            "pytorch",
            "-c",
            "conda-forge",
            "pytorch",
            "cpuonly",
        ]
        run_cmd(pytorch_cmd, env=env, module_preamble=module_preamble, dry_run=args.dry_run)
    else:
        pytorch_cuda_cmd = [
            conda_bin,
            "install",
            "-y",
            *env_flags,
            "-c",
            "pytorch",
            "-c",
            "nvidia",
            "-c",
            "conda-forge",
            "pytorch",
            f"pytorch-cuda={cuda_mode}",
        ]
        run_cmd(pytorch_cuda_cmd, env=env, module_preamble=module_preamble, dry_run=args.dry_run)

        numba_cuda_cmd = [
            conda_bin,
            "install",
            "-y",
            *env_flags,
            "-c",
            "conda-forge",
            "-c",
            "nvidia",
            "numba-cuda",
        ]
        run_cmd(numba_cuda_cmd, env=env, module_preamble=module_preamble, dry_run=args.dry_run)

    # 3. Verify imports inside the created environment
    verify_code = (
        "import numpy, scipy, matplotlib, psutil, numba, torch; "
        "print('numpy:', numpy.__version__); "
        "print('scipy:', scipy.__version__); "
        "print('matplotlib:', matplotlib.__version__); "
        "print('psutil:', psutil.__version__); "
        "print('numba:', numba.__version__); "
        "print('torch:', torch.__version__, 'cuda:', torch.cuda.is_available())"
    )
    verify_cmd = [conda_bin, "run", *env_flags, "python", "-c", verify_code]
    run_cmd(verify_cmd, env=env, module_preamble=module_preamble, dry_run=args.dry_run)

    # 4. Print activation instructions (without conda init)
    conda_base = Path(conda_bin).resolve().parent.parent
    env_target = args.name if args.name else str(args.prefix.resolve())
    print("\nInstallation complete.")
    print("To activate without modifying ~/.bashrc (DelftBlue recommended):")
    if module_preamble:
        print(f"  {module_preamble}")
    print(f"  source {conda_base}/etc/profile.d/conda.sh")
    print(f"  conda activate {env_target}")
    print("\nThen run the test suite:")
    print("  python test.py")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
