#!/usr/bin/env python3
"""
Installation script for the N-Body Simulation Framework (n-body-knows-the-trouble).

Supports both local workstations (Linux/macOS/Windows) and the TU Delft
DelftBlue supercomputer (following official DHPC Conda & GPU guidelines at
https://doc.dhpc.tudelft.nl/delftblue/howto/python/ and howto/pixi-conda/).

Key DelftBlue features:
  - Auto-detects DelftBlue login/compute nodes (or force via --delftblue).
  - Loads Conda via Environment Modules (`module load miniconda3` -> miniforge3)
    without ever running `conda init` (which DHPC warns against in ~/.bashrc).
  - Protects the 30 GB /home quota & BeeGFS metadata performance by redirecting
    CONDA_PKGS_DIRS, PIP_CACHE_DIR, and TMPDIR to /scratch/$USER/.cache/..., and
    using prefix-based Conda environments (`conda env create -p <prefix>`).
  - Installs the full GPU stack (PyTorch CUDA + Numba CUDA for V100 sm_70 and
    A100 sm_80) even when run on GPU-less DelftBlue login nodes (login01/02),
    verifying package imports on login nodes and live GPU kernels on GPU nodes.
  - Optionally generates a ready-to-submit DelftBlue SLURM job script
    (`--write-sbatch`) using `#SBATCH --gpus-per-task=1` and safe `conda.sh`
    activation.

Usage:
    python install.py                         # Auto-detect local vs DelftBlue
    python install.py --delftblue             # Force DelftBlue HPC configuration
    python install.py --delftblue --write-sbatch
    python install.py --prefix /scratch/$USER/conda_envs/nbody
    python install.py --env-storage home      # Keep Conda env in ~/conda_envs/nbody
    python install.py --mode venv             # Use Python venv instead of Conda
    python install.py --cpu-only              # Skip GPU/CUDA packages
"""

from __future__ import annotations

import argparse
import getpass
import os
import platform
import re
import shutil
import socket
import subprocess
import sys
from pathlib import Path

REPO_DIR = Path(__file__).resolve().parent
ENV_YML = REPO_DIR / "environment.yml"
DEFAULT_ENV_NAME = "nbody"
DEFAULT_PYTHON_VERSION = "3.12"

# Default CUDA wheel targets when installing on a GPU-less HPC login node
# (DelftBlue gpu-v100 [sm_70] and gpu-a100 [sm_80] nodes).
DELFTBLUE_DEFAULT_CUDA_TAGS = ("cu126", "cu12")

# Pin numpy<2.4 because numba-cuda currently references np.row_stack, which was
# removed in NumPy 2.4+.
CORE_PIP_PACKAGES = [
    "numpy>=1.26,<2.4",
    "scipy>=1.12",
    "matplotlib>=3.8",
    "psutil>=5.9",
    "numba>=0.60",
]

# Mapping from minimum supported CUDA driver version (major, minor) to
# (PyTorch wheel tag, numba-cuda extra).
CUDA_WHEEL_MATRIX: list[tuple[tuple[int, int], str, str]] = [
    ((12, 8), "cu128", "cu12"),
    ((12, 6), "cu126", "cu12"),
    ((12, 4), "cu124", "cu12"),
    ((12, 1), "cu121", "cu12"),
    ((11, 8), "cu118", "cu11"),
]


def print_header(title: str) -> None:
    bar = "=" * 74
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


def get_current_username() -> str:
    return os.environ.get("USER") or os.environ.get("LOGNAME") or getpass.getuser()


def detect_delftblue(
    *,
    hostname: str | None = None,
    environ: dict[str, str] | None = None,
    apps_dir: Path = Path("/apps"),
    scratch_root: Path = Path("/scratch"),
) -> bool:
    """
    Heuristic detection for TU Delft's DelftBlue supercomputer (login or compute nodes).
    """
    env = environ if environ is not None else os.environ
    host = (hostname if hostname is not None else socket.getfqdn()).lower()
    short_host = platform.node().lower()

    if "delftblue" in host or "delftblue" in short_host:
        return True

    cluster_name = env.get("SLURM_CLUSTER_NAME", "").lower()
    if "delftblue" in cluster_name:
        return True

    # DelftBlue software stack mounts /apps/arch & /apps/generic and user /scratch/<netid>
    user = env.get("USER") or get_current_username()
    if (
        (apps_dir / "arch").exists()
        or (apps_dir / "generic").exists()
    ) and (scratch_root / user).exists():
        return True

    return False


def resolve_scratch_dir(explicit_scratch: Path | None = None) -> Path | None:
    """
    Return a writable user scratch directory (e.g. /scratch/$USER on DelftBlue), or None.
    """
    candidates: list[Path] = []
    if explicit_scratch is not None:
        candidates.append(explicit_scratch)
    env_scratch = os.environ.get("SCRATCH")
    if env_scratch:
        candidates.append(Path(env_scratch))
    user = get_current_username()
    candidates.append(Path("/scratch") / user)

    for path in candidates:
        try:
            if path.is_dir() and os.access(path, os.W_OK):
                return path.resolve()
        except OSError:
            continue
    return None


def build_install_env(
    base_env: dict[str, str] | None = None,
    *,
    scratch_dir: Path | None = None,
    cache_dir: Path | None = None,
) -> tuple[dict[str, str], Path | None]:
    """
    Configure environment variables so Conda/pip caches and temporary wheel unpack
    directories do not exhaust DelftBlue's 30 GB /home quota or /tmp tmpfs.
    """
    env = dict(base_env if base_env is not None else os.environ)
    root_cache = cache_dir
    if root_cache is None and scratch_dir is not None:
        root_cache = scratch_dir / ".cache" / "nbody-install"

    if root_cache is not None:
        conda_pkgs = root_cache / "conda_pkgs"
        pip_cache = root_cache / "pip_cache"
        tmp_dir = root_cache / "tmp"
        for d in (conda_pkgs, pip_cache, tmp_dir):
            d.mkdir(parents=True, exist_ok=True)

        env.setdefault("CONDA_PKGS_DIRS", str(conda_pkgs))
        env.setdefault("PIP_CACHE_DIR", str(pip_cache))
        env["TMPDIR"] = str(tmp_dir)

    return env, root_cache


def detect_nvidia_gpu() -> tuple[bool, str | None, tuple[int, int] | None]:
    """
    Detect an attached NVIDIA GPU and the max CUDA version supported by the driver.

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
    *,
    is_delftblue: bool = False,
) -> tuple[str, str]:
    """
    Choose compatible (pytorch_cuda_tag, numba_cuda_extra) for the detected driver
    or HPC cluster target.
    """
    if override:
        tag = override.lower().strip()
        if not tag.startswith("cu"):
            tag = f"cu{tag.replace('.', '')}"
        numba_extra = "cu11" if tag.startswith("cu11") else "cu12"
        return tag, numba_extra

    if driver_cuda is None:
        if is_delftblue:
            return DELFTBLUE_DEFAULT_CUDA_TAGS
        return "cu126", "cu12"

    for min_ver, torch_tag, numba_extra in CUDA_WHEEL_MATRIX:
        if driver_cuda >= min_ver:
            return torch_tag, numba_extra

    return "cu118", "cu11"


def _conda_prefix_for_python(target_python: Path) -> Path | None:
    """
    If *target_python* resides inside a Conda environment (e.g. ``~/conda_envs/nbody/bin/python``),
    return that environment's root prefix ``Path``; otherwise ``None``.
    """
    for candidate in (target_python.parent, target_python.parent.parent):
        if (candidate / "conda-meta").is_dir():
            return candidate
    return None


def detect_active_conda_prefix(
    env_name: str = DEFAULT_ENV_NAME,
    *,
    environ: dict[str, str] | None = None,
    sys_prefix: Path | None = None,
) -> Path | None:
    """
    Return the currently active Conda environment prefix if its directory name
    matches *env_name* (e.g. ``~/conda_envs/nbody``) and it is not a base Conda
    installation root.
    """
    env = environ if environ is not None else os.environ
    cur_sys_prefix = sys_prefix if sys_prefix is not None else Path(sys.prefix)

    candidates: list[Path] = []
    conda_prefix_var = env.get("CONDA_PREFIX")
    if conda_prefix_var:
        candidates.append(Path(conda_prefix_var))
    candidates.append(cur_sys_prefix)

    for raw in candidates:
        try:
            resolved = raw.expanduser().resolve()
        except OSError:
            continue
        if (
            resolved.name == env_name
            and (resolved / "conda-meta").is_dir()
            and not (resolved / "condabin").is_dir()
        ):
            return resolved
    return None


def _conda_exe_from_history(prefix: Path) -> str | None:
    """
    Parse ``<prefix>/conda-meta/history`` for ``# cmd: <path_to_conda> ...`` to
    recover the base ``conda``/``mamba`` executable even when ``module load miniconda3``
    has not been run in the current shell.
    """
    history_file = prefix / "conda-meta" / "history"
    if not history_file.is_file():
        return None
    try:
        with open(history_file, "r", encoding="utf-8", errors="ignore") as f:
            for line in f:
                if line.startswith("# cmd:"):
                    parts = line[len("# cmd:"):].strip().split()
                    if not parts:
                        continue
                    cmd_path = Path(parts[0])
                    # Check sibling mamba/conda in the same Conda base installation
                    roots = [cmd_path.parent.parent] if cmd_path.parent.name in ("bin", "condabin") else []
                    for root in roots:
                        for exe_rel in ("bin/mamba", "bin/conda", "condabin/conda"):
                            cand = root / exe_rel
                            if cand.is_file() and os.access(cand, os.X_OK):
                                return str(cand)
                    if cmd_path.is_file() and os.access(cmd_path, os.X_OK):
                        return str(cmd_path)
    except OSError:
        pass
    return None


def find_conda(
    *,
    try_module_load: bool = True,
    environ: dict[str, str] | None = None,
    active_prefix: Path | None = None,
) -> tuple[str | None, bool]:
    """
    Locate a usable conda/mamba executable.

    On DelftBlue, DHPC recommends *not* running `conda init` in ~/.bashrc; instead
    `miniconda3` (aliased to `miniforge3`) is provided via `module load miniconda3`.
    When an environment is activated via `conda.sh`, `conda` is a shell function
    rather than on PATH, so `CONDA_EXE` / `MAMBA_EXE` and `conda-meta/history`
    are also checked.

    Returns:
        (conda_executable_path, loaded_via_module)
    """
    env = environ if environ is not None else os.environ

    # 1. Explicit CONDA_EXE / MAMBA_EXE exported by `conda.sh`
    for var in ("MAMBA_EXE", "CONDA_EXE"):
        exe_val = env.get(var)
        if exe_val:
            exe_path = Path(exe_val)
            if exe_path.is_file() and os.access(exe_path, os.X_OK):
                return str(exe_path), False

    # 2. Direct lookup on PATH
    search_path = env.get("PATH")
    for candidate in ("mamba", "conda"):
        path = shutil.which(candidate, path=search_path)
        if path:
            return path, False

    # 3. Recover from active prefix's conda-meta/history (handles `PATH=~/conda_envs/nbody/bin:$PATH`)
    history_prefixes: list[Path] = []
    if active_prefix is not None:
        history_prefixes.append(active_prefix)
    if env.get("CONDA_PREFIX"):
        history_prefixes.append(Path(env["CONDA_PREFIX"]))
    if environ is None:
        history_prefixes.append(Path(sys.prefix))
    for pref in history_prefixes:
        from_hist = _conda_exe_from_history(pref)
        if from_hist:
            return from_hist, False

    # 4. Check common user-space installations in $HOME and /scratch/$USER
    user = get_current_username()
    home = Path.home()
    search_roots = [
        home / "miniforge3",
        home / "miniconda3",
        Path("/scratch") / user / "miniforge3",
        Path("/scratch") / user / "miniconda3",
    ]
    for root in search_roots:
        for exe_rel in ("bin/mamba", "bin/conda", "condabin/conda"):
            candidate_path = root / exe_rel
            if candidate_path.is_file() and os.access(candidate_path, os.X_OK):
                return str(candidate_path), False

    # 5. Probe Lmod / Environment Modules (`module load miniconda3` or `miniforge3`)
    if try_module_load and platform.system() != "Windows" and shutil.which("bash"):
        for mod_name in ("miniconda3", "miniforge3"):
            probe_script = (
                "source /etc/profile >/dev/null 2>&1 || true; "
                "source /etc/profile.d/modules.sh >/dev/null 2>&1 || true; "
                "source /etc/profile.d/lmod.sh >/dev/null 2>&1 || true; "
                f"module load {mod_name} >/dev/null 2>&1 && conda info --base"
            )
            try:
                res = subprocess.run(
                    ["bash", "-lc", probe_script],
                    check=True,
                    text=True,
                    capture_output=True,
                )
                lines = [ln.strip() for ln in res.stdout.splitlines() if ln.strip()]
                if lines:
                    base_dir = Path(lines[-1])
                    for exe_rel in ("bin/mamba", "bin/conda", "condabin/conda"):
                        exe_path = base_dir / exe_rel
                        if exe_path.is_file() and os.access(exe_path, os.X_OK):
                            return str(exe_path), True
            except (subprocess.SubprocessError, OSError):
                continue

    return None, False


def get_conda_base_dir(conda_exe: str) -> Path | None:
    try:
        res = subprocess.run(
            [conda_exe, "info", "--base"],
            check=True,
            text=True,
            capture_output=True,
        )
        lines = [ln.strip() for ln in res.stdout.splitlines() if ln.strip()]
        if lines:
            return Path(lines[-1])
    except (subprocess.SubprocessError, OSError):
        pass
    return None


def conda_named_env_exists(conda_exe: str, env_name: str) -> bool:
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


def conda_prefix_env_exists(prefix: Path) -> bool:
    return (prefix / "conda-meta").is_dir()


def get_conda_python(
    conda_exe: str,
    *,
    env_name: str | None = None,
    env_prefix: Path | None = None,
) -> Path:
    if env_prefix is not None:
        direct = (
            env_prefix / "Scripts" / "python.exe"
            if platform.system() == "Windows"
            else env_prefix / "bin" / "python"
        )
        if direct.is_file():
            return direct
        target_args = ["-p", str(env_prefix)]
    else:
        assert env_name is not None
        target_args = ["-n", env_name]

    res = subprocess.run(
        [conda_exe, "run", *target_args, "python", "-c", "import sys; print(sys.executable)"],
        check=True,
        text=True,
        capture_output=True,
    )
    lines = [line.strip() for line in res.stdout.splitlines() if line.strip()]
    return Path(lines[-1])


def setup_conda_env(
    conda_exe: str,
    *,
    env_name: str,
    env_prefix: Path | None = None,
    env: dict[str, str] | None = None,
) -> Path:
    target_label = str(env_prefix) if env_prefix is not None else env_name
    target_flag = ["-p", str(env_prefix)] if env_prefix is not None else ["-n", env_name]
    exists = (
        conda_prefix_env_exists(env_prefix)
        if env_prefix is not None
        else conda_named_env_exists(conda_exe, env_name)
    )

    print_header(f"Setting up Conda environment '{target_label}'")
    if env_prefix is not None:
        env_prefix.parent.mkdir(parents=True, exist_ok=True)

    if exists:
        print(f"Conda environment '{target_label}' already exists; updating...")
        if ENV_YML.exists():
            run_cmd([conda_exe, "env", "update", *target_flag, "-f", str(ENV_YML)], env=env)
    else:
        if ENV_YML.exists():
            print(f"Creating Conda environment '{target_label}' from {ENV_YML.name}...")
            run_cmd([conda_exe, "env", "create", "-y", *target_flag, "-f", str(ENV_YML)], env=env)
        else:
            print(f"Creating Conda environment '{target_label}' with Python {DEFAULT_PYTHON_VERSION}...")
            run_cmd(
                [
                    conda_exe,
                    "create",
                    "-y",
                    *target_flag,
                    "-c",
                    "conda-forge",
                    f"python={DEFAULT_PYTHON_VERSION}",
                    "pip",
                    "ffmpeg",
                    "mpi4py>=3.1",
                ],
                env=env,
            )

    return get_conda_python(conda_exe, env_name=env_name, env_prefix=env_prefix)


def setup_venv(venv_dir: Path, *, env: dict[str, str] | None = None) -> Path:
    print_header(f"Setting up virtual environment at '{venv_dir}'")
    if not venv_dir.exists():
        run_cmd([sys.executable, "-m", "venv", str(venv_dir)], env=env)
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
    no_cache: bool = False,
    env: dict[str, str] | None = None,
) -> None:
    print_header("Installing Python dependencies")
    pip_base = [str(target_python), "-m", "pip", "install"]
    if no_cache:
        pip_base.append("--no-cache-dir")

    run_cmd([*pip_base, "--upgrade", "pip", "setuptools", "wheel"], env=env)
    run_cmd([*pip_base, *CORE_PIP_PACKAGES], env=env)

    if install_gpu and torch_cuda_tag and numba_cuda_extra:
        print_header(
            f"Installing GPU / CUDA libraries (PyTorch {torch_cuda_tag}, numba-cuda[{numba_cuda_extra}])"
        )
        # 1. PyTorch with CUDA support (supports V100 sm_70, T400 sm_75, A100 sm_80, etc.)
        torch_index = f"https://download.pytorch.org/whl/{torch_cuda_tag}"
        run_cmd([*pip_base, "torch", "--index-url", torch_index], env=env)

        # 2. Numba CUDA + bundled NVIDIA CUDA runtime/NVRTC/NVVM/nvJitLink libraries.
        # Bundling these wheels ensures GPUNumbaModel compiles & runs even without a
        # system-wide `module load cuda` or nvcc installation.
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
        run_cmd([*pip_base, *cuda_extra_pkgs], env=env)
    else:
        print_header("Installing CPU-only PyTorch")
        run_cmd([*pip_base, "torch"], env=env)


def _find_env_local_mpi_launcher(target_python: Path) -> str | None:
    """Locate ``mpiexec`` or ``mpirun`` strictly inside *target_python*'s own bin dir."""
    env_bin = str(target_python.parent)
    for candidate in ("mpiexec", "mpirun"):
        found = shutil.which(candidate, path=env_bin)
        if found:
            return found
    return None


def find_mpi_launcher(target_python: Path) -> str | None:
    """Locate an MPI launcher (mpiexec or mpirun), preferring the target env's bin dir."""
    local = _find_env_local_mpi_launcher(target_python)
    if local:
        return local
    env_bin = target_python.parent
    search_path = f"{env_bin}{os.pathsep}{os.environ.get('PATH', '')}"
    for candidate in ("mpiexec", "mpirun"):
        found = shutil.which(candidate, path=search_path)
        if found:
            return found
    return None


def _has_importable_mpi4py(target_python: Path) -> bool:
    env = os.environ.copy()
    env["PATH"] = f"{target_python.parent}{os.pathsep}{env.get('PATH', '')}"
    res = subprocess.run(
        [str(target_python), "-c", "from mpi4py import MPI; MPI.Get_library_version()"],
        env=env,
        capture_output=True,
        text=True,
    )
    return res.returncode == 0


def install_mpi_packages(
    target_python: Path,
    *,
    mode: str,
    conda_exe: str | None = None,
    env_name: str | None = None,
    env_prefix: Path | None = None,
    no_cache: bool = False,
    is_delftblue: bool = False,
    env: dict[str, str] | None = None,
) -> None:
    """Ensure mpi4py and a working MPI runtime are installed in the target environment."""
    detected_conda_prefix = env_prefix or _conda_prefix_for_python(target_python)
    is_conda_target = (mode == "conda") or (detected_conda_prefix is not None)

    # For Conda environments (especially on DelftBlue), require an env-local mpiexec/mpirun
    # so compute nodes do not depend on an external `module load openmpi`.
    launcher_ready = (
        _find_env_local_mpi_launcher(target_python) is not None
        if is_conda_target
        else find_mpi_launcher(target_python) is not None
    )
    if _has_importable_mpi4py(target_python) and launcher_ready:
        print("[OK] mpi4py and MPI launcher are already available.")
        return

    print_header("Installing MPI runtime and mpi4py")
    if is_conda_target and conda_exe:
        target_flag = (
            ["-p", str(detected_conda_prefix)]
            if detected_conda_prefix is not None
            else ["-n", env_name or DEFAULT_ENV_NAME]
        )
        conda_mpi_cmd = [
            conda_exe,
            "install",
            "-y",
            *target_flag,
            "--override-channels",
            "-c",
            "conda-forge",
            "mpi4py>=3.1",
        ]
        run_cmd(conda_mpi_cmd, env=env)

        # If a stale/broken pip wheel shadowed conda-forge's mpi4py, clean & force-reinstall
        if not _has_importable_mpi4py(target_python):
            print("[INFO] Cleaning broken mpi4py artifacts and force-reinstalling from conda-forge...")
            run_cmd(
                [str(target_python), "-m", "pip", "uninstall", "-y", "mpi4py"],
                check=False,
                env=env,
            )
            run_cmd(
                [
                    conda_exe,
                    "install",
                    "-y",
                    "--force-reinstall",
                    *target_flag,
                    "--override-channels",
                    "-c",
                    "conda-forge",
                    "mpi4py>=3.1",
                ],
                env=env,
            )
        return

    # venv / non-conda current mode: pip builds mpi4py against system mpicc
    if not shutil.which("mpicc"):
        if is_delftblue:
            print(
                "[WARNING] 'mpicc' was not found on PATH on DelftBlue.\n"
                "          Either load DelftBlue's MPI stack first (`module load 2026 gpu openmpi`)\n"
                "          or use Conda mode (`python install.py --mode conda`), which bundles\n"
                "          both MPI (`mpiexec`) and `mpi4py` from conda-forge automatically."
            )
        else:
            print(
                "[WARNING] 'mpicc' was not found on PATH. Installing mpi4py via pip requires a\n"
                "          system MPI library (e.g. OpenMPI or MPICH) or using Conda mode\n"
                "          (`python install.py --mode conda`), which bundles MPI via conda-forge."
            )
    pip_cmd = [str(target_python), "-m", "pip", "install"]
    if no_cache:
        pip_cmd.append("--no-cache-dir")
    pip_cmd.append("mpi4py>=3.1")
    run_cmd(pip_cmd, env=env)


def check_mpi(target_python: Path) -> bool:
    launcher = find_mpi_launcher(target_python)
    if not launcher:
        print(
            "[WARNING] Neither 'mpiexec' nor 'mpirun' was found on PATH.\n"
            "          Multi-rank MPI solvers require an MPI launcher."
        )
        return False

    print(f"[OK] MPI launcher found at: {launcher}")
    env = os.environ.copy()
    env["PATH"] = f"{target_python.parent}{os.pathsep}{env.get('PATH', '')}"
    smoke_code = (
        "from mpi4py import MPI; "
        "c = MPI.COMM_WORLD; "
        "s = c.allreduce(c.Get_rank() + 1, op=MPI.SUM); "
        "assert s == 3, f'Expected 3, got {s}'"
    )
    for extra in ([], ["--oversubscribe"]):
        res = subprocess.run(
            [launcher, *extra, "-n", "2", str(target_python), "-c", smoke_code],
            env=env,
            capture_output=True,
            text=True,
        )
        if res.returncode == 0:
            print("[OK] MPI 2-rank communication test passed")
            return True
    print(f"[WARNING] MPI 2-rank smoke test failed: {res.stderr.strip()}")
    return False


def check_ffmpeg(target_python: Path) -> None:
    env_bin = target_python.parent
    ffmpeg_path = shutil.which("ffmpeg", path=f"{env_bin}{os.pathsep}{os.environ.get('PATH', '')}")
    if ffmpeg_path:
        print(f"[OK] ffmpeg found at: {ffmpeg_path}")
    else:
        print(
            "[WARNING] ffmpeg was not found on PATH. Video rendering (renderers.py) requires ffmpeg.\n"
            "          Install it via Conda ('conda install -c conda-forge ffmpeg') or load an ffmpeg module."
        )


def verify_installation(
    target_python: Path,
    *,
    expect_gpu_packages: bool,
    expect_live_gpu: bool,
) -> bool:
    print_header("Verifying installation")
    verify_code = r"""
import sys
import numpy as np
import scipy
import matplotlib
import psutil
import numba as nb
import mpi4py
from mpi4py import MPI

expect_gpu_packages = bool(int(sys.argv[1]))
expect_live_gpu = bool(int(sys.argv[2]))

print(f"Python     : {sys.version.split()[0]}")
print(f"NumPy      : {np.__version__}")
print(f"SciPy      : {scipy.__version__}")
print(f"Matplotlib : {matplotlib.__version__}")
print(f"psutil     : {psutil.__version__}")
print(f"Numba      : {nb.__version__}")
print(f"mpi4py     : {mpi4py.__version__} ({MPI.Get_library_version().splitlines()[0].strip()})")

# 1. Verify Numba CPU JIT
@nb.njit
def _cpu_add(a, b):
    return a + b

assert _cpu_add(2, 3) == 5, "Numba CPU JIT check failed"
print("[OK] Numba CPU JIT works")

# 2. Verify PyTorch
import torch
print(f"PyTorch    : {torch.__version__} (CUDA build: {torch.version.cuda})")
torch_has_cuda_build = torch.version.cuda is not None
torch_live_ok = False

if expect_gpu_packages and not torch_has_cuda_build:
    print("[FAIL] Expected CUDA-enabled PyTorch build, but torch.version.cuda is None")
    sys.exit(1)

if torch.cuda.is_available():
    dev_name = torch.cuda.get_device_name(0)
    x = torch.tensor([1.0, 2.0, 3.0], device="cuda:0")
    y = (x * 2.0).sum().item()
    assert abs(y - 12.0) < 1e-6, f"Unexpected PyTorch CUDA result: {y}"
    torch_live_ok = True
    print(f"[OK] PyTorch CUDA execution works on {dev_name}")
elif expect_gpu_packages and not expect_live_gpu:
    print("[OK] PyTorch CUDA build installed (no physical GPU on this login node; will run on GPU compute nodes)")
else:
    print("[INFO] PyTorch CUDA is NOT available on this machine")

# 3. Verify Numba CUDA
numba_pkg_ok = False
numba_live_ok = False
try:
    from numba import cuda
    numba_pkg_ok = True
except Exception as exc:
    print(f"[FAIL] Failed to import numba.cuda: {exc}")
    if expect_gpu_packages:
        sys.exit(1)

if numba_pkg_ok:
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
            numba_live_ok = True
            dev_raw = cuda.get_current_device().name
            dev_str = dev_raw.decode() if isinstance(dev_raw, bytes) else str(dev_raw)
            print(f"[OK] Numba CUDA kernel execution works on {dev_str}")
        except Exception as exc:
            print(f"[FAIL] Numba CUDA kernel execution failed: {exc}")
            if expect_live_gpu:
                sys.exit(1)
    elif expect_gpu_packages and not expect_live_gpu:
        print("[OK] Numba CUDA packages imported cleanly (no physical GPU on this login node; will run on GPU compute nodes)")
    else:
        print("[INFO] Numba CUDA device is NOT available on this machine")

if expect_live_gpu and not (torch_live_ok and numba_live_ok):
    sys.exit(1)
"""
    env = os.environ.copy()
    env["PATH"] = f"{target_python.parent}{os.pathsep}{env.get('PATH', '')}"
    res = subprocess.run(
        [
            str(target_python),
            "-c",
            verify_code,
            "1" if expect_gpu_packages else "0",
            "1" if expect_live_gpu else "0",
        ],
        env=env,
        text=True,
    )
    check_ffmpeg(target_python)
    mpi_ok = check_mpi(target_python)
    return (res.returncode == 0) and mpi_ok


def format_delftblue_sbatch_script(
    *,
    activate_target: str,
    mode: str,
    conda_base: Path | None,
    loaded_via_module: bool,
    partition: str = "gpu-a100",
    account: str = "research-eemcs-diam",
) -> str:
    """
    Build a ready-to-submit DelftBlue SLURM script following official DHPC rules:
      - Uses `--gpus-per-task=1` (DelftBlue rejects `--gres=gpu` / `--gpus`).
      - Avoids `conda init`; initializes Conda via `unset CONDA_SHLVL` and
        `source "$(conda info --base)/etc/profile.d/conda.sh"`.
    """
    lines = [
        "#!/bin/bash",
        '#SBATCH --job-name="nbody-gpu"',
        "# Options: gpu-a100, gpu-v100 (for GPU) or compute-p1, compute-p2 (for CPU)",
        f"#SBATCH --partition={partition}",
        "#SBATCH --time=00:30:00",
        "#SBATCH --ntasks=1",
        "#SBATCH --cpus-per-task=4",
        "# DelftBlue requires --gpus-per-task (genericgres flags are rejected)",
        "#SBATCH --gpus-per-task=1",
        "#SBATCH --mem-per-cpu=4G",
        "# Replace with your DelftBlue SLURM account (check: sacctmgr show assoc user=$USER)",
        f"#SBATCH --account={account}",
        "#SBATCH --output=slurm-%j.out",
        "",
        "set -euo pipefail",
        "",
    ]

    if mode == "conda":
        if loaded_via_module or conda_base is None:
            lines.append("# Load DelftBlue Miniconda/Miniforge module (avoid `conda init` in ~/.bashrc)")
            lines.append("module load miniconda3")
            lines.append("unset CONDA_SHLVL")
            lines.append('source "$(conda info --base)/etc/profile.d/conda.sh"')
        else:
            lines.append("# Initialize Conda safely on DelftBlue compute node (without `conda init`)")
            lines.append("unset CONDA_SHLVL")
            lines.append(f'source "{conda_base}/etc/profile.d/conda.sh"')
        lines.append(f'conda activate "{activate_target}"')
    elif mode == "venv":
        lines.append(f'source "{activate_target}/bin/activate"')

    lines.extend([
        "",
        f'cd "{REPO_DIR}"',
        "",
        "# Verify environment & GPU visibility on the allocated compute node",
        "nvidia-smi",
        "",
        "# Run N-body GPU benchmark / simulation",
        "srun python main.py --processor gpu-pytorch-upper-triangle --n-bodies 2000 --dt 0.05 --n-timesteps 500",
        "srun python main.py --processor gpu-numba --n-bodies 2000 --dt 0.05 --n-timesteps 500",
        "",
    ])
    return "\n".join(lines)


def resolve_default_conda_prefix(
    *,
    is_delftblue: bool,
    env_storage: str,
    env_name: str,
    explicit_prefix: Path | None,
    scratch_dir: Path | None,
    active_prefix: Path | None = None,
    existing_home_prefix: Path | None = None,
) -> Path | None:
    """
    Determine whether to create a prefix-based Conda environment (`-p <prefix>`)
    or a standard named Conda environment (`-n <name>`).

    When ``env_storage == 'auto'`` and the user already has a matching Conda
    prefix active (e.g. ``~/conda_envs/nbody``), that prefix is reused in place
    so packages such as ``mpi4py`` are installed into the active environment
    rather than a separate ``/scratch`` directory.
    """
    if explicit_prefix is not None:
        return explicit_prefix.expanduser().resolve()

    if env_storage == "scratch":
        if scratch_dir is None:
            raise RuntimeError(
                "--env-storage scratch requested, but no writable /scratch/$USER (or --scratch-dir) was found."
            )
        return scratch_dir / "conda_envs" / env_name

    if env_storage == "home":
        if is_delftblue:
            return Path.home() / "conda_envs" / env_name
        return None  # Standard named Conda env in default envs_dirs

    # env_storage == "auto"
    if active_prefix is not None:
        return active_prefix.expanduser().resolve()

    if is_delftblue:
        scratch_candidate = (
            (scratch_dir / "conda_envs" / env_name) if scratch_dir is not None else None
        )
        if scratch_candidate is not None and conda_prefix_env_exists(scratch_candidate):
            return scratch_candidate
        if existing_home_prefix is not None and conda_prefix_env_exists(existing_home_prefix):
            return existing_home_prefix.expanduser().resolve()
        if scratch_candidate is not None:
            return scratch_candidate
        return Path.home() / "conda_envs" / env_name

    return None


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Install dependencies (including GPU/CUDA & DelftBlue HPC support) for n-body-knows-the-trouble."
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
        "--prefix",
        type=Path,
        default=None,
        help="Explicit Conda environment prefix path (`conda env create -p <PREFIX>`).",
    )
    parser.add_argument(
        "--env-storage",
        choices=("auto", "scratch", "home"),
        default="auto",
        help=(
            "Where to store the Conda environment on HPC systems: "
            "'scratch' (/scratch/$USER/conda_envs/<name>, avoids 30 GB /home quota), "
            "'home' (~/conda_envs/<name>, persistent across /scratch purges), "
            "or 'auto' (default: scratch on DelftBlue if /scratch/$USER exists, else standard)."
        ),
    )
    parser.add_argument(
        "--scratch-dir",
        type=Path,
        default=None,
        help="Override scratch directory used for Conda/pip caches and scratch environments.",
    )
    parser.add_argument(
        "--delftblue",
        action="store_true",
        help="Force DelftBlue supercomputer configuration (module load miniconda3, scratch caches, GPU wheels on login node).",
    )
    parser.add_argument(
        "--write-sbatch",
        nargs="?",
        const=str(REPO_DIR / "submit_delftblue.sh"),
        default=None,
        metavar="PATH",
        help="Generate a DelftBlue SLURM job script (default path: ./submit_delftblue.sh).",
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
        help="Install CPU-only packages even on GPU machines or DelftBlue.",
    )
    parser.add_argument(
        "--cuda-version",
        default=None,
        help="Override CUDA wheel tag (e.g. cu128, cu126, cu124, cu121, cu118).",
    )
    parser.add_argument(
        "--no-cache",
        action="store_true",
        help="Pass --no-cache-dir to pip to minimize disk usage.",
    )
    parser.add_argument(
        "--skip-verify",
        action="store_true",
        help="Skip post-installation verification checks.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)

    print_header("N-Body Simulation Installer (n-body-knows-the-trouble)")

    # 1. Detect DelftBlue & scratch storage
    auto_delftblue = detect_delftblue()
    is_delftblue = bool(args.delftblue or auto_delftblue)
    scratch_dir = resolve_scratch_dir(args.scratch_dir)

    if is_delftblue:
        origin = "auto-detected" if auto_delftblue else "enabled via --delftblue"
        print(f"Platform         : TU Delft DelftBlue HPC ({origin})")
        print(
            "DelftBlue note   : Conda creates many small files on BeeGFS; initial solve/extract\n"
            "                   can take several minutes on login nodes — this is normal."
        )
    else:
        print(f"Platform         : Local / Standard ({platform.system()} {platform.machine()})")

    install_env, cache_root = build_install_env(scratch_dir=scratch_dir)
    if cache_root is not None:
        print(f"Package caches   : Redirected to {cache_root} (protects /home quota)")

    # 2. Detect GPU / CUDA target
    has_gpu, gpu_name, driver_cuda = detect_nvidia_gpu()
    # On DelftBlue login nodes there is no local GPU, so we still install CUDA wheels
    # for V100/A100 compute nodes unless --cpu-only was requested.
    install_gpu = (not args.cpu_only) and (
        has_gpu or is_delftblue or args.cuda_version is not None
    )
    torch_cuda_tag: str | None = None
    numba_cuda_extra: str | None = None

    if install_gpu:
        torch_cuda_tag, numba_cuda_extra = select_cuda_tags(
            driver_cuda,
            args.cuda_version,
            is_delftblue=is_delftblue,
        )
        if has_gpu:
            cuda_str = f"{driver_cuda[0]}.{driver_cuda[1]}" if driver_cuda else "unknown"
            print(f"GPU detected     : {gpu_name or 'NVIDIA GPU'} (driver CUDA {cuda_str})")
        elif is_delftblue:
            print(
                "GPU target       : DelftBlue GPU partitions (gpu-a100 sm_80 / gpu-v100 sm_70)\n"
                "                   No physical GPU on login node — installing CUDA packages for compute nodes."
            )
        else:
            print(f"GPU target       : Forced via --cuda-version {args.cuda_version}")
        print(f"Selected wheels  : PyTorch {torch_cuda_tag}, numba-cuda[{numba_cuda_extra}]")
    elif args.cpu_only:
        print("GPU install      : Skipped (--cpu-only)")
    else:
        print("GPU detected     : None (nvidia-smi not found); installing CPU-only stack.")

    # 3. Choose environment strategy (Conda / venv / current)
    active_conda_prefix = detect_active_conda_prefix(args.env_name)
    conda_exe, loaded_via_module = find_conda(
        try_module_load=True,
        active_prefix=active_conda_prefix,
    )
    conda_base = get_conda_base_dir(conda_exe) if conda_exe else None
    if conda_exe and loaded_via_module:
        print(f"Conda located    : {conda_exe} (discovered via `module load miniconda3`)")

    mode = args.mode
    if mode == "auto":
        mode = "conda" if conda_exe else "venv"

    env_prefix: Path | None = None
    if mode == "conda":
        if not conda_exe:
            print(
                "ERROR: --mode conda requested, but neither 'conda' nor 'mamba' was found on PATH\n"
                "       or via `module load miniconda3`.",
                file=sys.stderr,
            )
            return 1
        home_candidate = Path.home() / "conda_envs" / args.env_name
        existing_home_prefix = (
            home_candidate if conda_prefix_env_exists(home_candidate) else None
        )
        # Only pass active_conda_prefix for custom prefix envs (like ~/conda_envs/nbody on DelftBlue),
        # not for standard named envs under <conda_base>/envs/<name>.
        standard_named_dir = (conda_base / "envs" / args.env_name).resolve() if conda_base else None
        reusable_active_prefix = (
            active_conda_prefix
            if (
                active_conda_prefix is not None
                and (is_delftblue or active_conda_prefix != standard_named_dir)
            )
            else None
        )
        try:
            env_prefix = resolve_default_conda_prefix(
                is_delftblue=is_delftblue,
                env_storage=args.env_storage,
                env_name=args.env_name,
                explicit_prefix=args.prefix,
                scratch_dir=scratch_dir,
                active_prefix=reusable_active_prefix,
                existing_home_prefix=existing_home_prefix,
            )
        except RuntimeError as exc:
            print(f"ERROR: {exc}", file=sys.stderr)
            return 1

        if reusable_active_prefix is not None and env_prefix == reusable_active_prefix:
            print(f"Active Conda env : Reusing currently active prefix {env_prefix}")
        elif is_delftblue and env_prefix is not None and scratch_dir is not None:
            if str(env_prefix).startswith(str(scratch_dir)):
                print(
                    f"Env location     : {env_prefix}\n"
                    "                   (Stored on /scratch to save your 30 GB /home quota.\n"
                    "                    Note: DelftBlue periodically purges /scratch; pass\n"
                    "                    `--env-storage home` or `--prefix ~/conda_envs/nbody` for persistent storage.)"
                )

        target_python = setup_conda_env(
            conda_exe,
            env_name=args.env_name,
            env_prefix=env_prefix,
            env=install_env,
        )
    elif mode == "venv":
        target_python = setup_venv(args.venv_dir.expanduser().resolve(), env=install_env)
    else:
        target_python = Path(sys.executable)
        print(f"Using current Python environment: {target_python}")

    # 4. Install Python, MPI & GPU packages
    install_python_packages(
        target_python,
        install_gpu=install_gpu,
        torch_cuda_tag=torch_cuda_tag,
        numba_cuda_extra=numba_cuda_extra,
        no_cache=args.no_cache,
        env=install_env,
    )
    install_mpi_packages(
        target_python,
        mode=mode,
        conda_exe=conda_exe,
        env_name=args.env_name,
        env_prefix=env_prefix,
        no_cache=args.no_cache,
        is_delftblue=is_delftblue,
        env=install_env,
    )

    # 5. Verify installation
    ok = True
    if not args.skip_verify:
        ok = verify_installation(
            target_python,
            expect_gpu_packages=install_gpu,
            expect_live_gpu=(install_gpu and has_gpu),
        )

    # 6. Optionally write DelftBlue SLURM batch script
    activate_target = (
        str(env_prefix)
        if (mode == "conda" and env_prefix is not None)
        else (args.env_name if mode == "conda" else str(args.venv_dir.expanduser().resolve()))
    )
    if args.write_sbatch:
        sbatch_path = Path(args.write_sbatch).expanduser().resolve()
        sbatch_content = format_delftblue_sbatch_script(
            activate_target=activate_target,
            mode=mode,
            conda_base=conda_base,
            loaded_via_module=loaded_via_module,
        )
        sbatch_path.write_text(sbatch_content, encoding="utf-8")
        sbatch_path.chmod(0o755)
        print(f"\n[OK] DelftBlue SLURM job template written → {sbatch_path}")

    # 7. Final activation & usage instructions
    print_header("Installation Complete" if ok else "Installation Completed with Warnings/Errors")

    if is_delftblue and mode == "conda":
        print("Activate safely on DelftBlue (do NOT run `conda init` in ~/.bashrc):")
        if loaded_via_module or conda_base is None:
            print("  module load miniconda3")
            print("  unset CONDA_SHLVL")
            print('  source "$(conda info --base)/etc/profile.d/conda.sh"')
        else:
            print("  unset CONDA_SHLVL")
            print(f'  source "{conda_base}/etc/profile.d/conda.sh"')
        print(f'  conda activate "{activate_target}"')
        print("\nDelftBlue GPU SLURM submission reminder:")
        print("  Use `#SBATCH --partition=gpu-a100` (or `gpu-v100`) and `#SBATCH --gpus-per-task=1`")
        if not args.write_sbatch:
            print("  Tip: re-run with `--write-sbatch` to generate a ready-to-submit `submit_delftblue.sh`.")
    elif mode == "conda":
        print(f"Activate your environment with:\n  conda activate {activate_target}")
    elif mode == "venv":
        activate_hint = (
            f"{activate_target}\\Scripts\\activate"
            if platform.system() == "Windows"
            else f"source {activate_target}/bin/activate"
        )
        print(f"Activate your environment with:\n  {activate_hint}")

    print("\nQuick test commands:")
    print("  python test.py -v")
    print("  mpiexec -n 4 python main.py --processor cpu-mpi-even-full --n-bodies 200 --dt 0.05 --n-timesteps 50")
    print("  python main.py --processor gpu-pytorch-upper-triangle --n-bodies 200 --dt 0.05 --n-timesteps 50")
    print("  python main.py --processor gpu-numba --n-bodies 200 --dt 0.05 --n-timesteps 50")

    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
