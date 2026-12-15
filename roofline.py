"""
Dynamic Roofline performance model and runtime hardware probing for the
N-Body Simulation Framework (n-body-knows-the-trouble).

All hardware identification (CPU model, socket/core topology, ISA, clocks, RAM,
GPU model, VRAM, compute capability, SM count) and Roofline ceilings (memory
bandwidth in GB/s and peak compute throughput in GFLOP/s) are auto-detected and
empirically probed at runtime before each benchmark — with zero hardcoded
hardware presets.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import math
import os
import platform
import re
import shutil
import socket
import subprocess
import sys
import time
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

try:
    import psutil
    _HAS_PSUTIL = True
except ImportError:
    _HAS_PSUTIL = False


# ═════════════════════════════════════════════════════════════════════════════
#  1. Hardware Profile & Runtime Allocation Models
# ═════════════════════════════════════════════════════════════════════════════

@dataclass(frozen=True)
class HardwareProfile:
    """Auto-detected and empirically probed Roofline parameters for the current host."""

    system_id: str
    display_name: str
    hostname: str
    cpu_model: str
    cpu_sockets: int
    cpu_cores: int                      # Total physical cores on the host
    base_clock_ghz: float
    boost_clock_ghz: float
    isa: str                            # e.g. "AVX-512", "AVX2", "NEON/ASIMD"
    fp64_flops_per_cycle: int           # Architectural FP64 FLOPs/cycle/core
    fp32_flops_per_cycle: int           # Architectural FP32 FLOPs/cycle/core
    ram_gb: float
    memory_type: str
    cpu_mem_bw_gbs: float               # Probed (or estimated) CPU DRAM bandwidth (GB/s)
    cpu_probed_fp64_gflops: float = 0.0 # Empirically probed active-core FP64 peak (GFLOP/s)
    cpu_probed_1core_fp64_gflops: float = 0.0  # Empirically probed 1-core FP64 peak (GFLOP/s)
    cpu_probed_fp32_gflops: float = 0.0 # Empirically probed active-core FP32 peak (GFLOP/s)
    cpu_probed_1core_fp32_gflops: float = 0.0  # Empirically probed 1-core FP32 peak (GFLOP/s)
    cpu_probe_method: str = ""
    # Single-GPU accelerator specifications (matching 1-GPU solvers)
    gpu_model: str | None = None
    gpu_count: int = 0
    gpu_vram_gb: float = 0.0
    gpu_sm_count: int = 0
    gpu_compute_cap: str = ""
    gpu_fp64_gflops: float = 0.0        # Empirically probed 1x GPU FP64 peak (GFLOP/s)
    gpu_fp32_gflops: float = 0.0        # Empirically probed 1x GPU FP32 peak (GFLOP/s)
    gpu_mem_bw_gbs: float = 0.0         # Empirically probed 1x GPU VRAM bandwidth (GB/s)
    gpu_probe_method: str = ""
    notes: str = ""

    @property
    def cpu_arch_per_core_fp64_gflops(self) -> float:
        return self.base_clock_ghz * self.fp64_flops_per_cycle

    @property
    def cpu_per_core_fp64_gflops(self) -> float:
        if self.cpu_probed_1core_fp64_gflops > 0:
            return self.cpu_probed_1core_fp64_gflops
        return self.cpu_arch_per_core_fp64_gflops

    @property
    def cpu_per_core_boost_fp64_gflops(self) -> float:
        return self.boost_clock_ghz * self.fp64_flops_per_cycle

    @property
    def cpu_peak_fp64_gflops(self) -> float:
        if self.cpu_probed_fp64_gflops > 0:
            return self.cpu_probed_fp64_gflops
        return self.cpu_cores * self.cpu_arch_per_core_fp64_gflops

    @property
    def cpu_arch_peak_fp64_gflops(self) -> float:
        return self.cpu_cores * self.cpu_arch_per_core_fp64_gflops

    @property
    def cpu_arch_per_core_fp32_gflops(self) -> float:
        return self.base_clock_ghz * self.fp32_flops_per_cycle

    @property
    def cpu_per_core_fp32_gflops(self) -> float:
        if self.cpu_probed_1core_fp32_gflops > 0:
            return self.cpu_probed_1core_fp32_gflops
        if self.cpu_probed_1core_fp64_gflops > 0:
            return 2.0 * self.cpu_probed_1core_fp64_gflops
        return self.cpu_arch_per_core_fp32_gflops

    @property
    def cpu_peak_fp32_gflops(self) -> float:
        if self.cpu_probed_fp32_gflops > 0:
            return self.cpu_probed_fp32_gflops
        if self.cpu_probed_fp64_gflops > 0:
            return 2.0 * self.cpu_probed_fp64_gflops
        return self.cpu_cores * self.cpu_arch_per_core_fp32_gflops

    @property
    def cpu_arch_peak_fp32_gflops(self) -> float:
        return self.cpu_cores * self.cpu_arch_per_core_fp32_gflops

    @property
    def cpu_ridge_fp64(self) -> float:
        return self.cpu_peak_fp64_gflops / self.cpu_mem_bw_gbs if self.cpu_mem_bw_gbs > 0 else 0.0

    @property
    def cpu_ridge_fp32(self) -> float:
        return self.cpu_peak_fp32_gflops / self.cpu_mem_bw_gbs if self.cpu_mem_bw_gbs > 0 else 0.0

    @property
    def gpu_ridge_fp32(self) -> float:
        return self.gpu_fp32_gflops / self.gpu_mem_bw_gbs if self.gpu_mem_bw_gbs > 0 else 0.0

    @property
    def gpu_ridge_fp64(self) -> float:
        return self.gpu_fp64_gflops / self.gpu_mem_bw_gbs if self.gpu_mem_bw_gbs > 0 else 0.0


def _scale_core_peak(one_core: float, active_peak: float, used: int, avail: int) -> float:
    """
    Smoothly interpolate compute peak for *used* cores in ``[1, avail]`` between
    probed ``1-core`` and ``active_cores`` peaks using power-law scaling
    ``one_core * used**alpha`` so turbo droop is modeled smoothly and every
    distinct core count receives a distinct monotonic ceiling.
    """
    if used <= 1:
        return one_core
    if avail <= 1 or used >= avail:
        return active_peak
    if one_core > 0.0 and active_peak > one_core:
        alpha = math.log(active_peak / one_core) / math.log(avail)
        return one_core * (used ** alpha)
    return active_peak * (used / avail)


@dataclass(frozen=True)
class DetectedSystem:
    """Resolved auto-detected hardware profile together with runtime allocation details."""

    profile: HardwareProfile
    detection_reason: str
    active_cpu_cores: int        # Physical cores available to OS / VM / SLURM allocation
    peak_cpu_bw_gbs: float       # Effective DRAM bandwidth (allows CLI override)
    peak_cpu_fp64_gflops_override: float | None = None
    peak_cpu_fp32_gflops_override: float | None = None
    peak_gpu_bw_gbs_override: float | None = None
    peak_gpu_fp32_gflops_override: float | None = None

    @property
    def effective_cpu_1core_fp64_gflops(self) -> float:
        if self.peak_cpu_fp64_gflops_override is not None:
            return self.peak_cpu_fp64_gflops_override / max(1, self.active_cpu_cores)
        return self.profile.cpu_per_core_fp64_gflops

    @property
    def effective_cpu_1core_fp32_gflops(self) -> float:
        if self.peak_cpu_fp32_gflops_override is not None:
            return self.peak_cpu_fp32_gflops_override / max(1, self.active_cpu_cores)
        if self.peak_cpu_fp64_gflops_override is not None:
            return 2.0 * self.effective_cpu_1core_fp64_gflops
        return self.profile.cpu_per_core_fp32_gflops

    def effective_cpu_peak_fp64_gflops(self, solver_cores: int | None = None) -> float:
        """
        Return applicable FP64 compute ceiling (GFLOP/s) for a CPU solver using
        *solver_cores* cores (1 for serial solvers, ``n_cores`` for MPI/parallel),
        bounded by the active physical core allocation.
        """
        avail = max(1, self.active_cpu_cores)
        used = avail if solver_cores is None else max(1, min(int(solver_cores), avail))

        if self.peak_cpu_fp64_gflops_override is not None:
            if solver_cores is None or avail <= 1 or used >= avail:
                return self.peak_cpu_fp64_gflops_override
            return self.peak_cpu_fp64_gflops_override * (used / avail)

        if self.profile.cpu_probed_fp64_gflops > 0:
            return _scale_core_peak(
                self.profile.cpu_per_core_fp64_gflops,
                self.profile.cpu_probed_fp64_gflops,
                used,
                avail,
            )

        return used * self.profile.cpu_arch_per_core_fp64_gflops

    def effective_cpu_peak_fp32_gflops(self, solver_cores: int | None = None) -> float:
        """
        Return applicable FP32 SIMD compute ceiling (GFLOP/s) for a CPU solver
        using *solver_cores* cores, backed by empirical SGEMM probing when available.
        """
        avail = max(1, self.active_cpu_cores)
        used = avail if solver_cores is None else max(1, min(int(solver_cores), avail))

        if self.peak_cpu_fp32_gflops_override is not None:
            if solver_cores is None or avail <= 1 or used >= avail:
                return self.peak_cpu_fp32_gflops_override
            return self.peak_cpu_fp32_gflops_override * (used / avail)

        if self.peak_cpu_fp64_gflops_override is not None:
            return 2.0 * self.effective_cpu_peak_fp64_gflops(solver_cores=solver_cores)

        if self.profile.cpu_probed_fp32_gflops > 0:
            return _scale_core_peak(
                self.profile.cpu_per_core_fp32_gflops,
                self.profile.cpu_probed_fp32_gflops,
                used,
                avail,
            )

        if self.profile.cpu_probed_fp64_gflops > 0:
            return 2.0 * self.effective_cpu_peak_fp64_gflops(solver_cores=solver_cores)

        return used * self.profile.cpu_arch_per_core_fp32_gflops

    @property
    def active_allocation_fp64_gflops(self) -> float:
        return self.effective_cpu_peak_fp64_gflops(solver_cores=self.active_cpu_cores)

    @property
    def active_allocation_fp32_gflops(self) -> float:
        return self.effective_cpu_peak_fp32_gflops(solver_cores=self.active_cpu_cores)

    @property
    def effective_gpu_fp32_gflops(self) -> float:
        if self.peak_gpu_fp32_gflops_override is not None:
            return self.peak_gpu_fp32_gflops_override
        return self.profile.gpu_fp32_gflops

    @property
    def effective_gpu_fp64_gflops(self) -> float:
        return self.profile.gpu_fp64_gflops

    @property
    def effective_gpu_bw_gbs(self) -> float:
        if self.peak_gpu_bw_gbs_override is not None:
            return self.peak_gpu_bw_gbs_override
        return self.profile.gpu_mem_bw_gbs

    def hardware_label(self, scope: str = "all") -> str:
        """
        Return a clean hardware descriptor string tailored to a plot or report scope
        (``'gpu'``, ``'cpu'``, ``'mpi'``, or ``'all'``).
        """
        p = self.profile
        cpu_tag = f"{p.cpu_model} ({self.active_cpu_cores}C, {p.isa})"
        gpu_tag = None
        if p.gpu_model:
            if p.gpu_vram_gb > 0:
                gpu_tag = f"{p.gpu_model} ({p.gpu_vram_gb:.0f} GB VRAM)"
            else:
                gpu_tag = p.gpu_model

        if scope == "gpu" and gpu_tag:
            return gpu_tag
        if scope in ("cpu", "mpi"):
            return cpu_tag
        if gpu_tag:
            return f"{gpu_tag} | {p.cpu_model} ({self.active_cpu_cores}C)"
        return cpu_tag


# ═════════════════════════════════════════════════════════════════════════════
#  2. Dynamic Hardware Inspection & Empirical Roofline Microbenchmarks
# ═════════════════════════════════════════════════════════════════════════════

def _clean_cpu_model(raw: str) -> str:
    """Normalize OS CPU brand strings for clean titles and specs."""
    s = (raw or "").strip()
    if not s:
        return "Unknown CPU"
    s = re.sub(r"\(R\)|\(TM\)|\(C\)", "", s, flags=re.IGNORECASE)
    s = re.sub(r"\bCPU\b", "", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s or "Unknown CPU"


def _clean_gpu_model(raw: str | None) -> str | None:
    """Normalize GPU model strings (stripping nvidia-smi index/UUID wrappers)."""
    if not raw:
        return None
    s = raw.strip()
    if not s:
        return None
    # Strip "GPU 0: <name> (UUID: ...)" from `nvidia-smi -L`
    first = s.split("|")[0].strip()
    first = re.sub(r"^GPU\s*\d+\s*:\s*", "", first, flags=re.IGNORECASE)
    first = re.sub(r"\s*\(UUID:[^)]*\)", "", first, flags=re.IGNORECASE)
    first = re.sub(r"\s+", " ", first).strip()
    return first or None


def _slugify(text: str) -> str:
    """Convert a hardware model string into a compact filesystem/CSV-safe slug."""
    s = text.lower()
    s = re.sub(r"@\s*[0-9.]+\s*ghz", "", s)
    s = re.sub(r"with\s+.*graphics", "", s)
    s = re.sub(r"[^a-z0-9]+", "-", s).strip("-")
    return s or "unknown"


def _build_system_id_and_display_name(
    cpu_model: str,
    gpu_model: str | None,
) -> tuple[str, str]:
    """Derive clean ``(system_id, display_name)`` directly from detected hardware."""
    cpu_short = re.sub(r"\s*@\s*[0-9.]+\s*GHz", "", cpu_model, flags=re.IGNORECASE).strip()
    cpu_short = re.sub(r"\s+with\s+.*Graphics$", "", cpu_short, flags=re.IGNORECASE).strip()
    cpu_slug = _slugify(cpu_short)

    if gpu_model:
        gpu_slug = _slugify(gpu_model)
        system_id = f"{gpu_slug}_{cpu_slug}"
        display_name = f"{gpu_model} + {cpu_short}"
    else:
        system_id = cpu_slug
        display_name = cpu_short

    return system_id, display_name


def _probe_cpu_info() -> tuple[str, set[str], int, int]:
    """
    Read CPU model string, instruction flags, physical core count, and socket
    count from the OS (/proc/cpuinfo on Linux, sysctl on macOS, platform fallback).
    """
    brand = ""
    flags: set[str] = set()
    phys_pairs: set[tuple[str, str]] = set()
    socket_ids: set[str] = set()
    cpu_cores_field: int | None = None

    if os.path.isfile("/proc/cpuinfo"):
        try:
            with open("/proc/cpuinfo", "r", encoding="utf-8", errors="ignore") as f:
                cur_phys = "0"
                for raw in f:
                    if ":" not in raw:
                        continue
                    k, v = [p.strip() for p in raw.split(":", 1)]
                    kl = k.lower()
                    if kl in ("model name", "hardware", "processor") and not brand:
                        if kl != "processor" or not v.isdigit():
                            brand = v
                    elif kl in ("flags", "features") and not flags:
                        flags = set(v.lower().split())
                    elif kl == "physical id":
                        cur_phys = v
                        socket_ids.add(v)
                    elif kl == "core id":
                        phys_pairs.add((cur_phys, v))
                    elif kl == "cpu cores" and cpu_cores_field is None and v.isdigit():
                        cpu_cores_field = int(v)
        except OSError:
            pass

    if not brand and platform.system() == "Darwin":
        try:
            res = subprocess.run(
                ["sysctl", "-n", "machdep.cpu.brand_string"],
                check=True,
                capture_output=True,
                text=True,
                timeout=3,
            )
            brand = res.stdout.strip()
        except Exception:
            pass

    if not brand:
        brand = platform.processor() or platform.machine() or "Unknown CPU"

    sockets = max(1, len(socket_ids))
    phys_cores: int | None = None
    if _HAS_PSUTIL:
        try:
            phys_cores = psutil.cpu_count(logical=False)
        except Exception:
            phys_cores = None
    if not phys_cores:
        if phys_pairs:
            phys_cores = len(phys_pairs)
        elif cpu_cores_field:
            phys_cores = cpu_cores_field * sockets
        else:
            phys_cores = os.cpu_count() or 1

    return _clean_cpu_model(brand), flags, max(1, int(phys_cores)), sockets


def _probe_cpu_clocks_ghz(cpu_model: str) -> tuple[float, float]:
    """Probe CPU base and max boost frequencies in GHz from OS interfaces."""
    base_ghz: float | None = None
    boost_ghz: float | None = None

    # Linux sysfs cpufreq (kHz)
    for sysfs_path, target in (
        ("/sys/devices/system/cpu/cpu0/cpufreq/base_frequency", "base"),
        ("/sys/devices/system/cpu/cpu0/cpufreq/cpuinfo_max_freq", "boost"),
        ("/sys/devices/system/cpu/cpu0/cpufreq/scaling_max_freq", "boost"),
    ):
        if os.path.isfile(sysfs_path):
            try:
                khz = float(open(sysfs_path, "r", encoding="utf-8").read().strip())
                if khz > 400_000:
                    ghz = round(khz / 1_000_000.0, 2)
                    if target == "base" and base_ghz is None:
                        base_ghz = ghz
                    elif target == "boost" and boost_ghz is None:
                        boost_ghz = ghz
            except (OSError, ValueError):
                pass

    if _HAS_PSUTIL:
        try:
            freq = psutil.cpu_freq()
            if freq:
                if boost_ghz is None and freq.max and freq.max > 400:
                    boost_ghz = round(freq.max / 1000.0, 2)
                if base_ghz is None and freq.current and freq.current > 400:
                    base_ghz = round(freq.current / 1000.0, 2)
        except Exception:
            pass

    m = re.search(r"@\s*([0-9]+(?:\.[0-9]+)?)\s*GHz", cpu_model, flags=re.IGNORECASE)
    if m:
        base_ghz = float(m.group(1))

    if base_ghz is None and boost_ghz is not None:
        base_ghz = boost_ghz
    if base_ghz is None:
        base_ghz = 2.5
    if boost_ghz is None or boost_ghz < base_ghz:
        boost_ghz = base_ghz

    return base_ghz, boost_ghz


def _infer_isa_and_flops_per_cycle(flags: set[str]) -> tuple[str, int, int]:
    """Infer SIMD ISA label and architectural (FP64, FP32) FLOPs/cycle/core."""
    if any(f.startswith("avx512") for f in flags):
        return "AVX-512", 32, 64
    if "avx2" in flags:
        if "fma" in flags or "fma3" in flags or not flags:
            return "AVX2", 16, 32
        return "AVX2", 8, 16
    if "avx" in flags:
        return "AVX", 8, 16
    if "asimd" in flags or "neon" in flags or platform.machine().lower() in ("arm64", "aarch64"):
        return "NEON/ASIMD", 4, 8
    return "SSE2/Scalar", 4, 8


def _probe_total_ram_gb() -> float:
    """Return total system RAM in GiB."""
    if _HAS_PSUTIL:
        try:
            return float(psutil.virtual_memory().total / (1024 ** 3))
        except Exception:
            pass
    if os.path.isfile("/proc/meminfo"):
        try:
            with open("/proc/meminfo", "r", encoding="utf-8") as f:
                for line in f:
                    if line.startswith("MemTotal:"):
                        kb = float(line.split()[1])
                        return kb / (1024 ** 2)
        except (OSError, ValueError, IndexError):
            pass
    return 0.0


def _probe_gpu_info() -> dict[str, Any]:
    """
    Dynamically inspect attached NVIDIA GPU(s) via PyTorch CUDA, Numba CUDA,
    and/or ``nvidia-smi``.
    """
    info: dict[str, Any] = {
        "gpu_model": None,
        "gpu_count": 0,
        "gpu_vram_gb": 0.0,
        "gpu_sm_count": 0,
        "gpu_compute_cap": "",
    }

    # 1. PyTorch CUDA device properties
    try:
        import torch
        if torch.cuda.is_available():
            count = int(torch.cuda.device_count())
            if count > 0:
                props = torch.cuda.get_device_properties(0)
                info["gpu_model"] = _clean_gpu_model(str(props.name))
                info["gpu_count"] = count
                info["gpu_vram_gb"] = float(props.total_memory) / (1024 ** 3)
                info["gpu_sm_count"] = int(getattr(props, "multi_processor_count", 0))
                info["gpu_compute_cap"] = f"{props.major}.{props.minor}"
    except Exception:
        pass

    # 2. Numba CUDA device properties (fills gaps if PyTorch CUDA is unavailable)
    if not info["gpu_model"] or info["gpu_sm_count"] == 0 or info["gpu_vram_gb"] <= 0:
        try:
            from numba import cuda
            if cuda.is_available():
                gpus = list(cuda.gpus)
                if gpus:
                    dev = cuda.get_current_device()
                    raw_name = dev.name.decode() if isinstance(dev.name, bytes) else str(dev.name)
                    if not info["gpu_model"]:
                        info["gpu_model"] = _clean_gpu_model(raw_name)
                    if info["gpu_count"] == 0:
                        info["gpu_count"] = len(gpus)
                    if info["gpu_sm_count"] == 0:
                        info["gpu_sm_count"] = int(getattr(dev, "MULTIPROCESSOR_COUNT", 0))
                    if not info["gpu_compute_cap"]:
                        cc = getattr(dev, "compute_capability", None)
                        if cc:
                            info["gpu_compute_cap"] = f"{cc[0]}.{cc[1]}"
                    if info["gpu_vram_gb"] <= 0:
                        try:
                            _, total_mem = cuda.current_context().get_memory_info()
                            info["gpu_vram_gb"] = float(total_mem) / (1024 ** 3)
                        except Exception:
                            pass
        except Exception:
            pass

    # 3. nvidia-smi fallback / supplement
    nvidia_smi = shutil.which("nvidia-smi")
    if nvidia_smi and (not info["gpu_model"] or info["gpu_vram_gb"] <= 0 or info["gpu_count"] == 0):
        try:
            res = subprocess.run(
                [
                    nvidia_smi,
                    "--query-gpu=name,memory.total",
                    "--format=csv,noheader,nounits",
                ],
                check=True,
                capture_output=True,
                text=True,
                timeout=4,
            )
            lines = [ln.strip() for ln in res.stdout.splitlines() if ln.strip()]
            if lines:
                parts = [p.strip() for p in lines[0].split(",")]
                if not info["gpu_model"] and parts:
                    info["gpu_model"] = _clean_gpu_model(parts[0])
                if info["gpu_count"] == 0:
                    info["gpu_count"] = len(lines)
                if info["gpu_vram_gb"] <= 0 and len(parts) >= 2:
                    try:
                        info["gpu_vram_gb"] = float(parts[1]) / 1024.0
                    except ValueError:
                        pass
        except Exception:
            pass

    return info


def _detect_allocated_cores(
    os_physical_cores: int,
    environ: dict[str, str],
) -> int:
    """Determine physical CPU cores available to the current job / VM / host."""
    slurm_on_node = environ.get("SLURM_CPUS_ON_NODE")
    if slurm_on_node and slurm_on_node.isdigit():
        return max(1, min(os_physical_cores, int(slurm_on_node)))

    ntasks = environ.get("SLURM_NTASKS")
    cpt = environ.get("SLURM_CPUS_PER_TASK")
    if ntasks and ntasks.isdigit():
        per_task = int(cpt) if (cpt and cpt.isdigit()) else 1
        return max(1, min(os_physical_cores, int(ntasks) * per_task))

    return max(1, os_physical_cores)


def _probe_cpu_1core_gemm_gflops() -> tuple[float, float]:
    """
    Measure single-core FP64 DGEMM and FP32 SGEMM throughput (GFLOP/s) in an
    isolated single-threaded BLAS subprocess so thread-pool env vars take effect
    cleanly. Returns ``(one_core_fp64_gflops, one_core_fp32_gflops)``.
    """
    snippet = (
        "import time, numpy as np; "
        "M = 512; "
        "flops = 2.0 * M * M * M; "
        "res = []; "
        "for dt_np in (np.float64, np.float32): "
        "    a = np.ones((M, M), dtype=dt_np) * dt_np(1.001); "
        "    b = np.ones((M, M), dtype=dt_np) * dt_np(0.999); "
        "    _ = a @ b; "
        "    best = 0.0; "
        "    for _ in range(3): "
        "        t0 = time.perf_counter(); "
        "        _ = a @ b; "
        "        dt = time.perf_counter() - t0; "
        "        best = max(best, flops / max(dt, 1e-9) / 1e9); "
        "    res.append(best); "
        "print(f'{res[0]:.6f} {res[1]:.6f}')"
    )
    env = os.environ.copy()
    for var in (
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "BLIS_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
        "NUMEXPR_NUM_THREADS",
    ):
        env[var] = "1"
    try:
        res = subprocess.run(
            [sys.executable, "-c", snippet],
            env=env,
            capture_output=True,
            text=True,
            timeout=10,
            check=True,
        )
        lines = [ln.strip() for ln in res.stdout.splitlines() if ln.strip()]
        if lines:
            parts = lines[-1].split()
            if len(parts) >= 2:
                return max(0.0, float(parts[0])), max(0.0, float(parts[1]))
    except Exception:
        pass
    return 0.0, 0.0


def probe_cpu_roofline(
    active_cores: int,
    total_ram_gb: float = 16.0,
) -> tuple[float, float, float, float, float, str]:
    """
    Empirically probe CPU Roofline parameters before benchmarking:
      - Sustained DRAM bandwidth (GB/s) via single- and multi-threaded STREAM Copy
        over buffers sized to exceed L3 cache.
      - Peak FP64 DGEMM and FP32 SGEMM compute throughput (GFLOP/s) for both the
        active core allocation and a single core.

    Returns ``(dram_bw_gbs, active_fp64_gflops, one_core_fp64_gflops,
    active_fp32_gflops, one_core_fp32_gflops, method_desc)``.
    """
    # 1. Empirical DRAM bandwidth probe (STREAM Copy: 2 * array_bytes transferred)
    ram_mb = max(512.0, total_ram_gb * 1024.0) if total_ram_gb > 0 else 4096.0
    arr_mb = min(64.0, max(8.0, ram_mb * 0.01))
    n_elems = int((arr_mb * 1024 * 1024) // 8)
    src = np.ones(n_elems, dtype=np.float64)
    dst = np.empty_like(src)
    bytes_per_copy = 2.0 * src.nbytes

    # Warm up page tables and caches
    np.copyto(dst, src)

    best_bw_gbs = 0.0
    for _ in range(3):
        t0 = time.perf_counter()
        np.copyto(dst, src)
        dt = time.perf_counter() - t0
        if dt > 0:
            best_bw_gbs = max(best_bw_gbs, (bytes_per_copy / dt) / 1e9)

    n_threads = min(max(1, active_cores), 16)
    if n_threads > 1:
        chunk = n_elems // n_threads
        slices = [
            (
                dst[i * chunk : (i + 1) * chunk if i < n_threads - 1 else n_elems],
                src[i * chunk : (i + 1) * chunk if i < n_threads - 1 else n_elems],
            )
            for i in range(n_threads)
        ]

        def _copy_chunk(pair: tuple[np.ndarray, np.ndarray]) -> None:
            np.copyto(pair[0], pair[1])

        with ThreadPoolExecutor(max_workers=n_threads) as pool:
            list(pool.map(_copy_chunk, slices))  # warmup
            for _ in range(3):
                t0 = time.perf_counter()
                list(pool.map(_copy_chunk, slices))
                dt = time.perf_counter() - t0
                if dt > 0:
                    best_bw_gbs = max(best_bw_gbs, (bytes_per_copy / dt) / 1e9)

    del src, dst

    # 2. Empirical FP64 DGEMM & FP32 SGEMM compute probes (2 * M^3 FLOPs)
    m = 1024 if active_cores >= 4 else 768
    flops = 2.0 * m * m * m

    a64 = np.ones((m, m), dtype=np.float64) * 1.001
    b64 = np.ones((m, m), dtype=np.float64) * 0.999
    _ = a64 @ b64  # warmup
    best_active_fp64 = 0.0
    for _ in range(3):
        t0 = time.perf_counter()
        _ = a64 @ b64
        dt = time.perf_counter() - t0
        if dt > 0:
            best_active_fp64 = max(best_active_fp64, (flops / dt) / 1e9)
    del a64, b64

    a32 = np.ones((m, m), dtype=np.float32) * np.float32(1.001)
    b32 = np.ones((m, m), dtype=np.float32) * np.float32(0.999)
    _ = a32 @ b32  # warmup
    best_active_fp32 = 0.0
    for _ in range(3):
        t0 = time.perf_counter()
        _ = a32 @ b32
        dt = time.perf_counter() - t0
        if dt > 0:
            best_active_fp32 = max(best_active_fp32, (flops / dt) / 1e9)
    del a32, b32

    if active_cores <= 1:
        one_core_fp64 = best_active_fp64
        one_core_fp32 = best_active_fp32
    else:
        probed_1c_fp64, probed_1c_fp32 = _probe_cpu_1core_gemm_gflops()
        if probed_1c_fp64 > 0:
            one_core_fp64 = min(probed_1c_fp64, best_active_fp64)
        else:
            one_core_fp64 = best_active_fp64 / max(1, active_cores)
        if probed_1c_fp32 > 0:
            one_core_fp32 = min(probed_1c_fp32, best_active_fp32)
        else:
            one_core_fp32 = best_active_fp32 / max(1, active_cores)

    method = f"SGEMM/DGEMM (M={m}) + {n_threads}T STREAM Copy ({int(arr_mb)} MB/buf)"
    return (
        float(best_bw_gbs),
        float(best_active_fp64),
        float(one_core_fp64),
        float(best_active_fp32),
        float(one_core_fp32),
        method,
    )


def _probe_gpu_roofline_pytorch(gpu_vram_gb: float) -> tuple[float, float, float, str] | None:
    """Empirical GPU VRAM BW and FP32/FP64 compute probe using PyTorch CUDA."""
    try:
        import torch
        if not torch.cuda.is_available():
            return None
    except Exception:
        return None

    bw_gbs = 0.0
    fp32_gflops = 0.0
    fp64_gflops = 0.0

    # 1. VRAM Bandwidth (STREAM Copy: 2 * nbytes)
    vram_mb = (gpu_vram_gb * 1024.0) if gpu_vram_gb > 0 else 4096.0
    buf_mb = min(128.0, max(16.0, vram_mb * 0.06))
    n_elems = int((buf_mb * 1024 * 1024) // 4)
    try:
        src = torch.ones(n_elems, dtype=torch.float32, device="cuda")
        dst = torch.empty_like(src)
        bytes_per_copy = 2.0 * src.element_size() * src.nelement()
        for _ in range(3):
            dst.copy_(src)
        torch.cuda.synchronize()

        for _ in range(6):
            t0 = time.perf_counter()
            dst.copy_(src)
            torch.cuda.synchronize()
            dt = time.perf_counter() - t0
            if dt > 0:
                bw_gbs = max(bw_gbs, (bytes_per_copy / dt) / 1e9)
        del src, dst
    except Exception:
        pass

    # 2. FP32 CUDA-core Compute Peak (TF32 disabled so it measures IEEE FP32, not Tensor Cores)
    prev_tf32 = None
    has_tf32_attr = hasattr(torch.backends, "cuda") and hasattr(torch.backends.cuda, "matmul")
    if has_tf32_attr:
        prev_tf32 = torch.backends.cuda.matmul.allow_tf32
        torch.backends.cuda.matmul.allow_tf32 = False
    try:
        m32 = 4096 if vram_mb >= 6144 else 2048
        a32 = torch.ones((m32, m32), dtype=torch.float32, device="cuda") * 1.001
        b32 = torch.ones((m32, m32), dtype=torch.float32, device="cuda") * 0.999
        flops32 = 2.0 * m32 * m32 * m32
        for _ in range(2):
            _ = torch.matmul(a32, b32)
        torch.cuda.synchronize()

        for _ in range(5):
            t0 = time.perf_counter()
            _ = torch.matmul(a32, b32)
            torch.cuda.synchronize()
            dt = time.perf_counter() - t0
            if dt > 0:
                fp32_gflops = max(fp32_gflops, (flops32 / dt) / 1e9)
        del a32, b32
    except Exception:
        pass
    finally:
        if has_tf32_attr and prev_tf32 is not None:
            torch.backends.cuda.matmul.allow_tf32 = prev_tf32

    # 3. FP64 Compute Peak
    try:
        m64 = 2048 if vram_mb >= 8192 else 1024
        a64 = torch.ones((m64, m64), dtype=torch.float64, device="cuda") * 1.001
        b64 = torch.ones((m64, m64), dtype=torch.float64, device="cuda") * 0.999
        flops64 = 2.0 * m64 * m64 * m64
        _ = torch.matmul(a64, b64)
        torch.cuda.synchronize()

        for _ in range(3):
            t0 = time.perf_counter()
            _ = torch.matmul(a64, b64)
            torch.cuda.synchronize()
            dt = time.perf_counter() - t0
            if dt > 0:
                fp64_gflops = max(fp64_gflops, (flops64 / dt) / 1e9)
        del a64, b64
    except Exception:
        pass

    try:
        torch.cuda.empty_cache()
    except Exception:
        pass

    if bw_gbs <= 0 and fp32_gflops <= 0:
        return None
    return bw_gbs, fp32_gflops, fp64_gflops, f"PyTorch CUDA GEMM (FP32 non-TF32) + Copy ({int(buf_mb)} MB)"


def _probe_gpu_roofline_numba(
    gpu_vram_gb: float,
    gpu_sm_count: int = 0,
) -> tuple[float, float, float, str] | None:
    """Empirical GPU VRAM BW and FP32/FP64 FMA compute probe using Numba CUDA."""
    try:
        from numba import cuda, float32, float64
        if not cuda.is_available():
            return None
    except Exception:
        return None

    bw_gbs = 0.0
    fp32_gflops = 0.0
    fp64_gflops = 0.0
    vram_mb = (gpu_vram_gb * 1024.0) if gpu_vram_gb > 0 else 4096.0
    buf_mb = min(128.0, max(16.0, vram_mb * 0.06))

    # 1. VRAM Bandwidth (STREAM Copy kernel)
    try:
        n_elems = int((buf_mb * 1024 * 1024) // 4)
        src = cuda.to_device(np.ones(n_elems, dtype=np.float32))
        dst = cuda.device_array(n_elems, dtype=np.float32)

        @cuda.jit
        def _copy_kernel(a, b):
            idx = cuda.grid(1)
            if idx < a.size:
                b[idx] = a[idx]

        tpb = 256
        bpg = (n_elems + tpb - 1) // tpb
        bytes_per_copy = 2.0 * n_elems * 4.0

        _copy_kernel[bpg, tpb](src, dst)
        cuda.synchronize()
        for _ in range(5):
            t0 = time.perf_counter()
            _copy_kernel[bpg, tpb](src, dst)
            cuda.synchronize()
            dt = time.perf_counter() - t0
            if dt > 0:
                bw_gbs = max(bw_gbs, (bytes_per_copy / dt) / 1e9)
        del src, dst
    except Exception:
        pass

    # 2. FP32 FMA Peak kernel (8 independent accumulators per thread)
    try:
        sms = gpu_sm_count if gpu_sm_count > 0 else 32
        tpb = 256
        bpg = max(64, sms * 16)
        n_threads = bpg * tpb
        iters = 2048
        inp = cuda.to_device(np.full(n_threads, 0.999999, dtype=np.float32))
        out = cuda.device_array(n_threads, dtype=np.float32)

        @cuda.jit(fastmath=True)
        def _fma_fp32_kernel(x, y):
            idx = cuda.grid(1)
            if idx < x.size:
                b = x[idx]
                c = float32(1e-6)
                a0 = b
                a1 = b + c
                a2 = b + float32(2e-6)
                a3 = b + float32(3e-6)
                a4 = b + float32(4e-6)
                a5 = b + float32(5e-6)
                a6 = b + float32(6e-6)
                a7 = b + float32(7e-6)
                for _ in range(iters):
                    a0 = a0 * b + c
                    a1 = a1 * b + c
                    a2 = a2 * b + c
                    a3 = a3 * b + c
                    a4 = a4 * b + c
                    a5 = a5 * b + c
                    a6 = a6 * b + c
                    a7 = a7 * b + c
                y[idx] = a0 + a1 + a2 + a3 + a4 + a5 + a6 + a7

        flops32 = float(n_threads) * float(iters) * 16.0  # 8 FMAs * 2 FLOPs
        _fma_fp32_kernel[bpg, tpb](inp, out)
        cuda.synchronize()
        for _ in range(5):
            t0 = time.perf_counter()
            _fma_fp32_kernel[bpg, tpb](inp, out)
            cuda.synchronize()
            dt = time.perf_counter() - t0
            if dt > 0:
                fp32_gflops = max(fp32_gflops, (flops32 / dt) / 1e9)
        del inp, out
    except Exception:
        pass

    # 3. FP64 FMA Peak kernel
    try:
        sms = gpu_sm_count if gpu_sm_count > 0 else 32
        tpb = 256
        bpg = max(32, sms * 8)
        n_threads = bpg * tpb
        iters64 = 512
        inp64 = cuda.to_device(np.full(n_threads, 0.999999, dtype=np.float64))
        out64 = cuda.device_array(n_threads, dtype=np.float64)

        @cuda.jit
        def _fma_fp64_kernel(x, y):
            idx = cuda.grid(1)
            if idx < x.size:
                b = x[idx]
                c = float64(1e-9)
                a0 = b
                a1 = b + c
                a2 = b + float64(2e-9)
                a3 = b + float64(3e-9)
                for _ in range(iters64):
                    a0 = a0 * b + c
                    a1 = a1 * b + c
                    a2 = a2 * b + c
                    a3 = a3 * b + c
                y[idx] = a0 + a1 + a2 + a3

        flops64 = float(n_threads) * float(iters64) * 8.0  # 4 FMAs * 2 FLOPs
        _fma_fp64_kernel[bpg, tpb](inp64, out64)
        cuda.synchronize()
        for _ in range(3):
            t0 = time.perf_counter()
            _fma_fp64_kernel[bpg, tpb](inp64, out64)
            cuda.synchronize()
            dt = time.perf_counter() - t0
            if dt > 0:
                fp64_gflops = max(fp64_gflops, (flops64 / dt) / 1e9)
        del inp64, out64
    except Exception:
        pass

    if bw_gbs <= 0 and fp32_gflops <= 0:
        return None
    return bw_gbs, fp32_gflops, fp64_gflops, f"Numba CUDA FMA + Copy ({int(buf_mb)} MB)"


def probe_gpu_roofline(
    gpu_vram_gb: float = 0.0,
    gpu_sm_count: int = 0,
) -> tuple[float, float, float, str]:
    """
    Empirically probe single-GPU VRAM bandwidth (GB/s) and FP32/FP64 compute
    peak (GFLOP/s) using PyTorch CUDA or Numba CUDA.
    """
    res = _probe_gpu_roofline_pytorch(gpu_vram_gb)
    if res is not None:
        return res
    res = _probe_gpu_roofline_numba(gpu_vram_gb, gpu_sm_count=gpu_sm_count)
    if res is not None:
        return res
    return 0.0, 0.0, 0.0, "unavailable (no CUDA runtime)"


def detect_system_profile(
    *,
    cpu_brand: str | None = None,
    cpu_flags: set[str] | None = None,
    physical_cores: int | None = None,
    cpu_sockets: int | None = None,
    base_clock_ghz: float | None = None,
    boost_clock_ghz: float | None = None,
    total_ram_gb: float | None = None,
    gpu_name: str | None = None,
    gpu_count: int | None = None,
    gpu_vram_gb: float | None = None,
    gpu_sm_count: int | None = None,
    gpu_compute_cap: str | None = None,
    hostname: str | None = None,
    environ: dict[str, str] | None = None,
    probe_cpu: bool = True,
    probe_gpu: bool = True,
    run_probe: bool = True,
    peak_cpu_fp64_gflops_override: float | None = None,
    peak_cpu_fp32_gflops_override: float | None = None,
    peak_cpu_bw_gbs_override: float | None = None,
    peak_gpu_fp32_gflops_override: float | None = None,
    peak_gpu_bw_gbs_override: float | None = None,
) -> DetectedSystem:
    """
    Dynamically detect the current host's CPU and GPU hardware and empirically
    probe its Roofline parameters (memory bandwidth and compute ceilings).

    No hardcoded hardware presets are used.
    """
    env = dict(environ if environ is not None else os.environ)
    probed_brand, probed_flags, probed_cores, probed_sockets = _probe_cpu_info()

    brand = _clean_cpu_model(cpu_brand) if cpu_brand is not None else probed_brand
    flags = cpu_flags if cpu_flags is not None else probed_flags
    phys_cores = max(1, int(physical_cores if physical_cores is not None else probed_cores))
    sockets = max(1, int(cpu_sockets if cpu_sockets is not None else probed_sockets))
    ram_gb = float(total_ram_gb if total_ram_gb is not None else _probe_total_ram_gb())

    probed_base_ghz, probed_boost_ghz = _probe_cpu_clocks_ghz(brand)
    eff_base_ghz = float(base_clock_ghz) if base_clock_ghz is not None else probed_base_ghz
    eff_boost_ghz = float(boost_clock_ghz) if boost_clock_ghz is not None else max(eff_base_ghz, probed_boost_ghz)

    isa, fp64_fpc, fp32_fpc = _infer_isa_and_flops_per_cycle(flags)
    active_cores = _detect_allocated_cores(phys_cores, env)

    host = (hostname if hostname is not None else socket.getfqdn()).strip()
    short_host = host.split(".")[0] if host else platform.node()

    # GPU metadata inspection
    if gpu_name is not None:
        gpu_model = _clean_gpu_model(gpu_name)
        eff_gpu_count = int(gpu_count) if gpu_count is not None else (1 if gpu_model else 0)
        eff_gpu_vram_gb = float(gpu_vram_gb) if gpu_vram_gb is not None else 0.0
        eff_gpu_sm = int(gpu_sm_count) if gpu_sm_count is not None else 0
        eff_gpu_cc = gpu_compute_cap or ""
    else:
        ginfo = _probe_gpu_info()
        gpu_model = ginfo["gpu_model"]
        eff_gpu_count = int(gpu_count) if gpu_count is not None else int(ginfo["gpu_count"])
        eff_gpu_vram_gb = float(gpu_vram_gb) if gpu_vram_gb is not None else float(ginfo["gpu_vram_gb"])
        eff_gpu_sm = int(gpu_sm_count) if gpu_sm_count is not None else int(ginfo["gpu_sm_count"])
        eff_gpu_cc = gpu_compute_cap if gpu_compute_cap is not None else str(ginfo["gpu_compute_cap"])

    # Empirical Roofline microbenchmarks
    cpu_bw_gbs = 0.0
    cpu_active_fp64 = 0.0
    cpu_1core_fp64 = 0.0
    cpu_active_fp32 = 0.0
    cpu_1core_fp32 = 0.0
    cpu_method = "not probed"
    if run_probe and probe_cpu:
        (
            cpu_bw_gbs,
            cpu_active_fp64,
            cpu_1core_fp64,
            cpu_active_fp32,
            cpu_1core_fp32,
            cpu_method,
        ) = probe_cpu_roofline(
            active_cores=active_cores,
            total_ram_gb=ram_gb,
        )

    gpu_bw_gbs = 0.0
    gpu_fp32 = 0.0
    gpu_fp64 = 0.0
    gpu_method = "not probed"
    if run_probe and probe_gpu and gpu_model:
        gpu_bw_gbs, gpu_fp32, gpu_fp64, gpu_method = probe_gpu_roofline(
            gpu_vram_gb=eff_gpu_vram_gb,
            gpu_sm_count=eff_gpu_sm,
        )

    system_id, display_name = _build_system_id_and_display_name(brand, gpu_model)

    reason_parts = [f"auto-detected on '{short_host}'"]
    if run_probe and probe_cpu:
        reason_parts.append(f"CPU probed ({cpu_method})")
    if run_probe and probe_gpu and gpu_model:
        reason_parts.append(f"GPU probed ({gpu_method})")

    profile = HardwareProfile(
        system_id=system_id,
        display_name=display_name,
        hostname=short_host,
        cpu_model=brand,
        cpu_sockets=sockets,
        cpu_cores=phys_cores,
        base_clock_ghz=eff_base_ghz,
        boost_clock_ghz=eff_boost_ghz,
        isa=isa,
        fp64_flops_per_cycle=fp64_fpc,
        fp32_flops_per_cycle=fp32_fpc,
        ram_gb=round(ram_gb, 1) if ram_gb > 0 else 0.0,
        memory_type="DRAM (empirically probed)" if cpu_bw_gbs > 0 else "DRAM",
        cpu_mem_bw_gbs=cpu_bw_gbs,
        cpu_probed_fp64_gflops=cpu_active_fp64,
        cpu_probed_1core_fp64_gflops=cpu_1core_fp64,
        cpu_probed_fp32_gflops=cpu_active_fp32,
        cpu_probed_1core_fp32_gflops=cpu_1core_fp32,
        cpu_probe_method=cpu_method,
        gpu_model=gpu_model,
        gpu_count=eff_gpu_count,
        gpu_vram_gb=round(eff_gpu_vram_gb, 1) if eff_gpu_vram_gb > 0 else 0.0,
        gpu_sm_count=eff_gpu_sm,
        gpu_compute_cap=eff_gpu_cc,
        gpu_fp64_gflops=gpu_fp64,
        gpu_fp32_gflops=gpu_fp32,
        gpu_mem_bw_gbs=gpu_bw_gbs,
        gpu_probe_method=gpu_method,
        notes="Dynamically auto-detected and empirically probed host hardware.",
    )

    eff_cpu_bw = (
        float(peak_cpu_bw_gbs_override)
        if peak_cpu_bw_gbs_override is not None
        else profile.cpu_mem_bw_gbs
    )

    return DetectedSystem(
        profile=profile,
        detection_reason="; ".join(reason_parts),
        active_cpu_cores=active_cores,
        peak_cpu_bw_gbs=eff_cpu_bw,
        peak_cpu_fp64_gflops_override=peak_cpu_fp64_gflops_override,
        peak_cpu_fp32_gflops_override=peak_cpu_fp32_gflops_override,
        peak_gpu_bw_gbs_override=peak_gpu_bw_gbs_override,
        peak_gpu_fp32_gflops_override=peak_gpu_fp32_gflops_override,
    )


# ═════════════════════════════════════════════════════════════════════════════
#  3. Solver FLOP & Memory-Traffic Models for Roofline Positioning
# ═════════════════════════════════════════════════════════════════════════════

def estimate_solver_work_and_traffic(
    processor: str,
    n_bodies: int,
    n_timesteps: int,
    *,
    mpi_ranks: int = 1,
    theta: float = 0.5,
    fmm_order: int = 5,
    tile_size: int = 1024,
    gpu_tile_width: int = 32,
) -> dict[str, float | str]:
    """
    Estimate total floating-point operations (FLOPs) and main-memory traffic (Bytes)
    for a complete ``n_timesteps`` Velocity-Verlet run of *processor*.
    """
    N = float(max(1, n_bodies))
    T = float(max(1, n_timesteps))
    n_force_evals = T + 1.0

    verlet_flops = T * 14.0 * N

    is_gpu = processor.startswith("gpu")
    is_fp32 = is_gpu or processor.endswith("-fp32")
    base_proc = processor[:-5] if processor.endswith("-fp32") else processor
    elem_bytes = 4.0 if is_fp32 else 8.0
    precision = "FP32" if is_fp32 else "FP64"

    verlet_bytes = T * 12.0 * N * elem_bytes

    pairs_full = N * N
    pairs_sym = 0.5 * N * max(0.0, N - 1.0)

    if base_proc == "cpu-serial":
        force_flops = n_force_evals * (13.0 * pairs_full)
        working_set_bytes = 7.0 * pairs_full * elem_bytes
        l3_ref = 16.0 * 1024.0 * 1024.0
        spill = working_set_bytes / (working_set_bytes + 0.25 * l3_ref)
        stream_doubles = (2.0 * N) + spill * (10.0 * pairs_full)
        force_bytes = n_force_evals * stream_doubles * elem_bytes

    elif base_proc == "cpu-numba-upper-triangle":
        force_flops = n_force_evals * (15.0 * pairs_sym)
        force_bytes = n_force_evals * (6.5 * pairs_sym + 4.0 * pairs_full + 4.0 * N) * elem_bytes

    elif base_proc in ("cpu-mpi-even-full", "cpu-mpi-hilbert-full"):
        P = float(max(1, mpi_ranks))
        n_local = N / P
        n_row_tiles = math.ceil(n_local / max(1, tile_size))
        force_flops = n_force_evals * (13.0 * pairs_full)
        locality_factor = 0.85 if "hilbert" in base_proc else 1.0
        bytes_per_eval = (
            P * (n_row_tiles * 2.0 * N + 4.0 * n_local + 2.0 * N) * elem_bytes * locality_factor
        )
        force_bytes = n_force_evals * bytes_per_eval

    elif base_proc in ("cpu-mpi-even-symmetric", "cpu-mpi-hilbert-symmetric"):
        P = float(max(1, mpi_ranks))
        n_local = N / P
        n_row_tiles = math.ceil(n_local / max(1, tile_size))
        n_ring_steps = max(1.0, math.floor(P / 2.0))
        force_flops = n_force_evals * (15.0 * pairs_sym)
        locality_factor = 0.85 if "hilbert" in base_proc else 1.0
        bytes_per_eval = (
            P
            * (
                0.5 * n_row_tiles * 2.0 * n_local
                + n_ring_steps * n_row_tiles * 4.0 * n_local
                + (n_ring_steps + 1.0) * 4.0 * n_local
            )
            * elem_bytes
            * locality_factor
        )
        force_bytes = n_force_evals * bytes_per_eval

    elif base_proc == "cpu-mpi-numba-symmetric":
        # Folded-cyclic L1-tiled (64x512) Numba symmetric kernel + single Allreduce(2*N)
        P = float(max(1, mpi_ranks))
        n_local = N / P
        n_row_blocks = math.ceil(n_local / 64.0)
        force_flops = n_force_evals * (15.0 * pairs_sym)
        # Each rank streams pos_x, pos_y, acc_x, acc_y (~4*N) over upper-triangle half
        # per 64-row block, plus MPI.Allreduce on (2, N) elements
        bytes_per_eval = (
            P * (0.5 * n_row_blocks * 4.0 * N + 4.0 * N) * elem_bytes
        )
        force_bytes = n_force_evals * bytes_per_eval

    elif base_proc in ("cpu-serial-barnes-hutt", "cpu-numba-barnes-hutt"):
        eff_theta = max(theta, 0.25)
        interactions_per_body = min(
            max(1.0, N - 1.0),
            max(4.0, (2.5 / (eff_theta * eff_theta)) * math.log2(max(2.0, N))),
        )
        force_flops = n_force_evals * (N * interactions_per_body * 16.0 + 12.0 * N * math.log2(max(2.0, N)))
        floats_per_node = 4.0 if base_proc == "cpu-numba-barnes-hutt" else 6.0
        force_bytes = n_force_evals * (N * interactions_per_body * floats_per_node + 4.0 * N) * elem_bytes

    elif base_proc in ("cpu-serial-fmm", "cpu-numba-fmm"):
        p = float(max(1, fmm_order))
        near_per_body = min(max(1.0, N - 1.0), 24.0)
        force_flops = n_force_evals * N * (36.0 * p * p + 15.0 * near_per_body)
        force_bytes = n_force_evals * N * ((12.0 * p + 4.0 * near_per_body) * elem_bytes)

    elif base_proc == "gpu-pytorch-naive":
        force_flops = n_force_evals * (13.0 * pairs_full)
        force_bytes = n_force_evals * (10.0 * pairs_full + 4.0 * N) * elem_bytes

    elif base_proc == "gpu-pytorch-upper-triangle":
        force_flops = n_force_evals * (15.0 * pairs_sym)
        force_bytes = n_force_evals * (7.0 * pairs_sym + 4.0 * pairs_full + 4.0 * N) * elem_bytes

    elif base_proc == "gpu-numba":
        W = float(max(1, gpu_tile_width))
        n_thread_groups = math.ceil(N / W)
        force_flops = n_force_evals * (14.0 * pairs_full)
        force_bytes = n_force_evals * (n_thread_groups * 2.0 * N + 4.0 * N) * elem_bytes

    else:
        force_flops = n_force_evals * (13.0 * pairs_full)
        force_bytes = n_force_evals * (4.0 * pairs_full + 4.0 * N) * elem_bytes

    total_flops = verlet_flops + force_flops
    total_bytes = max(verlet_bytes + force_bytes, 1.0)
    oi = total_flops / total_bytes

    return {
        "precision": precision,
        "total_flops": float(total_flops),
        "total_bytes": float(total_bytes),
        "operational_intensity": float(oi),
    }


def solver_used_cores(processor: str, n_cores: int | None, active_cores: int) -> int:
    """Return number of CPU cores utilized by *processor* (1 for serial solvers)."""
    if processor.startswith("cpu-mpi-"):
        req = int(n_cores) if (n_cores and n_cores > 0) else active_cores
        return max(1, min(req, active_cores))
    return 1


def enrich_entry_with_roofline(
    entry: dict[str, Any],
    detected: DetectedSystem,
    *,
    n_timesteps: int,
    n_cores: int | None = None,
    mpi_ranks: int | None = None,
    theta: float = 0.5,
    fmm_order: int = 5,
    gpu_tile_width: int = 32,
) -> dict[str, Any]:
    """
    Compute and attach Roofline model metrics (Operational Intensity, Attained GFLOP/s,
    hardware ceiling, % of Roofline ceiling, Memory- vs Compute-Bound regime, and
    detected CPU/GPU names) to a benchmark result dictionary in-place.
    """
    proc = str(entry["processor"])
    N = int(entry["n_bodies"])
    wall_s = float(entry["wall_mean_s"])
    is_gpu = proc.startswith("gpu")

    ranks = int(mpi_ranks if mpi_ranks is not None else (n_cores or 1))
    est = estimate_solver_work_and_traffic(
        proc,
        N,
        n_timesteps,
        mpi_ranks=ranks,
        theta=theta,
        fmm_order=fmm_order,
        gpu_tile_width=gpu_tile_width,
    )
    total_flops = float(est["total_flops"])
    total_bytes = float(est["total_bytes"])
    oi = float(est["operational_intensity"])

    attained_gflops = (total_flops / wall_s / 1e9) if wall_s > 0 else 0.0
    attained_bw_gbs = (total_bytes / wall_s / 1e9) if wall_s > 0 else 0.0

    if is_gpu:
        peak_compute = detected.effective_gpu_fp32_gflops
        peak_bw = detected.effective_gpu_bw_gbs
    else:
        used_cores = solver_used_cores(
            proc,
            ranks if proc.startswith("cpu-mpi-") else n_cores,
            detected.active_cpu_cores,
        )
        if est["precision"] == "FP32":
            peak_compute = detected.effective_cpu_peak_fp32_gflops(solver_cores=used_cores)
        else:
            peak_compute = detected.effective_cpu_peak_fp64_gflops(solver_cores=used_cores)
        peak_bw = detected.peak_cpu_bw_gbs

    if peak_compute > 0 and peak_bw > 0:
        ridge = peak_compute / peak_bw
        ceiling = min(peak_compute, peak_bw * oi)
        pct = (attained_gflops / ceiling * 100.0) if ceiling > 0 else 0.0
        regime = "memory-bound" if oi < ridge else "compute-bound"
    else:
        ridge = 0.0
        ceiling = 0.0
        pct = 0.0
        regime = "unknown"

    entry["system_id"] = detected.profile.system_id
    entry["cpu_model"] = detected.profile.cpu_model
    entry["gpu_model"] = detected.profile.gpu_model or ""
    entry["precision"] = est["precision"]
    entry["operational_intensity"] = oi
    entry["attained_gflops"] = attained_gflops
    entry["attained_bw_gbs"] = attained_bw_gbs
    entry["roofline_ceiling_gflops"] = ceiling
    entry["roofline_pct"] = pct
    entry["roofline_bound"] = regime
    entry["ridge_point"] = ridge
    return entry


# ═════════════════════════════════════════════════════════════════════════════
#  4. Console Reporting & Roofline Visualization
# ═════════════════════════════════════════════════════════════════════════════

def print_detected_system_banner(detected: DetectedSystem, n_cores: int | None = None) -> None:
    """Print auto-detected hardware specs and empirically probed Roofline ceilings."""
    p = detected.profile
    print("\n" + "=" * 96)
    print(f" Auto-Detected Hardware    : {p.display_name}  [{p.system_id}]")
    print(f" Detection & Probing       : {detected.detection_reason}")
    ram_str = f", {p.ram_gb:.1f} GB RAM" if p.ram_gb > 0 else ""
    print(
        f" CPU Architecture          : {p.cpu_model} ({p.isa}, "
        f"{p.base_clock_ghz:.2f} GHz base / {p.boost_clock_ghz:.2f} GHz boost{ram_str})"
    )
    print(
        f" CPU Cores (Active / Host) : {detected.active_cpu_cores} allocated / "
        f"{p.cpu_cores} physical cores ({p.cpu_sockets} socket{'s' if p.cpu_sockets != 1 else ''})"
    )
    one_core_fp32 = detected.effective_cpu_1core_fp32_gflops
    active_fp32 = detected.active_allocation_fp32_gflops
    one_core_fp64 = detected.effective_cpu_1core_fp64_gflops
    active_fp64 = detected.active_allocation_fp64_gflops
    cpu_fp32_src = "probed" if p.cpu_probed_fp32_gflops > 0 else "estimated"
    cpu_fp64_src = "probed" if p.cpu_probed_fp64_gflops > 0 else "estimated"
    print(
        f" CPU FP32 Peak ({cpu_fp32_src:<9}) : {one_core_fp32:.1f} GFLOP/s (1-core) | "
        f"{active_fp32:.1f} GFLOP/s ({detected.active_cpu_cores}C active)"
    )
    print(
        f" CPU FP64 Peak ({cpu_fp64_src:<9}) : {one_core_fp64:.1f} GFLOP/s (1-core) | "
        f"{active_fp64:.1f} GFLOP/s ({detected.active_cpu_cores}C active)"
    )
    if detected.peak_cpu_bw_gbs > 0:
        ridge_fp32 = active_fp32 / detected.peak_cpu_bw_gbs
        ridge_fp64 = active_fp64 / detected.peak_cpu_bw_gbs
        print(
            f" CPU DRAM Bandwidth        : {detected.peak_cpu_bw_gbs:.1f} GB/s ({p.memory_type})  "
            f"→ FP32 Ridge = {ridge_fp32:.2f} FLOP/B (FP64: {ridge_fp64:.2f})"
        )
    else:
        print(f" CPU DRAM Bandwidth        : not probed ({p.memory_type})")

    if p.gpu_model:
        gpu_details = []
        if p.gpu_count > 1:
            gpu_details.append(f"{p.gpu_count}x GPUs")
        if p.gpu_vram_gb > 0:
            gpu_details.append(f"{p.gpu_vram_gb:.1f} GB VRAM")
        if p.gpu_sm_count > 0:
            gpu_details.append(f"{p.gpu_sm_count} SMs")
        if p.gpu_compute_cap:
            gpu_details.append(f"CC {p.gpu_compute_cap}")
        detail_str = f" ({', '.join(gpu_details)})" if gpu_details else ""
        print(f" GPU Accelerator (1x)      : {p.gpu_model}{detail_str}")
        if detected.effective_gpu_fp32_gflops > 0 or detected.effective_gpu_bw_gbs > 0:
            fp64_str = (
                f", FP64 Peak = {detected.effective_gpu_fp64_gflops:.1f} GFLOP/s"
                if detected.effective_gpu_fp64_gflops > 0
                else ""
            )
            print(
                f" GPU Compute Peak (probed) : FP32 Peak = {detected.effective_gpu_fp32_gflops:.1f} GFLOP/s"
                f"{fp64_str}"
            )
            if detected.effective_gpu_bw_gbs > 0:
                gpu_ridge = detected.effective_gpu_fp32_gflops / detected.effective_gpu_bw_gbs
                print(
                    f" GPU VRAM Bandwidth        : {detected.effective_gpu_bw_gbs:.1f} GB/s (probed)  "
                    f"→ FP32 Ridge = {gpu_ridge:.2f} FLOP/B"
                )
    print("=" * 96)


def print_roofline_summary(
    results_by_proc: dict[str, list[dict]],
    detected: DetectedSystem,
) -> None:
    """Print a Roofline operational intensity & bottleneck summary table (at largest tested N)."""
    if not results_by_proc:
        return
    gpu_only = all(k.startswith("gpu") for k in results_by_proc)
    cpu_only = all(not k.startswith("gpu") for k in results_by_proc)
    scope = "gpu" if gpu_only else ("cpu" if cpu_only else "all")
    hw_title = detected.hardware_label(scope=scope)

    print("=" * 124)
    print(f" Roofline Model Bottleneck & Efficiency Summary  [{hw_title}]")
    print("=" * 124)
    header = (
        f"{'Processor':<34} | {'Prec':<4} | {'Max N':>7} | {'Op. Int. (FLOP/B)':>17} | "
        f"{'Attained (GF/s)':>15} | {'Ceiling (GF/s)':>14} | {'% Roof':>7} | {'Regime'}"
    )
    print(header)
    print("─" * len(header))
    for proc, entries in results_by_proc.items():
        last = entries[-1]
        print(
            f"{proc:<34} | {last.get('precision', 'FP64'):<4} | {last['n_bodies']:>7d} | "
            f"{last.get('operational_intensity', 0.0):>17.3f} | "
            f"{last.get('attained_gflops', 0.0):>15.3f} | "
            f"{last.get('roofline_ceiling_gflops', 0.0):>14.2f} | "
            f"{last.get('roofline_pct', 0.0):>6.2f}% | {last.get('roofline_bound', 'n/a')}"
        )
    print("=" * 124 + "\n")


_MULTI_CORE_ROOF_COLORS = [
    "#1f77b4",
    "#e67e22",
    "#2ca02c",
    "#d62728",
    "#9467bd",
    "#17becf",
    "#8c564b",
    "#e377c2",
]


def _build_roofline_ceilings(
    results_by_proc: dict[str, list[dict]],
    detected: DetectedSystem,
    palette: dict[str, tuple[str, str]],
    *,
    gpu_panel: bool,
    per_core_lines: bool,
    precision: str = "FP32",
) -> tuple[float, str, list[tuple[str, float, str, float, str, str]], str]:
    """
    Build Roofline bandwidth and compute ceilings tailored to *results_by_proc*.

    Returns ``(bw_gbs, bw_label, ceilings, precision_tag)`` where each entry in
    ``ceilings`` is ``(legend_label, peak_gflops, linestyle, linewidth, color, short_tag)``.
    When *per_core_lines* is True (e.g. ``--plot-mpi``), one ceiling entry is emitted
    per distinct core count present in *results_by_proc* so every core count gets its
    own horizontal peak line and vertical bandwidth-intersection (ridge) line.
    """
    p = detected.profile
    prec = precision.upper()
    use_fp32 = prec == "FP32"

    if gpu_panel:
        bw = detected.effective_gpu_bw_gbs
        gpu_name = p.gpu_model or "CUDA GPU"
        peak = detected.effective_gpu_fp32_gflops if use_fp32 else detected.effective_gpu_fp64_gflops
        ceilings: list[tuple[str, float, str, float, str, str]] = []
        if peak > 0:
            ridge_str = f", I*={peak / bw:.2f} FLOP/B" if bw > 0 else ""
            ceilings.append(
                (
                    f"{gpu_name} {prec} Peak ({peak:.0f} GF/s{ridge_str})",
                    peak,
                    "-",
                    2.5,
                    "#c0392b",
                    f"GPU {prec}",
                )
            )
        bw_label = f"GPU VRAM Bandwidth ({bw:.0f} GB/s, probed)"
        return bw, bw_label, ceilings, prec

    bw = detected.peak_cpu_bw_gbs
    bw_label = (
        f"DRAM Bandwidth ({bw:.1f} GB/s, probed)"
        if p.cpu_mem_bw_gbs > 0
        else f"DRAM Bandwidth ({bw:.1f} GB/s)"
    )
    active_c = detected.active_cpu_cores
    probed = (p.cpu_probed_fp32_gflops > 0) if use_fp32 else (p.cpu_probed_fp64_gflops > 0)
    tag_kind = "Probed" if (probed or p.cpu_probed_fp64_gflops > 0) else "Est."

    if per_core_lines:
        core_counts = sorted({
            int(r.get("mpi_ranks", 1))
            for rows in results_by_proc.values()
            for r in rows
            if int(r.get("mpi_ranks", 1)) >= 1
        })
        if not core_counts:
            core_counts = [max(1, active_c)]

        series_by_cores: dict[int, list[str]] = {}
        for proc_label, rows in results_by_proc.items():
            if not rows:
                continue
            c_val = int(rows[0].get("mpi_ranks", 1))
            series_by_cores.setdefault(c_val, []).append(proc_label)

        ceilings = []
        for idx, c in enumerate(core_counts):
            peak_c = (
                detected.effective_cpu_peak_fp32_gflops(solver_cores=c)
                if use_fp32
                else detected.effective_cpu_peak_fp64_gflops(solver_cores=c)
            )
            matching_series = series_by_cores.get(c, [])
            if len(matching_series) == 1 and matching_series[0] in palette:
                rc = palette[matching_series[0]][0]
            else:
                rc = _MULTI_CORE_ROOF_COLORS[idx % len(_MULTI_CORE_ROOF_COLORS)]
            ridge_str = f", I*={peak_c / bw:.2f} FLOP/B" if bw > 0 else ""
            core_note = f"{c}C" if c <= active_c else f"{c}C (max {active_c}C)"
            ceilings.append(
                (
                    f"{core_note} {prec} Peak ({peak_c:.1f} GF/s{ridge_str})",
                    peak_c,
                    "-",
                    2.2,
                    rc,
                    f"{c}C",
                )
            )
        return bw, bw_label, ceilings, prec

    one_core = (
        detected.effective_cpu_1core_fp32_gflops
        if use_fp32
        else detected.effective_cpu_1core_fp64_gflops
    )
    active_peak = (
        detected.active_allocation_fp32_gflops
        if use_fp32
        else detected.active_allocation_fp64_gflops
    )
    r1_str = f", I*={one_core / bw:.2f} FLOP/B" if bw > 0 else ""
    ceilings = [
        (
            f"1-Core {prec} {tag_kind} Peak ({one_core:.1f} GF/s{r1_str})",
            one_core,
            "-.",
            2.0,
            "#2980b9",
            f"1C {prec}",
        ),
    ]
    if active_c > 1 and active_peak > one_core * 1.02:
        ra_str = f", I*={active_peak / bw:.2f} FLOP/B" if bw > 0 else ""
        ceilings.append(
            (
                f"All-Core ({active_c}C) {prec} {tag_kind} Peak ({active_peak:.1f} GF/s{ra_str})",
                active_peak,
                "-",
                2.5,
                "#c0392b",
                f"{active_c}C {prec}",
            )
        )
    return bw, bw_label, ceilings, prec


def _draw_roofline_ceilings_and_ridges(
    ax,
    *,
    bw: float,
    bw_label: str,
    ceilings: list[tuple[str, float, str, float, str, str]],
    oi_min: float,
    oi_max: float,
    y_min: float,
    y_max: float,
    is_log: bool,
    fontsize_tag: float = 8.5,
) -> tuple[float, float]:
    """
    Draw the diagonal bandwidth ramp together with each ceiling's horizontal
    compute peak line, vertical bandwidth-intersection (ridge) line, and diamond
    intersection marker. Returns ``(min_ridge, max_ridge)``.
    """
    max_peak = max([c[1] for c in ceilings] or [100.0])
    ridges: list[float] = []

    if bw > 0:
        max_ridge_all = max_peak / bw
        x_end = min(oi_max, max_ridge_all * 1.08)
        if is_log:
            x_ramp = np.logspace(np.log10(oi_min), np.log10(max(x_end, oi_min * 1.05)), 200)
        else:
            x_ramp = np.linspace(oi_min, max(x_end, oi_min + 1e-6), 200)
        ax.plot(x_ramp, bw * x_ramp, color="#2c3e50", lw=2.6, label=bw_label, zorder=3)

    for label, peak_val, ls, lw, rc, short_tag in ceilings:
        if bw > 0:
            ridge_x = peak_val / bw
            ridges.append(ridge_x)

            # Horizontal peak compute line: light dashed guide left of ridge + bold solid roof right of ridge
            if ridge_x > oi_min:
                ax.plot(
                    [oi_min, min(ridge_x, oi_max)],
                    [peak_val, peak_val],
                    linestyle="--",
                    color=rc,
                    lw=max(1.0, lw * 0.52),
                    alpha=0.45,
                    zorder=2,
                )
            if ridge_x < oi_max:
                ax.plot(
                    [max(ridge_x, oi_min), oi_max],
                    [peak_val, peak_val],
                    linestyle=ls,
                    color=rc,
                    lw=lw,
                    label=label,
                    zorder=3,
                )
            else:
                ax.plot(
                    [oi_min, oi_max],
                    [peak_val, peak_val],
                    linestyle=ls,
                    color=rc,
                    lw=lw,
                    label=label,
                    zorder=3,
                )

            # Vertical intersection (ridge) line + diamond marker at (ridge_x, peak_val)
            if oi_min < ridge_x < oi_max:
                ax.plot(
                    [ridge_x, ridge_x],
                    [y_min, peak_val],
                    linestyle=":",
                    color=rc,
                    lw=1.6,
                    alpha=0.82,
                    zorder=3,
                )
                ax.scatter(
                    [ridge_x],
                    [peak_val],
                    marker="D",
                    s=52,
                    color=rc,
                    edgecolors="white",
                    linewidths=0.7,
                    zorder=6,
                )
        else:
            ax.axhline(peak_val, linestyle=ls, color=rc, lw=lw, label=label, zorder=3)

        if short_tag and y_min <= peak_val <= y_max:
            x_tag = oi_max * (0.94 if is_log else 0.99)
            ax.annotate(
                short_tag,
                (x_tag, peak_val),
                textcoords="offset points",
                xytext=(0, 3),
                ha="right",
                va="bottom",
                fontsize=fontsize_tag,
                fontweight="bold",
                color=rc,
                alpha=0.92,
                zorder=6,
            )

    min_ridge = min(ridges) if ridges else 0.0
    max_ridge = max(ridges) if ridges else 0.0
    return min_ridge, max_ridge


def _draw_single_roofline_panel(
    ax_roof,
    ax_eff,
    subset_results: dict[str, list[dict]],
    detected: DetectedSystem,
    palette: dict[str, tuple[str, str]],
    *,
    gpu_panel: bool,
    n_cores: int | None,
    precision: str = "FP32",
) -> None:
    """Render one Roofline log-log panel + companion GFLOP/s vs N scaling panel."""
    p = detected.profile

    all_oi = [
        max(1e-3, float(r.get("operational_intensity", 0.1)))
        for rows in subset_results.values()
        for r in rows
    ]
    all_gf = [
        max(1e-4, float(r.get("attained_gflops", 1e-3)))
        for rows in subset_results.values()
        for r in rows
    ]

    distinct_ranks = {
        int(r.get("mpi_ranks", 1))
        for rows in subset_results.values()
        for r in rows
    }
    has_mpi = any(
        str(r.get("processor", "")).startswith("cpu-mpi-")
        for rows in subset_results.values()
        for r in rows
    )
    per_core_lines = (not gpu_panel) and (len(distinct_ranks) > 1 or has_mpi)

    bw, bw_label, ceilings, prec_tag = _build_roofline_ceilings(
        subset_results,
        detected,
        palette,
        gpu_panel=gpu_panel,
        per_core_lines=per_core_lines,
        precision=precision,
    )
    panel_tag = (p.gpu_model or "CUDA GPU") if gpu_panel else f"{p.cpu_model} ({p.isa})"

    max_peak = max([c[1] for c in ceilings] or [100.0])
    min_peak = min([c[1] for c in ceilings] or [max_peak])
    max_ridge_est = (max_peak / bw) if bw > 0 else 1.0
    min_ridge_est = (min_peak / bw) if bw > 0 else 1.0

    oi_min = min(
        min(all_oi) * 0.45,
        (min_ridge_est * 0.45) if (bw > 0 and min_ridge_est > 0) else 0.04,
        0.04,
    )
    oi_max = max(max(all_oi) * 2.5, max_ridge_est * 3.5, 64.0)
    y_min = min(min(all_gf) * 0.30, 1e-2)
    y_max = max(max_peak * 6.0, max(all_gf) * 2.5)

    min_ridge, max_ridge = _draw_roofline_ceilings_and_ridges(
        ax_roof,
        bw=bw,
        bw_label=bw_label,
        ceilings=ceilings,
        oi_min=oi_min,
        oi_max=oi_max,
        y_min=y_min,
        y_max=y_max,
        is_log=True,
        fontsize_tag=7.5,
    )

    if bw > 0 and oi_min < min_ridge:
        ax_roof.axvspan(oi_min, min(min_ridge, oi_max), color="#3498db", alpha=0.05)
    if bw > 0 and max_ridge < oi_max:
        ax_roof.axvspan(max(max_ridge, oi_min), oi_max, color="#e67e22", alpha=0.05)

    for proc, rows in subset_results.items():
        color, marker = palette.get(proc, ("#34495e", "o"))
        ois = np.array([float(r["operational_intensity"]) for r in rows])
        gfs = np.array([float(r["attained_gflops"]) for r in rows])
        ns = np.array([int(r["n_bodies"]) for r in rows])

        sizes = np.linspace(38.0, 95.0, len(rows))
        ax_roof.plot(ois, gfs, "-", color=color, lw=1.6, alpha=0.75, zorder=4)
        ax_roof.scatter(
            ois,
            gfs,
            s=sizes,
            marker=marker,
            color=color,
            edgecolors="white",
            linewidths=0.6,
            zorder=5,
            label=f"{proc} (max {gfs.max():.2f} GF/s @ I={ois[-1]:.2f})",
        )
        ax_roof.annotate(
            f"N={ns[-1]}",
            (ois[-1], gfs[-1]),
            textcoords="offset points",
            xytext=(5, 4),
            fontsize=7.5,
            color=color,
            alpha=0.9,
        )

        if ax_eff is not None:
            pcts = np.array([float(r.get("roofline_pct", 0.0)) for r in rows])
            ax_eff.plot(
                ns,
                gfs,
                f"-{marker}",
                color=color,
                lw=2.0,
                markersize=6,
                label=f"{proc} ({pcts[-1]:.1f}% of roof @ N={ns[-1]})",
            )

    ax_roof.set_xscale("log")
    ax_roof.set_yscale("log")
    ax_roof.set_xlim(oi_min, oi_max)
    ax_roof.set_ylim(y_min, y_max)
    ax_roof.set_title(f"Roofline Model ({prec_tag}) — {panel_tag}", fontsize=12, fontweight="bold")
    ax_roof.set_xlabel("Operational Intensity I (FLOP / Byte) [log]", fontsize=11)
    ax_roof.set_ylabel(f"Attained Performance ({prec_tag} GFLOP / s) [log]", fontsize=11)
    if bw > 0 and oi_min < min_ridge < oi_max:
        ax_roof.text(
            math.sqrt(oi_min * min_ridge),
            y_min * 1.4,
            "Memory-Bound",
            ha="center",
            va="bottom",
            fontsize=8.5,
            fontweight="bold",
            color="#2471a3",
            alpha=0.85,
        )
    if bw > 0 and oi_min < max_ridge < oi_max:
        ax_roof.text(
            math.sqrt(max_ridge * oi_max),
            y_min * 1.4,
            "Compute-Bound",
            ha="center",
            va="bottom",
            fontsize=8.5,
            fontweight="bold",
            color="#ba4a00",
            alpha=0.85,
        )
    ax_roof.legend(loc="upper left", fontsize=7.0, framealpha=0.92)
    ax_roof.grid(True, which="both", linestyle="--", alpha=0.55)

    if ax_eff is not None:
        ax_eff.set_yscale("log")
        ax_eff.set_title(f"Attained Throughput ({prec_tag}) vs. N — {panel_tag}", fontsize=12, fontweight="bold")
        ax_eff.set_xlabel("Number of Bodies (N)", fontsize=11)
        ax_eff.set_ylabel(f"Attained Performance ({prec_tag} GFLOP / s) [log]", fontsize=11)
        ax_eff.legend(loc="best", fontsize=8.0, framealpha=0.92)
        ax_eff.grid(True, which="both", linestyle="--", alpha=0.55)


def plot_roofline_results(
    results_by_proc: dict[str, list[dict]],
    detected: DetectedSystem,
    palette: dict[str, tuple[str, str]],
    output_path: str,
    *,
    n_timesteps: int,
    dt: float,
    n_cores: int | None = None,
) -> None:
    """
    Generate a Roofline Model plot labeled with the auto-detected host hardware
    and empirically probed compute & bandwidth ceilings.
    """
    if not results_by_proc:
        return

    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    plt.style.use(
        "seaborn-v0_8-darkgrid"
        if "seaborn-v0_8-darkgrid" in plt.style.available
        else "default"
    )

    cpu_subset = {k: v for k, v in results_by_proc.items() if not k.startswith("gpu")}
    gpu_subset = {k: v for k, v in results_by_proc.items() if k.startswith("gpu")}

    p = detected.profile
    fig, axes = plt.subplots(1, 2, figsize=(16, 7.2))

    if gpu_subset and not cpu_subset:
        gpu_label = detected.hardware_label("gpu")
        spec_line = (
            f"GPU: {gpu_label} — Probed FP32 {detected.effective_gpu_fp32_gflops:.0f} GFLOP/s, "
            f"VRAM BW {detected.effective_gpu_bw_gbs:.0f} GB/s  |  Host CPU: {p.cpu_model}  |  "
            f"T = {n_timesteps}, dt = {dt}"
        )
        headline = f"Roofline Performance Analysis — {p.gpu_model or p.display_name}"
    elif cpu_subset and not gpu_subset:
        spec_line = (
            f"CPU: {p.cpu_model} ({detected.active_cpu_cores}/{p.cpu_cores}C, {p.isa}) — "
            f"Probed FP32 {detected.active_allocation_fp32_gflops:.1f} GFLOP/s, "
            f"DRAM BW {detected.peak_cpu_bw_gbs:.1f} GB/s  |  Precision: FP32  |  T = {n_timesteps}, dt = {dt}"
        )
        headline = f"Roofline Performance Analysis (FP32) — {p.cpu_model}"
    else:
        spec_line = (
            f"CPU: {p.cpu_model} ({detected.active_cpu_cores}/{p.cpu_cores}C, "
            f"FP32 {detected.active_allocation_fp32_gflops:.1f} GF/s, "
            f"DRAM {detected.peak_cpu_bw_gbs:.1f} GB/s)  |  "
            f"GPU: {p.gpu_model or 'CUDA'} (FP32 {detected.effective_gpu_fp32_gflops:.0f} GF/s, "
            f"VRAM {detected.effective_gpu_bw_gbs:.0f} GB/s)  |  T = {n_timesteps}, dt = {dt}"
        )
        headline = f"Roofline Performance Analysis (FP32) — {p.display_name}"

    fig.suptitle(
        f"{headline}\n{spec_line}",
        fontsize=12.0,
        fontweight="bold",
        y=0.98,
    )

    if cpu_subset and gpu_subset:
        _draw_single_roofline_panel(
            axes[0], None, cpu_subset, detected, palette, gpu_panel=False, n_cores=n_cores
        )
        _draw_single_roofline_panel(
            axes[1], None, gpu_subset, detected, palette, gpu_panel=True, n_cores=n_cores
        )
    elif gpu_subset:
        _draw_single_roofline_panel(
            axes[0], axes[1], gpu_subset, detected, palette, gpu_panel=True, n_cores=n_cores
        )
    else:
        _draw_single_roofline_panel(
            axes[0], axes[1], cpu_subset, detected, palette, gpu_panel=False, n_cores=n_cores
        )

    plt.tight_layout(rect=[0, 0, 1, 0.90])
    plt.savefig(output_path, dpi=200)
    plt.close(fig)
    print(f"Roofline model plot successfully saved → {output_path}")


SLIDE_FIGSIZE: tuple[float, float] = (13.333, 7.5)  # Standard 16:9 PowerPoint widescreen slide
SLIDE_DPI: int = 200


def plot_roofline_slides(
    results_by_proc: dict[str, list[dict]],
    detected: DetectedSystem,
    palette: dict[str, tuple[str, str]],
    output_dir: str,
    *,
    prefix: str,
    gpu_panel: bool,
    n_timesteps: int,
    dt: float,
    n_cores: int | None = None,
    precision: str = "FP32",
    figsize: tuple[float, float] = SLIDE_FIGSIZE,
) -> list[str]:
    """
    Save standalone 16:9 PowerPoint-slide Roofline and Attained-GFLOP/s plots
    (no subplots), each in both ``lin_lin`` and ``log_log`` versions, into
    *output_dir*.

    Uses FP32 compute ceilings by default (representing FP32 simulations).
    When ``prefix == "mpi"`` (or multiple core counts are present), draws a
    dedicated horizontal peak compute line, vertical bandwidth-intersection
    (ridge) line, and intersection diamond marker for every core count on the
    same single Roofline plot.
    """
    if not results_by_proc:
        return []

    os.makedirs(output_dir, exist_ok=True)
    plt.style.use(
        "seaborn-v0_8-darkgrid"
        if "seaborn-v0_8-darkgrid" in plt.style.available
        else "default"
    )

    saved_paths: list[str] = []

    all_oi = [
        max(1e-3, float(r.get("operational_intensity", 0.1)))
        for rows in results_by_proc.values()
        for r in rows
    ]
    all_gf = [
        max(1e-4, float(r.get("attained_gflops", 1e-3)))
        for rows in results_by_proc.values()
        for r in rows
    ]

    distinct_ranks = {
        int(r.get("mpi_ranks", 1))
        for rows in results_by_proc.values()
        for r in rows
    }
    per_core_lines = (not gpu_panel) and (prefix == "mpi" or len(distinct_ranks) > 1)

    bw, bw_label, ceilings, prec_tag = _build_roofline_ceilings(
        results_by_proc,
        detected,
        palette,
        gpu_panel=gpu_panel,
        per_core_lines=per_core_lines,
        precision=precision,
    )
    hw_tag = detected.hardware_label("gpu" if gpu_panel else ("mpi" if prefix == "mpi" else "cpu"))

    max_peak = max([c[1] for c in ceilings] or [100.0])
    min_peak = min([c[1] for c in ceilings] or [max_peak])
    max_ridge_est = (max_peak / bw) if bw > 0 else 1.0
    min_ridge_est = (min_peak / bw) if bw > 0 else 1.0
    subtitle = f"{hw_tag}  |  Precision: {prec_tag}  |  T = {n_timesteps} steps, dt = {dt}"

    # 1 & 2. Standalone Roofline plots (lin-lin and log-log)
    for scale in ("lin_lin", "log_log"):
        is_log = scale == "log_log"
        fig, ax = plt.subplots(figsize=figsize)

        if is_log:
            oi_min = min(
                min(all_oi) * 0.45,
                (min_ridge_est * 0.45) if (bw > 0 and min_ridge_est > 0) else 0.04,
                0.04,
            )
            oi_max = max(max(all_oi) * 2.5, max_ridge_est * 3.5, 64.0)
            y_min = min(min(all_gf) * 0.30, 1e-2)
            y_max = max(max_peak * 6.0, max(all_gf) * 2.5)
        else:
            oi_min = 0.0
            oi_max = max(max(all_oi) * 1.25, max_ridge_est * 1.45 if bw > 0 else 10.0)
            y_min = 0.0
            y_max = max(max_peak * 1.18, max(all_gf) * 1.25)

        min_ridge, max_ridge = _draw_roofline_ceilings_and_ridges(
            ax,
            bw=bw,
            bw_label=bw_label,
            ceilings=ceilings,
            oi_min=oi_min,
            oi_max=oi_max,
            y_min=y_min,
            y_max=y_max,
            is_log=is_log,
            fontsize_tag=9.0,
        )

        if bw > 0 and oi_min < min_ridge:
            ax.axvspan(oi_min, min(min_ridge, oi_max), color="#3498db", alpha=0.05)
        if bw > 0 and max_ridge < oi_max:
            ax.axvspan(max(max_ridge, oi_min), oi_max, color="#e67e22", alpha=0.05)

        for proc, rows in results_by_proc.items():
            color, marker = palette.get(proc, ("#34495e", "o"))
            ois = np.array([max(1e-4, float(r["operational_intensity"])) for r in rows])
            gfs = np.array([max(1e-5, float(r["attained_gflops"])) for r in rows])
            ns = np.array([int(r["n_bodies"]) for r in rows])
            sizes = np.linspace(48.0, 115.0, len(rows))
            ax.plot(ois, gfs, "-", color=color, lw=2.0, alpha=0.8, zorder=4)
            ax.scatter(
                ois,
                gfs,
                s=sizes,
                marker=marker,
                color=color,
                edgecolors="white",
                linewidths=0.7,
                zorder=5,
                label=f"{proc} (max {gfs.max():.2f} GF/s @ I={ois[-1]:.2f})",
            )
            ax.annotate(
                f"N={ns[-1]}",
                (ois[-1], gfs[-1]),
                textcoords="offset points",
                xytext=(6, 5),
                fontsize=9.5,
                color=color,
                alpha=0.95,
            )

        if is_log:
            ax.set_xscale("log")
            ax.set_yscale("log")
        ax.set_xlim(oi_min, oi_max)
        ax.set_ylim(y_min, y_max)

        scale_tag = "Log-Log" if is_log else "Linear"
        ax.set_title(
            f"Roofline Model — {prec_tag} ({scale_tag})\n{subtitle}",
            fontsize=14,
            fontweight="bold",
            pad=12,
        )
        ax.set_xlabel(
            f"Operational Intensity I (FLOP / Byte){' [log]' if is_log else ''}",
            fontsize=12.5,
        )
        ax.set_ylabel(
            f"Attained Performance ({prec_tag} GFLOP / s){' [log]' if is_log else ''}",
            fontsize=12.5,
        )
        ax.tick_params(labelsize=11)

        if bw > 0:
            y_txt = y_min * 1.45 if is_log else y_max * 0.03
            if oi_min < min_ridge < oi_max:
                x_mem = math.sqrt(oi_min * min_ridge) if is_log else 0.5 * min_ridge
                ax.text(
                    x_mem, y_txt, "Memory-Bound",
                    ha="center", va="bottom", fontsize=10, fontweight="bold",
                    color="#2471a3", alpha=0.85,
                )
            if oi_min < max_ridge < oi_max:
                x_cmp = math.sqrt(max_ridge * oi_max) if is_log else 0.5 * (max_ridge + oi_max)
                ax.text(
                    x_cmp, y_txt, "Compute-Bound",
                    ha="center", va="bottom", fontsize=10, fontweight="bold",
                    color="#ba4a00", alpha=0.85,
                )

        n_legend_items = (1 if bw > 0 else 0) + len(ceilings) + len(results_by_proc)
        ax.legend(
            loc="upper left",
            fontsize=8.5 if n_legend_items > 8 else 9.5,
            ncol=2 if n_legend_items > 9 else 1,
            framealpha=0.92,
        )
        ax.grid(True, which="both" if is_log else "major", linestyle="--", alpha=0.55)
        fig.tight_layout()

        out_path = os.path.join(output_dir, f"{prefix}_roofline_{scale}.png")
        fig.savefig(out_path, dpi=SLIDE_DPI)
        plt.close(fig)
        saved_paths.append(out_path)
        print(f"Plot saved → {out_path}")

    # 3 & 4. Standalone Attained GFLOP/s vs N plots (lin-lin and log-log)
    for scale in ("lin_lin", "log_log"):
        is_log = scale == "log_log"
        fig, ax = plt.subplots(figsize=figsize)

        for proc, rows in results_by_proc.items():
            color, marker = palette.get(proc, ("#34495e", "o"))
            ns = np.array([int(r["n_bodies"]) for r in rows], dtype=float)
            gfs = np.array([float(r["attained_gflops"]) for r in rows], dtype=float)
            pcts = np.array([float(r.get("roofline_pct", 0.0)) for r in rows], dtype=float)
            if is_log:
                gfs = np.maximum(gfs, 1e-5)
            ax.plot(
                ns,
                gfs,
                f"-{marker}",
                color=color,
                lw=2.4,
                markersize=7.5,
                label=f"{proc} ({pcts[-1]:.1f}% of {prec_tag} roof @ N={int(ns[-1])})",
            )

        if is_log:
            ax.set_xscale("log")
            ax.set_yscale("log")

        scale_tag = "Log-Log" if is_log else "Linear"
        ax.set_title(
            f"Attained {prec_tag} Compute Throughput vs. Particle Count ({scale_tag})\n{subtitle}",
            fontsize=14,
            fontweight="bold",
            pad=12,
        )
        ax.set_xlabel(f"Number of Bodies (N){' [log]' if is_log else ''}", fontsize=12.5)
        ax.set_ylabel(
            f"Attained Performance ({prec_tag} GFLOP / s){' [log]' if is_log else ''}",
            fontsize=12.5,
        )
        ax.tick_params(labelsize=11)
        ax.legend(loc="best", fontsize=10, framealpha=0.92)
        ax.grid(True, which="both" if is_log else "major", linestyle="--", alpha=0.55)
        fig.tight_layout()

        out_path = os.path.join(output_dir, f"{prefix}_attained_gflops_{scale}.png")
        fig.savefig(out_path, dpi=SLIDE_DPI)
        plt.close(fig)
        saved_paths.append(out_path)
        print(f"Plot saved → {out_path}")

    return saved_paths
