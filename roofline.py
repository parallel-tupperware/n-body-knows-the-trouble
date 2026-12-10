"""
Roofline performance model and automatic hardware recognition for the
N-Body Simulation Framework (n-body-knows-the-trouble).

Includes pre-configured architectural parameters for:
  * Every node category of the TU Delft DelftBlue supercomputer:
      - ``delftblue-compute-p1``     : Phase 1 standard CPU (2x Xeon Gold 6248R, 48C, DDR4-2933)
      - ``delftblue-compute-p2``     : Phase 2 standard CPU (2x Xeon Gold 6448Y, 64C, DDR5-4800)
      - ``delftblue-memory-a``       : High-memory Type A (2x Xeon Gold 6248R, 48C, 750 GB RAM)
      - ``delftblue-memory-b``       : High-memory Type B (2x Xeon Gold 6248R, 48C, 1.5 TB RAM)
      - ``delftblue-gpu-v100``       : Phase 1 GPU node (2x EPYC 7402 + 4x Tesla V100S 32GB)
      - ``delftblue-gpu-a100``       : Phase 2 GPU node (2x Xeon Gold 6448Y + 4x A100 80GB)
      - ``delftblue-gpu-a100-small`` : Phase 2 MIG slice (Xeon Gold 6448Y + A100 1g.10gb MIG)
      - ``delftblue-visual``         : Visualization node (2x Xeon Gold 6226R + Quadro RTX 4000)
      - ``delftblue-login``          : Login node (2x Xeon Gold 6226R, 32C, 384 GB RAM)
  * User laptop & workstation:
      - ``laptop-ryzen7-pro-6850u``       : AMD Ryzen 7 PRO 6850U (Zen 3+, 8C/16T, AVX2, LPDDR5-6400)
      - ``workstation-xeon-e5-2680v3``    : Intel Xeon E5-2680 v3 (Haswell-EP, 12C/24T, AVX2, 4ch DDR4-2133)
  * Dynamic fallback for any other workstation or VM based on runtime inspection.
"""

from __future__ import annotations

import math
import os
import platform
import re
import shutil
import socket
import subprocess
from dataclasses import dataclass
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
#  1. Hardware Profile Definitions
# ═════════════════════════════════════════════════════════════════════════════

@dataclass(frozen=True)
class HardwareProfile:
    """Architectural Roofline parameters for a compute node or workstation."""

    system_id: str
    display_name: str
    cpu_model: str
    cpu_sockets: int
    cpu_cores: int               # Total physical cores on the node / chip
    base_clock_ghz: float
    boost_clock_ghz: float
    isa: str                     # e.g. "AVX-512" or "AVX2"
    fp64_flops_per_cycle: int    # Per core (32 for 2x512b FMA, 16 for 2x256b FMA)
    fp32_flops_per_cycle: int    # Per core (64 for 2x512b FMA, 32 for 2x256b FMA)
    ram_gb: float
    memory_type: str
    cpu_mem_bw_gbs: float        # Theoretical peak DRAM bandwidth (GB/s)
    # Optional per-GPU accelerator specifications (single-device peak, matching 1-GPU solvers)
    gpu_model: str | None = None
    gpu_count: int = 0
    gpu_fp64_gflops: float = 0.0
    gpu_fp32_gflops: float = 0.0
    gpu_mem_bw_gbs: float = 0.0
    gpu_vram_gb: float = 0.0
    notes: str = ""

    @property
    def cpu_per_core_fp64_gflops(self) -> float:
        return self.base_clock_ghz * self.fp64_flops_per_cycle

    @property
    def cpu_per_core_boost_fp64_gflops(self) -> float:
        return self.boost_clock_ghz * self.fp64_flops_per_cycle

    @property
    def cpu_peak_fp64_gflops(self) -> float:
        return self.cpu_cores * self.cpu_per_core_fp64_gflops

    @property
    def cpu_boost_fp64_gflops(self) -> float:
        return self.cpu_cores * self.cpu_per_core_boost_fp64_gflops

    @property
    def cpu_peak_fp32_gflops(self) -> float:
        return self.cpu_cores * self.base_clock_ghz * self.fp32_flops_per_cycle

    @property
    def cpu_ridge_fp64(self) -> float:
        return self.cpu_peak_fp64_gflops / self.cpu_mem_bw_gbs if self.cpu_mem_bw_gbs > 0 else 0.0

    @property
    def gpu_ridge_fp32(self) -> float:
        return self.gpu_fp32_gflops / self.gpu_mem_bw_gbs if self.gpu_mem_bw_gbs > 0 else 0.0

    @property
    def gpu_ridge_fp64(self) -> float:
        return self.gpu_fp64_gflops / self.gpu_mem_bw_gbs if self.gpu_mem_bw_gbs > 0 else 0.0


@dataclass(frozen=True)
class DetectedSystem:
    """Resolved hardware profile together with runtime allocation details."""

    profile: HardwareProfile
    detection_reason: str
    active_cpu_cores: int        # Physical cores available to OS / VM / SLURM allocation
    peak_cpu_bw_gbs: float       # Effective DRAM bandwidth (allows CLI override)
    peak_cpu_fp64_gflops_override: float | None = None
    peak_gpu_bw_gbs_override: float | None = None
    peak_gpu_fp32_gflops_override: float | None = None

    def effective_cpu_peak_fp64_gflops(self, solver_cores: int | None = None) -> float:
        """
        Return applicable FP64 compute ceiling (GFLOP/s) for a CPU solver using
        *solver_cores* cores (1 for serial solvers, ``n_cores`` for MPI/parallel),
        bounded by the active physical core allocation.
        """
        if self.peak_cpu_fp64_gflops_override is not None:
            return self.peak_cpu_fp64_gflops_override
        avail = max(1, self.active_cpu_cores)
        used = avail if solver_cores is None else max(1, min(int(solver_cores), avail))
        return used * self.profile.cpu_per_core_fp64_gflops

    @property
    def active_allocation_fp64_gflops(self) -> float:
        if self.peak_cpu_fp64_gflops_override is not None:
            return self.peak_cpu_fp64_gflops_override
        return max(1, self.active_cpu_cores) * self.profile.cpu_per_core_fp64_gflops

    @property
    def effective_gpu_fp32_gflops(self) -> float:
        if self.peak_gpu_fp32_gflops_override is not None:
            return self.peak_gpu_fp32_gflops_override
        return self.profile.gpu_fp32_gflops

    @property
    def effective_gpu_bw_gbs(self) -> float:
        if self.peak_gpu_bw_gbs_override is not None:
            return self.peak_gpu_bw_gbs_override
        return self.profile.gpu_mem_bw_gbs


SYSTEM_PROFILES: dict[str, HardwareProfile] = {
    # ── TU Delft DelftBlue Supercomputer Node Types ──────────────────────
    "delftblue-compute-p1": HardwareProfile(
        system_id="delftblue-compute-p1",
        display_name="DelftBlue Phase 1 Compute Node (compute-p1)",
        cpu_model="2x Intel Xeon Gold 6248R (Cascade Lake Refresh)",
        cpu_sockets=2,
        cpu_cores=48,
        base_clock_ghz=3.0,
        boost_clock_ghz=4.0,
        isa="AVX-512",
        fp64_flops_per_cycle=32,  # 2x 512-bit FMA units/core
        fp32_flops_per_cycle=64,
        ram_gb=192.0,
        memory_type="12ch (2x6) DDR4-2933",
        cpu_mem_bw_gbs=281.6,     # 12 * 2.9333 GT/s * 8 B
        notes="218 standard Phase 1 CPU nodes (~185 GB usable RAM).",
    ),
    "delftblue-compute-p2": HardwareProfile(
        system_id="delftblue-compute-p2",
        display_name="DelftBlue Phase 2 Compute Node (compute-p2)",
        cpu_model="2x Intel Xeon Gold 6448Y (Sapphire Rapids)",
        cpu_sockets=2,
        cpu_cores=64,
        base_clock_ghz=2.1,
        boost_clock_ghz=4.1,
        isa="AVX-512",
        fp64_flops_per_cycle=32,  # 2x 512-bit FMA units/core
        fp32_flops_per_cycle=64,
        ram_gb=256.0,
        memory_type="16ch (2x8) DDR5-4800",
        cpu_mem_bw_gbs=614.4,     # 16 * 4.8 GT/s * 8 B
        notes="90 standard Phase 2 CPU nodes (~250 GB usable RAM).",
    ),
    "delftblue-memory-a": HardwareProfile(
        system_id="delftblue-memory-a",
        display_name="DelftBlue High-Memory Node Type A (memory, 750 GB)",
        cpu_model="2x Intel Xeon Gold 6248R (Cascade Lake Refresh)",
        cpu_sockets=2,
        cpu_cores=48,
        base_clock_ghz=3.0,
        boost_clock_ghz=4.0,
        isa="AVX-512",
        fp64_flops_per_cycle=32,
        fp32_flops_per_cycle=64,
        ram_gb=768.0,
        memory_type="12ch (2x6) DDR4-2933",
        cpu_mem_bw_gbs=281.6,
        notes="6 high-memory Type A nodes (~750 GB usable RAM).",
    ),
    "delftblue-memory-b": HardwareProfile(
        system_id="delftblue-memory-b",
        display_name="DelftBlue High-Memory Node Type B (memory, 1.5 TB)",
        cpu_model="2x Intel Xeon Gold 6248R (Cascade Lake Refresh)",
        cpu_sockets=2,
        cpu_cores=48,
        base_clock_ghz=3.0,
        boost_clock_ghz=4.0,
        isa="AVX-512",
        fp64_flops_per_cycle=32,
        fp32_flops_per_cycle=64,
        ram_gb=1536.0,
        memory_type="12ch (2x6) DDR4-2933",
        cpu_mem_bw_gbs=281.6,
        notes="4 high-memory Type B fat nodes (~1,500 GB usable RAM).",
    ),
    "delftblue-gpu-v100": HardwareProfile(
        system_id="delftblue-gpu-v100",
        display_name="DelftBlue Phase 1 GPU Node (gpu-v100)",
        cpu_model="2x AMD EPYC 7402 (Rome / Zen 2)",
        cpu_sockets=2,
        cpu_cores=48,
        base_clock_ghz=2.8,
        boost_clock_ghz=3.35,
        isa="AVX2",
        fp64_flops_per_cycle=16,  # 2x 256-bit FMA units/core (no AVX-512 on Zen 2)
        fp32_flops_per_cycle=32,
        ram_gb=256.0,
        memory_type="16ch (2x8) DDR4-3200",
        cpu_mem_bw_gbs=409.6,     # 16 * 3.2 GT/s * 8 B
        gpu_model="NVIDIA Tesla V100S PCIe 32GB",
        gpu_count=4,
        gpu_fp64_gflops=8200.0,   # 8.2 TFLOP/s FP64 per GPU
        gpu_fp32_gflops=16400.0,  # 16.4 TFLOP/s FP32 per GPU
        gpu_mem_bw_gbs=1134.0,    # 1,134 GB/s HBM2 per GPU
        gpu_vram_gb=32.0,
        notes="4x V100S 32GB per node; GPU ceilings reported per single GPU.",
    ),
    "delftblue-gpu-a100": HardwareProfile(
        system_id="delftblue-gpu-a100",
        display_name="DelftBlue Phase 2 GPU Node (gpu-a100)",
        cpu_model="2x Intel Xeon Gold 6448Y (Sapphire Rapids)",
        cpu_sockets=2,
        cpu_cores=64,
        base_clock_ghz=2.1,
        boost_clock_ghz=4.1,
        isa="AVX-512",
        fp64_flops_per_cycle=32,
        fp32_flops_per_cycle=64,
        ram_gb=512.0,
        memory_type="16ch (2x8) DDR5-4800",
        cpu_mem_bw_gbs=614.4,
        gpu_model="NVIDIA A100 80GB PCIe",
        gpu_count=4,
        gpu_fp64_gflops=9700.0,   # 9.7 TFLOP/s FP64 per GPU
        gpu_fp32_gflops=19500.0,  # 19.5 TFLOP/s FP32 per GPU
        gpu_mem_bw_gbs=1935.0,    # 1,935 GB/s HBM2e per GPU
        gpu_vram_gb=80.0,
        notes="4x A100 80GB per node; GPU ceilings reported per single GPU.",
    ),
    "delftblue-gpu-a100-small": HardwareProfile(
        system_id="delftblue-gpu-a100-small",
        display_name="DelftBlue MIG GPU Slice (gpu-a100-small, 1g.10gb)",
        cpu_model="2x Intel Xeon Gold 6448Y (Sapphire Rapids host)",
        cpu_sockets=2,
        cpu_cores=64,
        base_clock_ghz=2.1,
        boost_clock_ghz=4.1,
        isa="AVX-512",
        fp64_flops_per_cycle=32,
        fp32_flops_per_cycle=64,
        ram_gb=512.0,
        memory_type="16ch (2x8) DDR5-4800",
        cpu_mem_bw_gbs=614.4,
        gpu_model="NVIDIA A100 MIG 1g.10gb (14 SMs)",
        gpu_count=1,
        gpu_fp64_gflops=1257.4,   # 14/108 SMs of 9.7 TFLOP/s
        gpu_fp32_gflops=2527.8,   # 14/108 SMs of 19.5 TFLOP/s
        gpu_mem_bw_gbs=241.9,     # 1/8 HBM2e controllers of 1,935 GB/s
        gpu_vram_gb=10.0,
        notes="MIG-partitioned A100 slice (14 of 108 SMs, 10 GB VRAM).",
    ),
    "delftblue-visual": HardwareProfile(
        system_id="delftblue-visual",
        display_name="DelftBlue Visualization Node (visual)",
        cpu_model="2x Intel Xeon Gold 6226R (Cascade Lake Refresh)",
        cpu_sockets=2,
        cpu_cores=32,
        base_clock_ghz=2.9,
        boost_clock_ghz=3.9,
        isa="AVX-512",
        fp64_flops_per_cycle=32,
        fp32_flops_per_cycle=64,
        ram_gb=192.0,
        memory_type="12ch (2x6) DDR4-2933",
        cpu_mem_bw_gbs=281.6,
        gpu_model="NVIDIA Quadro RTX 4000 (8GB)",
        gpu_count=1,
        gpu_fp64_gflops=221.9,    # 1/32 of FP32 on Turing TU104
        gpu_fp32_gflops=7100.0,   # 7.1 TFLOP/s FP32
        gpu_mem_bw_gbs=416.0,     # 416 GB/s GDDR6
        gpu_vram_gb=8.0,
        notes="Interactive Open OnDemand visualization nodes (visual01/visual02).",
    ),
    "delftblue-login": HardwareProfile(
        system_id="delftblue-login",
        display_name="DelftBlue Login Node (login01-04)",
        cpu_model="2x Intel Xeon Gold 6226R (Cascade Lake Refresh)",
        cpu_sockets=2,
        cpu_cores=32,
        base_clock_ghz=2.9,
        boost_clock_ghz=3.9,
        isa="AVX-512",
        fp64_flops_per_cycle=32,
        fp32_flops_per_cycle=64,
        ram_gb=384.0,
        memory_type="12ch (2x6) DDR4-2933",
        cpu_mem_bw_gbs=281.6,
        notes="4 shared login nodes (384 GB RAM, no dedicated compute GPU).",
    ),

    # ── User Laptop & Workstation ────────────────────────────────────────
    "laptop-ryzen7-pro-6850u": HardwareProfile(
        system_id="laptop-ryzen7-pro-6850u",
        display_name="Laptop (AMD Ryzen 7 PRO 6850U)",
        cpu_model="AMD Ryzen 7 PRO 6850U with Radeon Graphics (Zen 3+)",
        cpu_sockets=1,
        cpu_cores=8,
        base_clock_ghz=2.7,
        boost_clock_ghz=4.7,
        isa="AVX2",
        fp64_flops_per_cycle=16,  # 2x 256-bit FMA units/core
        fp32_flops_per_cycle=32,
        ram_gb=16.0,
        memory_type="Dual-channel (128-bit) LPDDR5-6400 / DDR5-4800",
        cpu_mem_bw_gbs=102.4,     # 128-bit LPDDR5-6400 = 102.4 GB/s (DDR5-4800 = 76.8 GB/s)
        notes="8C/16T Zen 3+ mobile processor (102.4 GB/s LPDDR5-6400; 76.8 GB/s if DDR5-4800).",
    ),
    "workstation-xeon-e5-2680v3": HardwareProfile(
        system_id="workstation-xeon-e5-2680v3",
        display_name="Workstation (Intel Xeon E5-2680 v3)",
        cpu_model="Intel Xeon E5-2680 v3 (Haswell-EP)",
        cpu_sockets=1,
        cpu_cores=12,
        base_clock_ghz=2.5,
        boost_clock_ghz=3.3,
        isa="AVX2",
        fp64_flops_per_cycle=16,  # 2x 256-bit FMA units/core (Ports 0 & 1)
        fp32_flops_per_cycle=32,
        ram_gb=80.0,
        memory_type="Quad-channel (4ch) DDR4-2133",
        cpu_mem_bw_gbs=68.0,      # Intel ARK max memory bandwidth: 68 GB/s (4 * 2.1333 GT/s * 8 B = 68.27 GB/s)
        gpu_model="NVIDIA T400 (2GB)",
        gpu_count=1,
        gpu_fp64_gflops=34.2,     # 1/32 of FP32 on Turing TU117
        gpu_fp32_gflops=1094.0,   # 1.094 TFLOP/s FP32 (384 CUDA cores)
        gpu_mem_bw_gbs=80.0,      # 80 GB/s GDDR6 (64-bit)
        gpu_vram_gb=2.0,
        notes="12C/24T Haswell-EP (30 MB L3, 120 W TDP); Intel ARK theoretical peak: 480.0 GFLOP/s FP64 base (633.6 boost), 68 GB/s 4ch DDR4-2133.",
    ),
}


# ═════════════════════════════════════════════════════════════════════════════
#  2. Runtime Hardware Probe & Automatic System Recognition
# ═════════════════════════════════════════════════════════════════════════════

def _probe_cpu_info() -> tuple[str, set[str], int | None]:
    """
    Read CPU model string, instruction flags, and physical core count from
    the OS (/proc/cpuinfo on Linux, sysctl/platform elsewhere).
    """
    brand = ""
    flags: set[str] = set()
    phys_pairs: set[tuple[str, str]] = set()
    cpu_cores_field: int | None = None

    if os.path.isfile("/proc/cpuinfo"):
        try:
            with open("/proc/cpuinfo", "r", encoding="utf-8", errors="ignore") as f:
                cur_phys = "0"
                cur_core = None
                for raw in f:
                    if ":" not in raw:
                        continue
                    k, v = [p.strip() for p in raw.split(":", 1)]
                    kl = k.lower()
                    if kl == "model name" and not brand:
                        brand = v
                    elif kl == "flags" and not flags:
                        flags = set(v.lower().split())
                    elif kl == "physical id":
                        cur_phys = v
                    elif kl == "core id":
                        cur_core = v
                        phys_pairs.add((cur_phys, cur_core))
                    elif kl == "cpu cores" and cpu_cores_field is None and v.isdigit():
                        cpu_cores_field = int(v)
        except OSError:
            pass

    if not brand:
        brand = platform.processor() or "Unknown CPU"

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
            phys_cores = cpu_cores_field
        else:
            phys_cores = os.cpu_count() or 1

    return brand, flags, phys_cores


def _probe_total_ram_gb() -> float:
    """Return total system RAM in GiB/GB."""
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


def _probe_gpu_name() -> str | None:
    """Return attached NVIDIA GPU model string (including MIG profile if active), or None."""
    try:
        import torch
        if torch.cuda.is_available():
            return str(torch.cuda.get_device_name(0))
    except Exception:
        pass

    nvidia_smi = shutil.which("nvidia-smi")
    if nvidia_smi:
        try:
            res = subprocess.run(
                [nvidia_smi, "-L"],
                check=True,
                capture_output=True,
                text=True,
                timeout=4,
            )
            lines = [ln.strip() for ln in res.stdout.splitlines() if ln.strip()]
            if lines:
                return " | ".join(lines)
        except Exception:
            pass
    return None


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


def detect_system_profile(
    override: str = "auto",
    *,
    cpu_brand: str | None = None,
    cpu_flags: set[str] | None = None,
    physical_cores: int | None = None,
    total_ram_gb: float | None = None,
    gpu_name: str | None = None,
    hostname: str | None = None,
    environ: dict[str, str] | None = None,
    peak_cpu_fp64_gflops_override: float | None = None,
    peak_cpu_bw_gbs_override: float | None = None,
    peak_gpu_fp32_gflops_override: float | None = None,
    peak_gpu_bw_gbs_override: float | None = None,
) -> DetectedSystem:
    """
    Automatically identify which DelftBlue node type or local laptop/workstation
    the benchmark is executing on and return its Roofline hardware parameters.
    """
    env = dict(environ if environ is not None else os.environ)
    probed_brand, probed_flags, probed_cores = _probe_cpu_info()

    brand = cpu_brand if cpu_brand is not None else probed_brand
    flags = cpu_flags if cpu_flags is not None else probed_flags
    phys_cores = int(physical_cores if physical_cores is not None else (probed_cores or 1))
    ram_gb = float(total_ram_gb if total_ram_gb is not None else _probe_total_ram_gb())
    gpu = gpu_name if gpu_name is not None else _probe_gpu_name()
    host = (hostname if hostname is not None else socket.getfqdn()).lower()
    short_host = host.split(".")[0]

    active_cores = _detect_allocated_cores(phys_cores, env)

    def _wrap(prof: HardwareProfile, reason: str) -> DetectedSystem:
        # Clamp active cores to profile's max physical cores when running on hyperthreads
        eff_active = min(active_cores, prof.cpu_cores) if active_cores > 0 else prof.cpu_cores
        return DetectedSystem(
            profile=prof,
            detection_reason=reason,
            active_cpu_cores=eff_active,
            peak_cpu_bw_gbs=(
                peak_cpu_bw_gbs_override
                if peak_cpu_bw_gbs_override is not None
                else prof.cpu_mem_bw_gbs
            ),
            peak_cpu_fp64_gflops_override=peak_cpu_fp64_gflops_override,
            peak_gpu_bw_gbs_override=peak_gpu_bw_gbs_override,
            peak_gpu_fp32_gflops_override=peak_gpu_fp32_gflops_override,
        )

    # 1. Explicit user CLI selection
    if override and override != "auto":
        if override not in SYSTEM_PROFILES:
            valid = ", ".join(SYSTEM_PROFILES.keys())
            raise ValueError(f"Unknown system profile '{override}'. Valid choices: auto, {valid}")
        return _wrap(SYSTEM_PROFILES[override], f"explicitly selected via --system {override}")

    brand_l = brand.lower()
    gpu_l = (gpu or "").lower()
    partition = env.get("SLURM_JOB_PARTITION", "").strip().lower()
    cluster = env.get("SLURM_CLUSTER_NAME", "").strip().lower()
    is_delftblue = ("delftblue" in host) or ("delftblue" in cluster)

    # 2. User laptop & workstation: AMD Ryzen 7 PRO 6850U / Intel Xeon E5-2680 v3
    if "6850u" in brand_l:
        return _wrap(
            SYSTEM_PROFILES["laptop-ryzen7-pro-6850u"],
            f"auto-detected CPU '{brand}'",
        )

    if "e5-2680 v3" in brand_l or "2680v3" in brand_l.replace(" ", ""):
        return _wrap(
            SYSTEM_PROFILES["workstation-xeon-e5-2680v3"],
            f"auto-detected CPU '{brand}'",
        )

    # 3. GPU / SLURM partition / CPU model matching for all DelftBlue node types
    if partition == "gpu-a100-small" or ("a100" in gpu_l and ("mig" in gpu_l or "1g.10gb" in gpu_l)):
        return _wrap(
            SYSTEM_PROFILES["delftblue-gpu-a100-small"],
            f"auto-detected MIG A100 slice (partition='{partition or 'n/a'}', gpu='{gpu or 'n/a'}')",
        )

    if partition == "gpu-a100" or "a100" in gpu_l:
        return _wrap(
            SYSTEM_PROFILES["delftblue-gpu-a100"],
            f"auto-detected A100 GPU node (partition='{partition or 'n/a'}', gpu='{gpu or 'n/a'}')",
        )

    if partition == "gpu-v100" or "v100" in gpu_l or "epyc 7402" in brand_l:
        return _wrap(
            SYSTEM_PROFILES["delftblue-gpu-v100"],
            f"auto-detected V100 GPU node (cpu='{brand}', gpu='{gpu or 'n/a'}')",
        )

    if partition == "visual" or short_host.startswith("visual") or "rtx 4000" in gpu_l:
        return _wrap(
            SYSTEM_PROFILES["delftblue-visual"],
            f"auto-detected visualization node (host='{short_host}', gpu='{gpu or 'n/a'}')",
        )

    if "6226r" in brand_l or (is_delftblue and short_host.startswith("login")):
        return _wrap(
            SYSTEM_PROFILES["delftblue-login"],
            f"auto-detected DelftBlue login node (host='{short_host}', cpu='{brand}')",
        )

    if "6448y" in brand_l:
        if ram_gb >= 400.0:
            return _wrap(
                SYSTEM_PROFILES["delftblue-gpu-a100"],
                f"auto-detected Xeon Gold 6448Y node with {ram_gb:.0f} GB RAM (gpu-a100 host)",
            )
        return _wrap(
            SYSTEM_PROFILES["delftblue-compute-p2"],
            f"auto-detected Xeon Gold 6448Y node (compute-p2, {ram_gb:.0f} GB RAM)",
        )

    if "6248r" in brand_l:
        if ram_gb >= 1100.0:
            return _wrap(
                SYSTEM_PROFILES["delftblue-memory-b"],
                f"auto-detected Xeon Gold 6248R fat node with {ram_gb:.0f} GB RAM (Type B)",
            )
        if ram_gb >= 450.0:
            return _wrap(
                SYSTEM_PROFILES["delftblue-memory-a"],
                f"auto-detected Xeon Gold 6248R high-memory node with {ram_gb:.0f} GB RAM (Type A)",
            )
        return _wrap(
            SYSTEM_PROFILES["delftblue-compute-p1"],
            f"auto-detected Xeon Gold 6248R node (compute-p1, {ram_gb:.0f} GB RAM)",
        )

    # 4. DelftBlue SLURM partition fallback (if CPU string was generic in container/VM)
    if is_delftblue or partition:
        if partition == "compute-p2":
            return _wrap(SYSTEM_PROFILES["delftblue-compute-p2"], "SLURM partition 'compute-p2'")
        if partition == "compute-p1":
            return _wrap(SYSTEM_PROFILES["delftblue-compute-p1"], "SLURM partition 'compute-p1'")
        if partition == "memory":
            key = "delftblue-memory-b" if ram_gb >= 1100.0 else "delftblue-memory-a"
            return _wrap(SYSTEM_PROFILES[key], f"SLURM partition 'memory' ({ram_gb:.0f} GB RAM)")

    # 5. Generic fallback probed dynamically from host OS
    has_avx512 = any(f.startswith("avx512") for f in flags)
    has_avx2 = "avx2" in flags
    isa = "AVX-512" if has_avx512 else ("AVX2" if has_avx2 else "Scalar/SSE")
    fp64_fpc = 32 if has_avx512 else (16 if has_avx2 else 4)
    fp32_fpc = fp64_fpc * 2

    base_ghz = 2.5
    boost_ghz = 3.5
    if _HAS_PSUTIL:
        try:
            freq = psutil.cpu_freq()
            if freq:
                if freq.min and freq.min > 400:
                    base_ghz = round(freq.min / 1000.0, 2)
                elif freq.current and freq.current > 400:
                    base_ghz = round(freq.current / 1000.0, 2)
                if freq.max and freq.max > 400:
                    boost_ghz = round(freq.max / 1000.0, 2)
                else:
                    boost_ghz = base_ghz
        except Exception:
            pass
    m = re.search(r"@\s*([0-9]+\.[0-9]+)\s*GHz", brand, flags=re.IGNORECASE)
    if m:
        base_ghz = float(m.group(1))
        boost_ghz = max(boost_ghz, base_ghz)

    generic = HardwareProfile(
        system_id="generic-host",
        display_name=f"Auto-Probed Host ({brand})",
        cpu_model=brand,
        cpu_sockets=1,
        cpu_cores=max(1, phys_cores),
        base_clock_ghz=base_ghz,
        boost_clock_ghz=boost_ghz,
        isa=isa,
        fp64_flops_per_cycle=fp64_fpc,
        fp32_flops_per_cycle=fp32_fpc,
        ram_gb=round(ram_gb, 1) if ram_gb > 0 else 16.0,
        memory_type="Dual-channel DRAM (estimated)",
        cpu_mem_bw_gbs=51.2,
        gpu_model=gpu,
        gpu_count=1 if gpu else 0,
        notes="Dynamically probed generic host profile.",
    )
    return _wrap(generic, f"dynamically probed generic host '{brand}'")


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

    Models the actual data-movement characteristics of each implementation:
      - Unfused array/tensor broadcasting solvers (``cpu-serial``, ``gpu-pytorch-*``,
        ``cpu-numba-upper-triangle``) materialize O(N^2) intermediate matrices in
        DRAM / GPU VRAM across kernel calls, yielding low operational intensity.
      - Cache-tiled MPI solvers (``cpu-mpi-*``) keep 256x256 interaction tiles in
        L2/L3 cache while streaming particle coordinate blocks from DRAM, yielding
        higher operational intensity that grows with N.
      - Shared-memory tiled CUDA solver (``gpu-numba``) stages source tiles in
        on-chip shared memory and accumulates forces in registers.
      - Hierarchical tree/multipole solvers (``cpu-serial-barnes-hutt``,
        ``cpu-serial-fmm``) perform O(N log N) / O(N) operations with pointer/cell
        traversal memory traffic.
    """
    N = float(max(1, n_bodies))
    T = float(max(1, n_timesteps))
    n_force_evals = T + 1.0  # Initial t=0 force evaluation + 1 per Velocity-Verlet step

    # Velocity-Verlet integration arithmetic per timestep:
    #   pos_new = pos + vel*dt + 0.5*acc*dt^2  -> 2N * 4 = 8N FLOPs
    #   vel_new = vel + 0.5*dt*(acc + new_acc) -> 2N * 3 = 6N FLOPs
    verlet_flops = T * 14.0 * N

    is_gpu = processor.startswith("gpu")
    elem_bytes = 4.0 if is_gpu else 8.0  # GPU solvers use FP32; CPU solvers use FP64
    precision = "FP32" if is_gpu else "FP64"

    # Verlet state read/write per step: read pos, vel, acc, new_acc + write pos, vel -> 12*N floats
    verlet_bytes = T * 12.0 * N * elem_bytes

    # Pairwise 2D force FLOPs:
    #   Full pair (I, J): dx, dy (2) + dx^2+dy^2 (3) + sqrt (1) + cmp (1)
    #                     + r^3 & mG/r^3 (2) + fx, fy (2) + sum (2) = 13 FLOPs/ordered pair
    #   Symmetric unordered pair {I, J}: 11 pair FLOPs + 4 accumulation FLOPs = 15 FLOPs/pair
    pairs_full = N * N
    pairs_sym = 0.5 * N * max(0.0, N - 1.0)

    if processor == "cpu-serial":
        # Unfused NumPy ufuncs allocate & stream (2,N,N) dist, (N,N) r, (2,N,N) norm_dist, (2,N,N) acc
        force_flops = n_force_evals * (13.0 * pairs_full)
        # Smooth L3 cache factor: tiny N stays partially cached; large N streams ~10*N^2 doubles
        working_set_bytes = 7.0 * pairs_full * elem_bytes
        l3_ref = 16.0 * 1024.0 * 1024.0
        spill = working_set_bytes / (working_set_bytes + 0.25 * l3_ref)
        stream_doubles = (2.0 * N) + spill * (10.0 * pairs_full)
        force_bytes = n_force_evals * stream_doubles * elem_bytes

    elif processor == "cpu-numba-upper-triangle":
        # Upper-triangle @njit loop (N*(N-1)/2 pairs) + Reconstruct((2, N, N)) + np.sum
        force_flops = n_force_evals * (15.0 * pairs_sym)
        # Writes upper-triangle arrays (2.5*N^2) + reads/writes (2, N, N) Reconstruct matrix (4*N^2)
        force_bytes = n_force_evals * (6.5 * pairs_sym + 4.0 * pairs_full + 4.0 * N) * elem_bytes

    elif processor in ("cpu-mpi-even-full", "cpu-mpi-hilbert-full"):
        # 2D cache-tiled (tile_size x tile_size) evaluation across P ranks + Allgatherv(2*N)
        P = float(max(1, mpi_ranks))
        n_local = N / P
        n_row_tiles = math.ceil(n_local / max(1, tile_size))
        force_flops = n_force_evals * (13.0 * pairs_full)
        # Hilbert spatial ordering improves cache-line reuse across tiles (~15% less DRAM miss traffic)
        locality_factor = 0.85 if "hilbert" in processor else 1.0
        # Each rank streams pos_all (2*N) once per local row-tile + reads/writes local_pos & local_acc
        # + MPI Allgatherv reads/writes 2*N per rank
        bytes_per_eval = (
            P * (n_row_tiles * 2.0 * N + 4.0 * n_local + 2.0 * N) * elem_bytes * locality_factor
        )
        force_bytes = n_force_evals * bytes_per_eval

    elif processor in ("cpu-mpi-even-symmetric", "cpu-mpi-hilbert-symmetric"):
        # Newton's 3rd law half-ring + block upper-triangle 2D cache tiling (half the FLOPs!)
        P = float(max(1, mpi_ranks))
        n_local = N / P
        n_row_tiles = math.ceil(n_local / max(1, tile_size))
        n_ring_steps = max(1.0, math.floor(P / 2.0))
        force_flops = n_force_evals * (15.0 * pairs_sym)
        locality_factor = 0.85 if "hilbert" in processor else 1.0
        # Intra-rank upper-tri + S half-ring cross blocks + ring Sendrecv packet transfers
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

    elif processor == "cpu-serial-barnes-hutt":
        # Quadtree build + O(N log N) tree walks (~4 / max(theta, 0.25)^2 nodes visited per log2 level)
        eff_theta = max(theta, 0.25)
        interactions_per_body = min(
            max(1.0, N - 1.0),
            max(4.0, (2.5 / (eff_theta * eff_theta)) * math.log2(max(2.0, N))),
        )
        force_flops = n_force_evals * (N * interactions_per_body * 16.0 + 12.0 * N * math.log2(max(2.0, N)))
        # Pointer-chasing quadtree nodes (~6 floats/node = 48 B per visited node)
        force_bytes = n_force_evals * (N * interactions_per_body * 48.0 + 32.0 * N)

    elif processor == "cpu-serial-fmm":
        # 2D Fast Multipole Method of expansion order p: O(p^2 * N) + near-field direct interactions
        p = float(max(1, fmm_order))
        near_per_body = min(max(1.0, N - 1.0), 24.0)
        force_flops = n_force_evals * N * (36.0 * p * p + 15.0 * near_per_body)
        force_bytes = n_force_evals * N * ((12.0 * p + 4.0 * near_per_body) * elem_bytes)

    elif processor == "gpu-pytorch-naive":
        # Unfused PyTorch CUDA kernels materializing (2, N, N) FP32 tensors in HBM/VRAM
        force_flops = n_force_evals * (13.0 * pairs_full)
        force_bytes = n_force_evals * (10.0 * pairs_full + 4.0 * N) * elem_bytes

    elif processor == "gpu-pytorch-upper-triangle":
        # PyTorch upper-triangle index gather + (2, N, N) acc_tot reconstruction in VRAM
        force_flops = n_force_evals * (15.0 * pairs_sym)
        force_bytes = n_force_evals * (7.0 * pairs_sym + 4.0 * pairs_full + 4.0 * N) * elem_bytes

    elif processor == "gpu-numba":
        # Fused shared-memory tiled CUDA kernel: stages tiles of width W in shared memory
        W = float(max(1, gpu_tile_width))
        n_thread_groups = math.ceil(N / W)
        force_flops = n_force_evals * (14.0 * pairs_full)
        # Global VRAM reads: each thread block streams 2*N FP32 source coords into shared memory
        force_bytes = n_force_evals * (n_thread_groups * 2.0 * N + 4.0 * N) * elem_bytes

    else:
        # Generic O(N^2) fallback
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
    hardware ceiling, % of Roofline ceiling, and Memory- vs Compute-Bound regime)
    to a benchmark result dictionary in-place.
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
        used_cores = solver_used_cores(proc, ranks if proc.startswith("cpu-mpi-") else n_cores, detected.active_cpu_cores)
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
    """Print detected hardware architecture and Roofline ceilings."""
    p = detected.profile
    print("\n" + "=" * 96)
    print(f" Roofline Hardware Profile : {p.display_name}  [{p.system_id}]")
    print(f" Detection                 : {detected.detection_reason}")
    print(
        f" CPU Architecture          : {p.cpu_model} ({p.isa}, "
        f"{p.base_clock_ghz:.2f} GHz base / {p.boost_clock_ghz:.2f} GHz boost)"
    )
    print(
        f" CPU Cores (Active / Full) : {detected.active_cpu_cores} allocated / {p.cpu_cores} physical node cores"
    )
    print(
        f" CPU Peak FP64 Compute     : {p.cpu_per_core_fp64_gflops:.1f} GFLOP/s (1-core) | "
        f"{detected.active_allocation_fp64_gflops:.1f} GFLOP/s ({detected.active_cpu_cores}C active) | "
        f"{p.cpu_peak_fp64_gflops:.1f} GFLOP/s ({p.cpu_cores}C full base)"
    )
    print(
        f" CPU DRAM Bandwidth        : {detected.peak_cpu_bw_gbs:.1f} GB/s ({p.memory_type})  "
        f"→ Full-Node Ridge = {p.cpu_peak_fp64_gflops / detected.peak_cpu_bw_gbs:.2f} FLOP/B"
    )
    if p.gpu_model and detected.effective_gpu_fp32_gflops > 0:
        gpu_ridge = detected.effective_gpu_fp32_gflops / max(detected.effective_gpu_bw_gbs, 1e-9)
        print(
            f" GPU Accelerator (1x)      : {p.gpu_model} ({p.gpu_count}x on node) — "
            f"FP32 Peak = {detected.effective_gpu_fp32_gflops:.1f} GFLOP/s, "
            f"FP64 Peak = {p.gpu_fp64_gflops:.1f} GFLOP/s"
        )
        print(
            f" GPU Memory Bandwidth      : {detected.effective_gpu_bw_gbs:.1f} GB/s  "
            f"→ FP32 Ridge = {gpu_ridge:.2f} FLOP/B"
        )
    print("=" * 96)


def print_system_catalog() -> None:
    """Print a reference table of all built-in DelftBlue and laptop hardware profiles."""
    print("\n" + "=" * 124)
    print(" Built-in Roofline Hardware Profiles (DelftBlue Supercomputer & Local Systems)")
    print("=" * 124)
    header = (
        f"{'System ID':<26} | {'CPU (Cores @ Base)':<34} | {'ISA':<7} | "
        f"{'CPU FP64 (GF/s)':>15} | {'DRAM (GB/s)':>11} | {'GPU (1x FP32 GF/s / BW)'}"
    )
    print(header)
    print("─" * len(header))
    for sid, p in SYSTEM_PROFILES.items():
        cpu_short = f"{p.cpu_cores}C @ {p.base_clock_ghz:.2f}GHz"
        if "6248R" in p.cpu_model:
            cpu_short = f"2x Xeon 6248R ({cpu_short})"
        elif "6448Y" in p.cpu_model:
            cpu_short = f"2x Xeon 6448Y ({cpu_short})"
        elif "6226R" in p.cpu_model:
            cpu_short = f"2x Xeon 6226R ({cpu_short})"
        elif "7402" in p.cpu_model:
            cpu_short = f"2x EPYC 7402 ({cpu_short})"
        elif "6850U" in p.cpu_model:
            cpu_short = f"Ryzen 7 PRO 6850U ({cpu_short})"
        elif "2680" in p.cpu_model:
            cpu_short = f"Xeon E5-2680 v3 ({cpu_short})"

        gpu_col = (
            f"{p.gpu_model}: {p.gpu_fp32_gflops:.0f} GF/s, {p.gpu_mem_bw_gbs:.0f} GB/s"
            if p.gpu_model
            else "—"
        )
        print(
            f"{sid:<26} | {cpu_short:<34} | {p.isa:<7} | "
            f"{p.cpu_peak_fp64_gflops:>15.1f} | {p.cpu_mem_bw_gbs:>11.1f} | {gpu_col}"
        )
    print("=" * 124 + "\n")


def print_roofline_summary(
    results_by_proc: dict[str, list[dict]],
    detected: DetectedSystem,
) -> None:
    """Print a Roofline operational intensity & bottleneck summary table (at largest tested N)."""
    if not results_by_proc:
        return
    print("=" * 116)
    print(f" Roofline Model Bottleneck & Efficiency Summary  [{detected.profile.display_name}]")
    print("=" * 116)
    header = (
        f"{'Processor':<27} | {'Prec':<4} | {'Max N':>6} | {'Op. Int. (FLOP/B)':>17} | "
        f"{'Attained (GF/s)':>15} | {'Ceiling (GF/s)':>14} | {'% Roof':>7} | {'Regime'}"
    )
    print(header)
    print("─" * len(header))
    for proc, entries in results_by_proc.items():
        last = entries[-1]
        print(
            f"{proc:<27} | {last.get('precision', 'FP64'):<4} | {last['n_bodies']:>6d} | "
            f"{last.get('operational_intensity', 0.0):>17.3f} | "
            f"{last.get('attained_gflops', 0.0):>15.3f} | "
            f"{last.get('roofline_ceiling_gflops', 0.0):>14.2f} | "
            f"{last.get('roofline_pct', 0.0):>6.2f}% | {last.get('roofline_bound', 'n/a')}"
        )
    print("=" * 116 + "\n")


def _draw_single_roofline_panel(
    ax_roof,
    ax_eff,
    subset_results: dict[str, list[dict]],
    detected: DetectedSystem,
    palette: dict[str, tuple[str, str]],
    *,
    gpu_panel: bool,
    n_cores: int | None,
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

    if gpu_panel:
        bw = detected.effective_gpu_bw_gbs
        ceilings: list[tuple[str, float, str, float]] = []
        if detected.effective_gpu_fp32_gflops > 0:
            ceilings.append(
                (f"1x GPU FP32 Peak ({detected.effective_gpu_fp32_gflops:.0f} GFLOP/s)",
                 detected.effective_gpu_fp32_gflops, "-", 2.3)
            )
        if p.gpu_fp64_gflops > 0:
            ceilings.append(
                (f"1x GPU FP64 Peak ({p.gpu_fp64_gflops:.0f} GFLOP/s)",
                 p.gpu_fp64_gflops, "--", 1.5)
            )
        bw_label = f"GPU VRAM Bandwidth ({bw:.0f} GB/s)"
        panel_tag = f"GPU ({p.gpu_model or 'CUDA'})"
    else:
        bw = detected.peak_cpu_bw_gbs
        one_core = p.cpu_per_core_fp64_gflops
        active_c = detected.active_cpu_cores
        active_peak = detected.active_allocation_fp64_gflops
        full_peak = p.cpu_peak_fp64_gflops
        boost_peak = active_c * p.cpu_per_core_boost_fp64_gflops

        ceilings = [
            (f"1-Core FP64 Base ({one_core:.1f} GFLOP/s)", one_core, "-.", 1.6),
        ]
        if active_c > 1:
            ceilings.append(
                (f"Active {active_c}C FP64 Base ({active_peak:.1f} GFLOP/s)", active_peak, "-", 2.3)
            )
        if p.cpu_cores > active_c:
            ceilings.append(
                (f"Full Node {p.cpu_cores}C FP64 Base ({full_peak:.1f} GFLOP/s)", full_peak, "--", 1.9)
            )
        if boost_peak > active_peak * 1.05:
            ceilings.append(
                (f"Active {active_c}C Max Boost ({boost_peak:.1f} GFLOP/s)", boost_peak, ":", 1.4)
            )
        bw_label = f"DRAM Bandwidth ({bw:.1f} GB/s)"
        panel_tag = f"CPU FP64 ({p.isa})"

    max_peak = max([c[1] for c in ceilings] or [100.0])
    primary_peak = ceilings[1][1] if (not gpu_panel and len(ceilings) > 1) else (ceilings[0][1] if ceilings else 100.0)
    primary_ridge = (primary_peak / bw) if bw > 0 else 1.0

    oi_min = min(min(all_oi) * 0.45, 0.04)
    oi_max = max(max(all_oi) * 2.5, primary_ridge * 4.0, 64.0)
    x_grid = np.logspace(np.log10(oi_min), np.log10(oi_max), 400)

    # Plot bandwidth ramp & horizontal compute roofs (clipped at each ceiling's ridge point)
    if bw > 0:
        max_ridge = max_peak / bw
        x_ramp = x_grid[x_grid <= max_ridge * 1.15]
        ax_roof.plot(
            x_ramp,
            bw * x_ramp,
            color="#2c3e50",
            lw=2.4,
            label=bw_label,
            zorder=3,
        )

    roof_colors = ["#7f8c8d", "#c0392b", "#2c3e50", "#8e44ad"]
    for idx, (label, peak_val, ls, lw) in enumerate(ceilings):
        rc = roof_colors[idx % len(roof_colors)]
        if bw > 0:
            envelope = np.minimum(peak_val, bw * x_grid)
            ax_roof.plot(x_grid, envelope, linestyle=ls, color=rc, lw=lw, label=label, zorder=3)
            ridge_x = peak_val / bw
            if oi_min < ridge_x < oi_max:
                ax_roof.scatter([ridge_x], [peak_val], marker="D", s=38, color=rc, zorder=5)
        else:
            ax_roof.axhline(peak_val, linestyle=ls, color=rc, lw=lw, label=label, zorder=3)

    # Vertical ridge divider for primary ceiling
    if bw > 0 and oi_min < primary_ridge < oi_max:
        ax_roof.axvline(primary_ridge, color="#c0392b", linestyle=":", lw=1.2, alpha=0.6)
        ax_roof.axvspan(oi_min, primary_ridge, color="#3498db", alpha=0.05)
        ax_roof.axvspan(primary_ridge, oi_max, color="#e67e22", alpha=0.05)

    # Plot solver points (trajectory across N)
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
        # Annotate largest N point cleanly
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

    y_min = min(min(all_gf) * 0.30, 1e-2)
    y_max = max(max_peak * 6.0, max(all_gf) * 2.5)

    ax_roof.set_xscale("log")
    ax_roof.set_yscale("log")
    ax_roof.set_xlim(oi_min, oi_max)
    ax_roof.set_ylim(y_min, y_max)
    ax_roof.set_title(f"Roofline Model — {panel_tag}", fontsize=12, fontweight="bold")
    ax_roof.set_xlabel("Operational Intensity I (FLOP / Byte) [log]", fontsize=11)
    ax_roof.set_ylabel("Attained Performance (GFLOP / s) [log]", fontsize=11)
    if bw > 0 and oi_min < primary_ridge < oi_max:
        ax_roof.text(
            math.sqrt(oi_min * primary_ridge),
            y_min * 1.4,
            "Memory-Bound",
            ha="center",
            va="bottom",
            fontsize=8.5,
            fontweight="bold",
            color="#2471a3",
            alpha=0.85,
        )
        ax_roof.text(
            math.sqrt(primary_ridge * oi_max),
            y_min * 1.4,
            "Compute-Bound",
            ha="center",
            va="bottom",
            fontsize=8.5,
            fontweight="bold",
            color="#ba4a00",
            alpha=0.85,
        )
    ax_roof.legend(loc="upper left", fontsize=7.3, framealpha=0.92)
    ax_roof.grid(True, which="both", linestyle="--", alpha=0.55)

    if ax_eff is not None:
        ax_eff.set_yscale("log")
        ax_eff.set_title(f"Attained Throughput vs. N — {panel_tag}", fontsize=12, fontweight="bold")
        ax_eff.set_xlabel("Number of Bodies (N)", fontsize=11)
        ax_eff.set_ylabel("Attained Performance (GFLOP / s) [log]", fontsize=11)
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
    Generate a publication-quality Roofline Model plot tailored to the detected
    hardware profile (DelftBlue node type or local Ryzen 7 PRO 6850U laptop).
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
    fig.suptitle(
        f"Roofline Performance Analysis — {p.display_name} [{p.system_id}]\n"
        f"CPU: {p.cpu_model} ({detected.active_cpu_cores}/{p.cpu_cores}C, DRAM {detected.peak_cpu_bw_gbs:.1f} GB/s)"
        + (
            f"  |  GPU: {p.gpu_model} ({detected.effective_gpu_bw_gbs:.0f} GB/s)"
            if (p.gpu_model and gpu_subset)
            else f"  |  T = {n_timesteps} steps, dt = {dt}"
        ),
        fontsize=12.5,
        fontweight="bold",
        y=0.98,
    )

    if cpu_subset and gpu_subset:
        # Side-by-side CPU FP64 Roofline and GPU FP32 Roofline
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

    plt.tight_layout(rect=[0, 0, 1, 0.91])
    plt.savefig(output_path, dpi=200)
    plt.close(fig)
    print(f"Roofline model plot successfully saved → {output_path}")
