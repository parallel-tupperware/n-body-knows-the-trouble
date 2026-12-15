#!/usr/bin/env python3
"""
N-body simulation scaling benchmark and Big-O complexity verification tool.

Runs scaling benchmarks across all available CPU and GPU models (skipping
unavailable hardware backends), verifies whether each
solver empirically matches its predicted Big-O complexity (e.g. O(N^2),
O(N log N), O(N)), and saves:
  - Combined multi-panel scaling plot (CPU + GPU)
  - Separate GPU-only multi-panel scaling plot (whenever GPU solvers are run)
  - Separate CPU-only multi-panel scaling plot (when both CPU and GPU solvers are run)
  - Full CSV metrics table (including GPU VRAM where available)

Usage examples
--------------
# Benchmark all available CPU and GPU solvers
python bench.py

# Benchmark only GPU solvers with larger particle counts
python bench.py --processor gpu-all --n-bodies 200 400 800 1200 1600 2000 --n-timesteps 100

# Benchmark all solvers with a separate particle-count sweep for GPU solvers
python bench.py --n-bodies 200 400 800 --gpu-n-bodies 500 1000 2000 4000
"""

from __future__ import annotations

import argparse
import csv
from datetime import datetime
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")  # Non-interactive backend for headless environments
import matplotlib.pyplot as plt

from model_factory import ModelFactory
from models.generic_model import DEFAULT_MG, DEFAULT_R0, DEFAULT_SIDE_LEN
from models.cpu_mpi_base import DEFAULT_HILBERT_ORDER, DEFAULT_HILBERT_REBALANCE_EVERY
from roofline import (
    DetectedSystem,
    SLIDE_DPI,
    SLIDE_FIGSIZE,
    detect_system_profile,
    enrich_entry_with_roofline,
    plot_roofline_results,
    plot_roofline_slides,
    print_detected_system_banner,
    print_roofline_summary,
)


DEFAULT_N_BODIES = [200, 400, 600, 800, 1200, 1600, 2000]
DEFAULT_TIMESTEPS = 200
DEFAULT_DT = 0.05
DEFAULT_THETA = 0.5
DEFAULT_FMM_ORDER = 5
DEFAULT_TILE_WIDTH = 32
DEFAULT_BLOCK_HEIGHT = 8
DEFAULT_REPEATS = 2
DEFAULT_WARMUP = 1
SLOPE_TOLERANCE = 0.35
MIN_THEORY_R2 = 0.85

# Explicit solver groups for clarity and CLI convenience
CPU_PROCESSORS = [
    p for p in ModelFactory.available_processors() if p.startswith("cpu")
]
MPI_PROCESSORS = [
    p for p in ModelFactory.available_processors() if p.startswith("cpu-mpi-")
]
GPU_PROCESSORS = [
    p for p in ModelFactory.available_processors() if p.startswith("gpu")
]

PALETTE: dict[str, tuple[str, str]] = {
    "cpu-serial": ("#e74c3c", "o"),
    "cpu-serial-barnes-hutt": ("#2980b9", "s"),
    "cpu-serial-barnes-hutt-fp32": ("#5dade2", "s"),
    "cpu-serial-fmm": ("#27ae60", "^"),
    "cpu-serial-fmm-fp32": ("#58d68d", "^"),
    "cpu-numba-upper-triangle": ("#16a085", "P"),
    "cpu-numba-barnes-hutt": ("#3498db", "p"),
    "cpu-numba-barnes-hutt-fp32": ("#85c1e9", "p"),
    "cpu-numba-fmm": ("#2ecc71", "<"),
    "cpu-numba-fmm-fp32": ("#82e0aa", "<"),
    "cpu-mpi-even-full": ("#1f77b4", "o"),
    "cpu-mpi-even-symmetric": ("#17becf", "s"),
    "cpu-mpi-even-symmetric-fp32": ("#48c9b0", "D"),
    "cpu-mpi-hilbert-full": ("#9467bd", "^"),
    "cpu-mpi-hilbert-symmetric": ("#e377c2", "v"),
    "cpu-mpi-numba-symmetric": ("#d35400", "D"),
    "gpu-pytorch-naive": ("#c0392b", "X"),
    "gpu-pytorch-upper-triangle": ("#e67e22", "*"),
    "gpu-numba": ("#2c3e50", "h"),
}

_SWEEP_STYLE_CYCLE: list[tuple[str, str]] = [
    ("#1f77b4", "o"),
    ("#d35400", "s"),
    ("#27ae60", "^"),
    ("#8e44ad", "D"),
    ("#c0392b", "v"),
    ("#17becf", "P"),
    ("#e67e22", "*"),
    ("#2c3e50", "h"),
    ("#e377c2", "X"),
    ("#16a085", "<"),
    ("#7f8c8d", ">"),
    ("#bcbd22", "p"),
]


def normalize_n_cores(raw: int | list[int] | None) -> list[int]:
    """
    Normalize ``--n-cores`` (single int, list of ints, or None) into an ordered,
    deduplicated list of positive integers.
    """
    if raw is None:
        return [4]
    vals = [raw] if isinstance(raw, int) else list(raw)
    if not vals:
        return [4]
    out: list[int] = []
    for v in vals:
        iv = int(v)
        if iv < 1:
            raise ValueError(f"--n-cores values must be >= 1, got {iv}")
        if iv not in out:
            out.append(iv)
    return out


def format_series_label(processor: str, n_cores: int, *, multi_core: bool) -> str:
    """Format a benchmark series label, appending ``(<n_cores>C)`` during multi-core sweeps."""
    if multi_core and is_mpi_processor(processor):
        return f"{processor} ({n_cores}C)"
    return processor


def build_series_palette(labels: list[str]) -> dict[str, tuple[str, str]]:
    """
    Build a ``label -> (color, marker)`` mapping that preserves canonical ``PALETTE``
    styles for single-core runs while giving distinct styles to multi-core series.
    """
    resolved: dict[str, tuple[str, str]] = {}
    sweep_idx = 0
    for label in labels:
        if label in PALETTE:
            resolved[label] = PALETTE[label]
        else:
            resolved[label] = _SWEEP_STYLE_CYCLE[sweep_idx % len(_SWEEP_STYLE_CYCLE)]
            sweep_idx += 1
    return resolved


def is_gpu_processor(processor: str) -> bool:
    """Return True if *processor* targets a GPU backend."""
    return processor.startswith("gpu")


def is_mpi_processor(processor: str) -> bool:
    """Return True if *processor* is an mpi4py distributed CPU solver."""
    return processor.startswith("cpu-mpi-")


def is_serial_cpu_processor(processor: str) -> bool:
    """Return True if *processor* is a non-MPI, non-GPU CPU solver."""
    return (not is_gpu_processor(processor)) and (not is_mpi_processor(processor))


def _mpi_env_rank_size() -> tuple[int, int] | None:
    """
    Return ``(rank, size)`` if running inside a multi-rank MPI launcher,
    or ``None`` if running as a normal standalone process.
    """
    mpi_size_vars = (
        "OMPI_COMM_WORLD_SIZE",
        "PMI_SIZE",
        "PMIX_SIZE",
        "MV2_COMM_WORLD_SIZE",
        "MPI_LOCALNRANKS",
        "SLURM_NTASKS",
    )
    mpi_presence_vars = ("PMI_FD", "PMI_RANK", "OMPI_COMM_WORLD_RANK", "PMIX_RANK", "HYDRA_CONTROL_FD")
    detected_size = 0
    for var in mpi_size_vars:
        val = os.environ.get(var)
        if val and val.isdigit():
            detected_size = max(detected_size, int(val))
    has_mpi_env = detected_size > 1 or any(var in os.environ for var in mpi_presence_vars)
    if not has_mpi_env:
        return None
    try:
        from mpi4py import MPI
        comm = MPI.COMM_WORLD
        size = comm.Get_size()
        if size > 1:
            return comm.Get_rank(), size
        return None
    except ImportError:
        return None


def _find_mpi_launcher() -> str | None:
    """Locate ``mpiexec`` or ``mpirun``, preferring the current Python env's bin dir."""
    env_bin = Path(sys.executable).resolve().parent
    search_path = f"{env_bin}{os.pathsep}{os.environ.get('PATH', '')}"
    for candidate in ("mpiexec", "mpirun"):
        found = shutil.which(candidate, path=search_path)
        if found:
            return found
    return None


def resolve_processors(requested: list[str]) -> list[str]:
    """
    Expand convenience group aliases ('all', 'cpu-all', 'cpu-mpi-all', 'gpu-all')
    into an ordered, deduplicated list of registered processor identifiers.
    """
    all_procs = ModelFactory.available_processors()
    resolved: list[str] = []
    for item in requested:
        if item == "all":
            candidates = all_procs
        elif item == "cpu-all":
            candidates = CPU_PROCESSORS
        elif item == "cpu-mpi-all":
            candidates = MPI_PROCESSORS
        elif item == "gpu-all":
            candidates = GPU_PROCESSORS
        else:
            candidates = [item]
        for proc in candidates:
            if proc not in resolved:
                resolved.append(proc)
    return resolved


def derive_suffixed_plot_path(base_plot_path: str, suffix: str) -> str:
    """Turn 'dir/complexity_scaling.png' into 'dir/complexity_scaling_<suffix>.png'."""
    root, ext = os.path.splitext(base_plot_path)
    if not ext:
        ext = ".png"
    return f"{root}_{suffix}{ext}"


def build_parser() -> argparse.ArgumentParser:
    all_procs = ModelFactory.available_processors()
    choices = [*all_procs, "all", "cpu-all", "cpu-mpi-all", "gpu-all"]
    parser = argparse.ArgumentParser(
        description="Benchmark all available CPU and GPU N-body models and verify predicted Big-O scaling.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--processor",
        nargs="+",
        choices=choices,
        default=["all"],
        help=(
            "Processor solver back-end(s) or group aliases ('all', 'cpu-all', 'cpu-mpi-all', 'gpu-all') "
            f"to benchmark (default: all registered {all_procs})."
        ),
    )
    parser.add_argument(
        "--n-cores",
        type=int,
        nargs="+",
        default=[4],
        help=(
            "One or more CPU core / MPI rank counts when benchmarking parallel or MPI solvers "
            "(e.g. --n-cores 4 8 16 32; default: 4)."
        ),
    )
    parser.add_argument(
        "--theta",
        type=float,
        default=DEFAULT_THETA,
        help=f"Barnes-Hut / FMM opening-angle threshold (default: {DEFAULT_THETA}).",
    )
    parser.add_argument(
        "--fmm-order",
        type=int,
        default=DEFAULT_FMM_ORDER,
        help=f"Multipole expansion order for FMM (default: {DEFAULT_FMM_ORDER}).",
    )
    parser.add_argument(
        "--n-tile-width",
        type=int,
        default=DEFAULT_TILE_WIDTH,
        help=f"CUDA tile width (block x-dimension) for gpu-numba solver (default: {DEFAULT_TILE_WIDTH}).",
    )
    parser.add_argument(
        "--n-block-height",
        type=int,
        default=DEFAULT_BLOCK_HEIGHT,
        help=f"CUDA block height (block y-dimension) for gpu-numba solver (default: {DEFAULT_BLOCK_HEIGHT}).",
    )
    parser.add_argument(
        "--hilbert-order",
        type=int,
        default=DEFAULT_HILBERT_ORDER,
        help=f"2D Hilbert curve order for cpu-mpi-hilbert-* solvers (default: {DEFAULT_HILBERT_ORDER}).",
    )
    parser.add_argument(
        "--hilbert-rebalance-every",
        type=int,
        default=DEFAULT_HILBERT_REBALANCE_EVERY,
        help=(
            "Recompute Hilbert curve decomposition every K timesteps "
            f"(0 disables mid-run rebalancing; default: {DEFAULT_HILBERT_REBALANCE_EVERY})."
        ),
    )
    parser.add_argument(
        "--mG",
        type=float,
        default=DEFAULT_MG,
        help=f"Gravitational parameter m*G (default: {DEFAULT_MG}).",
    )
    parser.add_argument(
        "--r0",
        type=float,
        default=DEFAULT_R0,
        help=f"Softening / minimum interaction radius (default: {DEFAULT_R0}).",
    )
    parser.add_argument(
        "--side-len",
        type=float,
        default=DEFAULT_SIDE_LEN,
        help=f"Domain side length for random initial conditions (default: {DEFAULT_SIDE_LEN}).",
    )
    parser.add_argument(
        "--n-bodies",
        type=int,
        nargs="+",
        default=DEFAULT_N_BODIES,
        help=f"List of particle counts to test (default: {DEFAULT_N_BODIES}).",
    )
    parser.add_argument(
        "--gpu-n-bodies",
        type=int,
        nargs="+",
        default=None,
        help="Optional separate list of particle counts for GPU solvers (defaults to --n-bodies).",
    )
    parser.add_argument(
        "--n-timesteps",
        type=int,
        default=DEFAULT_TIMESTEPS,
        help=f"Number of timesteps per run (default: {DEFAULT_TIMESTEPS}).",
    )
    parser.add_argument(
        "--dt",
        type=float,
        default=DEFAULT_DT,
        help=f"Integrator timestep (default: {DEFAULT_DT}).",
    )
    parser.add_argument(
        "--repeats",
        type=int,
        default=DEFAULT_REPEATS,
        help=f"Number of repetitions per N value for statistical averaging (default: {DEFAULT_REPEATS}).",
    )
    parser.add_argument(
        "--warmup",
        type=int,
        default=DEFAULT_WARMUP,
        help=f"Number of warmup runs per N value before recording times (default: {DEFAULT_WARMUP}).",
    )
    parser.add_argument(
        "--plot-serial",
        type=str,
        default=None,
        metavar="DIR",
        help=(
            "Output directory for standalone 16:9 PowerPoint-slide plots "
            "(lin-lin & log-log, no subplots) of serial CPU solvers."
        ),
    )
    parser.add_argument(
        "--plot-mpi",
        type=str,
        default=None,
        metavar="DIR",
        help=(
            "Output directory for standalone 16:9 PowerPoint-slide plots "
            "(lin-lin & log-log, no subplots) of MPI CPU solvers."
        ),
    )
    parser.add_argument(
        "--plot-gpu",
        "--plot-pgu",
        dest="plot_gpu",
        type=str,
        default=None,
        metavar="DIR",
        help=(
            "Output directory for standalone 16:9 PowerPoint-slide plots "
            "(lin-lin & log-log, no subplots) of GPU solvers."
        ),
    )
    parser.add_argument(
        "--output-plot",
        type=str,
        default=None,
        help=(
            "Legacy path for the combined 2x2 benchmark plot "
            "(default when --plot-serial/--plot-mpi/--plot-gpu are omitted: "
            "benchmarks/complexity_scaling.png)."
        ),
    )
    parser.add_argument(
        "--output-gpu-plot",
        type=str,
        default=None,
        help=(
            "Path for the separate GPU-only benchmark plot "
            "(default: <output-plot-stem>_gpu.png, e.g. benchmarks/complexity_scaling_gpu.png)."
        ),
    )
    parser.add_argument(
        "--output-cpu-plot",
        type=str,
        default=None,
        help=(
            "Path for the separate CPU-only benchmark plot when both CPU and GPU solvers run "
            "(default: <output-plot-stem>_cpu.png, e.g. benchmarks/complexity_scaling_cpu.png)."
        ),
    )
    parser.add_argument(
        "--output-mpi-plot",
        type=str,
        default=None,
        help=(
            "Path for the separate MPI-only benchmark plot when MPI and non-MPI solvers run "
            "(default: <output-plot-stem>_mpi.png, e.g. benchmarks/complexity_scaling_mpi.png)."
        ),
    )
    parser.add_argument(
        "--output-roofline-plot",
        type=str,
        default=None,
        help=(
            "Path for the Roofline model plot "
            "(default: <output-plot-stem>_roofline.png, e.g. benchmarks/complexity_scaling_roofline.png)."
        ),
    )
    parser.add_argument(
        "--roofline-peak-gflops",
        type=float,
        default=None,
        help="Optional override for probed CPU FP64 peak compute ceiling (GFLOP/s).",
    )
    parser.add_argument(
        "--roofline-cpu-fp32-gflops",
        type=float,
        default=None,
        help="Optional override for probed CPU FP32 peak compute ceiling (GFLOP/s).",
    )
    parser.add_argument(
        "--roofline-bw-gbs",
        type=float,
        default=None,
        help="Optional override for probed CPU DRAM memory bandwidth ceiling (GB/s).",
    )
    parser.add_argument(
        "--roofline-gpu-peak-gflops",
        type=float,
        default=None,
        help="Optional override for probed GPU FP32 peak compute ceiling (GFLOP/s).",
    )
    parser.add_argument(
        "--roofline-gpu-bw-gbs",
        type=float,
        default=None,
        help="Optional override for probed GPU VRAM memory bandwidth ceiling (GB/s).",
    )
    parser.add_argument(
        "--output-data",
        type=str,
        default="benchmarks/scaling_data.csv",
        help="Path where CSV benchmark results will be saved (default: benchmarks/scaling_data.csv).",
    )
    parser.add_argument(
        "--save",
        action="store_true",
        help="Save simulation trajectory (.npy) for every timed benchmark run using a descriptive run filename.",
    )
    parser.add_argument(
        "--save-dir",
        type=str,
        default="results",
        help="Directory where simulation .npy files are saved when --save is set (default: results).",
    )
    parser.add_argument("--_mpi-worker", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--_mpi-worker-out", type=str, default=None, help=argparse.SUPPRESS)
    parser.add_argument("--_run-timestamp", type=str, default=None, help=argparse.SUPPRESS)
    return parser


def _make_model(processor: str, n_bodies: int, args: argparse.Namespace):
    n_cores_val = normalize_n_cores(getattr(args, "n_cores", 4))[0]
    model_args = argparse.Namespace(
        processor=processor,
        initial_condition=None,
        n_bodies=n_bodies,
        dt=args.dt,
        n_timesteps=args.n_timesteps,
        n_cores=n_cores_val,
        theta=args.theta,
        fmm_order=args.fmm_order,
        mG=args.mG,
        r0=args.r0,
        side_len=args.side_len,
        n_tile_width=args.n_tile_width,
        n_block_height=args.n_block_height,
        hilbert_order=getattr(args, "hilbert_order", DEFAULT_HILBERT_ORDER),
        hilbert_rebalance_every=getattr(
            args, "hilbert_rebalance_every", DEFAULT_HILBERT_REBALANCE_EVERY
        ),
    )
    return ModelFactory.from_args(model_args)


def _gpu_sync_and_reset_memory(processor: str) -> None:
    """Synchronize GPU queues and clear allocator caches before a timed run."""
    if processor.startswith("gpu-pytorch"):
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.synchronize()
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats()
        except Exception:
            pass
    elif processor == "gpu-numba":
        try:
            from numba import cuda
            if cuda.is_available():
                cuda.synchronize()
        except Exception:
            pass


def _gpu_finish_and_read_peak_mb(processor: str, n_bodies: int, n_timesteps: int) -> float:
    """Synchronize GPU and return peak GPU VRAM allocated (MB) for the run."""
    if processor.startswith("gpu-pytorch"):
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.synchronize()
                return float(torch.cuda.max_memory_allocated() / (1024 * 1024))
        except Exception:
            return 0.0
    elif processor == "gpu-numba":
        try:
            from numba import cuda
            if cuda.is_available():
                cuda.synchronize()
                # GPUNumbaModel allocates Pos_GPU and Vel_GPU of shape (T+1, 2, N) float32
                est_bytes = 2 * (n_timesteps + 1) * 2 * n_bodies * 4
                return float(est_bytes / (1024 * 1024))
        except Exception:
            return 0.0
    return 0.0


def _is_cuda_oom(exc: BaseException) -> bool:
    msg = str(exc).lower()
    if "out of memory" in msg or "cuda_error_out_of_memory" in msg:
        return True
    try:
        import torch
        if isinstance(exc, getattr(torch.cuda, "OutOfMemoryError", ())):
            return True
    except Exception:
        pass
    return False


def build_run_filename(
    processor: str,
    n_bodies: int,
    n_timesteps: int,
    dt: float,
    repeat_idx: int,
    run_timestamp: str,
    *,
    mpi_ranks: int | None = None,
) -> str:
    """Build a descriptive ``.npy`` filename identifying an exact benchmark run."""
    parts = [processor]
    if is_mpi_processor(processor) and mpi_ranks is not None:
        parts.append(f"ranks{mpi_ranks}")
    parts.extend([
        f"N{n_bodies}",
        f"T{n_timesteps}",
        f"dt{dt:g}",
        f"rep{repeat_idx}",
        run_timestamp,
    ])
    return "_".join(parts) + ".npy"


def _evaluate_once(
    processor: str,
    n_bodies: int,
    args: argparse.Namespace,
    *,
    save_dir: str | None = None,
    save_filename: str | None = None,
    save_on_root: bool = True,
) -> dict:
    """Run a single model evaluation with proper GPU synchronization and VRAM tracking."""
    gpu = is_gpu_processor(processor)
    if gpu:
        _gpu_sync_and_reset_memory(processor)

    model = _make_model(processor, n_bodies, args)
    stats = model.evaluate(save=False, verbose=False)

    if gpu:
        stats["peak_gpu_mem_mb"] = _gpu_finish_and_read_peak_mb(
            processor, n_bodies, args.n_timesteps
        )
    else:
        stats["peak_gpu_mem_mb"] = 0.0

    if save_dir is not None and save_filename is not None and save_on_root:
        stats["saved_file"] = model.save(
            directory=save_dir, filename=save_filename, verbose=False
        )

    return stats


def _print_processor_header(
    processor: str,
    device_label: str,
    expected_big_o: str,
    n_list: list[int],
    args: argparse.Namespace,
    *,
    mpi_ranks: int | None = None,
) -> str:
    gpu = is_gpu_processor(processor)
    print("\n" + "=" * 96)
    print(f" Starting N-Body Scaling Benchmark  [{processor}] ({device_label}, Predicted: {expected_big_o})")
    print(f" Particle counts (N) : {n_list}")
    print(f" Timesteps (T)       : {args.n_timesteps} (dt = {args.dt})")
    if mpi_ranks is not None:
        print(f" MPI ranks           : {mpi_ranks}")
    if processor in (
        "cpu-serial-barnes-hutt",
        "cpu-serial-barnes-hutt-fp32",
        "cpu-serial-fmm",
        "cpu-serial-fmm-fp32",
        "cpu-numba-barnes-hutt",
        "cpu-numba-barnes-hutt-fp32",
        "cpu-numba-fmm",
        "cpu-numba-fmm-fp32",
    ):
        print(f" Opening angle theta : {args.theta}")
    if processor in (
        "cpu-serial-fmm",
        "cpu-serial-fmm-fp32",
        "cpu-numba-fmm",
        "cpu-numba-fmm-fp32",
    ):
        print(f" FMM expansion order : {args.fmm_order}")
    if processor in ("cpu-mpi-hilbert-full", "cpu-mpi-hilbert-symmetric"):
        print(
            f" Hilbert settings    : order={args.hilbert_order}, "
            f"rebalance_every={args.hilbert_rebalance_every}"
        )
    if processor == "gpu-numba":
        print(f" CUDA tile / block   : tile_width={args.n_tile_width}, block_height={args.n_block_height}")
    print(f" Repetitions per N   : {args.repeats} (warmup = {args.warmup})")
    print("=" * 96 + "\n")

    mem_col = "GPU VRAM (MB)" if gpu else "Peak Heap (MB)"
    header = (
        f"{'N':>6} | {'Wall Time (s)':>14} | {'Std (s)':>9} | "
        f"{'Time/Step (ms)':>14} | {mem_col:>14} | {'Pairs/s (M)':>12} | "
        f"{'GFLOP/s':>9} | {'Op.Int.':>8}"
    )
    print(header)
    print("─" * len(header))
    return header


def _print_result_row(entry: dict, gpu: bool) -> None:
    mem_val = entry["peak_gpu_mem_mb"] if gpu else entry["peak_heap_mb"]
    gflops_val = float(entry.get("attained_gflops", 0.0))
    oi_val = float(entry.get("operational_intensity", 0.0))
    print(
        f"{entry['n_bodies']:6d} | "
        f"{entry['wall_mean_s']:14.4f} | "
        f"{entry['wall_std_s']:9.4f} | "
        f"{entry['step_time_mean_ms']:14.3f} | "
        f"{mem_val:14.2f} | "
        f"{entry['pairs_per_s_m_mean']:12.2f} | "
        f"{gflops_val:9.3f} | "
        f"{oi_val:8.2f}"
    )


def _run_benchmark_in_process(
    processor: str,
    args: argparse.Namespace,
    *,
    quiet: bool = False,
    detected: DetectedSystem | None = None,
) -> tuple[list[dict] | None, str | None, int | None, list[str]]:
    """
    Execute the benchmark suite for a single processor in the current process
    (or active MPI communicator). Returns ``(results, skip_reason, mpi_ranks, saved_files)``.
    """
    model_cls = ModelFactory.get_model_class(processor)
    expected_big_o = getattr(model_cls, "EXPECTED_COMPLEXITY", "O(N^2)")
    gpu = is_gpu_processor(processor)
    mpi = is_mpi_processor(processor)
    n_list = args.gpu_n_bodies if (gpu and args.gpu_n_bodies is not None) else args.n_bodies

    mpi_info = _mpi_env_rank_size() if mpi else None
    is_root = (mpi_info is None) or (mpi_info[0] == 0)
    mpi_ranks = mpi_info[1] if mpi_info is not None else (1 if mpi else None)
    n_cores_val = normalize_n_cores(getattr(args, "n_cores", 4))[0]

    # Quick probe to verify the solver is implemented & required hardware/libs exist
    try:
        probe_args = argparse.Namespace(
            processor=processor,
            initial_condition=None,
            n_bodies=min(10, n_list[0]),
            dt=args.dt,
            n_timesteps=1,
            n_cores=n_cores_val,
            theta=args.theta,
            fmm_order=args.fmm_order,
            mG=args.mG,
            r0=args.r0,
            side_len=args.side_len,
            n_tile_width=args.n_tile_width,
            n_block_height=args.n_block_height,
            hilbert_order=getattr(args, "hilbert_order", DEFAULT_HILBERT_ORDER),
            hilbert_rebalance_every=getattr(
                args, "hilbert_rebalance_every", DEFAULT_HILBERT_REBALANCE_EVERY
            ),
        )
        probe_stats = ModelFactory.from_args(probe_args).evaluate(save=False, verbose=False)
        if mpi and "mpi_ranks" in probe_stats:
            mpi_ranks = int(probe_stats["mpi_ranks"])
        if gpu:
            _gpu_sync_and_reset_memory(processor)
    except Exception as exc:
        if not quiet and is_root:
            print(f"\n[SKIPPED] {processor} ({model_cls.__name__}): {exc}")
        return None, str(exc), mpi_ranks, []

    device_label = "GPU" if gpu else "CPU"
    results: list[dict] = []
    saved_files: list[str] = []
    save_enabled = bool(getattr(args, "save", False))
    save_dir = getattr(args, "save_dir", "results")
    run_timestamp = getattr(args, "_run_timestamp", None) or datetime.now().strftime("%Y%m%d_%H%M%S")
    header = ""
    if not quiet and is_root:
        header = _print_processor_header(
            processor, device_label, expected_big_o, n_list, args, mpi_ranks=mpi_ranks
        )

    for N in n_list:
        try:
            for _ in range(args.warmup):
                _evaluate_once(processor, N, args)

            wall_times = []
            cpu_times = []
            step_times = []
            peak_mbs = []
            gpu_mbs = []
            rss_mbs = []
            pairs_m_rates = []
            body_steps_rates = []

            for rep_idx in range(1, args.repeats + 1):
                save_filename = (
                    build_run_filename(
                        processor,
                        N,
                        args.n_timesteps,
                        args.dt,
                        rep_idx,
                        run_timestamp,
                        mpi_ranks=mpi_ranks,
                    )
                    if save_enabled
                    else None
                )
                stats = _evaluate_once(
                    processor,
                    N,
                    args,
                    save_dir=save_dir if save_enabled else None,
                    save_filename=save_filename,
                    save_on_root=is_root,
                )
                if "saved_file" in stats:
                    saved_files.append(str(stats["saved_file"]))
                wall_times.append(stats["wall_time_s"])
                cpu_times.append(stats["cpu_time_s"])
                step_times.append(stats["time_per_step_ms"])
                peak_mbs.append(stats["peak_heap_mb"])
                gpu_mbs.append(stats["peak_gpu_mem_mb"])
                rss_mbs.append(stats["rss_mb"])
                pairs_m_rates.append(stats["interactions_per_sec"] / 1e6)
                body_steps_rates.append(
                    (N * args.n_timesteps) / stats["wall_time_s"]
                    if stats["wall_time_s"] > 0
                    else 0.0
                )
        except Exception as exc:
            if gpu and _is_cuda_oom(exc):
                if not quiet and is_root:
                    print(f"{N:6d} | [OOM] Stopping {processor} sweep: GPU memory exhausted.")
                _gpu_sync_and_reset_memory(processor)
                break
            raise

        entry = {
            "processor": processor,
            "device": device_label,
            "expected_big_o": expected_big_o,
            "n_bodies": N,
            "wall_mean_s": float(np.mean(wall_times)),
            "wall_std_s": float(np.std(wall_times)),
            "cpu_mean_s": float(np.mean(cpu_times)),
            "step_time_mean_ms": float(np.mean(step_times)),
            "step_time_std_ms": float(np.std(step_times)),
            "peak_heap_mb": float(np.mean(peak_mbs)),
            "peak_gpu_mem_mb": float(np.mean(gpu_mbs)),
            "rss_mb": float(np.mean(rss_mbs)),
            "pairs_per_s_m_mean": float(np.mean(pairs_m_rates)),
            "pairs_per_s_m_std": float(np.std(pairs_m_rates)),
            "body_steps_per_s_mean": float(np.mean(body_steps_rates)),
            "body_steps_per_s_std": float(np.std(body_steps_rates)),
            "mpi_ranks": int(mpi_ranks) if mpi_ranks is not None else 1,
        }
        active_sys = detected or _resolve_detected_system(args)
        enrich_entry_with_roofline(
            entry,
            active_sys,
            n_timesteps=args.n_timesteps,
            n_cores=n_cores_val,
            mpi_ranks=mpi_ranks,
            theta=args.theta,
            fmm_order=args.fmm_order,
            gpu_tile_width=args.n_tile_width,
        )
        results.append(entry)

        if not quiet and is_root:
            _print_result_row(entry, gpu)

    if not quiet and is_root:
        print("─" * len(header) + "\n")
        for path in saved_files:
            print(f"Results saved → {path}")
        if saved_files:
            print()
    return (results if results else None), None, mpi_ranks, saved_files


def _run_mpi_worker(processor: str, args: argparse.Namespace) -> None:
    """Internal MPI worker entry point launched via mpiexec/mpirun by bench.py."""
    worker_sys = _resolve_detected_system(args, processors=[processor], run_probe=False)
    results, skip_reason, mpi_ranks, saved_files = _run_benchmark_in_process(
        processor, args, quiet=True, detected=worker_sys
    )
    is_root = True
    try:
        from mpi4py import MPI
        comm = MPI.COMM_WORLD
        is_root = comm.Get_rank() == 0
        if mpi_ranks is None:
            mpi_ranks = comm.Get_size()
    except ImportError:
        pass
    if is_root and args._mpi_worker_out:
        payload = {
            "status": "ok" if results is not None else "skipped",
            "results": results,
            "error": skip_reason,
            "mpi_ranks": mpi_ranks,
            "saved_files": saved_files,
        }
        with open(args._mpi_worker_out, "w", encoding="utf-8") as f:
            json.dump(payload, f)


def _resolve_detected_system(
    args: argparse.Namespace,
    *,
    processors: list[str] | None = None,
    run_probe: bool = True,
) -> DetectedSystem:
    if processors is not None:
        probe_cpu = any(not is_gpu_processor(p) for p in processors)
        probe_gpu = any(is_gpu_processor(p) for p in processors)
    else:
        probe_cpu = True
        probe_gpu = True

    return detect_system_profile(
        probe_cpu=probe_cpu,
        probe_gpu=probe_gpu,
        run_probe=run_probe,
        peak_cpu_fp64_gflops_override=getattr(args, "roofline_peak_gflops", None),
        peak_cpu_fp32_gflops_override=getattr(args, "roofline_cpu_fp32_gflops", None),
        peak_cpu_bw_gbs_override=getattr(args, "roofline_bw_gbs", None),
        peak_gpu_fp32_gflops_override=getattr(args, "roofline_gpu_peak_gflops", None),
        peak_gpu_bw_gbs_override=getattr(args, "roofline_gpu_bw_gbs", None),
    )


def _run_mpi_benchmark_subprocess(
    processor: str,
    args: argparse.Namespace,
    launcher: str,
    *,
    detected: DetectedSystem | None = None,
) -> list[dict] | None:
    """Launch an MPI benchmark worker under mpiexec/mpirun for multi-rank timing."""
    model_cls = ModelFactory.get_model_class(processor)
    expected_big_o = getattr(model_cls, "EXPECTED_COMPLEXITY", "O(N^2)")
    n_ranks = normalize_n_cores(getattr(args, "n_cores", 4))[0]

    with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as tmp:
        out_path = tmp.name

    base_worker_args = [
        sys.executable,
        str(Path(__file__).resolve()),
        "--_mpi-worker",
        "--_mpi-worker-out",
        out_path,
        "--processor",
        processor,
        "--n-cores",
        str(n_ranks),
        "--n-bodies",
        *[str(n) for n in args.n_bodies],
        "--n-timesteps",
        str(args.n_timesteps),
        "--dt",
        str(args.dt),
        "--mG",
        str(args.mG),
        "--r0",
        str(args.r0),
        "--side-len",
        str(args.side_len),
        "--repeats",
        str(args.repeats),
        "--warmup",
        str(args.warmup),
        "--hilbert-order",
        str(getattr(args, "hilbert_order", DEFAULT_HILBERT_ORDER)),
        "--hilbert-rebalance-every",
        str(getattr(args, "hilbert_rebalance_every", DEFAULT_HILBERT_REBALANCE_EVERY)),
    ]
    run_timestamp = getattr(args, "_run_timestamp", None)
    if run_timestamp:
        base_worker_args.extend(["--_run-timestamp", str(run_timestamp)])
    if getattr(args, "save", False):
        base_worker_args.extend(["--save", "--save-dir", str(getattr(args, "save_dir", "results"))])

    env = os.environ.copy()
    env_bin = Path(sys.executable).resolve().parent
    env["PATH"] = f"{env_bin}{os.pathsep}{env.get('PATH', '')}"
    if n_ranks > 1:
        for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
            env.setdefault(var, "1")

    try:
        last_res = None
        for extra in ([], ["--oversubscribe"]):
            cmd = [launcher, *extra, "-n", str(n_ranks), *base_worker_args]
            last_res = subprocess.run(cmd, env=env, capture_output=True, text=True)
            if last_res.returncode == 0 and os.path.isfile(out_path) and os.path.getsize(out_path) > 0:
                break
            err_lower = (last_res.stderr or "").lower()
            if "not enough slots" not in err_lower and "oversubscribe" not in err_lower:
                break

        if not (last_res and last_res.returncode == 0 and os.path.getsize(out_path) > 0):
            err_msg = (last_res.stderr.strip() if last_res else "MPI worker failed")
            print(f"\n[SKIPPED] {processor} ({model_cls.__name__}): {err_msg}")
            return None

        with open(out_path, "r", encoding="utf-8") as f:
            payload = json.load(f)

        if payload.get("status") != "ok" or not payload.get("results"):
            print(
                f"\n[SKIPPED] {processor} ({model_cls.__name__}): "
                f"{payload.get('error') or 'no results'}"
            )
            return None

        results = payload["results"]
        mpi_ranks = payload.get("mpi_ranks") or n_ranks
        active_sys = detected or _resolve_detected_system(args)
        for entry in results:
            entry["mpi_ranks"] = int(mpi_ranks)
            enrich_entry_with_roofline(
                entry,
                active_sys,
                n_timesteps=args.n_timesteps,
                n_cores=n_ranks,
                mpi_ranks=mpi_ranks,
                theta=args.theta,
                fmm_order=args.fmm_order,
                gpu_tile_width=args.n_tile_width,
            )
        header = _print_processor_header(
            processor, "CPU", expected_big_o, args.n_bodies, args, mpi_ranks=mpi_ranks
        )
        for entry in results:
            _print_result_row(entry, gpu=False)
        print("─" * len(header) + "\n")
        saved_files = payload.get("saved_files") or []
        for path in saved_files:
            print(f"Results saved → {path}")
        if saved_files:
            print()
        return results
    finally:
        if os.path.exists(out_path):
            os.remove(out_path)


def run_benchmark_for_processor(
    processor: str,
    args: argparse.Namespace,
    *,
    detected: DetectedSystem | None = None,
) -> list[dict] | None:
    """
    Execute the benchmark suite for a single processor across all requested N.
    Returns None if the required hardware or runtime backend is unavailable.
    """
    active_sys = detected or _resolve_detected_system(args)
    n_cores_val = normalize_n_cores(getattr(args, "n_cores", 4))[0]
    if (
        is_mpi_processor(processor)
        and _mpi_env_rank_size() is None
        and n_cores_val > 1
    ):
        launcher = _find_mpi_launcher()
        if launcher is not None:
            return _run_mpi_benchmark_subprocess(
                processor, args, launcher, detected=active_sys
            )

    results, _, _, _ = _run_benchmark_in_process(
        processor, args, quiet=False, detected=active_sys
    )
    return results


def _theoretical_basis(N_arr: np.ndarray, expected_big_o: str) -> tuple[np.ndarray, str]:
    """Return theoretical complexity basis f(N) and LaTeX label for a given Big-O string."""
    if expected_big_o == "O(N)":
        return N_arr, r"\mathcal{O}(N)"
    if expected_big_o == "O(N log N)":
        return N_arr * np.log2(N_arr), r"\mathcal{O}(N \log N)"
    return N_arr ** 2, r"\mathcal{O}(N^2)"


def analyze_complexity(processor: str, results: list[dict]) -> dict:
    """
    Fit empirical power law T(N) = a * N^b and check whether it matches the model's
    predicted Big-O complexity over the tested particle counts.
    """
    base_proc = (
        str(results[0]["processor"])
        if (results and "processor" in results[0])
        else processor
    )
    model_cls = ModelFactory.get_model_class(base_proc)
    expected_big_o = getattr(model_cls, "EXPECTED_COMPLEXITY", "O(N^2)")

    N_arr = np.array([r["n_bodies"] for r in results], dtype=float)
    T_arr = np.array([r["wall_mean_s"] for r in results], dtype=float)
    basis, theor_tex = _theoretical_basis(N_arr, expected_big_o)

    if len(N_arr) < 2:
        b_empirical = 0.0
        a_empirical = float(T_arr[0]) if len(T_arr) else 0.0
        expected_slope = 2.0 if expected_big_o == "O(N^2)" else (1.0 if expected_big_o == "O(N)" else 1.15)
        c_theoretical = float(T_arr[0] / basis[0]) if len(T_arr) and basis[0] > 0 else 0.0
        return {
            "processor": processor,
            "device": "GPU" if is_gpu_processor(processor) else "CPU",
            "expected_big_o": expected_big_o,
            "theor_tex": theor_tex,
            "N_arr": N_arr,
            "T_arr": T_arr,
            "b_empirical": b_empirical,
            "a_empirical": a_empirical,
            "r2_empirical": 1.0,
            "r2_log": 1.0,
            "expected_slope": expected_slope,
            "c_theoretical": c_theoretical,
            "r2_theoretical": 1.0,
            "slope_err": abs(b_empirical - expected_slope),
            "passed": False,
        }

    log_N = np.log(N_arr)
    log_T = np.log(np.maximum(T_arr, 1e-12))

    coeffs = np.polyfit(log_N, log_T, 1)
    b_empirical = float(coeffs[0])
    a_empirical = float(np.exp(coeffs[1]))

    T_fit_empirical = a_empirical * (N_arr ** b_empirical)
    ss_tot = float(np.sum((T_arr - np.mean(T_arr)) ** 2))
    ss_res_empirical = float(np.sum((T_arr - T_fit_empirical) ** 2))
    r2_empirical = 1.0 - (ss_res_empirical / ss_tot) if ss_tot > 0 else 1.0

    expected_slope = float(np.polyfit(log_N, np.log(basis), 1)[0])

    c_theoretical = float(np.sum(T_arr * basis) / np.sum(basis ** 2))
    T_fit_theoretical = c_theoretical * basis
    ss_res_theor = float(np.sum((T_arr - T_fit_theoretical) ** 2))
    r2_theoretical = 1.0 - (ss_res_theor / ss_tot) if ss_tot > 0 else 1.0

    T_fit_log = coeffs[0] * log_N + coeffs[1]
    ss_tot_log = float(np.sum((log_T - np.mean(log_T)) ** 2))
    ss_res_log = float(np.sum((log_T - T_fit_log) ** 2))
    r2_log = 1.0 - (ss_res_log / ss_tot_log) if ss_tot_log > 0 else 1.0

    slope_err = abs(b_empirical - expected_slope)
    passed = (slope_err <= SLOPE_TOLERANCE) and (r2_theoretical >= MIN_THEORY_R2) and (r2_log >= 0.90)

    return {
        "processor": processor,
        "device": "GPU" if is_gpu_processor(processor) else "CPU",
        "expected_big_o": expected_big_o,
        "theor_tex": theor_tex,
        "N_arr": N_arr,
        "T_arr": T_arr,
        "b_empirical": b_empirical,
        "a_empirical": a_empirical,
        "r2_empirical": r2_empirical,
        "r2_log": r2_log,
        "expected_slope": expected_slope,
        "c_theoretical": c_theoretical,
        "r2_theoretical": r2_theoretical,
        "slope_err": slope_err,
        "passed": passed,
    }


def print_big_o_verification_summary(analyses_by_proc: dict[str, dict]) -> None:
    """Print an overall Big-O verification summary across all benchmarked models."""
    print("=" * 109)
    print(" Big-O Complexity Verification Summary")
    print("=" * 109)
    header = (
        f"{'Processor':<34} | {'Dev':<3} | {'Predicted':<11} | {'Exp. Slope':>10} | "
        f"{'Meas. Slope':>11} | {'Theory R²':>9} | {'Status'}"
    )
    print(header)
    print("─" * len(header))
    for proc, a in analyses_by_proc.items():
        status = "PASS" if a["passed"] else "FAIL"
        print(
            f"{proc:<34} | {a['device']:<3} | {a['expected_big_o']:<11} | {a['expected_slope']:>10.2f} | "
            f"{a['b_empirical']:>11.2f} | {a['r2_theoretical']:>9.4f} | {status}"
        )
    print("=" * 109 + "\n")


def save_csv_data(all_results: list[dict], filepath: str) -> None:
    """Save benchmark and Roofline metrics to a CSV file."""
    os.makedirs(os.path.dirname(filepath) or ".", exist_ok=True)
    fields = [
        "processor",
        "device",
        "mpi_ranks",
        "expected_big_o",
        "n_bodies",
        "wall_mean_s",
        "wall_std_s",
        "cpu_mean_s",
        "step_time_mean_ms",
        "step_time_std_ms",
        "peak_heap_mb",
        "peak_gpu_mem_mb",
        "rss_mb",
        "pairs_per_s_m_mean",
        "pairs_per_s_m_std",
        "body_steps_per_s_mean",
        "body_steps_per_s_std",
        "system_id",
        "cpu_model",
        "gpu_model",
        "precision",
        "operational_intensity",
        "attained_gflops",
        "attained_bw_gbs",
        "roofline_ceiling_gflops",
        "roofline_pct",
        "roofline_bound",
    ]
    with open(filepath, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(all_results)
    print(f"Benchmark CSV data saved → {filepath}")


def plot_benchmark_results(
    results_by_proc: dict[str, list[dict]],
    analyses_by_proc: dict[str, dict],
    n_timesteps: int,
    dt: float,
    output_path: str,
    *,
    title_prefix: str = "N-Body Simulation Complexity & Big-O Verification",
    gpu_mode: bool = False,
    detected: DetectedSystem | None = None,
    plot_scope: str = "all",
    palette: dict[str, tuple[str, str]] | None = None,
) -> None:
    """
    Generate a 4-panel visualization comparing time complexity and performance.

    When ``gpu_mode=True``, tailors the 4th panel to GPU pairwise throughput
    (M pairs/s) and annotates peak GPU VRAM in the legend, avoiding the
    scale-compression caused by mixing slow CPU solvers with fast GPU solvers.
    """
    if not results_by_proc:
        return

    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    active_palette = palette if palette is not None else build_series_palette(list(results_by_proc.keys()))

    plt.style.use(
        "seaborn-v0_8-darkgrid"
        if "seaborn-v0_8-darkgrid" in plt.style.available
        else "default"
    )
    fig, axes = plt.subplots(2, 2, figsize=(16, 10.5))
    proc_title = " vs. ".join(results_by_proc.keys())
    hw_suffix = f"  |  {detected.hardware_label(scope=plot_scope)}" if detected is not None else ""
    fig.suptitle(
        f"{title_prefix}\n[{proc_title}] — T = {n_timesteps} steps, dt = {dt}{hw_suffix}",
        fontsize=12.5,
        fontweight="bold",
        y=0.98,
    )

    ax1, ax2 = axes[0, 0], axes[0, 1]
    ax3, ax4 = axes[1, 0], axes[1, 1]

    for proc, results in results_by_proc.items():
        analysis = analyses_by_proc[proc]
        color, marker = active_palette.get(proc, ("#34495e", "o"))

        N = analysis["N_arr"]
        T_mean = analysis["T_arr"]
        T_std = np.array([r["wall_std_s"] for r in results])
        b_emp = analysis["b_empirical"]
        a_emp = analysis["a_empirical"]
        r2_emp = analysis["r2_empirical"]
        c_theor = analysis["c_theoretical"]
        theor_tex = analysis["theor_tex"]
        status = "PASS" if analysis["passed"] else "FAIL"

        peak_heap = np.array([r["peak_heap_mb"] for r in results])
        peak_vram = np.array([r.get("peak_gpu_mem_mb", 0.0) for r in results])
        step_ms = np.array([r["step_time_mean_ms"] for r in results])
        step_std = np.array([r["step_time_std_ms"] for r in results])
        pairs_m = np.array([r.get("pairs_per_s_m_mean", 0.0) for r in results])
        pairs_m_std = np.array([r.get("pairs_per_s_m_std", 0.0) for r in results])

        has_fit = len(N) >= 2
        if has_fit:
            N_dense = np.linspace(N.min(), N.max(), 200)
            T_dense_emp = a_emp * (N_dense ** b_emp)
            basis_dense, _ = _theoretical_basis(N_dense, analysis["expected_big_o"])
            T_dense_theor = c_theor * basis_dense

        # Panel 1: Linear execution time
        ax1.errorbar(
            N, T_mean, yerr=T_std, fmt=marker, color=color,
            capsize=4, label=f"{proc} (measured)", zorder=4,
        )
        if has_fit:
            ax1.plot(
                N_dense, T_dense_emp, "-", color=color, lw=2.0, alpha=0.85,
                label=f"{proc} fit: $\\mathcal{{O}}(N^{{{b_emp:.2f}}})$ ($R^2={r2_emp:.3f}$)",
            )
            ax1.plot(
                N_dense, T_dense_theor, "--", color=color, lw=1.3, alpha=0.55,
                label=f"{proc} theory: ${theor_tex}$ [{status}]",
            )

        # Panel 2: Log-Log scaling
        ax2.errorbar(
            N, T_mean, yerr=T_std, fmt=marker, color=color, capsize=4, zorder=4,
            label=f"{proc}: meas $b={b_emp:.2f}$ vs exp ${analysis['expected_slope']:.2f}$ [{status}]",
        )
        if has_fit:
            ax2.plot(N_dense, T_dense_emp, "-", color=color, lw=2.0, alpha=0.85)
            ax2.plot(N_dense, T_dense_theor, "--", color=color, lw=1.3, alpha=0.55)

        # Panel 3: Time per step (ms)
        ax3.errorbar(
            N, step_ms, yerr=step_std, fmt=f"-{marker}", color=color,
            capsize=4, lw=2, markersize=6, label=proc,
        )

        # Panel 4: GPU Throughput (in GPU plot) or Peak Heap Memory (in CPU/combined plot)
        if gpu_mode:
            max_vram = float(peak_vram.max()) if len(peak_vram) else 0.0
            vram_note = f" (peak VRAM {max_vram:.1f} MB)" if max_vram > 0 else ""
            ax4.errorbar(
                N, pairs_m, yerr=pairs_m_std, fmt=f"-{marker}", color=color,
                capsize=4, lw=2, markersize=6, label=f"{proc}{vram_note}",
            )
        else:
            ax4.plot(
                N, peak_heap, f"-{marker}", color=color,
                lw=2, markersize=6, label=proc,
            )

    ax1.set_title("Execution Time Scaling (Linear Scale)", fontsize=12, fontweight="bold")
    ax1.set_xlabel("Number of Bodies (N)", fontsize=11)
    ax1.set_ylabel("Total Wall Time (s)", fontsize=11)
    ax1.legend(loc="upper left", fontsize=7.5, framealpha=0.9)
    ax1.grid(True, linestyle="--", alpha=0.6)

    ax2.set_xscale("log")
    ax2.set_yscale("log")
    ax2.set_title("Big-O Complexity Verification (Log-Log Scale)", fontsize=12, fontweight="bold")
    ax2.set_xlabel("Number of Bodies (N) [log]", fontsize=11)
    ax2.set_ylabel("Total Wall Time (s) [log]", fontsize=11)
    ax2.legend(loc="upper left", fontsize=8, framealpha=0.9)
    ax2.grid(True, which="both", linestyle="--", alpha=0.6)

    ax3.set_title("Time per Integration Step vs. Particle Count", fontsize=12, fontweight="bold")
    ax3.set_xlabel("Number of Bodies (N)", fontsize=11)
    ax3.set_ylabel("Time per Step (ms)", fontsize=11)
    if not gpu_mode and any(is_gpu_processor(p) for p in results_by_proc) and any(
        not is_gpu_processor(p) for p in results_by_proc
    ):
        # Log y-axis on combined CPU+GPU step-time plot so GPU solvers remain visible
        ax3.set_yscale("log")
        ax3.set_ylabel("Time per Step (ms) [log]", fontsize=11)
    ax3.legend(loc="upper left", fontsize=8.5, framealpha=0.9)
    ax3.grid(True, which="both", linestyle="--", alpha=0.6)

    if gpu_mode:
        ax4.set_title("GPU Pairwise Throughput vs. Particle Count", fontsize=12, fontweight="bold")
        ax4.set_xlabel("Number of Bodies (N)", fontsize=11)
        ax4.set_ylabel("Pairwise Throughput (M pairs/s)", fontsize=11)
    else:
        ax4.set_title("Peak Heap Memory Usage vs. Particle Count", fontsize=12, fontweight="bold")
        ax4.set_xlabel("Number of Bodies (N)", fontsize=11)
        ax4.set_ylabel("Peak Traced Heap (MB)", fontsize=11)
    ax4.legend(loc="upper left", fontsize=8.5, framealpha=0.9)
    ax4.grid(True, linestyle="--", alpha=0.6)

    plt.tight_layout(rect=[0, 0, 1, 0.93])
    plt.savefig(output_path, dpi=200)
    plt.close(fig)
    print(f"Benchmark plot successfully saved → {output_path}")


def _safe_log_yerr(y: np.ndarray, yerr: np.ndarray) -> np.ndarray:
    """Clip lower error bars so ``y - yerr > 0`` on logarithmic axes."""
    y_pos = np.maximum(y, 1e-9)
    lower = np.minimum(yerr, y_pos * 0.95)
    upper = yerr
    return np.vstack([lower, upper])


def plot_benchmark_slides(
    results_by_proc: dict[str, list[dict]],
    analyses_by_proc: dict[str, dict],
    n_timesteps: int,
    dt: float,
    output_dir: str,
    *,
    prefix: str,
    category_title: str,
    gpu_mode: bool,
    detected: DetectedSystem,
    plot_scope: str,
    palette: dict[str, tuple[str, str]],
    n_cores: int | None = None,
) -> list[str]:
    """
    Save every benchmark metric as its own standalone 16:9 PowerPoint-slide PNG
    (no subplots), in both ``lin_lin`` and ``log_log`` versions, inside *output_dir*.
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
    hw_tag = detected.hardware_label(scope=plot_scope)
    precisions = sorted({
        str(r.get("precision", "FP32")).upper()
        for rows in results_by_proc.values()
        for r in rows
    })
    prec_str = "/".join(precisions) if precisions else "FP32"
    subtitle = f"{hw_tag}  |  Precision: {prec_str}  |  T = {n_timesteps} steps, dt = {dt}"

    def _save_fig(fig, filename: str) -> None:
        out_path = os.path.join(output_dir, filename)
        fig.tight_layout()
        fig.savefig(out_path, dpi=SLIDE_DPI)
        plt.close(fig)
        saved_paths.append(out_path)
        print(f"Plot saved → {out_path}")

    # 1. Wall Execution Time & Big-O Scaling (lin-lin & log-log)
    for scale in ("lin_lin", "log_log"):
        is_log = scale == "log_log"
        fig, ax = plt.subplots(figsize=SLIDE_FIGSIZE)

        for proc, results in results_by_proc.items():
            analysis = analyses_by_proc[proc]
            color, marker = palette.get(proc, ("#34495e", "o"))
            N = analysis["N_arr"]
            T_mean = np.maximum(analysis["T_arr"], 1e-9) if is_log else analysis["T_arr"]
            T_std = np.array([r["wall_std_s"] for r in results], dtype=float)
            b_emp = analysis["b_empirical"]
            a_emp = analysis["a_empirical"]
            r2_emp = analysis["r2_empirical"]
            c_theor = analysis["c_theoretical"]
            theor_tex = analysis["theor_tex"]
            status = "PASS" if analysis["passed"] else "FAIL"

            yerr = _safe_log_yerr(T_mean, T_std) if is_log else T_std
            if is_log:
                pts_label = (
                    f"{proc}: meas $b={b_emp:.2f}$ vs exp "
                    f"${analysis['expected_slope']:.2f}$ [{status}]"
                )
            else:
                pts_label = f"{proc} (measured)"

            ax.errorbar(
                N,
                T_mean,
                yerr=yerr,
                fmt=marker,
                color=color,
                markersize=7.5,
                capsize=4,
                label=pts_label,
                zorder=4,
            )

            if len(N) >= 2:
                N_dense = (
                    np.logspace(np.log10(N.min()), np.log10(N.max()), 200)
                    if is_log
                    else np.linspace(N.min(), N.max(), 200)
                )
                T_dense_emp = np.maximum(a_emp * (N_dense ** b_emp), 1e-9)
                basis_dense, _ = _theoretical_basis(N_dense, analysis["expected_big_o"])
                T_dense_theor = np.maximum(c_theor * basis_dense, 1e-9)
                ax.plot(
                    N_dense,
                    T_dense_emp,
                    "-",
                    color=color,
                    lw=2.4,
                    alpha=0.85,
                    label=(
                        None
                        if is_log
                        else f"{proc} fit: $\\mathcal{{O}}(N^{{{b_emp:.2f}}})$ ($R^2={r2_emp:.3f}$)"
                    ),
                )
                ax.plot(
                    N_dense,
                    T_dense_theor,
                    "--",
                    color=color,
                    lw=1.6,
                    alpha=0.6,
                    label=None if is_log else f"{proc} theory: ${theor_tex}$ [{status}]",
                )

        if is_log:
            ax.set_xscale("log")
            ax.set_yscale("log")
        scale_tag = "Log-Log" if is_log else "Linear"
        ax.set_title(
            f"{category_title} — Execution Time & Big-O Scaling ({scale_tag})\n{subtitle}",
            fontsize=14,
            fontweight="bold",
            pad=12,
        )
        ax.set_xlabel(f"Number of Bodies (N){' [log]' if is_log else ''}", fontsize=12.5)
        ax.set_ylabel(f"Total Wall Time (s){' [log]' if is_log else ''}", fontsize=12.5)
        ax.tick_params(labelsize=11)
        ax.legend(loc="upper left", fontsize=9.5, framealpha=0.92)
        ax.grid(True, which="both" if is_log else "major", linestyle="--", alpha=0.6)
        _save_fig(fig, f"{prefix}_wall_time_{scale}.png")

    # 2. Time per Integration Step (lin-lin & log-log)
    for scale in ("lin_lin", "log_log"):
        is_log = scale == "log_log"
        fig, ax = plt.subplots(figsize=SLIDE_FIGSIZE)

        for proc, results in results_by_proc.items():
            color, marker = palette.get(proc, ("#34495e", "o"))
            N = np.array([r["n_bodies"] for r in results], dtype=float)
            step_ms = np.array([r["step_time_mean_ms"] for r in results], dtype=float)
            step_std = np.array([r["step_time_std_ms"] for r in results], dtype=float)
            if is_log:
                step_ms = np.maximum(step_ms, 1e-6)
                yerr = _safe_log_yerr(step_ms, step_std)
            else:
                yerr = step_std
            ax.errorbar(
                N,
                step_ms,
                yerr=yerr,
                fmt=f"-{marker}",
                color=color,
                lw=2.4,
                markersize=7.5,
                capsize=4,
                label=proc,
            )

        if is_log:
            ax.set_xscale("log")
            ax.set_yscale("log")
        scale_tag = "Log-Log" if is_log else "Linear"
        ax.set_title(
            f"{category_title} — Time per Integration Step ({scale_tag})\n{subtitle}",
            fontsize=14,
            fontweight="bold",
            pad=12,
        )
        ax.set_xlabel(f"Number of Bodies (N){' [log]' if is_log else ''}", fontsize=12.5)
        ax.set_ylabel(f"Time per Step (ms){' [log]' if is_log else ''}", fontsize=12.5)
        ax.tick_params(labelsize=11)
        ax.legend(loc="upper left", fontsize=10, framealpha=0.92)
        ax.grid(True, which="both" if is_log else "major", linestyle="--", alpha=0.6)
        _save_fig(fig, f"{prefix}_step_time_{scale}.png")

    # 3. Pairwise Throughput (M pairs/s) (lin-lin & log-log)
    for scale in ("lin_lin", "log_log"):
        is_log = scale == "log_log"
        fig, ax = plt.subplots(figsize=SLIDE_FIGSIZE)

        for proc, results in results_by_proc.items():
            color, marker = palette.get(proc, ("#34495e", "o"))
            N = np.array([r["n_bodies"] for r in results], dtype=float)
            pairs_m = np.array([r.get("pairs_per_s_m_mean", 0.0) for r in results], dtype=float)
            pairs_std = np.array([r.get("pairs_per_s_m_std", 0.0) for r in results], dtype=float)
            if is_log:
                pairs_m = np.maximum(pairs_m, 1e-6)
                yerr = _safe_log_yerr(pairs_m, pairs_std)
            else:
                yerr = pairs_std

            label = proc
            if gpu_mode:
                peak_vram = [r.get("peak_gpu_mem_mb", 0.0) for r in results]
                max_vram = float(max(peak_vram)) if peak_vram else 0.0
                if max_vram > 0:
                    label = f"{proc} (peak VRAM {max_vram:.1f} MB)"

            ax.errorbar(
                N,
                pairs_m,
                yerr=yerr,
                fmt=f"-{marker}",
                color=color,
                lw=2.4,
                markersize=7.5,
                capsize=4,
                label=label,
            )

        if is_log:
            ax.set_xscale("log")
            ax.set_yscale("log")
        scale_tag = "Log-Log" if is_log else "Linear"
        ax.set_title(
            f"{category_title} — Pairwise Interaction Throughput ({scale_tag})\n{subtitle}",
            fontsize=14,
            fontweight="bold",
            pad=12,
        )
        ax.set_xlabel(f"Number of Bodies (N){' [log]' if is_log else ''}", fontsize=12.5)
        ax.set_ylabel(
            f"Pairwise Throughput (M pairs/s){' [log]' if is_log else ''}",
            fontsize=12.5,
        )
        ax.tick_params(labelsize=11)
        ax.legend(loc="best", fontsize=10, framealpha=0.92)
        ax.grid(True, which="both" if is_log else "major", linestyle="--", alpha=0.6)
        _save_fig(fig, f"{prefix}_throughput_pairs_{scale}.png")

    # 4. Memory Usage: GPU VRAM (gpu) or Peak Traced Heap (serial/mpi) (lin-lin & log-log)
    mem_key = "peak_gpu_mem_mb" if gpu_mode else "peak_heap_mb"
    mem_file_stem = f"{prefix}_memory_vram" if gpu_mode else f"{prefix}_memory_heap"
    mem_title = "Peak GPU VRAM Usage" if gpu_mode else "Peak Traced Heap Memory Usage"
    mem_ylabel = "Peak GPU VRAM (MB)" if gpu_mode else "Peak Traced Heap (MB)"

    for scale in ("lin_lin", "log_log"):
        is_log = scale == "log_log"
        fig, ax = plt.subplots(figsize=SLIDE_FIGSIZE)

        for proc, results in results_by_proc.items():
            color, marker = palette.get(proc, ("#34495e", "o"))
            N = np.array([r["n_bodies"] for r in results], dtype=float)
            mem_vals = np.array([r.get(mem_key, 0.0) for r in results], dtype=float)
            if is_log:
                mem_vals = np.maximum(mem_vals, 1e-4)
            ax.plot(
                N,
                mem_vals,
                f"-{marker}",
                color=color,
                lw=2.4,
                markersize=7.5,
                label=proc,
            )

        if is_log:
            ax.set_xscale("log")
            ax.set_yscale("log")
        scale_tag = "Log-Log" if is_log else "Linear"
        ax.set_title(
            f"{category_title} — {mem_title} ({scale_tag})\n{subtitle}",
            fontsize=14,
            fontweight="bold",
            pad=12,
        )
        ax.set_xlabel(f"Number of Bodies (N){' [log]' if is_log else ''}", fontsize=12.5)
        ax.set_ylabel(f"{mem_ylabel}{' [log]' if is_log else ''}", fontsize=12.5)
        ax.tick_params(labelsize=11)
        ax.legend(loc="upper left", fontsize=10, framealpha=0.92)
        ax.grid(True, which="both" if is_log else "major", linestyle="--", alpha=0.6)
        _save_fig(fig, f"{mem_file_stem}_{scale}.png")

    # 5. MPI Strong Scaling Speedup vs. Ranks (when >= 2 core counts were tested for an MPI solver)
    if prefix == "mpi":
        by_base_proc: dict[str, dict[int, list[dict]]] = {}
        for results in results_by_proc.values():
            if not results:
                continue
            base_p = str(results[0]["processor"])
            ranks = int(results[0].get("mpi_ranks", 1))
            by_base_proc.setdefault(base_p, {})[ranks] = results

        multi_rank_solvers = {bp: rm for bp, rm in by_base_proc.items() if len(rm) >= 2}
        if multi_rank_solvers:
            for scale in ("lin_lin", "log_log"):
                is_log = scale == "log_log"
                fig, ax = plt.subplots(figsize=SLIDE_FIGSIZE)
                all_ranks: list[int] = []
                style_idx = 0

                for base_p, rank_map in multi_rank_solvers.items():
                    sorted_ranks = sorted(rank_map.keys())
                    all_ranks.extend(sorted_ranks)
                    base_r = sorted_ranks[0]
                    # Pick the largest common N across all tested rank counts
                    common_ns = sorted(
                        set.intersection(
                            *({int(e["n_bodies"]) for e in rank_map[r]} for r in sorted_ranks)
                        )
                    )
                    if not common_ns:
                        continue
                    target_n = common_ns[-1]
                    t_by_r = {
                        r: next(float(e["wall_mean_s"]) for e in rank_map[r] if int(e["n_bodies"]) == target_n)
                        for r in sorted_ranks
                    }
                    t_base = t_by_r[base_r]
                    if t_base <= 0:
                        continue
                    speedups = [t_base / max(t_by_r[r], 1e-12) for r in sorted_ranks]
                    color, marker = PALETTE.get(
                        base_p, _SWEEP_STYLE_CYCLE[style_idx % len(_SWEEP_STYLE_CYCLE)]
                    )
                    style_idx += 1
                    ax.plot(
                        sorted_ranks,
                        speedups,
                        f"-{marker}",
                        color=color,
                        lw=2.5,
                        markersize=8,
                        label=f"{base_p} (N={target_n}, rel. to {base_r}C)",
                    )

                if all_ranks:
                    r_unique = sorted(set(all_ranks))
                    r_min = r_unique[0]
                    ideal = [r / r_min for r in r_unique]
                    ax.plot(
                        r_unique,
                        ideal,
                        "--",
                        color="#7f8c8d",
                        lw=1.8,
                        label=f"Ideal linear speedup (rel. to {r_min}C)",
                    )

                if is_log:
                    ax.set_xscale("log")
                    ax.set_yscale("log")
                scale_tag = "Log-Log" if is_log else "Linear"
                ax.set_title(
                    f"{category_title} — Strong Scaling Speedup vs. MPI Ranks ({scale_tag})\n{subtitle}",
                    fontsize=14,
                    fontweight="bold",
                    pad=12,
                )
                ax.set_xlabel(f"Number of MPI Ranks / Cores{' [log]' if is_log else ''}", fontsize=12.5)
                ax.set_ylabel(f"Speedup (T_base / T_P){' [log]' if is_log else ''}", fontsize=12.5)
                ax.tick_params(labelsize=11)
                ax.legend(loc="upper left", fontsize=10, framealpha=0.92)
                ax.grid(True, which="both" if is_log else "major", linestyle="--", alpha=0.6)
                _save_fig(fig, f"{prefix}_strong_scaling_speedup_{scale}.png")

    # 6. Roofline & Attained GFLOP/s standalone slides (lin-lin & log-log)
    saved_paths.extend(
        plot_roofline_slides(
            results_by_proc=results_by_proc,
            detected=detected,
            palette=palette,
            output_dir=output_dir,
            prefix=prefix,
            gpu_panel=gpu_mode,
            n_timesteps=n_timesteps,
            dt=dt,
            n_cores=n_cores,
        )
    )
    return saved_paths


def main(argv: list[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    n_cores_list = normalize_n_cores(args.n_cores)

    processors = resolve_processors(args.processor)

    if args._mpi_worker:
        worker_args = argparse.Namespace(**vars(args))
        worker_args.n_cores = n_cores_list[0]
        _run_mpi_worker(processors[0], worker_args)
        return

    if not getattr(args, "_run_timestamp", None):
        args._run_timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    mpi_info = _mpi_env_rank_size()
    is_root = (mpi_info is None) or (mpi_info[0] == 0)

    if is_root:
        print("Probing host hardware & Roofline parameters...")
    detected_system = _resolve_detected_system(
        args, processors=processors, run_probe=is_root
    )
    if is_root:
        print_detected_system_banner(detected_system, n_cores=max(n_cores_list))
        if mpi_info is not None and len(n_cores_list) > 1:
            print(
                f"[NOTE] Already running inside an MPI communicator of {mpi_info[1]} ranks; "
                "running MPI solvers once with the active communicator size.\n"
            )

    results_by_proc: dict[str, list[dict]] = {}
    analyses_by_proc: dict[str, dict] = {}
    all_results: list[dict] = []
    multi_core = len(n_cores_list) > 1

    for proc in processors:
        if is_mpi_processor(proc) and mpi_info is None:
            core_sweep = n_cores_list
        elif is_mpi_processor(proc) and mpi_info is not None:
            core_sweep = [mpi_info[1]]
        else:
            core_sweep = [n_cores_list[0]]

        for core_count in core_sweep:
            run_args = argparse.Namespace(**vars(args))
            run_args.n_cores = core_count
            proc_results = run_benchmark_for_processor(
                proc, run_args, detected=detected_system
            )
            if proc_results is None:
                continue
            series_label = format_series_label(
                proc,
                core_count,
                multi_core=(multi_core and mpi_info is None),
            )
            results_by_proc[series_label] = proc_results
            analyses_by_proc[series_label] = analyze_complexity(series_label, proc_results)
            all_results.extend(proc_results)

    if not is_root:
        return

    if not results_by_proc:
        print("No implemented models were benchmarked.")
        return

    print_big_o_verification_summary(analyses_by_proc)
    print_roofline_summary(results_by_proc, detected_system)

    if args.output_data:
        save_csv_data(all_results, args.output_data)

    series_palette = build_series_palette(list(results_by_proc.keys()))

    # Standalone 16:9 PowerPoint-slide plots (no subplots, lin-lin + log-log) per requested directory
    slide_specs = [
        (
            args.plot_serial,
            "serial",
            "Serial CPU Solvers",
            False,
            "cpu",
            {p: r for p, r in results_by_proc.items() if is_serial_cpu_processor(p)},
        ),
        (
            args.plot_mpi,
            "mpi",
            "MPI CPU Solvers",
            False,
            "mpi",
            {p: r for p, r in results_by_proc.items() if is_mpi_processor(p)},
        ),
        (
            args.plot_gpu,
            "gpu",
            "GPU Solvers",
            True,
            "gpu",
            {p: r for p, r in results_by_proc.items() if is_gpu_processor(p)},
        ),
    ]

    has_slide_dirs = any(spec[0] is not None for spec in slide_specs)
    for out_dir, prefix, cat_title, gpu_flag, scope_name, subset in slide_specs:
        if out_dir is None:
            continue
        if not subset:
            print(f"[INFO] --plot-{prefix} requested ({out_dir}), but no matching solvers were benchmarked.")
            continue
        subset_analyses = {p: analyses_by_proc[p] for p in subset}
        plot_benchmark_slides(
            results_by_proc=subset,
            analyses_by_proc=subset_analyses,
            n_timesteps=args.n_timesteps,
            dt=args.dt,
            output_dir=out_dir,
            prefix=prefix,
            category_title=cat_title,
            gpu_mode=gpu_flag,
            detected=detected_system,
            plot_scope=scope_name,
            palette=series_palette,
            n_cores=max(n_cores_list),
        )

    # Legacy multi-panel plots (run by default if no --plot-* directories were given,
    # or if --output-plot / --output-*-plot was explicitly requested alongside them).
    explicit_legacy = any(
        (
            args.output_plot,
            args.output_gpu_plot,
            args.output_cpu_plot,
            args.output_mpi_plot,
            args.output_roofline_plot,
        )
    )
    if has_slide_dirs and not explicit_legacy:
        return

    legacy_output_plot = args.output_plot or "benchmarks/complexity_scaling.png"
    all_gpu = all(is_gpu_processor(p) for p in results_by_proc)
    all_cpu = all(not is_gpu_processor(p) for p in results_by_proc)
    combined_scope = "gpu" if all_gpu else ("cpu" if all_cpu else "all")

    # 1. Combined plot (all benchmarked solvers)
    plot_benchmark_results(
        results_by_proc=results_by_proc,
        analyses_by_proc=analyses_by_proc,
        n_timesteps=args.n_timesteps,
        dt=args.dt,
        output_path=legacy_output_plot,
        title_prefix="N-Body Simulation Complexity & Big-O Verification (All Solvers)",
        gpu_mode=all_gpu,
        detected=detected_system,
        plot_scope=combined_scope,
        palette=series_palette,
    )

    # 2. Separate GPU-only plot (always generated when any GPU solver was benchmarked)
    gpu_results = {p: r for p, r in results_by_proc.items() if is_gpu_processor(p)}
    if gpu_results:
        gpu_analyses = {p: analyses_by_proc[p] for p in gpu_results}
        gpu_plot_path = args.output_gpu_plot or derive_suffixed_plot_path(legacy_output_plot, "gpu")
        plot_benchmark_results(
            results_by_proc=gpu_results,
            analyses_by_proc=gpu_analyses,
            n_timesteps=args.n_timesteps,
            dt=args.dt,
            output_path=gpu_plot_path,
            title_prefix="N-Body GPU Solver Scaling & Throughput Comparison",
            gpu_mode=True,
            detected=detected_system,
            plot_scope="gpu",
            palette=series_palette,
        )

    # 3. Separate CPU-only plot (generated when both CPU and GPU solvers ran, or if explicitly requested)
    cpu_results = {p: r for p, r in results_by_proc.items() if not is_gpu_processor(p)}
    if cpu_results and (gpu_results or args.output_cpu_plot):
        cpu_analyses = {p: analyses_by_proc[p] for p in cpu_results}
        cpu_plot_path = args.output_cpu_plot or derive_suffixed_plot_path(legacy_output_plot, "cpu")
        plot_benchmark_results(
            results_by_proc=cpu_results,
            analyses_by_proc=cpu_analyses,
            n_timesteps=args.n_timesteps,
            dt=args.dt,
            output_path=cpu_plot_path,
            title_prefix="N-Body CPU Solver Complexity & Big-O Verification",
            gpu_mode=False,
            detected=detected_system,
            plot_scope="cpu",
            palette=series_palette,
        )

    # 4. Separate MPI-only plot (generated when MPI & non-MPI solvers both ran, or if explicitly requested)
    mpi_results = {p: r for p, r in results_by_proc.items() if is_mpi_processor(p)}
    non_mpi_results = {p: r for p, r in results_by_proc.items() if not is_mpi_processor(p)}
    if mpi_results and (non_mpi_results or args.output_mpi_plot):
        mpi_analyses = {p: analyses_by_proc[p] for p in mpi_results}
        mpi_plot_path = args.output_mpi_plot or derive_suffixed_plot_path(legacy_output_plot, "mpi")
        plot_benchmark_results(
            results_by_proc=mpi_results,
            analyses_by_proc=mpi_analyses,
            n_timesteps=args.n_timesteps,
            dt=args.dt,
            output_path=mpi_plot_path,
            title_prefix="N-Body MPI Solver Scaling & Domain Decomposition Comparison",
            gpu_mode=False,
            detected=detected_system,
            plot_scope="mpi",
            palette=series_palette,
        )

    # 5. Roofline Model plot (always generated using auto-detected & probed hardware parameters)
    roofline_plot_path = args.output_roofline_plot or derive_suffixed_plot_path(
        legacy_output_plot, "roofline"
    )
    plot_roofline_results(
        results_by_proc=results_by_proc,
        detected=detected_system,
        palette=series_palette,
        output_path=roofline_plot_path,
        n_timesteps=args.n_timesteps,
        dt=args.dt,
        n_cores=max(n_cores_list),
    )


if __name__ == "__main__":
    main()
