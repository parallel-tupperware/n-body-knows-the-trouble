#!/usr/bin/env python3
"""
N-body simulation scaling benchmark and Big-O complexity verification tool.

Runs scaling benchmarks across all available CPU and GPU models (skipping
unimplemented stubs or unavailable hardware backends), verifies whether each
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
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")  # Non-interactive backend for headless environments
import matplotlib.pyplot as plt

from model_factory import ModelFactory
from models.generic_model import DEFAULT_MG, DEFAULT_R0, DEFAULT_SIDE_LEN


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
GPU_PROCESSORS = [
    p for p in ModelFactory.available_processors() if p.startswith("gpu")
]

PALETTE: dict[str, tuple[str, str]] = {
    "cpu-serial": ("#e74c3c", "o"),
    "cpu-serial-barnes-hutt": ("#2980b9", "s"),
    "cpu-serial-fmm": ("#27ae60", "^"),
    "cpu-numba-upper-triangle": ("#16a085", "P"),
    "cpu-parallel": ("#8e44ad", "D"),
    "gpu": ("#d35400", "v"),
    "gpu-pytorch-naive": ("#c0392b", "X"),
    "gpu-pytorch-upper-triangle": ("#e67e22", "*"),
    "gpu-numba": ("#2c3e50", "h"),
}


def is_gpu_processor(processor: str) -> bool:
    """Return True if *processor* targets a GPU backend."""
    return processor.startswith("gpu")


def resolve_processors(requested: list[str]) -> list[str]:
    """
    Expand convenience group aliases ('all', 'cpu-all', 'gpu-all') into an
    ordered, deduplicated list of registered processor identifiers.
    """
    all_procs = ModelFactory.available_processors()
    resolved: list[str] = []
    for item in requested:
        if item == "all":
            candidates = all_procs
        elif item == "cpu-all":
            candidates = CPU_PROCESSORS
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
    choices = [*all_procs, "all", "cpu-all", "gpu-all"]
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
            "Processor solver back-end(s) or group aliases ('all', 'cpu-all', 'gpu-all') "
            f"to benchmark (default: all registered {all_procs})."
        ),
    )
    parser.add_argument(
        "--n-cores",
        type=int,
        default=4,
        help="Number of CPU cores when benchmarking cpu-parallel (default: 4).",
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
        "--output-plot",
        type=str,
        default="benchmarks/complexity_scaling.png",
        help="Path for the combined benchmark plot (default: benchmarks/complexity_scaling.png).",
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
        "--output-data",
        type=str,
        default="benchmarks/scaling_data.csv",
        help="Path where CSV benchmark results will be saved (default: benchmarks/scaling_data.csv).",
    )
    return parser


def _make_model(processor: str, n_bodies: int, args: argparse.Namespace):
    model_args = argparse.Namespace(
        processor=processor,
        initial_condition=None,
        n_bodies=n_bodies,
        dt=args.dt,
        n_timesteps=args.n_timesteps,
        n_cores=args.n_cores,
        theta=args.theta,
        fmm_order=args.fmm_order,
        mG=args.mG,
        r0=args.r0,
        side_len=args.side_len,
        n_tile_width=args.n_tile_width,
        n_block_height=args.n_block_height,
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


def _evaluate_once(processor: str, n_bodies: int, args: argparse.Namespace) -> dict:
    """Run a single model evaluation with proper GPU synchronization and VRAM tracking."""
    gpu = is_gpu_processor(processor)
    if gpu:
        _gpu_sync_and_reset_memory(processor)

    stats = _make_model(processor, n_bodies, args).evaluate(save=False, verbose=False)

    if gpu:
        stats["peak_gpu_mem_mb"] = _gpu_finish_and_read_peak_mb(
            processor, n_bodies, args.n_timesteps
        )
    else:
        stats["peak_gpu_mem_mb"] = 0.0

    return stats


def run_benchmark_for_processor(processor: str, args: argparse.Namespace) -> list[dict] | None:
    """
    Execute the benchmark suite for a single processor across all requested N.
    Returns None if the processor is an unimplemented stub or unavailable.
    """
    model_cls = ModelFactory.get_model_class(processor)
    expected_big_o = getattr(model_cls, "EXPECTED_COMPLEXITY", "O(N^2)")
    gpu = is_gpu_processor(processor)
    n_list = args.gpu_n_bodies if (gpu and args.gpu_n_bodies is not None) else args.n_bodies

    # Quick probe to verify the solver is implemented & required hardware/libs exist
    try:
        probe_args = argparse.Namespace(
            processor=processor,
            initial_condition=None,
            n_bodies=min(10, n_list[0]),
            dt=args.dt,
            n_timesteps=1,
            n_cores=args.n_cores,
            theta=args.theta,
            fmm_order=args.fmm_order,
            mG=args.mG,
            r0=args.r0,
            side_len=args.side_len,
            n_tile_width=args.n_tile_width,
            n_block_height=args.n_block_height,
        )
        ModelFactory.from_args(probe_args).evaluate(save=False, verbose=False)
        if gpu:
            _gpu_sync_and_reset_memory(processor)
    except Exception as exc:
        print(f"\n[SKIPPED] {processor} ({model_cls.__name__}): {exc}")
        return None

    device_label = "GPU" if gpu else "CPU"
    results: list[dict] = []
    print("\n" + "=" * 96)
    print(f" Starting N-Body Scaling Benchmark  [{processor}] ({device_label}, Predicted: {expected_big_o})")
    print(f" Particle counts (N) : {n_list}")
    print(f" Timesteps (T)       : {args.n_timesteps} (dt = {args.dt})")
    if processor in ("cpu-serial-barnes-hutt", "cpu-serial-fmm"):
        print(f" Opening angle theta : {args.theta}")
    if processor == "cpu-serial-fmm":
        print(f" FMM expansion order : {args.fmm_order}")
    if processor == "gpu-numba":
        print(f" CUDA tile / block   : tile_width={args.n_tile_width}, block_height={args.n_block_height}")
    print(f" Repetitions per N   : {args.repeats} (warmup = {args.warmup})")
    print("=" * 96 + "\n")

    mem_col = "GPU VRAM (MB)" if gpu else "Peak Heap (MB)"
    header = (
        f"{'N':>6} | {'Wall Time (s)':>14} | {'Std (s)':>9} | "
        f"{'Time/Step (ms)':>14} | {mem_col:>14} | {'Pairs/s (M)':>12} | {'Body-Steps/s':>14}"
    )
    print(header)
    print("─" * len(header))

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

            for _ in range(args.repeats):
                stats = _evaluate_once(processor, N, args)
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
        }
        results.append(entry)

        mem_val = entry["peak_gpu_mem_mb"] if gpu else entry["peak_heap_mb"]
        print(
            f"{entry['n_bodies']:6d} | "
            f"{entry['wall_mean_s']:14.4f} | "
            f"{entry['wall_std_s']:9.4f} | "
            f"{entry['step_time_mean_ms']:14.3f} | "
            f"{mem_val:14.2f} | "
            f"{entry['pairs_per_s_m_mean']:12.2f} | "
            f"{entry['body_steps_per_s_mean']:14.1f}"
        )

    print("─" * len(header) + "\n")
    return results if results else None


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
    model_cls = ModelFactory.get_model_class(processor)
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
    print("=" * 102)
    print(" Big-O Complexity Verification Summary")
    print("=" * 102)
    header = (
        f"{'Processor':<27} | {'Dev':<3} | {'Predicted':<11} | {'Exp. Slope':>10} | "
        f"{'Meas. Slope':>11} | {'Theory R²':>9} | {'Status'}"
    )
    print(header)
    print("─" * len(header))
    for proc, a in analyses_by_proc.items():
        status = "PASS" if a["passed"] else "FAIL"
        print(
            f"{proc:<27} | {a['device']:<3} | {a['expected_big_o']:<11} | {a['expected_slope']:>10.2f} | "
            f"{a['b_empirical']:>11.2f} | {a['r2_theoretical']:>9.4f} | {status}"
        )
    print("=" * 102 + "\n")


def save_csv_data(all_results: list[dict], filepath: str) -> None:
    """Save benchmark metrics to a CSV file."""
    os.makedirs(os.path.dirname(filepath) or ".", exist_ok=True)
    fields = [
        "processor",
        "device",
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
    ]
    with open(filepath, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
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

    plt.style.use(
        "seaborn-v0_8-darkgrid"
        if "seaborn-v0_8-darkgrid" in plt.style.available
        else "default"
    )
    fig, axes = plt.subplots(2, 2, figsize=(16, 10.5))
    proc_title = " vs. ".join(results_by_proc.keys())
    fig.suptitle(
        f"{title_prefix}\n[{proc_title}] — T = {n_timesteps} steps, dt = {dt}",
        fontsize=13,
        fontweight="bold",
        y=0.98,
    )

    ax1, ax2 = axes[0, 0], axes[0, 1]
    ax3, ax4 = axes[1, 0], axes[1, 1]

    for proc, results in results_by_proc.items():
        analysis = analyses_by_proc[proc]
        color, marker = PALETTE.get(proc, ("#34495e", "o"))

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


def main(argv: list[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    processors = resolve_processors(args.processor)

    results_by_proc: dict[str, list[dict]] = {}
    analyses_by_proc: dict[str, dict] = {}
    all_results: list[dict] = []

    for proc in processors:
        proc_results = run_benchmark_for_processor(proc, args)
        if proc_results is None:
            continue
        results_by_proc[proc] = proc_results
        analyses_by_proc[proc] = analyze_complexity(proc, proc_results)
        all_results.extend(proc_results)

    if not results_by_proc:
        print("No implemented models were benchmarked.")
        return

    print_big_o_verification_summary(analyses_by_proc)

    if args.output_data:
        save_csv_data(all_results, args.output_data)

    # 1. Combined plot (all benchmarked solvers)
    plot_benchmark_results(
        results_by_proc=results_by_proc,
        analyses_by_proc=analyses_by_proc,
        n_timesteps=args.n_timesteps,
        dt=args.dt,
        output_path=args.output_plot,
        title_prefix="N-Body Simulation Complexity & Big-O Verification (All Solvers)",
        gpu_mode=all(is_gpu_processor(p) for p in results_by_proc),
    )

    # 2. Separate GPU-only plot (always generated when any GPU solver was benchmarked)
    gpu_results = {p: r for p, r in results_by_proc.items() if is_gpu_processor(p)}
    if gpu_results:
        gpu_analyses = {p: analyses_by_proc[p] for p in gpu_results}
        gpu_plot_path = args.output_gpu_plot or derive_suffixed_plot_path(args.output_plot, "gpu")
        plot_benchmark_results(
            results_by_proc=gpu_results,
            analyses_by_proc=gpu_analyses,
            n_timesteps=args.n_timesteps,
            dt=args.dt,
            output_path=gpu_plot_path,
            title_prefix="N-Body GPU Solver Scaling & Throughput Comparison",
            gpu_mode=True,
        )

    # 3. Separate CPU-only plot (generated when both CPU and GPU solvers ran, or if explicitly requested)
    cpu_results = {p: r for p, r in results_by_proc.items() if not is_gpu_processor(p)}
    if cpu_results and (gpu_results or args.output_cpu_plot):
        cpu_analyses = {p: analyses_by_proc[p] for p in cpu_results}
        cpu_plot_path = args.output_cpu_plot or derive_suffixed_plot_path(args.output_plot, "cpu")
        plot_benchmark_results(
            results_by_proc=cpu_results,
            analyses_by_proc=cpu_analyses,
            n_timesteps=args.n_timesteps,
            dt=args.dt,
            output_path=cpu_plot_path,
            title_prefix="N-Body CPU Solver Complexity & Big-O Verification",
            gpu_mode=False,
        )


if __name__ == "__main__":
    main()
