#!/usr/bin/env python3
"""
N-body simulation scaling benchmark and Big-O complexity verification tool.

Runs scaling benchmarks across all available models (skipping unimplemented stubs),
verifies whether each solver empirically matches its predicted Big-O complexity
(e.g. O(N^2), O(N log N), O(N)), and plots a multi-panel performance comparison.

Usage examples
--------------
# Benchmark and verify Big-O across all available models
python bench.py

# Benchmark specific models with custom particle counts
python bench.py --processor cpu-serial cpu-serial-barnes-hutt cpu-serial-fmm \\
                --n-bodies 100 200 400 800 --n-timesteps 20 --repeats 2
"""

import os
import argparse
import csv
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
DEFAULT_REPEATS = 2
DEFAULT_WARMUP = 1
SLOPE_TOLERANCE = 0.35
MIN_THEORY_R2 = 0.85


def build_parser() -> argparse.ArgumentParser:
    all_procs = ModelFactory.available_processors()
    parser = argparse.ArgumentParser(
        description="Benchmark all available N-body models and verify predicted Big-O scaling.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--processor",
        nargs="+",
        choices=all_procs,
        default=all_procs,
        help=f"Processor solver back-end(s) to benchmark (default: all registered {all_procs}).",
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
        default=32,
        help="CUDA tile width (block x-dimension) for gpu-numba solver (default: 32).",
    )
    parser.add_argument(
        "--n-block-height",
        type=int,
        default=8,
        help="CUDA block height (block y-dimension) for gpu-numba solver (default: 8).",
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
        help="Path where the generated plot will be saved (default: benchmarks/complexity_scaling.png).",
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


def run_benchmark_for_processor(processor: str, args: argparse.Namespace) -> list[dict] | None:
    """
    Execute the benchmark suite for a single processor across all requested N.
    Returns None if the processor is an unimplemented stub or unavailable.
    """
    model_cls = ModelFactory.get_model_class(processor)
    expected_big_o = getattr(model_cls, "EXPECTED_COMPLEXITY", "O(N^2)")

    # Quick probe to check if model is implemented before printing full table
    try:
        probe_args = argparse.Namespace(
            processor=processor,
            initial_condition=None,
            n_bodies=min(10, args.n_bodies[0]),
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
    except (NotImplementedError, ImportError, RuntimeError) as exc:
        print(f"\n[SKIPPED] {processor} ({model_cls.__name__}): {exc}")
        return None

    results = []
    print("\n" + "=" * 82)
    print(f" Starting N-Body Scaling Benchmark  [{processor}]  (Predicted: {expected_big_o})")
    print(f" Particle counts (N) : {args.n_bodies}")
    print(f" Timesteps (T)       : {args.n_timesteps} (dt = {args.dt})")
    if processor in ("cpu-serial-barnes-hutt", "cpu-serial-fmm"):
        print(f" Opening angle theta : {args.theta}")
    if processor == "cpu-serial-fmm":
        print(f" FMM expansion order : {args.fmm_order}")
    print(f" Repetitions per N   : {args.repeats} (warmup = {args.warmup})")
    print("=" * 82 + "\n")

    header = (
        f"{'N':>6} | {'Wall Time (s)':>14} | {'Std (s)':>9} | "
        f"{'Time/Step (ms)':>14} | {'Peak Heap (MB)':>14} | {'Body-Steps/s':>14}"
    )
    print(header)
    print("─" * len(header))

    for N in args.n_bodies:
        for _ in range(args.warmup):
            _make_model(processor, N, args).evaluate(save=False, verbose=False)

        wall_times = []
        cpu_times = []
        step_times = []
        peak_mbs = []
        rss_mbs = []
        body_steps_rates = []

        for _ in range(args.repeats):
            stats = _make_model(processor, N, args).evaluate(save=False, verbose=False)
            wall_times.append(stats["wall_time_s"])
            cpu_times.append(stats["cpu_time_s"])
            step_times.append(stats["time_per_step_ms"])
            peak_mbs.append(stats["peak_heap_mb"])
            rss_mbs.append(stats["rss_mb"])
            body_steps_rates.append((N * args.n_timesteps) / stats["wall_time_s"] if stats["wall_time_s"] > 0 else 0.0)

        entry = {
            "processor": processor,
            "expected_big_o": expected_big_o,
            "n_bodies": N,
            "wall_mean_s": float(np.mean(wall_times)),
            "wall_std_s": float(np.std(wall_times)),
            "cpu_mean_s": float(np.mean(cpu_times)),
            "step_time_mean_ms": float(np.mean(step_times)),
            "step_time_std_ms": float(np.std(step_times)),
            "peak_heap_mb": float(np.mean(peak_mbs)),
            "rss_mb": float(np.mean(rss_mbs)),
            "body_steps_per_s_mean": float(np.mean(body_steps_rates)),
            "body_steps_per_s_std": float(np.std(body_steps_rates)),
        }
        results.append(entry)

        print(
            f"{entry['n_bodies']:6d} | "
            f"{entry['wall_mean_s']:14.4f} | "
            f"{entry['wall_std_s']:9.4f} | "
            f"{entry['step_time_mean_ms']:14.3f} | "
            f"{entry['peak_heap_mb']:14.2f} | "
            f"{entry['body_steps_per_s_mean']:14.1f}"
        )

    print("─" * len(header) + "\n")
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
    model_cls = ModelFactory.get_model_class(processor)
    expected_big_o = getattr(model_cls, "EXPECTED_COMPLEXITY", "O(N^2)")

    N_arr = np.array([r["n_bodies"] for r in results], dtype=float)
    T_arr = np.array([r["wall_mean_s"] for r in results], dtype=float)

    log_N = np.log(N_arr)
    log_T = np.log(T_arr)

    coeffs = np.polyfit(log_N, log_T, 1)
    b_empirical = float(coeffs[0])
    a_empirical = float(np.exp(coeffs[1]))

    T_fit_empirical = a_empirical * (N_arr ** b_empirical)
    ss_tot = float(np.sum((T_arr - np.mean(T_arr)) ** 2))
    ss_res_empirical = float(np.sum((T_arr - T_fit_empirical) ** 2))
    r2_empirical = 1.0 - (ss_res_empirical / ss_tot) if ss_tot > 0 else 1.0

    basis, theor_tex = _theoretical_basis(N_arr, expected_big_o)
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
    print("=" * 94)
    print(" Big-O Complexity Verification Summary")
    print("=" * 94)
    header = (
        f"{'Processor':<24} | {'Predicted':<11} | {'Exp. Slope':>10} | "
        f"{'Meas. Slope':>11} | {'Theory R²':>9} | {'Status'}"
    )
    print(header)
    print("─" * len(header))
    for proc, a in analyses_by_proc.items():
        status = "PASS" if a["passed"] else "FAIL"
        print(
            f"{proc:<24} | {a['expected_big_o']:<11} | {a['expected_slope']:>10.2f} | "
            f"{a['b_empirical']:>11.2f} | {a['r2_theoretical']:>9.4f} | {status}"
        )
    print("=" * 94 + "\n")


def save_csv_data(all_results: list[dict], filepath: str) -> None:
    """Save benchmark metrics to a CSV file."""
    os.makedirs(os.path.dirname(filepath) or ".", exist_ok=True)
    fields = [
        "processor",
        "expected_big_o",
        "n_bodies",
        "wall_mean_s",
        "wall_std_s",
        "cpu_mean_s",
        "step_time_mean_ms",
        "step_time_std_ms",
        "peak_heap_mb",
        "rss_mb",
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
) -> None:
    """Generate a multi-panel visualization comparing time complexity and system resources."""
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)

    plt.style.use(
        "seaborn-v0_8-darkgrid"
        if "seaborn-v0_8-darkgrid" in plt.style.available
        else "default"
    )
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    proc_title = " vs. ".join(results_by_proc.keys())
    fig.suptitle(
        f"N-Body Simulation Complexity & Big-O Verification [{proc_title}]\n"
        f"T = {n_timesteps} steps, dt = {dt}",
        fontsize=14,
        fontweight="bold",
        y=0.98,
    )

    palette = {
        "cpu-serial": ("#e74c3c", "o"),
        "cpu-serial-barnes-hutt": ("#2980b9", "s"),
        "cpu-serial-fmm": ("#27ae60", "^"),
        "cpu-numba-upper-triangle": ("#16a085", "P"),
        "cpu-parallel": ("#8e44ad", "D"),
        "gpu": ("#d35400", "v"),
        "gpu-pytorch-naive": ("#c0392b", "X"),
        "gpu-pytorch-upper-triangle": ("#e67e22", "*"),
        "gpu-numba": ("#f39c12", "h"),
    }

    ax1, ax2 = axes[0, 0], axes[0, 1]
    ax3, ax4 = axes[1, 0], axes[1, 1]

    for proc, results in results_by_proc.items():
        analysis = analyses_by_proc[proc]
        color, marker = palette.get(proc, ("#34495e", "o"))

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
        step_ms = np.array([r["step_time_mean_ms"] for r in results])
        step_std = np.array([r["step_time_std_ms"] for r in results])

        N_dense = np.linspace(N.min(), N.max(), 200)
        T_dense_emp = a_emp * (N_dense ** b_emp)
        basis_dense, _ = _theoretical_basis(N_dense, analysis["expected_big_o"])
        T_dense_theor = c_theor * basis_dense

        # Panel 1: Linear execution time
        ax1.errorbar(
            N, T_mean, yerr=T_std, fmt=marker, color=color,
            capsize=4, label=f"{proc} (measured)", zorder=4,
        )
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
        ax2.plot(N_dense, T_dense_emp, "-", color=color, lw=2.0, alpha=0.85)
        ax2.plot(N_dense, T_dense_theor, "--", color=color, lw=1.3, alpha=0.55)

        # Panel 3: Time per step (ms)
        ax3.errorbar(
            N, step_ms, yerr=step_std, fmt=f"-{marker}", color=color,
            capsize=4, lw=2, markersize=6, label=proc,
        )

        # Panel 4: Peak heap memory
        ax4.plot(
            N, peak_heap, f"-{marker}", color=color,
            lw=2, markersize=6, label=proc,
        )

    ax1.set_title("Execution Time Scaling (Linear Scale)", fontsize=12, fontweight="bold")
    ax1.set_xlabel("Number of Bodies (N)", fontsize=11)
    ax1.set_ylabel("Total Wall Time (s)", fontsize=11)
    ax1.legend(loc="upper left", fontsize=8, framealpha=0.9)
    ax1.grid(True, linestyle="--", alpha=0.6)

    ax2.set_xscale("log")
    ax2.set_yscale("log")
    ax2.set_title("Big-O Complexity Verification (Log-Log Scale)", fontsize=12, fontweight="bold")
    ax2.set_xlabel("Number of Bodies (N) [log]", fontsize=11)
    ax2.set_ylabel("Total Wall Time (s) [log]", fontsize=11)
    ax2.legend(loc="upper left", fontsize=8.5, framealpha=0.9)
    ax2.grid(True, which="both", linestyle="--", alpha=0.6)

    ax3.set_title("Time per Integration Step vs. Particle Count", fontsize=12, fontweight="bold")
    ax3.set_xlabel("Number of Bodies (N)", fontsize=11)
    ax3.set_ylabel("Time per Step (ms)", fontsize=11)
    ax3.legend(loc="upper left", fontsize=9, framealpha=0.9)
    ax3.grid(True, linestyle="--", alpha=0.6)

    ax4.set_title("Peak Heap Memory Usage vs. Particle Count", fontsize=12, fontweight="bold")
    ax4.set_xlabel("Number of Bodies (N)", fontsize=11)
    ax4.set_ylabel("Peak Traced Heap (MB)", fontsize=11)
    ax4.legend(loc="upper left", fontsize=9, framealpha=0.9)
    ax4.grid(True, linestyle="--", alpha=0.6)

    plt.tight_layout(rect=[0, 0, 1, 0.94])
    plt.savefig(output_path, dpi=200)
    plt.close(fig)
    print(f"Benchmark plot successfully saved → {output_path}")


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    results_by_proc: dict[str, list[dict]] = {}
    analyses_by_proc: dict[str, dict] = {}
    all_results: list[dict] = []

    for proc in args.processor:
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

    plot_benchmark_results(
        results_by_proc=results_by_proc,
        analyses_by_proc=analyses_by_proc,
        n_timesteps=args.n_timesteps,
        dt=args.dt,
        output_path=args.output_plot,
    )


if __name__ == "__main__":
    main()
