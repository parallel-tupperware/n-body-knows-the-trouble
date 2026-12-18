"""
Standalone verification tool for N-body simulation result files (.npy).

Compares a candidate trajectory file against a reference trajectory file that is
assumed to be the true, physically accurate solution. Both files must contain
NumPy arrays of shape ``(2, N, T+1)`` storing particle ``(x, y)`` coordinates
over ``T`` timesteps.

Example usage::

    python verify.py --reference results/ref_fp64.npy --candidate results/bh_fp32.npy
    python verify.py -r results/ref.npy -c results/cand.npy --rmse-tol 1e-3 --plot benchmarks/verify_err.png
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Any

import numpy as np


def _validate_trajectory_array(arr: np.ndarray, label: str) -> np.ndarray:
    """Validate that *arr* has shape (2, N, T+1) and return it as float64."""
    if arr.ndim != 3 or arr.shape[0] != 2:
        raise ValueError(
            f"{label} trajectory must have shape (2, N, T+1); got {arr.shape}."
        )
    return np.asarray(arr, dtype=np.float64)


def verify_trajectories(
    reference: np.ndarray,
    candidate: np.ndarray,
    *,
    rmse_tol: float = 1e-2,
    rel_tol: float = 1e-2,
    com_tol: float = 1e-3,
    max_error_tol: float | None = None,
    ic_tol: float = 1e-5,
) -> dict[str, Any]:
    """
    Compare *candidate* trajectories against a *reference* ground-truth array.

    Parameters
    ----------
    reference : np.ndarray, shape (2, N, T+1)
        Reference trajectory assumed to be true and physical.
    candidate : np.ndarray, shape (2, N, T+1)
        Candidate trajectory to verify.
    rmse_tol : float
        Maximum allowed global Euclidean position RMSE.
    rel_tol : float
        Maximum allowed global relative L2 error.
    com_tol : float
        Maximum allowed center-of-mass deviation from the reference.
    max_error_tol : float or None
        Optional hard upper bound on the single-particle max Euclidean error.
    ic_tol : float
        Maximum allowed Euclidean difference at t = 0 (initial condition check).

    Returns
    -------
    dict[str, Any]
        Dictionary containing summary metrics, per-timestep error arrays,
        individual check results, and overall ``passed`` boolean.
    """
    ref_dtype = str(reference.dtype)
    cand_dtype = str(candidate.dtype)

    ref = _validate_trajectory_array(reference, "Reference")
    cand = _validate_trajectory_array(candidate, "Candidate")

    if ref.shape != cand.shape:
        raise ValueError(
            f"Shape mismatch: reference has {ref.shape}, candidate has {cand.shape}."
        )

    _, n_bodies, n_frames = ref.shape
    n_timesteps = n_frames - 1

    ref_finite = bool(np.all(np.isfinite(ref)))
    cand_finite = bool(np.all(np.isfinite(cand)))

    if not (ref_finite and cand_finite):
        return {
            "passed": False,
            "n_bodies": n_bodies,
            "n_timesteps": n_timesteps,
            "reference_dtype": ref_dtype,
            "candidate_dtype": cand_dtype,
            "reference_finite": ref_finite,
            "candidate_finite": cand_finite,
            "failures": [
                msg
                for ok, msg in [
                    (ref_finite, "Reference trajectory contains NaN or Inf values."),
                    (cand_finite, "Candidate trajectory contains NaN or Inf values."),
                ]
                if not ok
            ],
        }

    # Per-particle Euclidean error: shape (N, T+1)
    diff = cand - ref
    dist = np.hypot(diff[0], diff[1])

    # Per-timestep aggregates: shape (T+1,)
    rmse_per_step = np.sqrt(np.mean(dist * dist, axis=0))
    mean_err_per_step = np.mean(dist, axis=0)
    max_err_per_step = np.max(dist, axis=0)

    # Global error statistics
    ic_max_error = float(max_err_per_step[0])
    global_rmse = float(np.sqrt(np.mean(dist * dist)))
    global_mean_error = float(np.mean(dist))
    global_max_error = float(np.max(dist))
    final_rmse = float(rmse_per_step[-1])
    final_max_error = float(max_err_per_step[-1])

    ref_norm = float(np.linalg.norm(ref))
    diff_norm = float(np.linalg.norm(diff))
    rel_l2_error = (diff_norm / ref_norm) if ref_norm > 0.0 else diff_norm

    # Physical invariants: center of mass & gyration radius
    ref_com = np.mean(ref, axis=1)      # (2, T+1)
    cand_com = np.mean(cand, axis=1)    # (2, T+1)
    com_err_per_step = np.hypot(cand_com[0] - ref_com[0], cand_com[1] - ref_com[1])
    max_com_error = float(np.max(com_err_per_step))

    ref_com_drift = float(
        np.max(np.hypot(ref_com[0] - ref_com[0, 0], ref_com[1] - ref_com[1, 0]))
    )
    cand_com_drift = float(
        np.max(np.hypot(cand_com[0] - cand_com[0, 0], cand_com[1] - cand_com[1, 0]))
    )

    ref_rg = np.sqrt(
        np.mean(
            (ref[0] - ref_com[0 : 1, :]) ** 2 + (ref[1] - ref_com[1 : 2, :]) ** 2,
            axis=0,
        )
    )
    cand_rg = np.sqrt(
        np.mean(
            (cand[0] - cand_com[0 : 1, :]) ** 2 + (cand[1] - cand_com[1 : 2, :]) ** 2,
            axis=0,
        )
    )
    rg_denom = np.where(ref_rg > 0.0, ref_rg, 1.0)
    max_rel_rg_error = float(np.max(np.abs(cand_rg - ref_rg) / rg_denom))

    # Tolerance checks
    checks: dict[str, bool] = {
        "finite": True,
        "initial_condition": ic_max_error <= ic_tol,
        "global_rmse": global_rmse <= rmse_tol,
        "rel_l2_error": rel_l2_error <= rel_tol,
        "center_of_mass": max_com_error <= com_tol,
    }
    failures: list[str] = []
    if not checks["initial_condition"]:
        failures.append(
            f"Initial condition mismatch at t=0: max error {ic_max_error:.3e} > ic_tol {ic_tol:.3e}"
        )
    if not checks["global_rmse"]:
        failures.append(
            f"Global RMSE {global_rmse:.3e} > rmse_tol {rmse_tol:.3e}"
        )
    if not checks["rel_l2_error"]:
        failures.append(
            f"Relative L2 error {rel_l2_error:.3e} > rel_tol {rel_tol:.3e}"
        )
    if not checks["center_of_mass"]:
        failures.append(
            f"Max center-of-mass error {max_com_error:.3e} > com_tol {com_tol:.3e}"
        )
    if max_error_tol is not None:
        checks["max_error"] = global_max_error <= max_error_tol
        if not checks["max_error"]:
            failures.append(
                f"Max position error {global_max_error:.3e} > max_error_tol {max_error_tol:.3e}"
            )

    return {
        "passed": len(failures) == 0,
        "n_bodies": n_bodies,
        "n_timesteps": n_timesteps,
        "reference_dtype": ref_dtype,
        "candidate_dtype": cand_dtype,
        "reference_finite": True,
        "candidate_finite": True,
        "ic_max_error": ic_max_error,
        "global_rmse": global_rmse,
        "global_mean_error": global_mean_error,
        "global_max_error": global_max_error,
        "final_rmse": final_rmse,
        "final_max_error": final_max_error,
        "rel_l2_error": rel_l2_error,
        "max_com_error": max_com_error,
        "reference_com_drift": ref_com_drift,
        "candidate_com_drift": cand_com_drift,
        "max_rel_rg_error": max_rel_rg_error,
        "tolerances": {
            "ic_tol": ic_tol,
            "rmse_tol": rmse_tol,
            "rel_tol": rel_tol,
            "com_tol": com_tol,
            "max_error_tol": max_error_tol,
        },
        "checks": checks,
        "failures": failures,
        "rmse_per_step": rmse_per_step,
        "mean_err_per_step": mean_err_per_step,
        "max_err_per_step": max_err_per_step,
        "com_err_per_step": com_err_per_step,
    }


def verify_files(
    reference_path: str,
    candidate_path: str,
    **kwargs,
) -> dict[str, Any]:
    """Load two ``.npy`` result files and run :func:`verify_trajectories`."""
    ref = np.load(reference_path)
    cand = np.load(candidate_path)
    report = verify_trajectories(ref, cand, **kwargs)
    report["reference_file"] = reference_path
    report["candidate_file"] = candidate_path
    return report


def save_error_plot(report: dict[str, Any], output_path: str) -> str:
    """Save a two-panel diagnostic plot of position and center-of-mass errors over time."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    steps = np.arange(report["n_timesteps"] + 1)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.5), dpi=130)

    ax1.plot(steps, report["rmse_per_step"], label="RMSE", linewidth=2)
    ax1.plot(steps, report["mean_err_per_step"], label="Mean error", linestyle="--", linewidth=1.5)
    ax1.plot(steps, report["max_err_per_step"], label="Max error", alpha=0.8, linewidth=1.5)
    ax1.set_title("Particle Position Error vs. Timestep")
    ax1.set_xlabel("Timestep")
    ax1.set_ylabel("Euclidean Position Error")
    ax1.grid(True, alpha=0.3)
    ax1.legend()

    ax2.plot(steps, report["com_err_per_step"], color="tab:red", linewidth=2, label="CoM Error")
    ax2.set_title("Center-of-Mass Deviation vs. Timestep")
    ax2.set_xlabel("Timestep")
    ax2.set_ylabel("Euclidean CoM Error")
    ax2.grid(True, alpha=0.3)
    ax2.legend()

    verdict = "PASS" if report["passed"] else "FAIL"
    fig.suptitle(
        f"Trajectory Verification [{verdict}] — N={report['n_bodies']}, T={report['n_timesteps']}",
        fontsize=12,
    )
    plt.tight_layout()

    out_dir = os.path.dirname(output_path)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    fig.savefig(output_path)
    plt.close(fig)
    return output_path


def print_report(report: dict[str, Any]) -> None:
    """Print a human-readable verification summary table."""
    bar = "─" * 60
    verdict = "PASS" if report["passed"] else "FAIL"
    print(f"\n{bar}")
    print(f" N-Body Trajectory Verification  [{verdict}]")
    print(bar)
    if "reference_file" in report:
        print(f" Reference file      : {report['reference_file']} ({report['reference_dtype']})")
    if "candidate_file" in report:
        print(f" Candidate file      : {report['candidate_file']} ({report['candidate_dtype']})")
    print(f" Particles (N)       : {report['n_bodies']}")
    print(f" Timesteps (T)       : {report['n_timesteps']}")

    if not (report["reference_finite"] and report["candidate_finite"]):
        print(f" Reference finite    : {report['reference_finite']}")
        print(f" Candidate finite    : {report['candidate_finite']}")
    else:
        print(f" IC max error (t=0)  : {report['ic_max_error']:.4e}")
        print(f" Global RMSE         : {report['global_rmse']:.4e}")
        print(f" Global mean error   : {report['global_mean_error']:.4e}")
        print(f" Global max error    : {report['global_max_error']:.4e}")
        print(f" Final-step RMSE     : {report['final_rmse']:.4e}")
        print(f" Final-step max err  : {report['final_max_error']:.4e}")
        print(f" Relative L2 error   : {report['rel_l2_error']:.4e}")
        print(f" Max CoM deviation   : {report['max_com_error']:.4e}")
        print(f" Ref / Cand CoM drift: {report['reference_com_drift']:.4e} / {report['candidate_com_drift']:.4e}")
        print(f" Max rel Rg error    : {report['max_rel_rg_error']:.4e}")

    print(bar)
    if report["failures"]:
        print(" Failed checks:")
        for msg in report["failures"]:
            print(f"  - {msg}")
        print(bar)
    print()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Verify a candidate N-body result (.npy) against a reference ground-truth "
            "result (.npy) of shape (2, N, T+1)."
        )
    )
    parser.add_argument(
        "--reference",
        "-r",
        required=True,
        help="Path to the reference .npy result file assumed to be true and physical.",
    )
    parser.add_argument(
        "--candidate",
        "-c",
        required=True,
        help="Path to the candidate .npy result file to be checked.",
    )
    parser.add_argument(
        "--rmse-tol",
        type=float,
        default=1e-2,
        help="Maximum allowed global position RMSE (default: 1e-2).",
    )
    parser.add_argument(
        "--rel-tol",
        type=float,
        default=1e-2,
        help="Maximum allowed global relative L2 error (default: 1e-2).",
    )
    parser.add_argument(
        "--com-tol",
        type=float,
        default=1e-3,
        help="Maximum allowed center-of-mass deviation from reference (default: 1e-3).",
    )
    parser.add_argument(
        "--max-error-tol",
        type=float,
        default=None,
        help="Optional hard upper bound on maximum single-particle Euclidean error.",
    )
    parser.add_argument(
        "--ic-tol",
        type=float,
        default=1e-5,
        help="Maximum allowed initial-condition difference at t=0 (default: 1e-5).",
    )
    parser.add_argument(
        "--plot",
        type=str,
        default=None,
        help="Optional output path (.png) to save an error-vs-timestep diagnostic plot.",
    )
    parser.add_argument(
        "--json",
        dest="json_out",
        type=str,
        default=None,
        help="Optional output path (.json) to save machine-readable verification metrics.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    report = verify_files(
        args.reference,
        args.candidate,
        rmse_tol=args.rmse_tol,
        rel_tol=args.rel_tol,
        com_tol=args.com_tol,
        max_error_tol=args.max_error_tol,
        ic_tol=args.ic_tol,
    )
    print_report(report)

    if args.plot and report.get("reference_finite") and report.get("candidate_finite"):
        saved = save_error_plot(report, args.plot)
        print(f"Verification plot saved → {saved}")

    if args.json_out:
        serializable = {
            k: v
            for k, v in report.items()
            if not isinstance(v, np.ndarray)
        }
        out_dir = os.path.dirname(args.json_out)
        if out_dir:
            os.makedirs(out_dir, exist_ok=True)
        with open(args.json_out, "w", encoding="utf-8") as f:
            json.dump(serializable, f, indent=2)
        print(f"Verification JSON saved → {args.json_out}")

    return 0 if report["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
