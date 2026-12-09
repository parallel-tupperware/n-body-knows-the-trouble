#!/usr/bin/env python3
"""
Deterministic, comprehensive test suite for n-body-knows-the-trouble.

Tests all core framework components, CLI parameter propagation, physics
invariants, every available solver (serial, Barnes-Hut, FMM, Numba CPU,
PyTorch CUDA, Numba CUDA, and stubs), renderers, and the benchmarking suite.

Logs detailed output to stdout and to ``logs/test_run_<timestamp>.log``
(plus ``logs/test_run_latest.log`` and ``logs/test_run_latest.json``).

Usage
-----
# Run all applicable tests (skips GPU/optional tests if hardware/pkg missing)
python test.py

# Fail if any CPU dependency (e.g. numba, ffmpeg) is missing
python test.py --require-cpu-deps

# Strict mode: fail if ANY optional dependency or GPU solver is skipped
python test.py --strict
"""

from __future__ import annotations

import argparse
import csv
import importlib
import json
import logging
import os
import shutil
import subprocess
import sys
import tempfile
import time
import traceback
from dataclasses import dataclass, asdict
from datetime import datetime
from pathlib import Path
from typing import Callable

import matplotlib
matplotlib.use("Agg")
import numpy as np


REPO_ROOT = Path(__file__).resolve().parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

SEED = 42


class SkipTest(Exception):
    """Raised when a test cannot run due to missing optional package or GPU."""


@dataclass
class TestResult:
    name: str
    group: str
    subsystem: str
    status: str  # PASS, FAIL, SKIP
    duration_s: float
    message: str = ""


def setup_logging(log_dir: Path) -> tuple[logging.Logger, Path, Path]:
    log_dir.mkdir(parents=True, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    ts_log = log_dir / f"test_run_{ts}.log"
    latest_log = log_dir / "test_run_latest.log"

    logger = logging.getLogger("nbody_test_suite")
    logger.setLevel(logging.DEBUG)
    logger.handlers.clear()

    fmt = logging.Formatter("%(asctime)s | %(levelname)-7s | %(message)s", datefmt="%H:%M:%S")

    sh = logging.StreamHandler(sys.stdout)
    sh.setLevel(logging.INFO)
    sh.setFormatter(fmt)
    logger.addHandler(sh)

    for path in (ts_log, latest_log):
        fh = logging.FileHandler(path, mode="w", encoding="utf-8")
        fh.setLevel(logging.DEBUG)
        fh.setFormatter(fmt)
        logger.addHandler(fh)

    return logger, ts_log, log_dir / "test_run_latest.json"


# ── Capability probing ───────────────────────────────────────────────────────

def probe_environment() -> dict:
    info: dict[str, object] = {
        "python": sys.version.split()[0],
        "platform": sys.platform,
        "packages": {},
        "binaries": {"ffmpeg": shutil.which("ffmpeg")},
        "cuda": {"torch_cuda": False, "numba_cuda": False},
    }
    for pkg in ("numpy", "scipy", "matplotlib", "psutil", "numba", "torch"):
        try:
            mod = importlib.import_module(pkg)
            info["packages"][pkg] = getattr(mod, "__version__", "installed")
        except Exception:
            info["packages"][pkg] = None

    if info["packages"]["torch"] is not None:
        import torch
        info["cuda"]["torch_cuda"] = bool(torch.cuda.is_available())
        if torch.cuda.is_available():
            info["cuda"]["torch_device"] = torch.cuda.get_device_name(0)

    if info["packages"]["numba"] is not None:
        try:
            from numba import cuda
            avail = bool(cuda.is_available())
            info["cuda"]["numba_cuda"] = avail
        except Exception:
            info["cuda"]["numba_cuda"] = False

    return info


# ── Deterministic test helpers ───────────────────────────────────────────────

def make_well_separated_ic(n_bodies: int, *, seed: int = SEED, side_len: float = 100.0) -> np.ndarray:
    """
    Generate deterministic (2, N) positions with guaranteed pairwise spacing > 1.0
    so softening thresholds (r < r0 vs r^2 < r0 for r0 <= 0.5) behave identically.
    """
    rng = np.random.default_rng(seed)
    pts = []
    while len(pts) < n_bodies:
        cand = rng.uniform(0.0, side_len, size=2)
        if all(np.hypot(cand[0] - p[0], cand[1] - p[1]) > 1.5 for p in pts):
            pts.append(cand)
    return np.array(pts, dtype=float).T  # (2, N)


# ── Test definitions ─────────────────────────────────────────────────────────

def make_tests(env_info: dict) -> list[tuple[str, str, str, Callable[[], str]]]:
    has_numba = env_info["packages"]["numba"] is not None
    has_torch = env_info["packages"]["torch"] is not None
    has_torch_cuda = bool(env_info["cuda"]["torch_cuda"])
    has_numba_cuda = bool(env_info["cuda"]["numba_cuda"])
    has_ffmpeg = env_info["binaries"]["ffmpeg"] is not None

    tests: list[tuple[str, str, str, Callable[[], str]]] = []

    # ── Group 1: Core Framework & CLI ────────────────────────────────────────
    def test_imports_and_registry() -> str:
        import models
        from model_factory import ModelFactory
        expected = {
            "cpu-serial",
            "cpu-serial-barnes-hutt",
            "cpu-serial-fmm",
            "cpu-numba-upper-triangle",
            "cpu-parallel",
            "gpu",
            "gpu-pytorch-naive",
            "gpu-pytorch-upper-triangle",
            "gpu-numba",
        }
        actual = set(ModelFactory.available_processors())
        assert expected == actual, f"Mismatch: {actual ^ expected}"
        try:
            ModelFactory.get_model_class("nonexistent-solver")
        except ValueError:
            pass
        else:
            raise AssertionError("Expected ValueError for unknown processor")
        assert len(models.__all__) >= 10
        return f"Registered {len(actual)} processors"

    def test_ic_loading_and_generation() -> str:
        from models import GenericModel
        np.random.seed(SEED)
        pos1 = GenericModel.generate_random_positions(25, side_len=40.0)
        np.random.seed(SEED)
        pos2 = GenericModel.generate_random_positions(25, side_len=40.0)
        assert pos1.shape == (2, 25)
        assert np.array_equal(pos1, pos2)
        assert (pos1 >= 0.0).all() and (pos1 < 40.0).all()

        with tempfile.TemporaryDirectory() as tmp:
            ic_path = Path(tmp) / "ic.npy"
            raw = np.arange(20, dtype=float).reshape(10, 2)
            np.save(ic_path, raw)
            loaded = GenericModel.load_initial_conditions(str(ic_path))
            assert loaded.shape == (2, 10)
            assert np.array_equal(loaded, raw.T)

            bad_path = Path(tmp) / "bad.npy"
            np.save(bad_path, np.zeros((10, 3)))
            try:
                GenericModel.load_initial_conditions(str(bad_path))
            except ValueError:
                pass
            else:
                raise AssertionError("Expected ValueError for shape (10, 3)")
        return "IC generation & validation deterministic"

    def test_cli_parameter_propagation() -> str:
        from main import build_parser, validate_args
        from model_factory import ModelFactory

        parser = build_parser()
        for proc in ModelFactory.available_processors():
            argv = [
                "--processor", proc,
                "--n-bodies", "12",
                "--dt", "0.02",
                "--n-timesteps", "4",
                "--mG", "0.75",
                "--r0", "0.03",
                "--side-len", "60.0",
                "--theta", "0.35",
                "--fmm-order", "4",
                "--n-tile-width", "16",
                "--n-block-height", "4",
            ]
            if proc == "cpu-parallel":
                argv.extend(["--n-cores", "2"])
            np.random.seed(SEED)
            args = parser.parse_args(argv)
            validate_args(args)
            m = ModelFactory.from_args(args)
            assert m.mG == 0.75, f"{proc}: mG={m.mG}"
            assert m.r0 == 0.03, f"{proc}: r0={m.r0}"
            assert m.side_len == 60.0, f"{proc}: side_len={m.side_len}"
            assert m.dt == 0.02, f"{proc}: dt={m.dt}"
            assert m.n_timesteps == 4, f"{proc}: n_timesteps={m.n_timesteps}"
            assert m.n_bodies == 12, f"{proc}: n_bodies={m.n_bodies}"
            assert m.Pos.shape == (2, 12, 5)
            assert m.Vel.shape == (2, 12, 5)
            assert m.Pos[:, :, 0].max() < 60.0
            if proc == "cpu-serial-barnes-hutt":
                assert m.theta == 0.35
            if proc == "cpu-serial-fmm":
                assert m.theta == 0.35 and m.order == 4
            if proc == "gpu-numba":
                assert m.n_tile_width == 16 and m.n_block_height == 4

        # Validate cpu-parallel error without --n-cores
        bad_args = parser.parse_args([
            "--processor", "cpu-parallel", "--n-bodies", "5", "--dt", "0.01", "--n-timesteps", "1"
        ])
        try:
            validate_args(bad_args)
        except SystemExit:
            pass
        else:
            raise AssertionError("Expected SystemExit when cpu-parallel lacks --n-cores")
        return "CLI flags propagate uniformly across all 9 processors"

    def test_evaluate_and_save() -> str:
        from models import CPUSerialModel
        ic = make_well_separated_ic(8)
        m = CPUSerialModel(ic, dt=0.05, n_timesteps=3, mG=0.1, r0=0.05)
        with tempfile.TemporaryDirectory() as tmp:
            metrics = m.evaluate(save=False, verbose=False)
            required_keys = {
                "wall_time_s", "cpu_time_s", "cpu_percent", "peak_heap_mb",
                "rss_mb", "delta_rss_mb", "steps_per_sec", "time_per_step_ms",
                "interactions_per_sec", "n_bodies", "n_timesteps", "dt", "processor",
            }
            assert required_keys.issubset(metrics.keys())
            assert metrics["wall_time_s"] >= 0.0
            assert metrics["n_bodies"] == 8 and metrics["n_timesteps"] == 3
            saved_path = m.save(directory=tmp)
            assert Path(saved_path).exists()
            assert m.file == saved_path
            loaded = np.load(saved_path)
            assert loaded.shape == (2, 8, 4)
            assert np.array_equal(loaded, m.Pos)
        return "evaluate() metrics and save() persistence verified"

    tests.extend([
        ("core_registry_and_factory", "Core", "core", test_imports_and_registry),
        ("core_ic_loading_generation", "Core", "core", test_ic_loading_and_generation),
        ("core_cli_param_propagation", "Core", "core", test_cli_parameter_propagation),
        ("core_evaluate_and_save", "Core", "core", test_evaluate_and_save),
    ])

    # ── Group 2: Stubs ───────────────────────────────────────────────────────
    def test_cpu_parallel_stub() -> str:
        from models import CPUParallelModel
        m = CPUParallelModel(make_well_separated_ic(5), dt=0.01, n_timesteps=1, n_cores=2)
        try:
            m.solve(save=False, verbose=False)
        except NotImplementedError:
            return "Correctly raises NotImplementedError (stub)"
        raise AssertionError("CPUParallelModel did not raise NotImplementedError")

    def test_gpu_stub() -> str:
        from models import GPUModel
        m = GPUModel(make_well_separated_ic(5), dt=0.01, n_timesteps=1)
        try:
            m.solve(save=False, verbose=False)
        except NotImplementedError:
            return "Correctly raises NotImplementedError (stub)"
        raise AssertionError("GPUModel did not raise NotImplementedError")

    tests.extend([
        ("stub_cpu_parallel", "Stubs", "cpu-parallel", test_cpu_parallel_stub),
        ("stub_gpu", "Stubs", "gpu", test_gpu_stub),
    ])

    # ── Group 3: Physics Invariants (per available solver) ───────────────────
    def run_physics_checks_for(proc: str, **extra) -> str:
        from model_factory import ModelFactory
        cls = ModelFactory.get_model_class(proc)

        # 1. Two-body symmetry & attraction: (-5, 0) and (+5, 0), sep = 10
        ic_sym = np.array([[-5.0, 5.0], [0.0, 0.0]], dtype=float)
        dt = 0.05
        mG = 2.0
        m = cls(ic_sym, dt=dt, n_timesteps=5, mG=mG, r0=0.05, **extra)
        pos = m.solve(save=False, verbose=False)
        assert pos.shape == (2, 2, 6)
        assert np.isfinite(pos).all() and np.isfinite(m.Vel).all()
        assert np.allclose(pos[:, :, 0], ic_sym, atol=1e-6)
        # Symmetry: x0 + x1 == 0, y == 0
        assert np.allclose(pos[0, 0, :] + pos[0, 1, :], 0.0, atol=1e-5), "COM x drifted"
        assert np.allclose(pos[1, :, :], 0.0, atol=1e-5), "y-coords drifted"
        # Mutual attraction: particles moved inward
        assert pos[0, 0, -1] > -5.0 and pos[0, 1, -1] < 5.0, "Particles did not attract"

        # Analytical step-1 check for Velocity-Verlet solvers (all except leapfrog gpu-numba)
        if proc != "gpu-numba":
            # a0 = +mG / 10^2 = 0.02 on particle 0 => x0(dt) = -5 + 0.5 * 0.02 * dt^2
            expected_dx = 0.5 * (mG / 100.0) * (dt ** 2)
            actual_dx = pos[0, 0, 1] - (-5.0)
            assert np.isclose(actual_dx, expected_dx, rtol=1e-3, atol=1e-6), (
                f"Step-1 displacement {actual_dx} != analytical {expected_dx}"
            )

        # 2. Softening r0 cutoff: separation 0.02 < r0=0.5 (and r^2 = 0.0004 < 0.5) => zero force
        ic_close = np.array([[-0.01, 0.01], [0.0, 0.0]], dtype=float)
        m_close = cls(ic_close, dt=0.05, n_timesteps=3, mG=1.0, r0=0.5, **extra)
        pos_close = m_close.solve(save=False, verbose=False)
        assert np.allclose(pos_close[:, :, -1], ic_close, atol=1e-6), "Softening cutoff r0 did not zero force"

        # 3. mG = 0 => zero motion
        m_zero = cls(ic_sym, dt=0.05, n_timesteps=3, mG=0.0, r0=0.05, **extra)
        pos_zero = m_zero.solve(save=False, verbose=False)
        assert np.allclose(pos_zero[:, :, -1], ic_sym, atol=1e-6), "mG=0 still moved particles"

        return "Symmetry, attraction, softening r0, and mG=0 verified"

    def make_physics_test(proc: str, require: str | None = None, **extra) -> Callable[[], str]:
        def _fn() -> str:
            if require == "numba" and not has_numba:
                raise SkipTest("numba not installed")
            if require == "torch_cuda" and not (has_torch and has_torch_cuda):
                reason = "torch not installed" if not has_torch else "CUDA GPU unavailable"
                raise SkipTest(reason)
            if require == "numba_cuda" and not (has_numba and has_numba_cuda):
                reason = "numba not installed" if not has_numba else "Numba CUDA GPU unavailable"
                raise SkipTest(reason)
            return run_physics_checks_for(proc, **extra)
        return _fn

    tests.extend([
        ("physics_cpu_serial", "Physics", "cpu-serial", make_physics_test("cpu-serial")),
        ("physics_barnes_hutt", "Physics", "cpu-serial-barnes-hutt", make_physics_test("cpu-serial-barnes-hutt", theta=0.5)),
        ("physics_fmm", "Physics", "cpu-serial-fmm", make_physics_test("cpu-serial-fmm", theta=0.5, order=5)),
        ("physics_cpu_numba", "Physics", "cpu-numba-upper-triangle", make_physics_test("cpu-numba-upper-triangle", require="numba")),
        ("physics_gpu_pytorch_naive", "Physics", "gpu-pytorch-naive", make_physics_test("gpu-pytorch-naive", require="torch_cuda")),
        ("physics_gpu_pytorch_tri", "Physics", "gpu-pytorch-upper-triangle", make_physics_test("gpu-pytorch-upper-triangle", require="torch_cuda")),
        ("physics_gpu_numba", "Physics", "gpu-numba", make_physics_test("gpu-numba", require="numba_cuda")),
    ])

    # ── Group 4: Cross-Solver Accuracy vs Reference CPUSerialModel ───────────
    def run_cross_solver_reference(proc: str, *, rtol: float, atol: float, require: str | None = None, **extra) -> str:
        if require == "numba" and not has_numba:
            raise SkipTest("numba not installed")
        if require == "torch_cuda" and not (has_torch and has_torch_cuda):
            reason = "torch not installed" if not has_torch else "CUDA GPU unavailable"
            raise SkipTest(reason)
        if require == "numba_cuda" and not (has_numba and has_numba_cuda):
            reason = "numba not installed" if not has_numba else "Numba CUDA GPU unavailable"
            raise SkipTest(reason)

        from models import CPUSerialModel
        from model_factory import ModelFactory

        ic = make_well_separated_ic(30, seed=SEED, side_len=100.0)
        dt = 0.02
        steps = 8
        mG = 0.5
        r0 = 0.05

        ref = CPUSerialModel(ic.copy(), dt=dt, n_timesteps=steps, mG=mG, r0=r0)
        ref_pos = ref.solve(save=False, verbose=False)

        cls = ModelFactory.get_model_class(proc)
        cand = cls(ic.copy(), dt=dt, n_timesteps=steps, mG=mG, r0=r0, **extra)
        cand_pos = cand.solve(save=False, verbose=False)

        assert cand_pos.shape == ref_pos.shape
        assert np.isfinite(cand_pos).all() and np.isfinite(cand.Vel).all()

        # Determinism check: second run with identical IC produces identical trajectory
        cand2 = cls(ic.copy(), dt=dt, n_timesteps=steps, mG=mG, r0=r0, **extra)
        cand2_pos = cand2.solve(save=False, verbose=False)
        assert np.allclose(cand_pos, cand2_pos, rtol=1e-12, atol=1e-12), f"{proc} is not deterministic"

        if proc == "gpu-numba":
            # Leapfrog + float32 differs from Velocity-Verlet slightly, check displacement correlation
            disp_ref = ref_pos[:, :, -1] - ic
            disp_cand = cand_pos[:, :, -1] - ic
            rel_err = float(np.linalg.norm(disp_cand - disp_ref) / (np.linalg.norm(disp_ref) + 1e-12))
            assert rel_err < 0.25, f"gpu-numba displacement diverged too far from ref: rel_err={rel_err:.4f}"
            return f"Deterministic; leapfrog vs VV displacement rel_err={rel_err:.4e}"

        max_abs = float(np.max(np.abs(cand_pos - ref_pos)))
        disp_ref = np.linalg.norm(ref_pos[:, :, -1] - ic)
        rel_disp = float(np.linalg.norm(cand_pos[:, :, -1] - ref_pos[:, :, -1]) / (disp_ref + 1e-12))
        assert np.allclose(cand_pos, ref_pos, rtol=rtol, atol=atol), (
            f"{proc} diverged from CPUSerialModel: max_abs={max_abs:.4e}, rel_disp={rel_disp:.4e}"
        )
        return f"Matches reference (max_abs={max_abs:.2e}, rel_disp={rel_disp:.2e})"

    tests.extend([
        ("cross_barnes_hutt_vs_ref", "Cross-Solver", "cpu-serial-barnes-hutt",
         lambda: run_cross_solver_reference("cpu-serial-barnes-hutt", rtol=1e-2, atol=1e-3, theta=0.2)),
        ("cross_fmm_vs_ref", "Cross-Solver", "cpu-serial-fmm",
         lambda: run_cross_solver_reference("cpu-serial-fmm", rtol=1e-2, atol=1e-3, theta=0.3, order=6)),
        ("cross_cpu_numba_vs_ref", "Cross-Solver", "cpu-numba-upper-triangle",
         lambda: run_cross_solver_reference("cpu-numba-upper-triangle", rtol=1e-10, atol=1e-12, require="numba")),
        ("cross_gpu_pytorch_naive_vs_ref", "Cross-Solver", "gpu-pytorch-naive",
         lambda: run_cross_solver_reference("gpu-pytorch-naive", rtol=1e-3, atol=1e-3, require="torch_cuda")),
        ("cross_gpu_pytorch_tri_vs_ref", "Cross-Solver", "gpu-pytorch-upper-triangle",
         lambda: run_cross_solver_reference("gpu-pytorch-upper-triangle", rtol=1e-3, atol=1e-3, require="torch_cuda")),
        ("cross_gpu_numba_vs_ref", "Cross-Solver", "gpu-numba",
         lambda: run_cross_solver_reference("gpu-numba", rtol=0.25, atol=0.1, require="numba_cuda")),
    ])

    # ── Group 5: Renderers ───────────────────────────────────────────────────
    def test_renderer_extents_and_frames() -> str:
        from renderers import DiscreteRenderer, DensityRenderer, GenericRenderer
        ic = make_well_separated_ic(12, side_len=50.0)
        data = np.stack([ic, ic + 2.0, ic + 4.0], axis=2)  # (2, 12, 3)

        xf, yf = GenericRenderer.compute_full_extent(data, buffer_ratio=0.05)
        xi, yi = GenericRenderer.compute_initial_extent(data, buffer_ratio=0.20)
        assert xf[0] < data[0].min() and xf[1] > data[0].max()
        assert yf[0] < data[1].min() and yf[1] > data[1].max()
        assert xi[0] < data[0, :, 0].min() and xi[1] > data[0, :, 0].max()

        for kind, cls in (("discrete", DiscreteRenderer), ("density", DensityRenderer)):
            r = cls(data, output="unused.mp4", extent="both")
            fig, ax = r._setup_figure(xf, yf)
            artists = r._init_frame(ax, xf, yf)
            r._update_frame(ax, artists, 1, xf, yf)
            import matplotlib.pyplot as plt
            plt.close(fig)
        return "Extents and frame artists verified for discrete & density"

    def test_renderer_mp4_encoding() -> str:
        if not has_ffmpeg:
            raise SkipTest("ffmpeg binary not installed")
        from renderers import GenericRenderer
        ic = make_well_separated_ic(10, side_len=40.0)
        data = np.stack([ic, ic + 1.0, ic + 2.0], axis=2)
        with tempfile.TemporaryDirectory() as tmp:
            for rtype in ("discrete", "density"):
                out_base = str(Path(tmp) / f"vid_{rtype}.mp4")
                args = argparse.Namespace(
                    input=None,
                    render=rtype,
                    output=out_base,
                    extent="both",
                    fps=10,
                    bitrate=2000,
                    dpi=50,
                    bins=16,
                )
                renderer = GenericRenderer.renderer(args, data=data)
                files = renderer.render()
                assert len(files) == 2
                for f in files:
                    p = Path(f)
                    assert p.exists() and p.stat().st_size > 0, f"Empty/missing video {f}"
        return "Encoded full + initial MP4s for discrete and density"

    tests.extend([
        ("renderers_extents_and_frames", "Renderers", "renderers", test_renderer_extents_and_frames),
        ("renderers_mp4_encoding", "Renderers", "renderers", test_renderer_mp4_encoding),
    ])

    # ── Group 6: Benchmark & CLI Integration ─────────────────────────────────
    def test_bench_complexity_math() -> str:
        import bench
        N = np.array([100.0, 200.0, 400.0, 800.0])

        res_n2 = [{"n_bodies": int(n), "wall_mean_s": 1e-6 * (n ** 2)} for n in N]
        a_n2 = bench.analyze_complexity("cpu-serial", res_n2)
        assert a_n2["passed"] and abs(a_n2["b_empirical"] - 2.0) < 1e-6

        res_nlogn = [{"n_bodies": int(n), "wall_mean_s": 1e-4 * n * np.log2(n)} for n in N]
        a_bh = bench.analyze_complexity("cpu-serial-barnes-hutt", res_nlogn)
        assert a_bh["passed"] and a_bh["r2_theoretical"] > 0.99

        res_n = [{"n_bodies": int(n), "wall_mean_s": 1e-3 * n} for n in N]
        a_fmm = bench.analyze_complexity("cpu-serial-fmm", res_n)
        assert a_fmm["passed"] and abs(a_fmm["b_empirical"] - 1.0) < 1e-6
        return "O(N^2), O(N log N), and O(N) complexity fits verified"

    def test_bench_end_to_end() -> str:
        with tempfile.TemporaryDirectory() as tmp:
            csv_path = Path(tmp) / "scaling.csv"
            plot_path = Path(tmp) / "scaling.png"
            cmd = [
                sys.executable,
                str(REPO_ROOT / "bench.py"),
                "--processor", "cpu-serial", "cpu-serial-barnes-hutt", "cpu-parallel",
                "--n-bodies", "16", "32",
                "--n-timesteps", "3",
                "--repeats", "1",
                "--warmup", "0",
                "--mG", "0.2",
                "--r0", "0.05",
                "--output-data", str(csv_path),
                "--output-plot", str(plot_path),
            ]
            proc = subprocess.run(cmd, cwd=REPO_ROOT, capture_output=True, text=True, check=False)
            assert proc.returncode == 0, f"bench.py failed:\n{proc.stderr}\n{proc.stdout}"
            assert csv_path.exists() and plot_path.exists() and plot_path.stat().st_size > 0
            with open(csv_path, newline="", encoding="utf-8") as f:
                rows = list(csv.DictReader(f))
            assert len(rows) == 4  # 2 implemented models * 2 N values; cpu-parallel skipped cleanly
        return "bench.py produced valid CSV (4 rows) and PNG plot while skipping stub"

    def test_main_cli_subprocess() -> str:
        with tempfile.TemporaryDirectory() as tmp:
            ic_path = Path(tmp) / "ic.npy"
            np.save(ic_path, make_well_separated_ic(10, seed=SEED).T)
            res_dir = Path(tmp) / "results"
            # Run main.py from tmp so results/ stays isolated inside tmp
            env = os.environ.copy()
            env["PYTHONPATH"] = str(REPO_ROOT)
            cmd = [
                sys.executable,
                str(REPO_ROOT / "main.py"),
                "--processor", "cpu-serial",
                "--initial-condition", str(ic_path),
                "--dt", "0.05",
                "--n-timesteps", "4",
                "--mG", "0.25",
                "--r0", "0.05",
            ]
            proc = subprocess.run(cmd, cwd=tmp, env=env, capture_output=True, text=True, check=False)
            assert proc.returncode == 0, f"main.py failed:\n{proc.stderr}\n{proc.stdout}"
            npy_files = list(res_dir.glob("*.npy"))
            assert len(npy_files) == 1
            arr = np.load(npy_files[0])
            assert arr.shape == (2, 10, 5)
        return "main.py subprocess ran and saved (2, 10, 5) trajectory"

    tests.extend([
        ("bench_complexity_math", "Benchmark", "bench", test_bench_complexity_math),
        ("bench_end_to_end", "Benchmark", "bench", test_bench_end_to_end),
        ("cli_main_subprocess", "CLI", "core", test_main_cli_subprocess),
    ])

    return tests


def main() -> int:
    parser = argparse.ArgumentParser(description="Deterministic test suite for n-body-knows-the-trouble.")
    parser.add_argument(
        "--require-cpu-deps",
        action="store_true",
        help="Treat missing CPU dependencies (e.g. numba, ffmpeg) as FAIL instead of SKIP.",
    )
    parser.add_argument(
        "--strict",
        action="store_true",
        help="Treat ANY skipped test (including CUDA GPU tests) as FAIL.",
    )
    parser.add_argument(
        "--log-dir",
        type=Path,
        default=REPO_ROOT / "logs",
        help=f"Directory for log files (default: {REPO_ROOT / 'logs'}).",
    )
    args = parser.parse_args()

    logger, log_path, json_path = setup_logging(args.log_dir)
    env_info = probe_environment()

    logger.info("=" * 74)
    logger.info(" n-body-knows-the-trouble Deterministic Test Suite")
    logger.info("=" * 74)
    logger.info("Python   : %s (%s)", env_info["python"], env_info["platform"])
    logger.info("Packages : %s", json.dumps(env_info["packages"]))
    logger.info("Binaries : %s", json.dumps(env_info["binaries"]))
    logger.info("CUDA     : %s", json.dumps(env_info["cuda"]))
    logger.info("Log file : %s", log_path)
    logger.info("-" * 74)

    tests = make_tests(env_info)
    results: list[TestResult] = []
    suite_start = time.perf_counter()

    for name, group, subsystem, fn in tests:
        t0 = time.perf_counter()
        try:
            msg = fn()
            dt = time.perf_counter() - t0
            res = TestResult(name=name, group=group, subsystem=subsystem, status="PASS", duration_s=dt, message=msg)
            logger.info("[PASS] %-32s (%.3fs) - %s", name, dt, msg)
        except SkipTest as exc:
            dt = time.perf_counter() - t0
            reason = str(exc)
            is_gpu_skip = "GPU" in reason or "CUDA" in reason
            if args.strict or (args.require_cpu_deps and not is_gpu_skip):
                res = TestResult(name=name, group=group, subsystem=subsystem, status="FAIL", duration_s=dt, message=f"Missing required dep: {reason}")
                logger.error("[FAIL] %-32s (%.3fs) - %s", name, dt, res.message)
            else:
                res = TestResult(name=name, group=group, subsystem=subsystem, status="SKIP", duration_s=dt, message=reason)
                logger.warning("[SKIP] %-32s (%.3fs) - %s", name, dt, reason)
        except Exception as exc:
            dt = time.perf_counter() - t0
            res = TestResult(name=name, group=group, subsystem=subsystem, status="FAIL", duration_s=dt, message=f"{type(exc).__name__}: {exc}")
            logger.error("[FAIL] %-32s (%.3fs) - %s", name, dt, res.message)
            logger.debug(traceback.format_exc())
        results.append(res)

    total_time = time.perf_counter() - suite_start
    n_pass = sum(r.status == "PASS" for r in results)
    n_fail = sum(r.status == "FAIL" for r in results)
    n_skip = sum(r.status == "SKIP" for r in results)

    # Compute deterministic subsystem capability summary
    subsystems_order = [
        "core",
        "cpu-serial",
        "cpu-serial-barnes-hutt",
        "cpu-serial-fmm",
        "cpu-numba-upper-triangle",
        "cpu-parallel",
        "gpu",
        "gpu-pytorch-naive",
        "gpu-pytorch-upper-triangle",
        "gpu-numba",
        "renderers",
        "bench",
    ]
    subsystem_status: dict[str, str] = {}
    for sub in subsystems_order:
        sub_res = [r for r in results if r.subsystem == sub]
        if any(r.status == "FAIL" for r in sub_res):
            subsystem_status[sub] = "BROKEN"
        elif sub_res and all(r.status == "PASS" for r in sub_res):
            if all(r.group == "Stubs" for r in sub_res):
                subsystem_status[sub] = "STUB (NotImplementedError as expected)"
            else:
                subsystem_status[sub] = "WORKING"
        elif any(r.status == "PASS" for r in sub_res) and any(r.status == "SKIP" for r in sub_res):
            subsystem_status[sub] = "PARTIAL (optional step skipped)"
        else:
            reasons = "; ".join(sorted({r.message for r in sub_res if r.message}))
            subsystem_status[sub] = f"UNAVAILABLE ({reasons})"

    logger.info("-" * 74)
    logger.info(" Subsystem Readiness Summary")
    logger.info("-" * 74)
    for sub in subsystems_order:
        logger.info("  %-28s : %s", sub, subsystem_status[sub])

    logger.info("=" * 74)
    logger.info(
        " TOTAL: %d | PASS: %d | FAIL: %d | SKIP: %d | TIME: %.2fs",
        len(results), n_pass, n_fail, n_skip, total_time,
    )
    logger.info("=" * 74)

    report = {
        "timestamp": datetime.now().isoformat(),
        "environment": env_info,
        "summary": {
            "total": len(results),
            "pass": n_pass,
            "fail": n_fail,
            "skip": n_skip,
            "duration_s": total_time,
        },
        "subsystem_status": subsystem_status,
        "tests": [asdict(r) for r in results],
    }
    json_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    logger.info("JSON report written -> %s", json_path)

    return 1 if n_fail > 0 else 0


if __name__ == "__main__":
    raise SystemExit(main())
