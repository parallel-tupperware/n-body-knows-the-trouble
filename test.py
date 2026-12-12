#!/usr/bin/env python3
"""
Comprehensive test suite for the N-Body Simulation Framework (n-body-knows-the-trouble).

Covers:
  - GenericModel utilities (initial conditions, save/load, metrics evaluation)
  - ModelFactory dispatch and CLI argument handling
  - CPU solvers (serial, Barnes-Hut, FMM, Numba upper-triangle, and MPI variants)
  - Physics & cross-solver numerical accuracy (two-body attraction, COM conservation, r0 cutoff)
  - GPU solvers (PyTorch naive, PyTorch upper-triangle, Numba CUDA) when CUDA is available
  - Renderers (extent calculations, DiscreteRenderer, DensityRenderer, MP4 export, CLI)
  - Main CLI (argument parsing, validation, end-to-end runs)
  - Benchmark suite (complexity analysis, CSV export, plotting, CLI)

Usage:
    python test.py          # Run with standard unittest runner
    python test.py -v       # Verbose output
    pytest test.py          # Also compatible with pytest
"""

from __future__ import annotations

import argparse
import csv
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO_DIR = Path(__file__).resolve().parent
if str(REPO_DIR) not in sys.path:
    sys.path.insert(0, str(REPO_DIR))

import bench
import install
import main as main_cli
import renderers
import roofline
from model_factory import ModelFactory
from models import (
    CPUMPIEvenFullModel,
    CPUMPIEvenSymmetricModel,
    CPUMPIHilbertFullModel,
    CPUMPIHilbertSymmetricModel,
    CPUNumbaUpperTriangleModel,
    CPUSerialBarnesHuttModel,
    CPUSerialFMMModel,
    CPUSerialModel,
    DEFAULT_MG,
    DEFAULT_R0,
    DEFAULT_SIDE_LEN,
    GenericModel,
    GPUNumbaModel,
    GPUPyTorchNaiveModel,
    GPUPyTorchUpperTriangleModel,
    hilbert_indices_2d,
    partition_counts_and_displs,
)
from renderers import DensityRenderer, DiscreteRenderer, GenericRenderer


def _has_numba() -> bool:
    try:
        import numba  # noqa: F401
        return True
    except ImportError:
        return False


def _has_torch_cuda() -> bool:
    try:
        import torch
        return bool(torch.cuda.is_available())
    except Exception:
        return False


def _has_numba_cuda() -> bool:
    try:
        from numba import cuda
        if not cuda.is_available():
            return False
        # Quick probe to make sure NVRTC/NVVM actually work
        @cuda.jit
        def _probe(arr):
            idx = cuda.grid(1)
            if idx < arr.size:
                arr[idx] += 1.0

        d = cuda.to_device(np.zeros(4, dtype=np.float32))
        _probe[1, 4](d)
        d.copy_to_host()
        return True
    except Exception:
        return False


def _has_ffmpeg() -> bool:
    return shutil.which("ffmpeg") is not None


def _has_mpi4py() -> bool:
    try:
        from mpi4py import MPI  # noqa: F401
        return True
    except ImportError:
        return False


def _find_mpi_launcher() -> str | None:
    env_bin = Path(sys.executable).resolve().parent
    search_path = f"{env_bin}{os.pathsep}{os.environ.get('PATH', '')}"
    for candidate in ("mpiexec", "mpirun"):
        found = shutil.which(candidate, path=search_path)
        if found:
            return found
    return None


HAS_NUMBA = _has_numba()
HAS_TORCH_CUDA = _has_torch_cuda()
HAS_NUMBA_CUDA = _has_numba_cuda()
HAS_FFMPEG = _has_ffmpeg()
HAS_MPI4PY = _has_mpi4py()
MPI_LAUNCHER = _find_mpi_launcher()


def _make_deterministic_positions(n: int = 16, seed: int = 42, side_len: float = 50.0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.uniform(5.0, side_len - 5.0, size=(2, n))


# ═════════════════════════════════════════════════════════════════════════════
#  1. GenericModel & ModelFactory Tests
# ═════════════════════════════════════════════════════════════════════════════

class TestGenericModelAndFactory(unittest.TestCase):
    def test_generate_random_positions(self):
        pos = GenericModel.generate_random_positions(25, side_len=80.0)
        self.assertEqual(pos.shape, (2, 25))
        self.assertTrue(np.all(pos >= 0.0) and np.all(pos < 80.0))

    def test_load_initial_conditions_valid_and_invalid(self):
        with tempfile.TemporaryDirectory() as tmp:
            valid_path = os.path.join(tmp, "ic.npy")
            ic = np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])
            np.save(valid_path, ic)
            loaded = GenericModel.load_initial_conditions(valid_path)
            self.assertEqual(loaded.shape, (2, 3))
            np.testing.assert_allclose(loaded, ic.T)

            bad_path = os.path.join(tmp, "bad.npy")
            np.save(bad_path, np.zeros((3, 3)))
            with self.assertRaises(ValueError):
                GenericModel.load_initial_conditions(bad_path)

            bad_1d = os.path.join(tmp, "bad1d.npy")
            np.save(bad_1d, np.zeros((6,)))
            with self.assertRaises(ValueError):
                GenericModel.load_initial_conditions(bad_1d)

    def test_save_and_metrics_evaluation(self):
        pos = _make_deterministic_positions(8)
        model = CPUSerialModel(pos, dt=0.05, n_timesteps=5)
        metrics = model.evaluate(save=False, verbose=False)

        expected_keys = {
            "wall_time_s",
            "cpu_time_s",
            "cpu_percent",
            "peak_heap_mb",
            "rss_mb",
            "delta_rss_mb",
            "steps_per_sec",
            "time_per_step_ms",
            "interactions_per_sec",
            "n_bodies",
            "n_timesteps",
            "dt",
            "processor",
        }
        self.assertTrue(expected_keys.issubset(metrics.keys()))
        self.assertEqual(metrics["n_bodies"], 8)
        self.assertEqual(metrics["n_timesteps"], 5)
        self.assertEqual(metrics["processor"], "CPUSerialModel")
        self.assertGreaterEqual(metrics["wall_time_s"], 0.0)

        with tempfile.TemporaryDirectory() as tmp:
            saved_path = model.save(directory=tmp)
            self.assertEqual(model.file, saved_path)
            self.assertTrue(os.path.isfile(saved_path))
            reloaded = np.load(saved_path)
            self.assertEqual(reloaded.shape, (2, 8, 6))
            np.testing.assert_allclose(reloaded, model.Pos)

    def test_model_factory_registry_and_dispatch(self):
        procs = ModelFactory.available_processors()
        expected = {
            "cpu-serial",
            "cpu-serial-barnes-hutt",
            "cpu-serial-fmm",
            "cpu-numba-upper-triangle",
            "cpu-mpi-even-full",
            "cpu-mpi-even-symmetric",
            "cpu-mpi-hilbert-full",
            "cpu-mpi-hilbert-symmetric",
            "gpu-pytorch-naive",
            "gpu-pytorch-upper-triangle",
            "gpu-numba",
        }
        self.assertEqual(set(procs), expected)

        with self.assertRaises(ValueError):
            ModelFactory.get_model_class("non-existent-processor")

        args = argparse.Namespace(
            processor="cpu-serial-fmm",
            initial_condition=None,
            n_bodies=12,
            dt=0.02,
            n_timesteps=3,
            n_cores=None,
            theta=0.4,
            fmm_order=4,
            mG=0.25,
            r0=0.1,
            side_len=100.0,
            n_tile_width=32,
            n_block_height=8,
        )
        model = ModelFactory.from_args(args)
        self.assertIsInstance(model, CPUSerialFMMModel)
        self.assertEqual(model.n_bodies, 12)
        self.assertEqual(model.theta, 0.4)
        self.assertEqual(model.order, 4)
        self.assertEqual(model.mG, 0.25)
        self.assertEqual(model.r0, 0.1)

        mpi_args = argparse.Namespace(
            processor="cpu-mpi-hilbert-symmetric",
            initial_condition=None,
            n_bodies=10,
            dt=0.05,
            n_timesteps=4,
            n_cores=4,
            hilbert_order=12,
            hilbert_rebalance_every=5,
            mG=0.2,
            r0=0.08,
            side_len=80.0,
        )
        mpi_model = ModelFactory.from_args(mpi_args)
        self.assertIsInstance(mpi_model, CPUMPIHilbertSymmetricModel)
        self.assertEqual(mpi_model.hilbert_order, 12)
        self.assertEqual(mpi_model.hilbert_rebalance_every, 5)
        self.assertEqual(mpi_model.mG, 0.2)
        self.assertEqual(mpi_model.r0, 0.08)


# ═════════════════════════════════════════════════════════════════════════════
#  2. CPU Solver & Physics Tests
# ═════════════════════════════════════════════════════════════════════════════

class TestCPUSolversAndPhysics(unittest.TestCase):
    def test_two_body_attraction_and_com_conservation(self):
        # Two equal-mass particles at (-5, 0) and (+5, 0) with zero initial velocity
        pos = np.array([[-5.0, 5.0], [0.0, 0.0]])
        model = CPUSerialModel(pos, dt=0.1, n_timesteps=20, mG=1.0, r0=0.05)
        traj = model.solve(save=False, verbose=False)

        self.assertEqual(traj.shape, (2, 2, 21))
        self.assertTrue(np.all(np.isfinite(traj)))
        np.testing.assert_allclose(traj[:, :, 0], pos)

        # Particles must move closer together along x, stay at y=0
        initial_dist = abs(traj[0, 1, 0] - traj[0, 0, 0])
        final_dist = abs(traj[0, 1, -1] - traj[0, 0, -1])
        self.assertLess(final_dist, initial_dist)
        np.testing.assert_allclose(traj[1, :, :], 0.0, atol=1e-12)

        # Center of mass must stay at (0, 0)
        com_x = traj[0].mean(axis=0)
        com_y = traj[1].mean(axis=0)
        np.testing.assert_allclose(com_x, 0.0, atol=1e-12)
        np.testing.assert_allclose(com_y, 0.0, atol=1e-12)

    def test_softening_cutoff_r0_prevents_singularity(self):
        # Two particles closer than r0 should experience zero force and stay put
        pos = np.array([[0.0, 0.01], [0.0, 0.0]])
        model = CPUSerialModel(pos, dt=0.1, n_timesteps=5, mG=1.0, r0=0.5)
        traj = model.solve(save=False, verbose=False)
        self.assertTrue(np.all(np.isfinite(traj)))
        np.testing.assert_allclose(traj[:, :, -1], pos, atol=1e-12)

    def test_barnes_hut_exact_and_approx(self):
        pos = _make_deterministic_positions(15, seed=7)
        ref = CPUSerialModel(pos.copy(), dt=0.05, n_timesteps=10)
        ref.solve(save=False, verbose=False)

        # theta=0.0 forces exact direct summation in Barnes-Hut
        bh_exact = CPUSerialBarnesHuttModel(pos.copy(), dt=0.05, n_timesteps=10, theta=0.0)
        bh_exact.solve(save=False, verbose=False)
        self.assertTrue(np.all(np.isfinite(bh_exact.Pos)))
        np.testing.assert_allclose(bh_exact.Pos, ref.Pos, rtol=1e-6, atol=1e-6)

        # Default theta=0.5 should still track reference reasonably closely
        bh_approx = CPUSerialBarnesHuttModel(pos.copy(), dt=0.05, n_timesteps=10, theta=0.5)
        bh_approx.solve(save=False, verbose=False)
        self.assertTrue(np.all(np.isfinite(bh_approx.Pos)))
        max_err = np.max(np.abs(bh_approx.Pos - ref.Pos))
        self.assertLess(max_err, 1e-2)

    def test_fmm_accuracy(self):
        pos = _make_deterministic_positions(24, seed=11)
        ref = CPUSerialModel(pos.copy(), dt=0.05, n_timesteps=8)
        ref.solve(save=False, verbose=False)

        fmm = CPUSerialFMMModel(pos.copy(), dt=0.05, n_timesteps=8, theta=0.5, order=5)
        fmm.solve(save=False, verbose=False)
        self.assertEqual(fmm.Pos.shape, (2, 24, 9))
        self.assertTrue(np.all(np.isfinite(fmm.Pos)))
        max_err = np.max(np.abs(fmm.Pos - ref.Pos))
        self.assertLess(max_err, 1e-2)

    @unittest.skipUnless(HAS_NUMBA, "numba is not installed")
    def test_cpu_numba_upper_triangle_matches_serial(self):
        pos = _make_deterministic_positions(16, seed=19)
        ref = CPUSerialModel(pos.copy(), dt=0.05, n_timesteps=10)
        ref.solve(save=False, verbose=False)

        nb_model = CPUNumbaUpperTriangleModel(pos.copy(), dt=0.05, n_timesteps=10)
        nb_model.solve(save=False, verbose=False)
        self.assertTrue(np.all(np.isfinite(nb_model.Pos)))
        np.testing.assert_allclose(nb_model.Pos, ref.Pos, rtol=1e-6, atol=1e-6)


# ═════════════════════════════════════════════════════════════════════════════
#  2b. MPI Solver & Hilbert Decomposition Tests
# ═════════════════════════════════════════════════════════════════════════════

class TestMPISolversAndHilbert(unittest.TestCase):
    def test_hilbert_curve_bijection_and_locality(self):
        # On a 16x16 grid (order=4), keys must form a bijection onto 0..255
        # and consecutive points along the curve must have Manhattan distance 1.
        order = 4
        side = 1 << order
        gx, gy = np.meshgrid(np.arange(side, dtype=float), np.arange(side, dtype=float))
        pts = np.vstack([gx.ravel(), gy.ravel()])  # (2, 256)
        keys = hilbert_indices_2d(pts, order=order)

        self.assertEqual(keys.shape, (side * side,))
        self.assertEqual(set(keys.tolist()), set(range(side * side)))

        ordered = pts[:, np.argsort(keys)]
        diffs = np.abs(np.diff(ordered, axis=1)).sum(axis=0)
        np.testing.assert_allclose(diffs, 1.0)

        # Degenerate identical points should return zeros without error
        same = np.ones((2, 5)) * 7.0
        np.testing.assert_array_equal(hilbert_indices_2d(same), np.zeros(5, dtype=np.uint64))

    def test_partition_counts_and_displs(self):
        counts, displs = partition_counts_and_displs(17, 4)
        np.testing.assert_array_equal(counts, [5, 4, 4, 4])
        np.testing.assert_array_equal(displs, [0, 5, 9, 13])

        counts_small, displs_small = partition_counts_and_displs(2, 4)
        np.testing.assert_array_equal(counts_small, [1, 1, 0, 0])
        np.testing.assert_array_equal(displs_small, [0, 1, 2, 2])

    @unittest.skipUnless(HAS_MPI4PY, "mpi4py is not installed")
    def test_all_four_mpi_solvers_single_rank_match_serial(self):
        pos = _make_deterministic_positions(21, seed=101)
        ref = CPUSerialModel(pos.copy(), dt=0.05, n_timesteps=12, mG=0.3, r0=0.1)
        ref.solve(save=False, verbose=False)

        for cls in (
            CPUMPIEvenFullModel,
            CPUMPIEvenSymmetricModel,
            CPUMPIHilbertFullModel,
            CPUMPIHilbertSymmetricModel,
        ):
            with self.subTest(solver=cls.__name__):
                model = cls(
                    pos.copy(),
                    dt=0.05,
                    n_timesteps=12,
                    mG=0.3,
                    r0=0.1,
                    hilbert_rebalance_every=4,
                    tile_size=8,
                )
                traj = model.solve(save=False, verbose=False)
                self.assertEqual(traj.shape, (2, 21, 13))
                self.assertTrue(np.all(np.isfinite(traj)))
                np.testing.assert_allclose(traj, ref.Pos, rtol=1e-10, atol=1e-10)
                np.testing.assert_allclose(model.Vel, ref.Vel, rtol=1e-10, atol=1e-10)

    @unittest.skipUnless(HAS_MPI4PY and MPI_LAUNCHER is not None, "mpi4py and mpiexec/mpirun required")
    def test_all_four_mpi_solvers_multi_rank_match_serial(self):
        # Verify even (2, 4) and odd (3) rank counts, non-divisible N=17, and N<P (N=2, P=4)
        script = r"""
import sys
import numpy as np
from mpi4py import MPI
from model_factory import ModelFactory
from models import CPUSerialModel

proc = sys.argv[1]
n_bodies = int(sys.argv[2])
n_steps = int(sys.argv[3])

rng = np.random.default_rng(123)
pos = rng.uniform(5.0, 45.0, size=(2, n_bodies))
if n_bodies == 2:
    pos = np.array([[-5.0, 5.0], [0.0, 0.0]])

ref = CPUSerialModel(pos.copy(), dt=0.05, n_timesteps=n_steps, mG=0.5, r0=0.1)
ref.solve(save=False, verbose=False)

cls = ModelFactory.get_model_class(proc)
model = cls(
    pos.copy(),
    dt=0.05,
    n_timesteps=n_steps,
    mG=0.5,
    r0=0.1,
    hilbert_rebalance_every=3,
    tile_size=6,
)
model.solve(save=False, verbose=False)

comm = MPI.COMM_WORLD
assert model.metrics["mpi_ranks"] == comm.Get_size()
np.testing.assert_allclose(model.Pos, ref.Pos, rtol=1e-10, atol=1e-10)
np.testing.assert_allclose(model.Vel, ref.Vel, rtol=1e-10, atol=1e-10)
"""
        env = os.environ.copy()
        env_bin = Path(sys.executable).resolve().parent
        env["PATH"] = f"{env_bin}{os.pathsep}{env.get('PATH', '')}"
        env["PYTHONPATH"] = f"{REPO_DIR}{os.pathsep}{env.get('PYTHONPATH', '')}"

        cases = [
            ("cpu-mpi-even-full", 17, 8, 3),
            ("cpu-mpi-even-symmetric", 17, 8, 3),
            ("cpu-mpi-even-symmetric", 17, 8, 4),
            ("cpu-mpi-hilbert-full", 17, 8, 4),
            ("cpu-mpi-hilbert-symmetric", 17, 8, 4),
            ("cpu-mpi-hilbert-symmetric", 17, 8, 3),
            ("cpu-mpi-even-symmetric", 2, 6, 4),  # N < P edge case
            ("cpu-mpi-hilbert-full", 2, 6, 4),    # N < P edge case
        ]

        for proc, n_bodies, n_steps, n_ranks in cases:
            with self.subTest(proc=proc, n_bodies=n_bodies, n_ranks=n_ranks):
                res = None
                for extra in ([], ["--oversubscribe"]):
                    res = subprocess.run(
                        [
                            MPI_LAUNCHER,
                            *extra,
                            "-n",
                            str(n_ranks),
                            sys.executable,
                            "-c",
                            script,
                            proc,
                            str(n_bodies),
                            str(n_steps),
                        ],
                        env=env,
                        capture_output=True,
                        text=True,
                        check=False,
                    )
                    if res.returncode == 0:
                        break
                    if "not enough slots" not in res.stderr.lower():
                        break
                self.assertEqual(res.returncode, 0, msg=res.stderr)

    @unittest.skipUnless(HAS_MPI4PY and MPI_LAUNCHER is not None, "mpi4py and mpiexec/mpirun required")
    def test_main_cli_and_bench_with_mpi_solvers(self):
        env = os.environ.copy()
        env_bin = Path(sys.executable).resolve().parent
        env["PATH"] = f"{env_bin}{os.pathsep}{env.get('PATH', '')}"

        with tempfile.TemporaryDirectory() as tmp:
            # 1. main.py run under mpiexec should save exactly ONE .npy file (rank 0 only)
            res = subprocess.run(
                [
                    MPI_LAUNCHER,
                    "-n",
                    "2",
                    sys.executable,
                    str(REPO_DIR / "main.py"),
                    "--processor",
                    "cpu-mpi-hilbert-symmetric",
                    "--n-bodies",
                    "14",
                    "--dt",
                    "0.05",
                    "--n-timesteps",
                    "5",
                ],
                cwd=tmp,
                env=env,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(res.returncode, 0, msg=res.stderr)
            saved_npy = list(Path(tmp, "results").glob("*.npy"))
            self.assertEqual(len(saved_npy), 1)
            arr = np.load(saved_npy[0])
            self.assertEqual(arr.shape, (2, 14, 6))

            # 2. bench.py with cpu-mpi-all group alias launches MPI workers and saves CSV/plot
            csv_out = os.path.join(tmp, "mpi_scaling.csv")
            plot_out = os.path.join(tmp, "mpi_scaling.png")
            res_bench = subprocess.run(
                [
                    sys.executable,
                    str(REPO_DIR / "bench.py"),
                    "--processor",
                    "cpu-mpi-all",
                    "--n-cores",
                    "2",
                    "--n-bodies",
                    "12",
                    "24",
                    "--n-timesteps",
                    "3",
                    "--repeats",
                    "1",
                    "--warmup",
                    "0",
                    "--output-data",
                    csv_out,
                    "--output-plot",
                    plot_out,
                ],
                cwd=tmp,
                env=env,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(res_bench.returncode, 0, msg=res_bench.stderr)
            self.assertTrue(os.path.isfile(csv_out))
            self.assertTrue(os.path.isfile(plot_out))
            with open(csv_out, newline="") as f:
                rows = list(csv.DictReader(f))
            self.assertEqual(len(rows), 8)  # 4 MPI processors x 2 N values


# ═════════════════════════════════════════════════════════════════════════════
#  3. GPU Solver Tests
# ═════════════════════════════════════════════════════════════════════════════

class TestGPUSolvers(unittest.TestCase):
    @unittest.skipUnless(HAS_TORCH_CUDA, "PyTorch with CUDA is not available")
    def test_gpu_pytorch_naive_matches_serial(self):
        pos = _make_deterministic_positions(20, seed=23)
        ref = CPUSerialModel(pos.copy(), dt=0.05, n_timesteps=10)
        ref.solve(save=False, verbose=False)

        gpu_naive = GPUPyTorchNaiveModel(pos.copy(), dt=0.05, n_timesteps=10)
        gpu_naive.solve(save=False, verbose=False)
        self.assertEqual(gpu_naive.Pos.shape, (2, 20, 11))
        self.assertTrue(np.all(np.isfinite(gpu_naive.Pos)))
        np.testing.assert_allclose(gpu_naive.Pos, ref.Pos, rtol=1e-3, atol=1e-3)

    @unittest.skipUnless(HAS_TORCH_CUDA, "PyTorch with CUDA is not available")
    def test_gpu_pytorch_upper_triangle_matches_serial(self):
        pos = _make_deterministic_positions(20, seed=29)
        ref = CPUSerialModel(pos.copy(), dt=0.05, n_timesteps=10)
        ref.solve(save=False, verbose=False)

        gpu_tri = GPUPyTorchUpperTriangleModel(pos.copy(), dt=0.05, n_timesteps=10)
        gpu_tri.solve(save=False, verbose=False)
        self.assertEqual(gpu_tri.Pos.shape, (2, 20, 11))
        self.assertTrue(np.all(np.isfinite(gpu_tri.Pos)))
        np.testing.assert_allclose(gpu_tri.Pos, ref.Pos, rtol=1e-3, atol=1e-3)

    @unittest.skipUnless(HAS_NUMBA_CUDA, "Numba CUDA is not available")
    def test_gpu_numba_runs_and_produces_finite_output(self):
        pos = _make_deterministic_positions(36, seed=31)
        gpu_nb = GPUNumbaModel(
            pos.copy(),
            dt=0.05,
            n_timesteps=10,
            n_tile_width=32,
            n_block_height=8,
        )
        gpu_nb.solve(save=False, verbose=False)
        self.assertEqual(gpu_nb.Pos.shape, (2, 36, 11))
        self.assertTrue(np.all(np.isfinite(gpu_nb.Pos)))
        self.assertTrue(np.all(np.isfinite(gpu_nb.Vel)))


# ═════════════════════════════════════════════════════════════════════════════
#  4. Renderer Tests
# ═════════════════════════════════════════════════════════════════════════════

class TestRenderers(unittest.TestCase):
    def setUp(self):
        pos = _make_deterministic_positions(12, seed=5)
        model = CPUSerialModel(pos, dt=0.05, n_timesteps=4)
        self.data = model.solve(save=False, verbose=False)

    def test_extent_calculations(self):
        # Simple known trajectory: t=0 in [0, 10]x[0, 20], t=1 expands to [-5, 15]x[0, 40]
        arr = np.zeros((2, 2, 2))
        arr[:, :, 0] = [[0.0, 10.0], [0.0, 20.0]]
        arr[:, :, 1] = [[-5.0, 15.0], [0.0, 40.0]]

        xlim_full, ylim_full = GenericRenderer.compute_full_extent(arr, buffer_ratio=0.05)
        self.assertAlmostEqual(xlim_full[0], -5.0 - 0.05 * 20.0)
        self.assertAlmostEqual(xlim_full[1], 15.0 + 0.05 * 20.0)
        self.assertAlmostEqual(ylim_full[0], 0.0 - 0.05 * 40.0)
        self.assertAlmostEqual(ylim_full[1], 40.0 + 0.05 * 40.0)

        xlim_init, ylim_init = GenericRenderer.compute_initial_extent(arr, buffer_ratio=0.20)
        self.assertAlmostEqual(xlim_init[0], 0.0 - 0.20 * 10.0)
        self.assertAlmostEqual(xlim_init[1], 10.0 + 0.20 * 10.0)
        self.assertAlmostEqual(ylim_init[0], 0.0 - 0.20 * 20.0)
        self.assertAlmostEqual(ylim_init[1], 20.0 + 0.20 * 20.0)

        # Degenerate zero-span case should pad by 1.0 instead of collapsing
        single = np.ones((2, 1, 2)) * 3.0
        xlim_deg, ylim_deg = GenericRenderer.compute_full_extent(single)
        self.assertEqual(xlim_deg, (2.0, 4.0))
        self.assertEqual(ylim_deg, (2.0, 4.0))

    def test_renderer_factory_and_frame_updates(self):
        args = argparse.Namespace(render="discrete", output="out.mp4", extent="full")
        disc = GenericRenderer.from_args(args, data=self.data)
        self.assertIsInstance(disc, DiscreteRenderer)

        fig, ax = disc._setup_figure(disc.xlim, disc.ylim)
        artists = disc._init_frame(ax, disc.xlim, disc.ylim)
        disc._update_frame(ax, artists, 2, disc.xlim, disc.ylim)
        plt.close(fig)

        args_dens = argparse.Namespace(render="density", output="out.mp4", extent="initial", bins=16)
        dens = GenericRenderer.renderer(args_dens, data=self.data)
        self.assertIsInstance(dens, DensityRenderer)
        self.assertEqual(dens.bins, 16)

        fig, ax = dens._setup_figure(dens.xlim_initial, dens.ylim_initial)
        artists = dens._init_frame(ax, dens.xlim_initial, dens.ylim_initial)
        dens._update_frame(ax, artists, 2, dens.xlim_initial, dens.ylim_initial)
        plt.close(fig)

        with self.assertRaises(ValueError):
            GenericRenderer.from_args(argparse.Namespace(render="invalid"), data=self.data)

    @unittest.skipUnless(HAS_FFMPEG, "ffmpeg is not installed")
    def test_video_rendering_discrete_and_density(self):
        with tempfile.TemporaryDirectory() as tmp:
            out_disc = os.path.join(tmp, "disc.mp4")
            disc = DiscreteRenderer(self.data, output=out_disc, extent="both", fps=10, dpi=50)
            files = disc.render()
            self.assertEqual(len(files), 2)
            for path in files:
                self.assertTrue(os.path.isfile(path))
                self.assertGreater(os.path.getsize(path), 0)

            out_dens = os.path.join(tmp, "dens.mp4")
            dens = DensityRenderer(self.data, output=out_dens, extent="initial", bins=16, fps=10, dpi=50)
            files_dens = dens.render()
            self.assertEqual(files_dens, [out_dens])
            self.assertTrue(os.path.isfile(out_dens))
            self.assertGreater(os.path.getsize(out_dens), 0)

            # Standalone renderers.py CLI test
            npy_path = os.path.join(tmp, "traj.npy")
            np.save(npy_path, self.data)
            cli_out = os.path.join(tmp, "cli_out.mp4")
            res = subprocess.run(
                [
                    sys.executable,
                    str(REPO_DIR / "renderers.py"),
                    "--input", npy_path,
                    "--render", "discrete",
                    "--extent", "full",
                    "--fps", "10",
                    "--dpi", "50",
                    "--output", cli_out,
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(res.returncode, 0, msg=res.stderr)
            self.assertTrue(os.path.isfile(cli_out))


# ═════════════════════════════════════════════════════════════════════════════
#  5. Main CLI Tests
# ═════════════════════════════════════════════════════════════════════════════

class TestMainCLI(unittest.TestCase):
    def test_validate_args_rejects_invalid_n_cores(self):
        parser = main_cli.build_parser()
        args = parser.parse_args([
            "--processor", "cpu-serial",
            "--n-cores", "0",
            "--n-bodies", "10",
            "--dt", "0.05",
            "--n-timesteps", "5",
        ])
        with self.assertRaises(SystemExit):
            main_cli.validate_args(args)

    def test_main_cli_end_to_end_random_and_ic_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            # 1. Random initial conditions
            cmd = [
                sys.executable,
                str(REPO_DIR / "main.py"),
                "--processor", "cpu-serial",
                "--n-bodies", "10",
                "--dt", "0.05",
                "--n-timesteps", "4",
            ]
            if HAS_FFMPEG:
                cmd.extend(["--render", "discrete", "--render-extent", "initial"])

            res = subprocess.run(cmd, cwd=tmp, capture_output=True, text=True, check=False)
            self.assertEqual(res.returncode, 0, msg=res.stderr)

            saved_npy = list(Path(tmp, "results").glob("*.npy"))
            self.assertEqual(len(saved_npy), 1)
            arr = np.load(saved_npy[0])
            self.assertEqual(arr.shape, (2, 10, 5))

            if HAS_FFMPEG:
                saved_mp4 = list(Path(tmp, "renders").glob("*.mp4"))
                self.assertEqual(len(saved_mp4), 1)
                self.assertGreater(saved_mp4[0].stat().st_size, 0)

            # 2. Explicit initial condition file with Barnes-Hut
            ic_path = Path(tmp) / "custom_ic.npy"
            np.save(ic_path, np.array([[1.0, 2.0], [10.0, 20.0], [30.0, 5.0], [15.0, 15.0]]))
            res2 = subprocess.run(
                [
                    sys.executable,
                    str(REPO_DIR / "main.py"),
                    "--processor", "cpu-serial-barnes-hutt",
                    "--initial-condition", str(ic_path),
                    "--theta", "0.5",
                    "--dt", "0.05",
                    "--n-timesteps", "3",
                ],
                cwd=tmp,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(res2.returncode, 0, msg=res2.stderr)
            self.assertEqual(len(list(Path(tmp, "results").glob("*.npy"))), 2)


# ═════════════════════════════════════════════════════════════════════════════
#  6. Benchmark Suite Tests
# ═════════════════════════════════════════════════════════════════════════════

class TestBenchmarkTool(unittest.TestCase):
    def test_theoretical_basis_and_complexity_analysis(self):
        N = np.array([100.0, 200.0, 400.0, 800.0])
        b_n, _ = bench._theoretical_basis(N, "O(N)")
        b_nlogn, _ = bench._theoretical_basis(N, "O(N log N)")
        b_n2, _ = bench._theoretical_basis(N, "O(N^2)")
        np.testing.assert_allclose(b_n, N)
        np.testing.assert_allclose(b_nlogn, N * np.log2(N))
        np.testing.assert_allclose(b_n2, N ** 2)

        # Synthetic exact O(N^2) timing data
        synthetic_results = [
            {"n_bodies": int(n), "wall_mean_s": 1e-6 * (n ** 2)}
            for n in N
        ]
        analysis = bench.analyze_complexity("cpu-serial", synthetic_results)
        self.assertAlmostEqual(analysis["b_empirical"], 2.0, places=5)
        self.assertAlmostEqual(analysis["r2_theoretical"], 1.0, places=5)
        self.assertTrue(analysis["passed"])

    def test_benchmark_runs_end_to_end(self):
        with tempfile.TemporaryDirectory() as tmp:
            csv_out = os.path.join(tmp, "scaling.csv")
            plot_out = os.path.join(tmp, "scaling.png")
            res = subprocess.run(
                [
                    sys.executable,
                    str(REPO_DIR / "bench.py"),
                    "--processor", "cpu-serial", "cpu-serial-barnes-hutt",
                    "--n-bodies", "12", "24",
                    "--n-timesteps", "3",
                    "--repeats", "1",
                    "--warmup", "0",
                    "--output-data", csv_out,
                    "--output-plot", plot_out,
                ],
                cwd=tmp,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(res.returncode, 0, msg=res.stderr)
            self.assertTrue(os.path.isfile(csv_out))
            self.assertTrue(os.path.isfile(plot_out))
            self.assertGreater(os.path.getsize(plot_out), 0)

            with open(csv_out, newline="") as f:
                rows = list(csv.DictReader(f))
            self.assertEqual(len(rows), 4)  # 2 processors x 2 N values
            self.assertIn("device", rows[0])
            self.assertIn("peak_gpu_mem_mb", rows[0])
            self.assertIn("system_id", rows[0])
            self.assertIn("operational_intensity", rows[0])
            self.assertIn("attained_gflops", rows[0])
            self.assertIn("roofline_bound", rows[0])
            roof_plot_out = os.path.join(tmp, "scaling_roofline.png")
            self.assertTrue(os.path.isfile(roof_plot_out))
            self.assertGreater(os.path.getsize(roof_plot_out), 0)

    def test_benchmark_processor_groups_and_separate_gpu_plot(self):
        self.assertEqual(
            bench.resolve_processors(["all"]),
            ModelFactory.available_processors(),
        )
        gpu_procs = bench.resolve_processors(["gpu-all"])
        self.assertIn("gpu-pytorch-naive", gpu_procs)
        self.assertIn("gpu-pytorch-upper-triangle", gpu_procs)
        self.assertIn("gpu-numba", gpu_procs)
        self.assertIn("cpu-numba-upper-triangle", bench.resolve_processors(["cpu-all"]))
        self.assertEqual(
            bench.resolve_processors(["cpu-mpi-all"]),
            [
                "cpu-mpi-even-full",
                "cpu-mpi-even-symmetric",
                "cpu-mpi-hilbert-full",
                "cpu-mpi-hilbert-symmetric",
            ],
        )
        self.assertEqual(
            bench.derive_suffixed_plot_path("benchmarks/complexity_scaling.png", "gpu"),
            "benchmarks/complexity_scaling_gpu.png",
        )

        if not (HAS_TORCH_CUDA or HAS_NUMBA_CUDA):
            return

        with tempfile.TemporaryDirectory() as tmp:
            csv_out = os.path.join(tmp, "scaling.csv")
            plot_out = os.path.join(tmp, "scaling.png")
            gpu_plot_out = os.path.join(tmp, "scaling_gpu.png")
            cpu_plot_out = os.path.join(tmp, "scaling_cpu.png")

            procs = ["cpu-serial"]
            if HAS_NUMBA:
                procs.append("cpu-numba-upper-triangle")
            if HAS_TORCH_CUDA:
                procs.extend(["gpu-pytorch-naive", "gpu-pytorch-upper-triangle"])
            if HAS_NUMBA_CUDA:
                procs.append("gpu-numba")

            res = subprocess.run(
                [
                    sys.executable,
                    str(REPO_DIR / "bench.py"),
                    "--processor", *procs,
                    "--n-bodies", "16", "32",
                    "--n-timesteps", "3",
                    "--repeats", "1",
                    "--warmup", "0",
                    "--output-data", csv_out,
                    "--output-plot", plot_out,
                ],
                cwd=tmp,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(res.returncode, 0, msg=res.stderr)
            for path in (csv_out, plot_out, gpu_plot_out, cpu_plot_out):
                self.assertTrue(os.path.isfile(path), msg=f"Missing expected output: {path}")
                self.assertGreater(os.path.getsize(path), 0)

    def test_benchmark_save_flag_saves_all_runs_with_descriptive_names(self):
        self.assertEqual(
            bench.build_run_filename(
                "gpu-numba", 1000, 100, 0.05, 2, "20261212_160000"
            ),
            "gpu-numba_N1000_T100_dt0.05_rep2_20261212_160000.npy",
        )
        self.assertEqual(
            bench.build_run_filename(
                "cpu-mpi-even-full", 500, 50, 0.02, 1, "20261212_160000", mpi_ranks=4
            ),
            "cpu-mpi-even-full_ranks4_N500_T50_dt0.02_rep1_20261212_160000.npy",
        )

        with tempfile.TemporaryDirectory() as tmp:
            save_dir = os.path.join(tmp, "sim_runs")
            csv_out = os.path.join(tmp, "scaling.csv")
            plot_out = os.path.join(tmp, "scaling.png")
            res = subprocess.run(
                [
                    sys.executable,
                    str(REPO_DIR / "bench.py"),
                    "--processor", "cpu-serial", "cpu-serial-barnes-hutt",
                    "--n-bodies", "10", "16",
                    "--n-timesteps", "3",
                    "--dt", "0.05",
                    "--repeats", "2",
                    "--warmup", "1",
                    "--save",
                    "--save-dir", save_dir,
                    "--output-data", csv_out,
                    "--output-plot", plot_out,
                ],
                cwd=tmp,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(res.returncode, 0, msg=res.stderr)

            saved = sorted(Path(save_dir).glob("*.npy"))
            # 2 processors x 2 N values x 2 repeats = 8 files (warmup excluded)
            self.assertEqual(len(saved), 8)
            names = [p.name for p in saved]
            for proc in ("cpu-serial", "cpu-serial-barnes-hutt"):
                for n_val, expected_shape in ((10, (2, 10, 4)), (16, (2, 16, 4))):
                    for rep in (1, 2):
                        prefix = f"{proc}_N{n_val}_T3_dt0.05_rep{rep}_"
                        matches = [p for p in saved if p.name.startswith(prefix)]
                        self.assertEqual(len(matches), 1, msg=f"Missing {prefix} in {names}")
                        arr = np.load(matches[0])
                        self.assertEqual(arr.shape, expected_shape)


# ═════════════════════════════════════════════════════════════════════════════
#  7. Installer & DelftBlue HPC Configuration Tests
# ═════════════════════════════════════════════════════════════════════════════

class TestInstallerDelftBlue(unittest.TestCase):
    def test_detect_delftblue_heuristics(self):
        with tempfile.TemporaryDirectory() as tmp:
            fake_apps = Path(tmp) / "apps"
            fake_scratch = Path(tmp) / "scratch"

            self.assertTrue(
                install.detect_delftblue(
                    hostname="login01.delftblue.tudelft.nl",
                    environ={},
                    apps_dir=fake_apps,
                    scratch_root=fake_scratch,
                )
            )
            self.assertTrue(
                install.detect_delftblue(
                    hostname="node042",
                    environ={"SLURM_CLUSTER_NAME": "delftblue"},
                    apps_dir=fake_apps,
                    scratch_root=fake_scratch,
                )
            )
            self.assertFalse(
                install.detect_delftblue(
                    hostname="my-laptop.local",
                    environ={"USER": "alice"},
                    apps_dir=fake_apps,
                    scratch_root=fake_scratch,
                )
            )

            # Filesystem heuristic (/apps/generic + /scratch/<user>)
            (fake_apps / "generic").mkdir(parents=True)
            (fake_scratch / "alice").mkdir(parents=True)
            self.assertTrue(
                install.detect_delftblue(
                    hostname="login02",
                    environ={"USER": "alice"},
                    apps_dir=fake_apps,
                    scratch_root=fake_scratch,
                )
            )

    def test_scratch_cache_redirection_and_prefix_resolution(self):
        with tempfile.TemporaryDirectory() as tmp:
            scratch = Path(tmp) / "scratch_user"
            scratch.mkdir()

            env, cache_root = install.build_install_env({}, scratch_dir=scratch)
            self.assertIsNotNone(cache_root)
            self.assertTrue(env["CONDA_PKGS_DIRS"].startswith(str(scratch)))
            self.assertTrue(env["PIP_CACHE_DIR"].startswith(str(scratch)))
            self.assertTrue(env["TMPDIR"].startswith(str(scratch)))
            self.assertTrue(Path(env["CONDA_PKGS_DIRS"]).is_dir())

            # DelftBlue auto storage -> /scratch/$USER/conda_envs/nbody
            prefix_auto = install.resolve_default_conda_prefix(
                is_delftblue=True,
                env_storage="auto",
                env_name="nbody",
                explicit_prefix=None,
                scratch_dir=scratch,
            )
            self.assertEqual(prefix_auto, scratch / "conda_envs" / "nbody")

            # DelftBlue home storage -> ~/conda_envs/nbody
            prefix_home = install.resolve_default_conda_prefix(
                is_delftblue=True,
                env_storage="home",
                env_name="nbody",
                explicit_prefix=None,
                scratch_dir=scratch,
            )
            self.assertEqual(prefix_home, Path.home() / "conda_envs" / "nbody")

            # Local workstation default -> None (standard named conda env)
            prefix_local = install.resolve_default_conda_prefix(
                is_delftblue=False,
                env_storage="auto",
                env_name="nbody",
                explicit_prefix=None,
                scratch_dir=None,
            )
            self.assertIsNone(prefix_local)

            # Active ~/conda_envs/nbody prefix on DelftBlue is reused in place
            fake_home_env = Path(tmp) / "home_user" / "conda_envs" / "nbody"
            (fake_home_env / "conda-meta").mkdir(parents=True)
            (fake_home_env / "bin").mkdir(parents=True)
            fake_py = fake_home_env / "bin" / "python"
            fake_py.write_text("#!/bin/sh\n", encoding="utf-8")
            fake_py.chmod(0o755)

            detected_active = install.detect_active_conda_prefix(
                "nbody",
                environ={"CONDA_PREFIX": str(fake_home_env)},
                sys_prefix=fake_home_env,
            )
            self.assertEqual(detected_active, fake_home_env.resolve())
            self.assertEqual(install._conda_prefix_for_python(fake_py), fake_home_env)

            prefix_reused = install.resolve_default_conda_prefix(
                is_delftblue=True,
                env_storage="auto",
                env_name="nbody",
                explicit_prefix=None,
                scratch_dir=scratch,
                active_prefix=detected_active,
            )
            self.assertEqual(prefix_reused, fake_home_env.resolve())

            # Existing ~/conda_envs/nbody is reused if /scratch/$USER/conda_envs/nbody doesn't exist yet
            prefix_existing_home = install.resolve_default_conda_prefix(
                is_delftblue=True,
                env_storage="auto",
                env_name="nbody",
                explicit_prefix=None,
                scratch_dir=scratch,
                active_prefix=None,
                existing_home_prefix=fake_home_env,
            )
            self.assertEqual(prefix_existing_home, fake_home_env.resolve())

            # find_conda discovers conda via CONDA_EXE or conda-meta/history even off PATH
            fake_conda_root = Path(tmp) / "apps" / "miniforge3"
            (fake_conda_root / "bin").mkdir(parents=True)
            fake_conda_bin = fake_conda_root / "bin" / "conda"
            fake_conda_bin.write_text("#!/bin/sh\n", encoding="utf-8")
            fake_conda_bin.chmod(0o755)

            found_env, _ = install.find_conda(
                try_module_load=False,
                environ={"CONDA_EXE": str(fake_conda_bin), "PATH": ""},
            )
            self.assertEqual(found_env, str(fake_conda_bin))

            (fake_home_env / "conda-meta" / "history").write_text(
                f"==> 2026-12-10 <==\n# cmd: {fake_conda_bin} create -p {fake_home_env}\n",
                encoding="utf-8",
            )
            found_hist, _ = install.find_conda(
                try_module_load=False,
                environ={"PATH": ""},
                active_prefix=fake_home_env,
            )
            self.assertEqual(found_hist, str(fake_conda_bin))

    def test_delftblue_login_node_cuda_selection_and_sbatch_template(self):
        # Login node has driver_cuda=None; DelftBlue still selects CUDA 12 wheels for V100/A100
        torch_tag, numba_extra = install.select_cuda_tags(None, is_delftblue=True)
        self.assertEqual((torch_tag, numba_extra), ("cu126", "cu12"))

        script = install.format_delftblue_sbatch_script(
            activate_target="/scratch/netid/conda_envs/nbody",
            mode="conda",
            conda_base=None,
            loaded_via_module=True,
        )
        self.assertIn("#SBATCH --gpus-per-task=1", script)
        self.assertNotIn("--gres=gpu", script)
        self.assertIn("module load miniconda3", script)
        self.assertIn("unset CONDA_SHLVL", script)
        self.assertIn("etc/profile.d/conda.sh", script)
        self.assertIn('conda activate "/scratch/netid/conda_envs/nbody"', script)


# ═════════════════════════════════════════════════════════════════════════════
#  8. Roofline Hardware Auto-Detection & Performance Model Tests
# ═════════════════════════════════════════════════════════════════════════════

class TestRooflineModel(unittest.TestCase):
    def test_all_delftblue_nodes_and_ryzen_6850u_profiles_exist(self):
        expected_ids = {
            "delftblue-compute-p1",
            "delftblue-compute-p2",
            "delftblue-memory-a",
            "delftblue-memory-b",
            "delftblue-gpu-v100",
            "delftblue-gpu-a100",
            "delftblue-gpu-a100-small",
            "delftblue-visual",
            "delftblue-login",
            "laptop-ryzen7-pro-6850u",
            "workstation-xeon-e5-2680v3",
        }
        self.assertEqual(set(roofline.SYSTEM_PROFILES.keys()), expected_ids)

        # Spot-check architectural formulas
        p1 = roofline.SYSTEM_PROFILES["delftblue-compute-p1"]
        self.assertAlmostEqual(p1.cpu_peak_fp64_gflops, 48 * 3.0 * 32)
        self.assertAlmostEqual(p1.cpu_mem_bw_gbs, 281.6)

        p2 = roofline.SYSTEM_PROFILES["delftblue-compute-p2"]
        self.assertAlmostEqual(p2.cpu_peak_fp64_gflops, 64 * 2.1 * 32)
        self.assertAlmostEqual(p2.cpu_mem_bw_gbs, 614.4)

        lap = roofline.SYSTEM_PROFILES["laptop-ryzen7-pro-6850u"]
        self.assertAlmostEqual(lap.cpu_peak_fp64_gflops, 8 * 2.7 * 16)
        self.assertAlmostEqual(lap.cpu_per_core_fp64_gflops, 43.2)

        xeon = roofline.SYSTEM_PROFILES["workstation-xeon-e5-2680v3"]
        self.assertAlmostEqual(xeon.cpu_peak_fp64_gflops, 12 * 2.5 * 16)
        self.assertAlmostEqual(xeon.cpu_mem_bw_gbs, 68.0)

    def test_auto_detection_of_every_delftblue_node_and_laptop(self):
        # 1. Laptop Ryzen 7 PRO 6850U
        det_lap = roofline.detect_system_profile(
            cpu_brand="AMD Ryzen 7 PRO 6850U with Radeon Graphics",
            physical_cores=8,
            total_ram_gb=16.0,
            gpu_name="",
            hostname="my-laptop",
            environ={},
        )
        self.assertEqual(det_lap.profile.system_id, "laptop-ryzen7-pro-6850u")
        self.assertEqual(det_lap.active_cpu_cores, 8)

        det_xeon = roofline.detect_system_profile(
            cpu_brand="Intel(R) Xeon(R) CPU E5-2680 v3 @ 2.50GHz",
            physical_cores=12,
            total_ram_gb=80.0,
            gpu_name="NVIDIA T400",
            hostname="my-workstation",
            environ={},
        )
        self.assertEqual(det_xeon.profile.system_id, "workstation-xeon-e5-2680v3")
        self.assertEqual(det_xeon.active_cpu_cores, 12)

        # 2. DelftBlue compute-p1 vs memory-a vs memory-b (distinguished by RAM)
        for ram, expected in (
            (192.0, "delftblue-compute-p1"),
            (768.0, "delftblue-memory-a"),
            (1536.0, "delftblue-memory-b"),
        ):
            det = roofline.detect_system_profile(
                cpu_brand="Intel(R) Xeon(R) Gold 6248R CPU @ 3.00GHz",
                physical_cores=48,
                total_ram_gb=ram,
                gpu_name="",
                hostname="node001.delftblue.tudelft.nl",
                environ={"SLURM_CPUS_ON_NODE": "12"},
            )
            self.assertEqual(det.profile.system_id, expected)
            self.assertEqual(det.active_cpu_cores, 12)

        # 3. DelftBlue compute-p2
        det_p2 = roofline.detect_system_profile(
            cpu_brand="Intel(R) Xeon(R) Gold 6448Y",
            physical_cores=64,
            total_ram_gb=256.0,
            gpu_name="",
            hostname="node250.delftblue.tudelft.nl",
            environ={},
        )
        self.assertEqual(det_p2.profile.system_id, "delftblue-compute-p2")

        # 4. DelftBlue gpu-v100
        det_v100 = roofline.detect_system_profile(
            cpu_brand="AMD EPYC 7402 24-Core Processor",
            physical_cores=48,
            total_ram_gb=256.0,
            gpu_name="Tesla V100S-PCIE-32GB",
            hostname="gpu01.delftblue.tudelft.nl",
            environ={"SLURM_JOB_PARTITION": "gpu-v100"},
        )
        self.assertEqual(det_v100.profile.system_id, "delftblue-gpu-v100")

        # 5. DelftBlue gpu-a100 and gpu-a100-small (MIG)
        det_a100 = roofline.detect_system_profile(
            cpu_brand="Intel(R) Xeon(R) Gold 6448Y",
            physical_cores=64,
            total_ram_gb=512.0,
            gpu_name="NVIDIA A100 80GB PCIe",
            hostname="gpu11.delftblue.tudelft.nl",
            environ={"SLURM_JOB_PARTITION": "gpu-a100"},
        )
        self.assertEqual(det_a100.profile.system_id, "delftblue-gpu-a100")

        det_mig = roofline.detect_system_profile(
            cpu_brand="Intel(R) Xeon(R) Gold 6448Y",
            physical_cores=64,
            total_ram_gb=512.0,
            gpu_name="NVIDIA A100 80GB PCIe MIG 1g.10gb",
            hostname="gpu12.delftblue.tudelft.nl",
            environ={},
        )
        self.assertEqual(det_mig.profile.system_id, "delftblue-gpu-a100-small")

        # 6. DelftBlue visual & login nodes (both use Xeon Gold 6226R)
        det_vis = roofline.detect_system_profile(
            cpu_brand="Intel(R) Xeon(R) Gold 6226R CPU @ 2.90GHz",
            physical_cores=32,
            total_ram_gb=192.0,
            gpu_name="Quadro RTX 4000",
            hostname="visual01.delftblue.tudelft.nl",
            environ={},
        )
        self.assertEqual(det_vis.profile.system_id, "delftblue-visual")

        det_login = roofline.detect_system_profile(
            cpu_brand="Intel(R) Xeon(R) Gold 6226R CPU @ 2.90GHz",
            physical_cores=32,
            total_ram_gb=384.0,
            gpu_name="",
            hostname="login01.delftblue.tudelft.nl",
            environ={},
        )
        self.assertEqual(det_login.profile.system_id, "delftblue-login")

    def test_roofline_work_traffic_and_cli_list_systems(self):
        # Symmetric MPI solver must execute ~half the FLOPs of Full MPI solver
        w_full = roofline.estimate_solver_work_and_traffic(
            "cpu-mpi-even-full", n_bodies=500, n_timesteps=20, mpi_ranks=4
        )
        w_sym = roofline.estimate_solver_work_and_traffic(
            "cpu-mpi-even-symmetric", n_bodies=500, n_timesteps=20, mpi_ranks=4
        )
        w_hilb = roofline.estimate_solver_work_and_traffic(
            "cpu-mpi-hilbert-full", n_bodies=500, n_timesteps=20, mpi_ranks=4
        )
        self.assertLess(w_sym["total_flops"], 0.65 * w_full["total_flops"])
        self.assertGreater(
            w_hilb["operational_intensity"], w_full["operational_intensity"]
        )

        # CLI --list-systems exits 0 and lists all DelftBlue & laptop profiles
        res = subprocess.run(
            [sys.executable, str(REPO_DIR / "bench.py"), "--list-systems"],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(res.returncode, 0, msg=res.stderr)
        self.assertIn("delftblue-compute-p1", res.stdout)
        self.assertIn("delftblue-gpu-a100", res.stdout)
        self.assertIn("laptop-ryzen7-pro-6850u", res.stdout)
        self.assertIn("workstation-xeon-e5-2680v3", res.stdout)


if __name__ == "__main__":
    unittest.main(verbosity=2)
