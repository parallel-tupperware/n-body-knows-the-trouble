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
    CPUMPIEvenSymmetricFP32Model,
    CPUMPIEvenSymmetricModel,
    CPUMPIHilbertFullModel,
    CPUMPIHilbertSymmetricModel,
    CPUMPINumbaSymmetricModel,
    CPUNumbaBarnesHuttFP32Model,
    CPUNumbaBarnesHuttModel,
    CPUNumbaFMMFP32Model,
    CPUNumbaFMMModel,
    CPUNumbaUpperTriangleModel,
    CPUSerialBarnesHuttFP32Model,
    CPUSerialBarnesHuttModel,
    CPUSerialFMMFP32Model,
    CPUSerialFMMModel,
    CPUSerialModel,
    DEFAULT_MG,
    DEFAULT_R0,
    DEFAULT_SIDE_LEN,
    GenericModel,
    GPUNumbaModel,
    GPUPyTorchNaiveModel,
    GPUPyTorchUpperTriangleModel,
    build_fmm_sparse_tables,
    folded_cyclic_rows,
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
            "cpu-serial-barnes-hutt-fp32",
            "cpu-serial-fmm",
            "cpu-serial-fmm-fp32",
            "cpu-numba-upper-triangle",
            "cpu-numba-barnes-hutt",
            "cpu-numba-barnes-hutt-fp32",
            "cpu-numba-fmm",
            "cpu-numba-fmm-fp32",
            "cpu-mpi-even-full",
            "cpu-mpi-even-symmetric",
            "cpu-mpi-even-symmetric-fp32",
            "cpu-mpi-hilbert-full",
            "cpu-mpi-hilbert-symmetric",
            "cpu-mpi-numba-symmetric",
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

        nb_bh = ModelFactory.from_args(
            argparse.Namespace(
                processor="cpu-numba-barnes-hutt",
                initial_condition=None,
                n_bodies=12,
                dt=0.05,
                n_timesteps=3,
                theta=0.35,
            )
        )
        self.assertIsInstance(nb_bh, CPUNumbaBarnesHuttModel)
        self.assertEqual(nb_bh.theta, 0.35)
        self.assertEqual(nb_bh.EXPECTED_COMPLEXITY, "O(N log N)")

        nb_fmm = ModelFactory.from_args(
            argparse.Namespace(
                processor="cpu-numba-fmm",
                initial_condition=None,
                n_bodies=12,
                dt=0.05,
                n_timesteps=3,
                theta=0.45,
                fmm_order=6,
            )
        )
        self.assertIsInstance(nb_fmm, CPUNumbaFMMModel)
        self.assertEqual(nb_fmm.theta, 0.45)
        self.assertEqual(nb_fmm.order, 6)
        self.assertEqual(nb_fmm.EXPECTED_COMPLEXITY, "O(N)")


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

    def test_fmm_sparse_tables_match_serial_dense_tables(self):
        pos = _make_deterministic_positions(10, seed=41)
        serial_fmm = CPUSerialFMMModel(pos.copy(), dt=0.05, n_timesteps=1, order=5)
        sparse = build_fmm_sparse_tables(5)

        K = serial_fmm._n_terms
        self.assertEqual(sparse["n_terms"], K)
        np.testing.assert_array_equal(sparse["alpha_arr"], serial_fmm._alpha_arr)
        np.testing.assert_array_equal(sparse["beta_arr"], serial_fmm._beta_arr)

        # Reconstruct dense matrices from sparse lists and verify exact match
        C_m2l = np.zeros((K, K), dtype=float)
        U_m2l = np.zeros((K, K), dtype=int)
        V_m2l = np.zeros((K, K), dtype=int)
        for idx in range(len(sparse["m2l_i"])):
            i, j = int(sparse["m2l_i"][idx]), int(sparse["m2l_j"][idx])
            C_m2l[i, j] = sparse["m2l_c"][idx]
            U_m2l[i, j] = sparse["m2l_u"][idx]
            V_m2l[i, j] = sparse["m2l_v"][idx]
        np.testing.assert_allclose(C_m2l, serial_fmm._C_m2l)
        np.testing.assert_array_equal(U_m2l, serial_fmm._U_m2l)
        np.testing.assert_array_equal(V_m2l, serial_fmm._V_m2l)

        C_m2m = np.zeros((K, K), dtype=float)
        for idx in range(len(sparse["m2m_i"])):
            C_m2m[int(sparse["m2m_i"][idx]), int(sparse["m2m_j"][idx])] = sparse["m2m_c"][idx]
        np.testing.assert_allclose(C_m2m, serial_fmm._C_m2m)

        C_l2l = np.zeros((K, K), dtype=float)
        for idx in range(len(sparse["l2l_i"])):
            C_l2l[int(sparse["l2l_i"][idx]), int(sparse["l2l_j"][idx])] = sparse["l2l_c"][idx]
        np.testing.assert_allclose(C_l2l, serial_fmm._C_l2l)

    @unittest.skipUnless(HAS_NUMBA, "numba is not installed")
    def test_cpu_numba_barnes_hutt_matches_serial(self):
        pos = _make_deterministic_positions(24, seed=37)
        ref = CPUSerialModel(pos.copy(), dt=0.05, n_timesteps=10)
        ref.solve(save=False, verbose=False)

        # Exact mode (theta = 0.0) must match direct O(N^2) serial solver
        nb_exact = CPUNumbaBarnesHuttModel(pos.copy(), dt=0.05, n_timesteps=10, theta=0.0)
        nb_exact.solve(save=False, verbose=False)
        self.assertTrue(np.all(np.isfinite(nb_exact.Pos)))
        np.testing.assert_allclose(nb_exact.Pos, ref.Pos, rtol=1e-10, atol=1e-10)

        # Approximate mode (theta = 0.5) must match CPUSerialBarnesHuttModel closely
        serial_bh = CPUSerialBarnesHuttModel(pos.copy(), dt=0.05, n_timesteps=10, theta=0.5)
        serial_bh.solve(save=False, verbose=False)
        nb_bh = CPUNumbaBarnesHuttModel(pos.copy(), dt=0.05, n_timesteps=10, theta=0.5)
        nb_bh.solve(save=False, verbose=False)
        self.assertTrue(np.all(np.isfinite(nb_bh.Pos)))
        np.testing.assert_allclose(nb_bh.Pos, serial_bh.Pos, rtol=1e-10, atol=1e-10)
        np.testing.assert_allclose(nb_bh.Vel, serial_bh.Vel, rtol=1e-10, atol=1e-10)

    @unittest.skipUnless(HAS_NUMBA, "numba is not installed")
    def test_cpu_numba_fmm_matches_serial(self):
        pos = _make_deterministic_positions(32, seed=43)
        ref = CPUSerialModel(pos.copy(), dt=0.05, n_timesteps=8)
        ref.solve(save=False, verbose=False)

        serial_fmm = CPUSerialFMMModel(pos.copy(), dt=0.05, n_timesteps=8, theta=0.5, order=5)
        serial_fmm.solve(save=False, verbose=False)

        nb_fmm = CPUNumbaFMMModel(pos.copy(), dt=0.05, n_timesteps=8, theta=0.5, order=5)
        nb_fmm.solve(save=False, verbose=False)
        self.assertEqual(nb_fmm.Pos.shape, (2, 32, 9))
        self.assertTrue(np.all(np.isfinite(nb_fmm.Pos)))
        np.testing.assert_allclose(nb_fmm.Pos, serial_fmm.Pos, rtol=1e-10, atol=1e-10)
        np.testing.assert_allclose(nb_fmm.Vel, serial_fmm.Vel, rtol=1e-10, atol=1e-10)
        self.assertLess(np.max(np.abs(nb_fmm.Pos - ref.Pos)), 1e-2)

    def test_fp32_serial_barnes_hutt_and_fmm_match_fp64(self):
        pos = _make_deterministic_positions(24, seed=53)
        ref_bh = CPUSerialBarnesHuttModel(pos.copy(), dt=0.05, n_timesteps=8, theta=0.5)
        ref_bh.solve(save=False, verbose=False)
        bh32 = CPUSerialBarnesHuttFP32Model(pos.copy(), dt=0.05, n_timesteps=8, theta=0.5)
        bh32.solve(save=False, verbose=False)
        self.assertEqual(bh32.Pos.dtype, np.float32)
        self.assertEqual(bh32.Vel.dtype, np.float32)
        np.testing.assert_allclose(bh32.Pos, ref_bh.Pos, rtol=1e-4, atol=1e-4)

        ref_fmm = CPUSerialFMMModel(pos.copy(), dt=0.05, n_timesteps=8, theta=0.5, order=5)
        ref_fmm.solve(save=False, verbose=False)
        fmm32 = CPUSerialFMMFP32Model(pos.copy(), dt=0.05, n_timesteps=8, theta=0.5, order=5)
        fmm32.solve(save=False, verbose=False)
        self.assertEqual(fmm32.Pos.dtype, np.float32)
        self.assertEqual(fmm32.Vel.dtype, np.float32)
        np.testing.assert_allclose(fmm32.Pos, ref_fmm.Pos, rtol=1e-4, atol=1e-4)

        # Verify Roofline reports FP32 precision and 2x operational intensity vs FP64
        w64 = roofline.estimate_solver_work_and_traffic("cpu-mpi-even-symmetric", 1000, 20, mpi_ranks=4)
        w32 = roofline.estimate_solver_work_and_traffic("cpu-mpi-even-symmetric-fp32", 1000, 20, mpi_ranks=4)
        self.assertEqual(w64["precision"], "FP64")
        self.assertEqual(w32["precision"], "FP32")
        self.assertAlmostEqual(w32["operational_intensity"], 2.0 * w64["operational_intensity"], places=5)

    @unittest.skipUnless(HAS_NUMBA, "numba is not installed")
    def test_fp32_numba_barnes_hutt_and_fmm_match_fp64(self):
        pos = _make_deterministic_positions(24, seed=59)
        ref_bh = CPUSerialBarnesHuttModel(pos.copy(), dt=0.05, n_timesteps=8, theta=0.5)
        ref_bh.solve(save=False, verbose=False)
        nb_bh32 = CPUNumbaBarnesHuttFP32Model(pos.copy(), dt=0.05, n_timesteps=8, theta=0.5)
        nb_bh32.solve(save=False, verbose=False)
        self.assertEqual(nb_bh32.Pos.dtype, np.float32)
        np.testing.assert_allclose(nb_bh32.Pos, ref_bh.Pos, rtol=1e-4, atol=1e-4)

        ref_fmm = CPUSerialFMMModel(pos.copy(), dt=0.05, n_timesteps=8, theta=0.5, order=5)
        ref_fmm.solve(save=False, verbose=False)
        nb_fmm32 = CPUNumbaFMMFP32Model(pos.copy(), dt=0.05, n_timesteps=8, theta=0.5, order=5)
        nb_fmm32.solve(save=False, verbose=False)
        self.assertEqual(nb_fmm32.Pos.dtype, np.float32)
        np.testing.assert_allclose(nb_fmm32.Pos, ref_fmm.Pos, rtol=1e-4, atol=1e-4)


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

    def test_folded_cyclic_rows_exact_coverage_and_balance_for_4_to_32_ranks(self):
        # Verify exact partition of rows 0..N-2 and near-perfect pair balance across 4, 8, 16, 32 ranks
        for n_bodies, size in ((1000, 4), (1000, 8), (1000, 16), (1000, 32), (17, 3), (2, 4)):
            all_rows: list[int] = []
            pair_loads: list[int] = []
            for r in range(size):
                rows = folded_cyclic_rows(n_bodies, r, size)
                self.assertTrue(np.all(np.diff(rows) > 0))
                all_rows.extend(rows.tolist())
                pair_loads.append(int(sum(n_bodies - 1 - int(i) for i in rows)))

            expected_rows = list(range(max(0, n_bodies - 1)))
            self.assertEqual(sorted(all_rows), expected_rows)
            self.assertEqual(sum(pair_loads), n_bodies * (n_bodies - 1) // 2)

            if n_bodies == 1000:
                avg = sum(pair_loads) / size
                max_rel_imbalance = max(abs(load - avg) / avg for load in pair_loads)
                self.assertLess(max_rel_imbalance, 0.01)

    @unittest.skipUnless(HAS_MPI4PY and HAS_NUMBA, "mpi4py and numba are required")
    def test_cpu_mpi_numba_symmetric_single_rank_matches_serial(self):
        pos = _make_deterministic_positions(21, seed=107)
        ref = CPUSerialModel(pos.copy(), dt=0.05, n_timesteps=12, mG=0.3, r0=0.1)
        ref.solve(save=False, verbose=False)

        model = CPUMPINumbaSymmetricModel(
            pos.copy(), dt=0.05, n_timesteps=12, mG=0.3, r0=0.1, row_block=4, col_tile=8
        )
        traj = model.solve(save=False, verbose=False)
        self.assertEqual(traj.shape, (2, 21, 13))
        self.assertTrue(np.all(np.isfinite(traj)))
        np.testing.assert_allclose(traj, ref.Pos, rtol=1e-10, atol=1e-10)
        np.testing.assert_allclose(model.Vel, ref.Vel, rtol=1e-10, atol=1e-10)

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
        if HAS_NUMBA:
            cases.extend([
                ("cpu-mpi-numba-symmetric", 17, 8, 3),
                ("cpu-mpi-numba-symmetric", 17, 8, 4),
                ("cpu-mpi-numba-symmetric", 2, 6, 4),  # N < P edge case
            ])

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
            expected_mpi_procs = 6 if HAS_NUMBA else 5
            self.assertEqual(len(rows), expected_mpi_procs * 2)  # MPI processors x 2 N values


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
            self.assertIn("cpu_model", rows[0])
            self.assertIn("gpu_model", rows[0])
            self.assertNotEqual(rows[0]["system_id"], "generic-host")
            self.assertTrue(len(rows[0]["cpu_model"]) > 0)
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
        cpu_procs = bench.resolve_processors(["cpu-all"])
        self.assertIn("cpu-numba-upper-triangle", cpu_procs)
        self.assertIn("cpu-numba-barnes-hutt", cpu_procs)
        self.assertIn("cpu-numba-fmm", cpu_procs)
        self.assertEqual(
            bench.resolve_processors(["cpu-mpi-all"]),
            [
                "cpu-mpi-even-full",
                "cpu-mpi-even-symmetric",
                "cpu-mpi-even-symmetric-fp32",
                "cpu-mpi-hilbert-full",
                "cpu-mpi-hilbert-symmetric",
                "cpu-mpi-numba-symmetric",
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

    def test_benchmark_multi_n_cores_sweep(self):
        from unittest import mock

        # Parser accepts multiple --n-cores values and normalizes/deduplicates them
        parser = bench.build_parser()
        parsed = parser.parse_args([
            "--processor", "cpu-mpi-numba-symmetric",
            "--n-cores", "4", "8", "16", "32", "8",
            "--n-bodies", "100", "200",
        ])
        self.assertEqual(bench.normalize_n_cores(parsed.n_cores), [4, 8, 16, 32])
        with self.assertRaises(ValueError):
            bench.normalize_n_cores([4, 0])

        labels = [
            bench.format_series_label("cpu-mpi-numba-symmetric", c, multi_core=True)
            for c in (4, 8, 16, 32)
        ]
        self.assertEqual(
            labels,
            [
                "cpu-mpi-numba-symmetric (4C)",
                "cpu-mpi-numba-symmetric (8C)",
                "cpu-mpi-numba-symmetric (16C)",
                "cpu-mpi-numba-symmetric (32C)",
            ],
        )
        pal = bench.build_series_palette(labels)
        self.assertEqual(len(set(pal.values())), 4)

        # End-to-end main() sweep across 4, 8, 16, 32 cores (mocking MPI execution so it runs anywhere)
        recorded_calls: list[tuple[str, int]] = []

        def fake_run(proc, run_args, *, detected=None):
            c = int(run_args.n_cores)
            recorded_calls.append((proc, c))
            rows = []
            for n in run_args.n_bodies:
                wall = (1e-6 * (n ** 2)) / c
                entry = {
                    "processor": proc,
                    "device": "CPU",
                    "expected_big_o": "O(N^2)",
                    "n_bodies": n,
                    "wall_mean_s": wall,
                    "wall_std_s": 0.0,
                    "cpu_mean_s": wall * c,
                    "step_time_mean_ms": wall * 1000.0 / run_args.n_timesteps,
                    "step_time_std_ms": 0.0,
                    "peak_heap_mb": 2.0,
                    "peak_gpu_mem_mb": 0.0,
                    "rss_mb": 50.0,
                    "pairs_per_s_m_mean": (n * (n - 1) * 0.5 * run_args.n_timesteps / wall) / 1e6,
                    "pairs_per_s_m_std": 0.0,
                    "body_steps_per_s_mean": (n * run_args.n_timesteps) / wall,
                    "body_steps_per_s_std": 0.0,
                    "mpi_ranks": c,
                }
                roofline.enrich_entry_with_roofline(
                    entry,
                    detected,
                    n_timesteps=run_args.n_timesteps,
                    n_cores=c,
                    mpi_ranks=c,
                )
                rows.append(entry)
            return rows

        det_sys = roofline.detect_system_profile(
            cpu_brand="AMD EPYC 9654",
            cpu_flags={"avx512f"},
            physical_cores=32,
            total_ram_gb=128.0,
            gpu_name="",
            run_probe=False,
            peak_cpu_fp64_gflops_override=2000.0,
            peak_cpu_bw_gbs_override=300.0,
        )

        with tempfile.TemporaryDirectory() as tmp:
            csv_out = os.path.join(tmp, "sweep.csv")
            plot_out = os.path.join(tmp, "sweep.png")
            roof_out = os.path.join(tmp, "sweep_roofline.png")
            with (
                mock.patch.object(bench, "_mpi_env_rank_size", return_value=None),
                mock.patch.object(bench, "_resolve_detected_system", return_value=det_sys),
                mock.patch.object(bench, "run_benchmark_for_processor", side_effect=fake_run),
            ):
                bench.main([
                    "--processor", "cpu-mpi-numba-symmetric",
                    "--n-cores", "4", "8", "16", "32",
                    "--n-bodies", "200", "400",
                    "--n-timesteps", "10",
                    "--repeats", "1",
                    "--warmup", "0",
                    "--output-data", csv_out,
                    "--output-plot", plot_out,
                    "--output-roofline-plot", roof_out,
                ])

            self.assertEqual(
                recorded_calls,
                [
                    ("cpu-mpi-numba-symmetric", 4),
                    ("cpu-mpi-numba-symmetric", 8),
                    ("cpu-mpi-numba-symmetric", 16),
                    ("cpu-mpi-numba-symmetric", 32),
                ],
            )
            self.assertTrue(os.path.isfile(csv_out))
            self.assertTrue(os.path.isfile(plot_out))
            self.assertTrue(os.path.isfile(roof_out))
            with open(csv_out, newline="") as f:
                csv_rows = list(csv.DictReader(f))
            self.assertEqual(len(csv_rows), 8)  # 4 core counts x 2 N values
            self.assertEqual(
                sorted({int(r["mpi_ranks"]) for r in csv_rows}),
                [4, 8, 16, 32],
            )

    def test_benchmark_slide_plot_directories_16_9_lin_and_log(self):
        import struct
        from unittest import mock

        # Verify --plot-pgu alias maps to plot_gpu as well as --plot-gpu
        parser = bench.build_parser()
        p_alias = parser.parse_args(["--plot-pgu", "/tmp/gpu_out"])
        self.assertEqual(p_alias.plot_gpu, "/tmp/gpu_out")

        def _png_size(path: Path) -> tuple[int, int]:
            with open(path, "rb") as f:
                header = f.read(24)
            self.assertEqual(header[:8], b"\x89PNG\r\n\x1a\n")
            return struct.unpack(">II", header[16:24])

        def fake_run(proc, run_args, *, detected=None):
            c = int(run_args.n_cores) if bench.is_mpi_processor(proc) else 1
            is_gpu = bench.is_gpu_processor(proc)
            rows = []
            for n in run_args.n_bodies:
                wall = (1e-6 * (n ** 2)) / (20.0 if is_gpu else c)
                entry = {
                    "processor": proc,
                    "device": "GPU" if is_gpu else "CPU",
                    "expected_big_o": "O(N^2)",
                    "n_bodies": n,
                    "wall_mean_s": wall,
                    "wall_std_s": wall * 0.05,
                    "cpu_mean_s": wall * c,
                    "step_time_mean_ms": wall * 1000.0 / run_args.n_timesteps,
                    "step_time_std_ms": 0.01,
                    "peak_heap_mb": 4.0 * (n / 100.0),
                    "peak_gpu_mem_mb": 64.0 * (n / 100.0) if is_gpu else 0.0,
                    "rss_mb": 60.0,
                    "pairs_per_s_m_mean": (n * (n - 1) * 0.5 * run_args.n_timesteps / wall) / 1e6,
                    "pairs_per_s_m_std": 0.05,
                    "body_steps_per_s_mean": (n * run_args.n_timesteps) / wall,
                    "body_steps_per_s_std": 0.0,
                    "mpi_ranks": c,
                }
                roofline.enrich_entry_with_roofline(
                    entry,
                    detected,
                    n_timesteps=run_args.n_timesteps,
                    n_cores=c,
                    mpi_ranks=c,
                )
                rows.append(entry)
            return rows

        det_sys = roofline.detect_system_profile(
            cpu_brand="AMD EPYC 9654",
            cpu_flags={"avx512f"},
            physical_cores=32,
            total_ram_gb=128.0,
            gpu_name="NVIDIA GeForce RTX 5090",
            gpu_count=1,
            gpu_vram_gb=32.0,
            run_probe=False,
            peak_cpu_fp64_gflops_override=2000.0,
            peak_cpu_bw_gbs_override=300.0,
            peak_gpu_fp32_gflops_override=95000.0,
            peak_gpu_bw_gbs_override=1600.0,
        )

        with tempfile.TemporaryDirectory() as tmp:
            serial_dir = Path(tmp) / "serial_plots"
            mpi_dir = Path(tmp) / "mpi_plots"
            gpu_dir = Path(tmp) / "gpu_plots"
            csv_out = os.path.join(tmp, "all.csv")

            with (
                mock.patch.object(bench, "_mpi_env_rank_size", return_value=None),
                mock.patch.object(bench, "_resolve_detected_system", return_value=det_sys),
                mock.patch.object(bench, "run_benchmark_for_processor", side_effect=fake_run),
            ):
                bench.main([
                    "--processor", "cpu-serial", "cpu-mpi-numba-symmetric", "gpu-numba",
                    "--n-cores", "4", "8",
                    "--n-bodies", "100", "200",
                    "--n-timesteps", "10",
                    "--repeats", "1",
                    "--warmup", "0",
                    "--output-data", csv_out,
                    "--plot-serial", str(serial_dir),
                    "--plot-mpi", str(mpi_dir),
                    "--plot-pgu", str(gpu_dir),
                ])

            expected_serial = {
                "serial_wall_time_lin_lin.png",
                "serial_wall_time_log_log.png",
                "serial_step_time_lin_lin.png",
                "serial_step_time_log_log.png",
                "serial_throughput_pairs_lin_lin.png",
                "serial_throughput_pairs_log_log.png",
                "serial_memory_heap_lin_lin.png",
                "serial_memory_heap_log_log.png",
                "serial_roofline_lin_lin.png",
                "serial_roofline_log_log.png",
                "serial_attained_gflops_lin_lin.png",
                "serial_attained_gflops_log_log.png",
            }
            expected_mpi = {
                "mpi_wall_time_lin_lin.png",
                "mpi_wall_time_log_log.png",
                "mpi_step_time_lin_lin.png",
                "mpi_step_time_log_log.png",
                "mpi_throughput_pairs_lin_lin.png",
                "mpi_throughput_pairs_log_log.png",
                "mpi_memory_heap_lin_lin.png",
                "mpi_memory_heap_log_log.png",
                "mpi_strong_scaling_speedup_lin_lin.png",
                "mpi_strong_scaling_speedup_log_log.png",
                "mpi_roofline_lin_lin.png",
                "mpi_roofline_log_log.png",
                "mpi_attained_gflops_lin_lin.png",
                "mpi_attained_gflops_log_log.png",
            }
            expected_gpu = {
                "gpu_wall_time_lin_lin.png",
                "gpu_wall_time_log_log.png",
                "gpu_step_time_lin_lin.png",
                "gpu_step_time_log_log.png",
                "gpu_throughput_pairs_lin_lin.png",
                "gpu_throughput_pairs_log_log.png",
                "gpu_memory_vram_lin_lin.png",
                "gpu_memory_vram_log_log.png",
                "gpu_roofline_lin_lin.png",
                "gpu_roofline_log_log.png",
                "gpu_attained_gflops_lin_lin.png",
                "gpu_attained_gflops_log_log.png",
            }

            self.assertEqual({p.name for p in serial_dir.glob("*.png")}, expected_serial)
            self.assertEqual({p.name for p in mpi_dir.glob("*.png")}, expected_mpi)
            self.assertEqual({p.name for p in gpu_dir.glob("*.png")}, expected_gpu)

            # Verify every single generated PNG has 16:9 PowerPoint aspect ratio
            for out_dir in (serial_dir, mpi_dir, gpu_dir):
                for png in out_dir.glob("*.png"):
                    w, h = _png_size(png)
                    self.assertAlmostEqual(w / h, 16.0 / 9.0, places=2, msg=f"{png.name}: {w}x{h}")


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
    def test_no_hardcoded_hardware_presets_exist(self):
        self.assertFalse(hasattr(roofline, "SYSTEM_PROFILES"))
        self.assertFalse(hasattr(roofline, "print_system_catalog"))

        # CLI should no longer expose --system or --list-systems
        parser = bench.build_parser()
        option_strings = {opt for action in parser._actions for opt in action.option_strings}
        self.assertNotIn("--system", option_strings)
        self.assertNotIn("--list-systems", option_strings)
        self.assertIn("--roofline-gpu-peak-gflops", option_strings)
        self.assertIn("--roofline-gpu-bw-gbs", option_strings)

    def test_dynamic_hardware_detection_and_clean_naming(self):
        # 1. GPU + CPU host (e.g., RTX 5090 + EPYC)
        det_gpu = roofline.detect_system_profile(
            cpu_brand="AMD EPYC 9654 96-Core Processor",
            cpu_flags={"avx512f", "avx2", "fma"},
            physical_cores=96,
            cpu_sockets=1,
            base_clock_ghz=2.4,
            boost_clock_ghz=3.7,
            total_ram_gb=256.0,
            gpu_name="GPU 0: NVIDIA GeForce RTX 5090 (UUID: GPU-1234)",
            gpu_count=1,
            gpu_vram_gb=32.0,
            gpu_sm_count=170,
            gpu_compute_cap="12.0",
            hostname="gpu-work-01.corp.local",
            environ={"SLURM_CPUS_ON_NODE": "16"},
            run_probe=False,
            peak_gpu_fp32_gflops_override=104800.0,
            peak_gpu_bw_gbs_override=1792.0,
        )
        self.assertEqual(det_gpu.profile.gpu_model, "NVIDIA GeForce RTX 5090")
        self.assertEqual(det_gpu.profile.cpu_model, "AMD EPYC 9654 96-Core Processor")
        self.assertEqual(det_gpu.profile.isa, "AVX-512")
        self.assertEqual(det_gpu.active_cpu_cores, 16)
        self.assertIn("nvidia-geforce-rtx-5090", det_gpu.profile.system_id)
        self.assertIn("NVIDIA GeForce RTX 5090", det_gpu.profile.display_name)
        self.assertIn("NVIDIA GeForce RTX 5090 (32 GB VRAM)", det_gpu.hardware_label("gpu"))
        self.assertIn("AMD EPYC 9654", det_gpu.hardware_label("cpu"))
        self.assertAlmostEqual(det_gpu.effective_gpu_fp32_gflops, 104800.0)
        self.assertAlmostEqual(det_gpu.effective_gpu_bw_gbs, 1792.0)

        # 2. CPU-only host
        det_cpu = roofline.detect_system_profile(
            cpu_brand="Intel(R) Xeon(R) CPU E5-2680 v3 @ 2.50GHz",
            cpu_flags={"avx2", "fma"},
            physical_cores=12,
            cpu_sockets=1,
            total_ram_gb=80.0,
            gpu_name="",
            hostname="workstation01",
            environ={},
            run_probe=False,
        )
        self.assertEqual(det_cpu.profile.cpu_model, "Intel Xeon E5-2680 v3 @ 2.50GHz")
        self.assertIsNone(det_cpu.profile.gpu_model)
        self.assertEqual(det_cpu.profile.system_id, "intel-xeon-e5-2680-v3")
        self.assertEqual(det_cpu.profile.display_name, "Intel Xeon E5-2680 v3")
        self.assertEqual(det_cpu.profile.isa, "AVX2")
        self.assertAlmostEqual(det_cpu.profile.base_clock_ghz, 2.5)
        self.assertEqual(det_cpu.active_cpu_cores, 12)

    def test_live_cpu_roofline_probe_and_enrichment(self):
        det = roofline.detect_system_profile(probe_cpu=True, probe_gpu=False, run_probe=True)
        self.assertGreater(det.peak_cpu_bw_gbs, 0.0)
        self.assertGreater(det.active_allocation_fp64_gflops, 0.0)
        self.assertGreater(det.effective_cpu_1core_fp64_gflops, 0.0)
        self.assertLessEqual(
            det.effective_cpu_1core_fp64_gflops, det.active_allocation_fp64_gflops + 1e-6
        )
        self.assertGreater(det.profile.cpu_probed_fp32_gflops, 0.0)
        self.assertGreater(det.profile.cpu_probed_1core_fp32_gflops, 0.0)
        self.assertGreater(det.active_allocation_fp32_gflops, 0.0)
        self.assertLessEqual(
            det.effective_cpu_1core_fp32_gflops, det.active_allocation_fp32_gflops + 1e-6
        )
        self.assertNotEqual(det.profile.system_id, "generic-host")

        entry = {
            "processor": "cpu-serial",
            "n_bodies": 200,
            "wall_mean_s": 0.25,
        }
        roofline.enrich_entry_with_roofline(entry, det, n_timesteps=20)
        self.assertEqual(entry["system_id"], det.profile.system_id)
        self.assertEqual(entry["cpu_model"], det.profile.cpu_model)
        self.assertGreater(entry["roofline_ceiling_gflops"], 0.0)
        self.assertIn(entry["roofline_bound"], ("memory-bound", "compute-bound"))

    def test_roofline_work_traffic_and_gpu_plot_generation(self):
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

        # Verify GPU-only Roofline plot renders cleanly with probed/overridden GPU parameters
        det_gpu = roofline.detect_system_profile(
            cpu_brand="AMD EPYC 9654",
            cpu_flags={"avx512f"},
            physical_cores=32,
            total_ram_gb=128.0,
            gpu_name="NVIDIA GeForce RTX 5090",
            gpu_count=1,
            gpu_vram_gb=32.0,
            run_probe=False,
            peak_gpu_fp32_gflops_override=95000.0,
            peak_gpu_bw_gbs_override=1600.0,
        )
        gpu_rows = [
            {"processor": "gpu-numba", "n_bodies": 10000, "wall_mean_s": 0.12},
            {"processor": "gpu-numba", "n_bodies": 100000, "wall_mean_s": 1.85},
        ]
        for row in gpu_rows:
            roofline.enrich_entry_with_roofline(row, det_gpu, n_timesteps=100)
            self.assertEqual(row["gpu_model"], "NVIDIA GeForce RTX 5090")
            self.assertGreater(row["roofline_ceiling_gflops"], 0.0)

        with tempfile.TemporaryDirectory() as tmp:
            out_png = os.path.join(tmp, "rtx5090_roofline.png")
            roofline.plot_roofline_results(
                {"gpu-numba": gpu_rows},
                det_gpu,
                bench.PALETTE,
                out_png,
                n_timesteps=100,
                dt=0.05,
            )
            self.assertTrue(os.path.isfile(out_png))
            self.assertGreater(os.path.getsize(out_png), 0)

    def test_fp32_mpi_roofline_multiple_core_lines_and_ridges(self):
        import matplotlib.pyplot as plt
        from unittest import mock

        # Synthetic 32-core host with distinct probed 1C and 32C FP32 peaks
        profile = roofline.HardwareProfile(
            system_id="amd-epyc-9654",
            display_name="AMD EPYC 9654",
            hostname="node01",
            cpu_model="AMD EPYC 9654",
            cpu_sockets=1,
            cpu_cores=32,
            base_clock_ghz=2.4,
            boost_clock_ghz=3.7,
            isa="AVX-512",
            fp64_flops_per_cycle=32,
            fp32_flops_per_cycle=64,
            ram_gb=128.0,
            memory_type="DRAM (empirically probed)",
            cpu_mem_bw_gbs=200.0,
            cpu_probed_fp64_gflops=1400.0,
            cpu_probed_1core_fp64_gflops=60.0,
            cpu_probed_fp32_gflops=2800.0,
            cpu_probed_1core_fp32_gflops=120.0,
            cpu_probe_method="SGEMM/DGEMM + STREAM Copy",
        )
        det = roofline.DetectedSystem(
            profile=profile,
            detection_reason="test",
            active_cpu_cores=32,
            peak_cpu_bw_gbs=200.0,
        )

        core_counts = [2, 4, 8, 16, 32]
        peaks = [det.effective_cpu_peak_fp32_gflops(solver_cores=c) for c in core_counts]
        # Strictly increasing across all core counts, matching exact 32C probed endpoint
        for i in range(len(peaks) - 1):
            self.assertLess(peaks[i], peaks[i + 1])
        self.assertAlmostEqual(det.effective_cpu_peak_fp32_gflops(solver_cores=1), 120.0, places=5)
        self.assertAlmostEqual(peaks[-1], 2800.0, places=5)

        results_by_proc: dict[str, list[dict]] = {}
        for c in core_counts:
            label = bench.format_series_label("cpu-mpi-even-symmetric-fp32", c, multi_core=True)
            rows = []
            for n in (500, 1000):
                row = {
                    "processor": "cpu-mpi-even-symmetric-fp32",
                    "n_bodies": n,
                    "wall_mean_s": (1e-5 * n * n) / c,
                    "mpi_ranks": c,
                }
                roofline.enrich_entry_with_roofline(row, det, n_timesteps=10, n_cores=c, mpi_ranks=c)
                self.assertEqual(row["precision"], "FP32")
                rows.append(row)
            results_by_proc[label] = rows

        palette = bench.build_series_palette(list(results_by_proc.keys()))

        # Verify _build_roofline_ceilings emits one FP32 ceiling per core count, color-matched
        bw, _bw_lbl, ceilings, prec_tag = roofline._build_roofline_ceilings(
            results_by_proc, det, palette, gpu_panel=False, per_core_lines=True, precision="FP32"
        )
        self.assertEqual(prec_tag, "FP32")
        self.assertAlmostEqual(bw, 200.0)
        self.assertEqual(len(ceilings), len(core_counts))
        for idx, c in enumerate(core_counts):
            lbl, pk, _ls, _lw, col, short_tag = ceilings[idx]
            self.assertIn(f"{c}C FP32 Peak", lbl)
            self.assertIn("I*=", lbl)
            self.assertNotIn("FP64", lbl)
            self.assertAlmostEqual(pk, peaks[idx], places=5)
            self.assertEqual(short_tag, f"{c}C")
            series_key = bench.format_series_label("cpu-mpi-even-symmetric-fp32", c, multi_core=True)
            self.assertEqual(col, palette[series_key][0])

        # Verify actual plotted axes for both lin-lin and log-log MPI roofline slides
        captured_axes: list[dict] = []
        orig_savefig = plt.Figure.savefig

        def spy_savefig(fig, fname, *args, **kwargs):
            ax = fig.axes[0]
            if "mpi_roofline_" in str(fname):
                horiz_y = []
                vert_x = []
                for line in ax.get_lines():
                    xd = line.get_xdata()
                    yd = line.get_ydata()
                    if len(xd) == 2:
                        if abs(float(yd[0]) - float(yd[1])) < 1e-9 and abs(float(xd[0]) - float(xd[1])) > 1e-9:
                            horiz_y.append(round(float(yd[0]), 3))
                        elif abs(float(xd[0]) - float(xd[1])) < 1e-9 and abs(float(yd[0]) - float(yd[1])) > 1e-9:
                            vert_x.append(round(float(xd[0]), 3))
                captured_axes.append(
                    {
                        "fname": str(fname),
                        "title": ax.get_title(),
                        "ylabel": ax.get_ylabel(),
                        "horiz_y": set(horiz_y),
                        "vert_x": set(vert_x),
                    }
                )
            return orig_savefig(fig, fname, *args, **kwargs)

        with tempfile.TemporaryDirectory() as tmp:
            with mock.patch.object(plt.Figure, "savefig", autospec=True, side_effect=spy_savefig):
                saved = roofline.plot_roofline_slides(
                    results_by_proc,
                    det,
                    palette,
                    tmp,
                    prefix="mpi",
                    gpu_panel=False,
                    n_timesteps=10,
                    dt=0.05,
                    n_cores=32,
                )
            self.assertEqual(len(saved), 4)
            self.assertEqual(len(captured_axes), 2)  # lin_lin and log_log
            expected_peaks = {round(pk, 3) for pk in peaks}
            expected_ridges = {round(pk / bw, 3) for pk in peaks}
            for info in captured_axes:
                self.assertIn("FP32", info["title"])
                self.assertIn("FP32", info["ylabel"])
                self.assertTrue(expected_peaks.issubset(info["horiz_y"]), msg=str(info))
                self.assertTrue(expected_ridges.issubset(info["vert_x"]), msg=str(info))


if __name__ == "__main__":
    unittest.main(verbosity=2)
