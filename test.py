#!/usr/bin/env python3
"""
Comprehensive test suite for the N-Body Simulation Framework (n-body-knows-the-trouble).

Covers:
  - GenericModel utilities (initial conditions, save/load, metrics evaluation)
  - ModelFactory dispatch and CLI argument handling
  - CPU solvers (serial, Barnes-Hut, FMM, Numba upper-triangle) and stubs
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
from model_factory import ModelFactory
from models import (
    CPUNumbaUpperTriangleModel,
    CPUParallelModel,
    CPUSerialBarnesHuttModel,
    CPUSerialFMMModel,
    CPUSerialModel,
    DEFAULT_MG,
    DEFAULT_R0,
    DEFAULT_SIDE_LEN,
    GenericModel,
    GPUModel,
    GPUNumbaModel,
    GPUPyTorchNaiveModel,
    GPUPyTorchUpperTriangleModel,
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


HAS_NUMBA = _has_numba()
HAS_TORCH_CUDA = _has_torch_cuda()
HAS_NUMBA_CUDA = _has_numba_cuda()
HAS_FFMPEG = _has_ffmpeg()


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
            "cpu-parallel",
            "gpu",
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

    def test_stub_models_raise_not_implemented(self):
        pos = _make_deterministic_positions(6)
        with self.assertRaises(NotImplementedError):
            CPUParallelModel(pos.copy(), dt=0.05, n_timesteps=2, n_cores=2).solve(verbose=False)
        with self.assertRaises(NotImplementedError):
            GPUModel(pos.copy(), dt=0.05, n_timesteps=2).solve(verbose=False)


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
    def test_validate_args_requires_n_cores_for_cpu_parallel(self):
        parser = main_cli.build_parser()
        args = parser.parse_args([
            "--processor", "cpu-parallel",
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

    def test_benchmark_skips_stub_and_runs_end_to_end(self):
        parser = bench.build_parser()
        args = parser.parse_args([
            "--processor", "gpu",
            "--n-bodies", "10", "20",
            "--n-timesteps", "2",
            "--repeats", "1",
            "--warmup", "0",
        ])
        self.assertIsNone(bench.run_benchmark_for_processor("gpu", args))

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


if __name__ == "__main__":
    unittest.main(verbosity=2)
