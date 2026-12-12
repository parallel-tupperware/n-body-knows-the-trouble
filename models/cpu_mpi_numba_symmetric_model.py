"""
Standalone MPI + Numba JIT symmetric O(N^2) N-body CPU solver.

Designed from first principles for multi-rank CPU execution (4 to 32+ ranks):
  * Folded-cyclic (snake) upper-triangle row assignment balances the O(N^2 / 2)
    Newton's 3rd-law pair workload evenly across arbitrary rank counts P >= 1
    with < 0.01% imbalance for large N.
  * L1-cache-blocked Numba @njit force kernel operates on Structure-of-Arrays
    (SoA) contiguous float64 coordinates with zero heap allocations per step.
  * One compact MPI.Allreduce (2 * N doubles) per timestep synchronizes global
    accelerations across all ranks, eliminating separate position/velocity
    gather collectives during integration.
"""

from __future__ import annotations

import math
import os
import time
import tracemalloc
import numpy as np

try:
    from mpi4py import MPI
except ImportError:
    MPI = None

try:
    from numba import njit
except ImportError:
    njit = None

from .generic_model import GenericModel, _HAS_PSUTIL

if _HAS_PSUTIL:
    import psutil


DEFAULT_ROW_BLOCK = 64
DEFAULT_COL_TILE = 512

_KERNELS_WARMED = False


def folded_cyclic_rows(n_bodies: int, rank: int, size: int) -> np.ndarray:
    """
    Assign upper-triangle outer row indices ``i in [0, n_bodies - 1)`` to
    ``rank`` out of ``size`` MPI ranks using a snake / folded-cyclic pattern.

    Every pair of consecutive blocks ``(2k, 2k + 1)`` assigns rows whose
    indices sum to the same constant across every rank, giving near-exact
    pairwise load balance for any rank count (including 4, 8, 16, 32, or odd P).
    """
    if size <= 0:
        raise ValueError(f"size must be >= 1, got {size}")
    if not (0 <= rank < size):
        raise ValueError(f"rank {rank} out of range for size {size}")
    max_row = n_bodies - 1
    if max_row <= 0:
        return np.empty(0, dtype=np.int64)

    rows: list[int] = []
    blk = 0
    while True:
        base = blk * size
        if base >= max_row:
            break
        row = (base + rank) if (blk & 1) == 0 else (base + (size - 1 - rank))
        if row < max_row:
            rows.append(row)
        blk += 1
    return np.array(rows, dtype=np.int64)


if njit is not None:

    @njit
    def _compute_symmetric_forces_tiled(
        pos_x: np.ndarray,
        pos_y: np.ndarray,
        owned_rows: np.ndarray,
        acc_x: np.ndarray,
        acc_y: np.ndarray,
        mG: float,
        r0_sq: float,
        row_block: int,
        col_tile: int,
    ) -> None:
        n = pos_x.shape[0]
        for k in range(n):
            acc_x[k] = 0.0
            acc_y[k] = 0.0

        n_owned = owned_rows.shape[0]
        if n_owned == 0:
            return

        for r0 in range(0, n_owned, row_block):
            r1 = r0 + row_block
            if r1 > n_owned:
                r1 = n_owned
            i_min = owned_rows[r0]

            for j0 in range(i_min + 1, n, col_tile):
                j1 = j0 + col_tile
                if j1 > n:
                    j1 = n

                for idx in range(r0, r1):
                    i = owned_rows[idx]
                    j_start = i + 1
                    if j0 > j_start:
                        j_start = j0
                    if j_start >= j1:
                        continue

                    xi = pos_x[i]
                    yi = pos_y[i]
                    axi = 0.0
                    ayi = 0.0

                    for j in range(j_start, j1):
                        dx = pos_x[j] - xi
                        dy = pos_y[j] - yi
                        r2 = dx * dx + dy * dy
                        if r2 >= r0_sq:
                            inv_r = 1.0 / math.sqrt(r2)
                            f = mG * inv_r / r2
                            fx = dx * f
                            fy = dy * f
                            axi += fx
                            ayi += fy
                            acc_x[j] -= fx
                            acc_y[j] -= fy

                    acc_x[i] += axi
                    acc_y[i] += ayi

    @njit
    def _verlet_step_positions(
        pos_x: np.ndarray,
        pos_y: np.ndarray,
        vel_x: np.ndarray,
        vel_y: np.ndarray,
        acc_x: np.ndarray,
        acc_y: np.ndarray,
        dt: float,
    ) -> None:
        half_dt2 = 0.5 * dt * dt
        n = pos_x.shape[0]
        for k in range(n):
            pos_x[k] = pos_x[k] + vel_x[k] * dt + acc_x[k] * half_dt2
            pos_y[k] = pos_y[k] + vel_y[k] * dt + acc_y[k] * half_dt2

    @njit
    def _verlet_step_velocities(
        vel_x: np.ndarray,
        vel_y: np.ndarray,
        acc_x: np.ndarray,
        acc_y: np.ndarray,
        new_acc_x: np.ndarray,
        new_acc_y: np.ndarray,
        dt: float,
    ) -> None:
        half_dt = 0.5 * dt
        n = vel_x.shape[0]
        for k in range(n):
            vel_x[k] = vel_x[k] + half_dt * (acc_x[k] + new_acc_x[k])
            vel_y[k] = vel_y[k] + half_dt * (acc_y[k] + new_acc_y[k])

else:
    _compute_symmetric_forces_tiled = None
    _verlet_step_positions = None
    _verlet_step_velocities = None


def _ensure_kernels_compiled() -> None:
    """Trigger one-time Numba JIT compilation before timed MPI barriers."""
    global _KERNELS_WARMED
    if _KERNELS_WARMED or njit is None:
        return
    px = np.array([0.0, 1.0], dtype=np.float64)
    py = np.array([0.0, 0.0], dtype=np.float64)
    vx = np.zeros(2, dtype=np.float64)
    vy = np.zeros(2, dtype=np.float64)
    ax = np.zeros(2, dtype=np.float64)
    ay = np.zeros(2, dtype=np.float64)
    rows = np.array([0], dtype=np.int64)
    _compute_symmetric_forces_tiled(px, py, rows, ax, ay, 0.1, 0.0025, 64, 512)
    _verlet_step_positions(px, py, vx, vy, ax, ay, 0.05)
    _verlet_step_velocities(vx, vy, ax, ay, ax, ay, 0.05)
    _KERNELS_WARMED = True


class CPUMPINumbaSymmetricModel(GenericModel):
    """
    MPI + Numba JIT symmetric O(N^2) CPU N-body solver using Velocity-Verlet.

    * Workload partitioning: folded-cyclic (snake) upper-triangle row ownership
      across MPI ranks (scales cleanly across 4–32+ ranks and any P >= 1).
    * Force kernel: L1-cache-blocked Numba ``@njit`` symmetric pair loop using
      Newton's 3rd law over contiguous Structure-of-Arrays (SoA) buffers.
    * Collective communication: one ``MPI.Allreduce(SUM)`` of shape ``(2, N)``
      per force evaluation.
    """

    EXPECTED_COMPLEXITY = "O(N^2)"

    def __init__(
        self,
        positions: np.ndarray,
        dt: float,
        n_timesteps: int,
        *,
        comm=None,
        row_block: int = DEFAULT_ROW_BLOCK,
        col_tile: int = DEFAULT_COL_TILE,
        **kwargs,
    ):
        super().__init__(positions, dt, n_timesteps, **kwargs)
        self._comm = comm
        self.row_block = max(1, int(row_block))
        self.col_tile = max(1, int(col_tile))

    def _require_dependencies(self):
        if njit is None:
            raise ImportError(
                "numba is required to run CPUMPINumbaSymmetricModel. "
                "Install it with `python install.py` or `pip install numba`."
            )
        if MPI is None:
            raise ImportError(
                "mpi4py is required to run CPUMPINumbaSymmetricModel. "
                "Install it with `python install.py` or `conda install -c conda-forge mpi4py`."
            )
        return self._comm if self._comm is not None else MPI.COMM_WORLD

    def evaluate(
        self, *, save: bool = False, verbose: bool = True
    ) -> dict[str, float | int | str]:
        """
        Execute the MPI + Numba simulation with JIT pre-compilation,
        barrier-synchronized wall timing, and root-only persistence/reporting.
        """
        comm = self._require_dependencies()
        rank = comm.Get_rank()
        size = comm.Get_size()

        # Pre-compile Numba kernels outside the timed region so --warmup 0 timings stay clean
        _ensure_kernels_compiled()

        tracemalloc.start()
        proc = psutil.Process(os.getpid()) if _HAS_PSUTIL else None
        rss_start_mb = (proc.memory_info().rss / (1024 * 1024)) if proc else 0.0

        comm.Barrier()
        wall_start = time.perf_counter()
        cpu_start = time.process_time()

        self._run_solver()

        comm.Barrier()
        wall_end = time.perf_counter()
        cpu_end = time.process_time()

        local_wall = wall_end - wall_start
        local_cpu = cpu_end - cpu_start

        _, peak_traced_bytes = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        local_peak_heap_mb = peak_traced_bytes / (1024 * 1024)
        local_rss_end_mb = (proc.memory_info().rss / (1024 * 1024)) if proc else 0.0
        local_delta_rss_mb = max(0.0, local_rss_end_mb - rss_start_mb)

        wall_time = float(comm.allreduce(local_wall, op=MPI.MAX))
        cpu_time = float(comm.allreduce(local_cpu, op=MPI.SUM))
        peak_heap_mb = float(comm.allreduce(local_peak_heap_mb, op=MPI.MAX))
        rss_end_mb = float(comm.allreduce(local_rss_end_mb, op=MPI.MAX))
        delta_rss_mb = float(comm.allreduce(local_delta_rss_mb, op=MPI.MAX))

        cpu_percent = (cpu_time / wall_time * 100.0) if wall_time > 0 else 0.0
        steps_per_sec = (self.n_timesteps / wall_time) if wall_time > 0 else 0.0
        time_per_step_ms = (
            (wall_time / self.n_timesteps * 1000.0) if self.n_timesteps > 0 else 0.0
        )

        total_pairs = (self.n_bodies * (self.n_bodies - 1) / 2.0) * self.n_timesteps
        interactions_per_sec = (total_pairs / wall_time) if wall_time > 0 else 0.0

        if save and rank == 0:
            self.save()
        if save and size > 1:
            self._result_file = comm.bcast(self._result_file, root=0)

        self.metrics = {
            "wall_time_s": wall_time,
            "cpu_time_s": cpu_time,
            "cpu_percent": cpu_percent,
            "peak_heap_mb": peak_heap_mb,
            "rss_mb": rss_end_mb,
            "delta_rss_mb": delta_rss_mb,
            "steps_per_sec": steps_per_sec,
            "time_per_step_ms": time_per_step_ms,
            "interactions_per_sec": interactions_per_sec,
            "n_bodies": self.n_bodies,
            "n_timesteps": self.n_timesteps,
            "dt": self.dt,
            "mpi_ranks": size,
            "processor": self.__class__.__name__,
        }

        if verbose and rank == 0:
            print("\n" + "─" * 52)
            print(f" Simulation Performance  [{self.__class__.__name__}]")
            print("─" * 52)
            print(f" MPI ranks           : {size}")
            print(f" Particles (N)       : {self.n_bodies}")
            print(f" Timesteps (T)       : {self.n_timesteps} (dt = {self.dt})")
            print(f" Total wall time     : {wall_time:.4f} s")
            print(f" CPU time (all ranks): {cpu_time:.4f} s ({cpu_percent:.1f}% CPU)")
            print(f" Time per step       : {time_per_step_ms:.3f} ms")
            print(f" Simulation rate     : {steps_per_sec:.1f} steps/s")
            print(f" Pairwise throughput : {interactions_per_sec / 1e6:.2f} M pairs/s")
            print(f" Peak heap memory    : {peak_heap_mb:.2f} MB")
            if _HAS_PSUTIL:
                print(f" Process RSS memory  : {rss_end_mb:.2f} MB")
            print("─" * 52 + "\n")

        return self.metrics

    def _run_solver(self) -> None:
        comm = self._require_dependencies()
        rank = comm.Get_rank()
        size = comm.Get_size()

        n = self.n_bodies
        dt = float(self.dt)
        n_steps = self.n_timesteps
        mG = float(self.mG)
        r0_sq = float(self.r0) * float(self.r0)

        # Synchronize initial state from rank 0 into contiguous SoA (2, N) buffers
        pos_buf = np.ascontiguousarray(self.Pos[:, :, 0], dtype=np.float64)
        vel_buf = np.ascontiguousarray(self.Vel[:, :, 0], dtype=np.float64)
        if size > 1:
            comm.Bcast(pos_buf, root=0)
            comm.Bcast(vel_buf, root=0)

        self.Pos[:, :, 0] = pos_buf
        self.Vel[:, :, 0] = vel_buf

        if n == 0 or n_steps == 0:
            return

        pos_x = pos_buf[0]
        pos_y = pos_buf[1]
        vel_x = vel_buf[0]
        vel_y = vel_buf[1]

        owned_rows = folded_cyclic_rows(n, rank, size)
        local_acc = np.empty((2, n), dtype=np.float64)
        acc = np.empty((2, n), dtype=np.float64)
        new_acc = np.empty((2, n), dtype=np.float64)

        def eval_global_acc(target: np.ndarray) -> None:
            if size == 1:
                _compute_symmetric_forces_tiled(
                    pos_x,
                    pos_y,
                    owned_rows,
                    target[0],
                    target[1],
                    mG,
                    r0_sq,
                    self.row_block,
                    self.col_tile,
                )
            else:
                _compute_symmetric_forces_tiled(
                    pos_x,
                    pos_y,
                    owned_rows,
                    local_acc[0],
                    local_acc[1],
                    mG,
                    r0_sq,
                    self.row_block,
                    self.col_tile,
                )
                comm.Allreduce(local_acc, target, op=MPI.SUM)

        # Initial acceleration at t = 0
        eval_global_acc(acc)

        for step in range(n_steps):
            _verlet_step_positions(pos_x, pos_y, vel_x, vel_y, acc[0], acc[1], dt)
            eval_global_acc(new_acc)
            _verlet_step_velocities(
                vel_x, vel_y, acc[0], acc[1], new_acc[0], new_acc[1], dt
            )
            acc, new_acc = new_acc, acc

            self.Pos[0, :, step + 1] = pos_x
            self.Pos[1, :, step + 1] = pos_y
            self.Vel[0, :, step + 1] = vel_x
            self.Vel[1, :, step + 1] = vel_y
