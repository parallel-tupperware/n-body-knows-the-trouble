"""
FP32 copy of ``CPUMPIEvenSymmetricModel``: MPI-parallel symmetric O(N^2) CPU
solver using even contiguous partitioning, 2D cache-tiled Newton's 3rd-law
force evaluation, and Velocity-Verlet integration in float32 (``MPI.FLOAT``).
"""

from __future__ import annotations

import os
import time
import tracemalloc
import numpy as np

try:
    from mpi4py import MPI
except ImportError:
    MPI = None

from .generic_model import GenericModel, _HAS_PSUTIL
from .cpu_mpi_base import (
    DEFAULT_TILE_SIZE,
    DEFAULT_DIAG_TILE_SIZE,
    partition_counts_and_displs,
)

if _HAS_PSUTIL:
    import psutil


def _compute_sym_cross_tiled_f32(
    pos_a: np.ndarray,
    pos_b: np.ndarray,
    acc_a: np.ndarray,
    acc_b: np.ndarray,
    mG: np.float32,
    r0_sq: np.float32,
    tile_size: int,
) -> None:
    """FP32 tiled pairwise forces between disjoint blocks using Newton's 3rd law."""
    n_a = pos_a.shape[0]
    n_b = pos_b.shape[0]
    if n_a == 0 or n_b == 0:
        return

    zero = np.float32(0.0)
    for i0 in range(0, n_a, tile_size):
        i1 = min(i0 + tile_size, n_a)
        ax = pos_a[i0:i1, 0:1]
        ay = pos_a[i0:i1, 1:2]
        for j0 in range(0, n_b, tile_size):
            j1 = min(j0 + tile_size, n_b)
            dx = pos_b[j0:j1, 0] - ax
            dy = pos_b[j0:j1, 1] - ay
            r2 = dx * dx + dy * dy
            with np.errstate(divide="ignore", invalid="ignore"):
                inv_r3 = np.where(
                    r2 >= r0_sq,
                    mG / (r2 * np.sqrt(r2, dtype=np.float32)),
                    zero,
                )
            fx = dx * inv_r3
            fy = dy * inv_r3
            acc_a[i0:i1, 0] += np.sum(fx, axis=1, dtype=np.float32)
            acc_a[i0:i1, 1] += np.sum(fy, axis=1, dtype=np.float32)
            acc_b[j0:j1, 0] -= np.sum(fx, axis=0, dtype=np.float32)
            acc_b[j0:j1, 1] -= np.sum(fy, axis=0, dtype=np.float32)


def _compute_sym_intra_tiled_f32(
    pos: np.ndarray,
    acc: np.ndarray,
    mG: np.float32,
    r0_sq: np.float32,
    tile_size: int,
    triu_cache: dict[int, tuple[np.ndarray, np.ndarray]],
) -> None:
    """FP32 intra-block upper-triangle pairs (i < j) using Newton's 3rd law."""
    n = pos.shape[0]
    if n <= 1:
        return

    zero = np.float32(0.0)
    diag_step = min(max(16, tile_size), DEFAULT_DIAG_TILE_SIZE)
    for i0 in range(0, n, diag_step):
        i1 = min(i0 + diag_step, n)
        m = i1 - i0

        if m > 1:
            triu = triu_cache.get(m)
            if triu is None:
                triu = np.triu_indices(m, k=1)
                triu_cache[m] = triu
            ti, tj = triu
            sub = pos[i0:i1]
            dx = sub[tj, 0] - sub[ti, 0]
            dy = sub[tj, 1] - sub[ti, 1]
            r2 = dx * dx + dy * dy
            with np.errstate(divide="ignore", invalid="ignore"):
                inv_r3 = np.where(
                    r2 >= r0_sq,
                    mG / (r2 * np.sqrt(r2, dtype=np.float32)),
                    zero,
                )
            fx = dx * inv_r3
            fy = dy * inv_r3
            acc[i0:i1, 0] += (
                np.bincount(ti, weights=fx, minlength=m)
                - np.bincount(tj, weights=fx, minlength=m)
            ).astype(np.float32)
            acc[i0:i1, 1] += (
                np.bincount(ti, weights=fy, minlength=m)
                - np.bincount(tj, weights=fy, minlength=m)
            ).astype(np.float32)

        if i1 < n:
            _compute_sym_cross_tiled_f32(
                pos[i0:i1],
                pos[i1:n],
                acc[i0:i1],
                acc[i1:n],
                mG,
                r0_sq,
                tile_size,
            )


class CPUMPIEvenSymmetricFP32Model(GenericModel):
    """
    FP32 copy of ``CPUMPIEvenSymmetricModel``: MPI-parallel naive O(N^2) CPU
    solver with even contiguous partitioning and symmetric Newton's 3rd-law
    half-ring force evaluation in single-precision float32.
    """

    EXPECTED_COMPLEXITY = "O(N^2)"
    DECOMPOSITION = "even"
    SYMMETRIC_FORCES = True

    def __init__(
        self,
        positions: np.ndarray,
        dt: float,
        n_timesteps: int,
        *,
        comm=None,
        tile_size: int = DEFAULT_TILE_SIZE,
        **kwargs,
    ):
        super().__init__(positions, dt, n_timesteps, **kwargs)
        self.Pos = np.zeros((2, self.n_bodies, n_timesteps + 1), dtype=np.float32)
        self.Vel = np.zeros((2, self.n_bodies, n_timesteps + 1), dtype=np.float32)
        self.Pos[:, :, 0] = np.asarray(positions, dtype=np.float32)
        self._comm = comm
        self.tile_size = tile_size

    def _get_comm(self):
        if MPI is None:
            raise ImportError(
                f"mpi4py is required to run {self.__class__.__name__}. "
                "Install it with `python install.py` or `conda install -c conda-forge mpi4py`."
            )
        return self._comm if self._comm is not None else MPI.COMM_WORLD

    def evaluate(
        self, *, save: bool = False, verbose: bool = True
    ) -> dict[str, float | int | str]:
        """Execute the FP32 MPI simulation with barrier-synchronized wall timing."""
        comm = self._get_comm()
        rank = comm.Get_rank()
        size = comm.Get_size()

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

    def _compute_acc_symmetric_f32(
        self,
        comm,
        rank: int,
        size: int,
        local_pos: np.ndarray,
        all_pos: np.ndarray,
        acc_buf: np.ndarray,
        counts: np.ndarray,
        displs: np.ndarray,
        recvcounts_2: tuple[int, ...],
        displs_2: tuple[int, ...],
        triu_cache: dict[int, tuple[np.ndarray, np.ndarray]],
    ) -> np.ndarray:
        n_local = local_pos.shape[0]
        mG = np.float32(self.mG)
        r0 = np.float32(self.r0)
        r0_sq = np.float32(r0 * r0)
        tile_size = self.tile_size

        if size == 1:
            local_acc = np.zeros((n_local, 2), dtype=np.float32)
            _compute_sym_intra_tiled_f32(
                local_pos, local_acc, mG, r0_sq, tile_size, triu_cache
            )
            return local_acc

        comm.Allgatherv(
            np.ascontiguousarray(local_pos, dtype=np.float32),
            [all_pos, recvcounts_2, displs_2, MPI.FLOAT],
        )
        acc_buf.fill(np.float32(0.0))

        start = int(displs[rank])
        end = start + n_local

        if n_local > 1:
            _compute_sym_intra_tiled_f32(
                all_pos[start:end],
                acc_buf[start:end],
                mG,
                r0_sq,
                tile_size,
                triu_cache,
            )

        n_steps = size // 2
        for step in range(1, n_steps + 1):
            other = (rank + step) % size
            o_count = int(counts[other])
            if n_local == 0 or o_count == 0:
                continue
            o_start = int(displs[other])
            o_end = o_start + o_count

            if (size % 2 == 0) and (step == n_steps):
                if rank < other:
                    mid = n_local // 2
                    if mid > 0:
                        _compute_sym_cross_tiled_f32(
                            all_pos[start : start + mid],
                            all_pos[o_start:o_end],
                            acc_buf[start : start + mid],
                            acc_buf[o_start:o_end],
                            mG,
                            r0_sq,
                            tile_size,
                        )
                else:
                    mid = o_count // 2
                    if o_count - mid > 0:
                        _compute_sym_cross_tiled_f32(
                            all_pos[start:end],
                            all_pos[o_start + mid : o_end],
                            acc_buf[start:end],
                            acc_buf[o_start + mid : o_end],
                            mG,
                            r0_sq,
                            tile_size,
                        )
            else:
                _compute_sym_cross_tiled_f32(
                    all_pos[start:end],
                    all_pos[o_start:o_end],
                    acc_buf[start:end],
                    acc_buf[o_start:o_end],
                    mG,
                    r0_sq,
                    tile_size,
                )

        local_acc = np.empty((n_local, 2), dtype=np.float32)
        comm.Reduce_scatter(
            [acc_buf, MPI.FLOAT],
            [local_acc, MPI.FLOAT],
            recvcounts=recvcounts_2,
            op=MPI.SUM,
        )
        return local_acc

    def _run_solver(self) -> None:
        comm = self._get_comm()
        rank = comm.Get_rank()
        size = comm.Get_size()

        N = self.n_bodies
        dt = np.float32(self.dt)
        n_steps = self.n_timesteps

        pos0 = np.ascontiguousarray(self.Pos[:, :, 0].T, dtype=np.float32)
        vel0 = np.ascontiguousarray(self.Vel[:, :, 0].T, dtype=np.float32)
        if size > 1:
            comm.Bcast(pos0, root=0)
            comm.Bcast(vel0, root=0)
        self.Pos[:, :, 0] = pos0.T
        self.Vel[:, :, 0] = vel0.T

        if N == 0 or n_steps == 0:
            return

        counts, displs = partition_counts_and_displs(N, size)
        n_local = int(counts[rank])
        start = int(displs[rank])
        end = start + n_local

        recvcounts_2 = tuple(int(c * 2) for c in counts)
        displs_2 = tuple(int(d * 2) for d in displs)

        local_pos = np.ascontiguousarray(pos0[start:end], dtype=np.float32)
        local_vel = np.ascontiguousarray(vel0[start:end], dtype=np.float32)

        all_pos = np.empty((N, 2), dtype=np.float32)
        acc_buf = np.empty((N, 2), dtype=np.float32)
        triu_cache: dict[int, tuple[np.ndarray, np.ndarray]] = {}

        seg_pos = np.empty((n_local, 2, n_steps), dtype=np.float32)
        seg_vel = np.empty((n_local, 2, n_steps), dtype=np.float32)

        local_acc = self._compute_acc_symmetric_f32(
            comm,
            rank,
            size,
            local_pos,
            all_pos,
            acc_buf,
            counts,
            displs,
            recvcounts_2,
            displs_2,
            triu_cache,
        )

        half_dt = np.float32(np.float32(0.5) * dt)
        half_dt2 = np.float32(half_dt * dt)

        for step in range(n_steps):
            local_pos = local_pos + local_vel * dt + local_acc * half_dt2
            new_acc = self._compute_acc_symmetric_f32(
                comm,
                rank,
                size,
                local_pos,
                all_pos,
                acc_buf,
                counts,
                displs,
                recvcounts_2,
                displs_2,
                triu_cache,
            )
            local_vel = local_vel + half_dt * (local_acc + new_acc)
            local_acc = new_acc

            seg_pos[:, :, step] = local_pos
            seg_vel[:, :, step] = local_vel

        send_p = np.ascontiguousarray(seg_pos, dtype=np.float32)
        send_v = np.ascontiguousarray(seg_vel, dtype=np.float32)
        if size == 1:
            gathered_p = send_p
            gathered_v = send_v
        else:
            stride = 2 * n_steps
            rc = tuple(int(c * stride) for c in counts)
            dp = tuple(int(d * stride) for d in displs)
            gathered_p = np.empty((N, 2, n_steps), dtype=np.float32)
            gathered_v = np.empty((N, 2, n_steps), dtype=np.float32)
            comm.Allgatherv(send_p, [gathered_p, rc, dp, MPI.FLOAT])
            comm.Allgatherv(send_v, [gathered_v, rc, dp, MPI.FLOAT])

        self.Pos[:, :, 1:] = gathered_p.transpose(1, 0, 2)
        self.Vel[:, :, 1:] = gathered_v.transpose(1, 0, 2)
