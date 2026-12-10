"""
Shared base class and utilities for MPI-parallel O(N^2) N-body solvers using mpi4py.

Provides:
  - 2D Hilbert space-filling curve key computation for memory/cache-friendly
    spatial domain decomposition.
  - Even contiguous body partitioning across MPI ranks.
  - Cache-tiled pairwise force kernels for both:
      * Full force evaluation (computes both F_IJ and F_JI; N^2 pairs/step).
      * Symmetric / Newton's 3rd-law force evaluation using an MPI half-ring
        algorithm (computes each unordered pair {I, J} once; N*(N-1)/2 pairs/step).
  - Rank-synchronized timing, resource metrics, and root-only saving/reporting.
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

if _HAS_PSUTIL:
    import psutil


DEFAULT_HILBERT_ORDER = 16
DEFAULT_HILBERT_REBALANCE_EVERY = 25
DEFAULT_TILE_SIZE = 1024
DEFAULT_DIAG_TILE_SIZE = 128


def hilbert_indices_2d(pos: np.ndarray, order: int = DEFAULT_HILBERT_ORDER) -> np.ndarray:
    """
    Compute 2D Hilbert space-filling curve keys for particle positions.

    Parameters
    ----------
    pos : np.ndarray, shape (2, N)
        2D particle coordinates where ``pos[0]`` is x and ``pos[1]`` is y.
    order : int
        Hilbert curve order (grid resolution ``2**order x 2**order``).
        Must satisfy ``1 <= order <= 31``.

    Returns
    -------
    keys : np.ndarray, shape (N,), dtype uint64
        1D Hilbert curve index for each particle, preserving 2D spatial locality.
    """
    if pos.ndim != 2 or pos.shape[0] != 2:
        raise ValueError(f"Expected positions of shape (2, N), got {pos.shape}")
    if not (1 <= order <= 31):
        raise ValueError(f"Hilbert order must be in [1, 31], got {order}")

    n_bodies = pos.shape[1]
    if n_bodies <= 1:
        return np.zeros(n_bodies, dtype=np.uint64)

    x = pos[0]
    y = pos[1]
    x_min = float(np.min(x))
    x_max = float(np.max(x))
    y_min = float(np.min(y))
    y_max = float(np.max(y))
    span = max(x_max - x_min, y_max - y_min)
    if span <= 0.0:
        return np.zeros(n_bodies, dtype=np.uint64)

    grid_n = 1 << order
    scale = (grid_n - 1) / span
    ix = np.clip(((x - x_min) * scale).astype(np.int64), 0, grid_n - 1)
    iy = np.clip(((y - y_min) * scale).astype(np.int64), 0, grid_n - 1)

    d = np.zeros(n_bodies, dtype=np.uint64)
    s = grid_n >> 1
    while s > 0:
        rx = (ix & s) > 0
        ry = (iy & s) > 0
        rx_u = rx.astype(np.uint64)
        ry_u = ry.astype(np.uint64)
        d += np.uint64(s * s) * ((np.uint64(3) * rx_u) ^ ry_u)

        # Restrict coordinates to the current sub-quadrant [0, s - 1]
        mask_low = s - 1
        ix = ix & mask_low
        iy = iy & mask_low

        # Rotate / flip sub-quadrants where ry == 0
        rot_mask = ~ry
        flip_mask = rot_mask & rx
        ix = np.where(flip_mask, mask_low - ix, ix)
        iy = np.where(flip_mask, mask_low - iy, iy)

        new_ix = np.where(rot_mask, iy, ix)
        new_iy = np.where(rot_mask, ix, iy)
        ix, iy = new_ix, new_iy

        s >>= 1

    return d


def partition_counts_and_displs(n_bodies: int, size: int) -> tuple[np.ndarray, np.ndarray]:
    """
    Evenly partition ``n_bodies`` items across ``size`` MPI ranks.

    Returns ``(counts, displs)`` as 1D int64 arrays of length ``size``.
    """
    base, rem = divmod(n_bodies, size)
    counts = np.array([base + (1 if r < rem else 0) for r in range(size)], dtype=np.int64)
    displs = np.zeros(size, dtype=np.int64)
    if size > 1:
        np.cumsum(counts[:-1], out=displs[1:])
    return counts, displs


def _compute_full_tiled(
    pos_local: np.ndarray,
    pos_all: np.ndarray,
    mG: float,
    r0_sq: float,
    tile_size: int,
) -> np.ndarray:
    """
    Compute full all-pairs gravitational acceleration on ``pos_local`` (n_local, 2)
    due to ``pos_all`` (N, 2) using cache-friendly 2D tiling.

    Evaluates every ordered pair (I, J) independently (both F_IJ and F_JI).
    """
    n_local = pos_local.shape[0]
    n_all = pos_all.shape[0]
    acc = np.zeros((n_local, 2), dtype=np.float64)
    if n_local == 0 or n_all == 0:
        return acc

    for i0 in range(0, n_local, tile_size):
        i1 = min(i0 + tile_size, n_local)
        ax = pos_local[i0:i1, 0:1]
        ay = pos_local[i0:i1, 1:2]
        acc_x = np.zeros(i1 - i0, dtype=np.float64)
        acc_y = np.zeros(i1 - i0, dtype=np.float64)
        for j0 in range(0, n_all, tile_size):
            j1 = min(j0 + tile_size, n_all)
            dx = pos_all[j0:j1, 0] - ax
            dy = pos_all[j0:j1, 1] - ay
            r2 = dx * dx + dy * dy
            with np.errstate(divide="ignore", invalid="ignore"):
                inv_r3 = np.where(r2 >= r0_sq, mG / (r2 * np.sqrt(r2)), 0.0)
            acc_x += np.sum(dx * inv_r3, axis=1)
            acc_y += np.sum(dy * inv_r3, axis=1)
        acc[i0:i1, 0] = acc_x
        acc[i0:i1, 1] = acc_y

    return acc


def _compute_sym_cross_tiled(
    pos_a: np.ndarray,
    pos_b: np.ndarray,
    acc_a: np.ndarray,
    acc_b: np.ndarray,
    mG: float,
    r0_sq: float,
    tile_size: int,
) -> None:
    """
    Compute pairwise forces between disjoint blocks ``pos_a`` and ``pos_b`` once
    and accumulate equal-and-opposite accelerations into ``acc_a`` and ``acc_b``.
    """
    n_a = pos_a.shape[0]
    n_b = pos_b.shape[0]
    if n_a == 0 or n_b == 0:
        return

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
                inv_r3 = np.where(r2 >= r0_sq, mG / (r2 * np.sqrt(r2)), 0.0)
            fx = dx * inv_r3
            fy = dy * inv_r3
            acc_a[i0:i1, 0] += np.sum(fx, axis=1)
            acc_a[i0:i1, 1] += np.sum(fy, axis=1)
            acc_b[j0:j1, 0] -= np.sum(fx, axis=0)
            acc_b[j0:j1, 1] -= np.sum(fy, axis=0)


def _compute_sym_intra_tiled(
    pos: np.ndarray,
    acc: np.ndarray,
    mG: float,
    r0_sq: float,
    tile_size: int,
    triu_cache: dict[int, tuple[np.ndarray, np.ndarray]],
) -> None:
    """
    Compute intra-block upper-triangle pairs (i < j) once using Newton's 3rd law.

    Subdivides into small diagonal sub-blocks (``<= DEFAULT_DIAG_TILE_SIZE``) so
    that the vast majority of pairs execute as fast 2D contiguous matrix tiles
    via ``_compute_sym_cross_tiled``.
    """
    n = pos.shape[0]
    if n <= 1:
        return

    diag_step = min(max(16, tile_size), DEFAULT_DIAG_TILE_SIZE)
    for i0 in range(0, n, diag_step):
        i1 = min(i0 + diag_step, n)
        m = i1 - i0

        # Diagonal sub-tile: strict upper triangle (i < j)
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
                inv_r3 = np.where(r2 >= r0_sq, mG / (r2 * np.sqrt(r2)), 0.0)
            fx = dx * inv_r3
            fy = dy * inv_r3
            acc[i0:i1, 0] += np.bincount(ti, weights=fx, minlength=m) - np.bincount(
                tj, weights=fx, minlength=m
            )
            acc[i0:i1, 1] += np.bincount(ti, weights=fy, minlength=m) - np.bincount(
                tj, weights=fy, minlength=m
            )

        # Off-diagonal upper rectangle: (i0:i1) vs (i1:n)
        if i1 < n:
            _compute_sym_cross_tiled(
                pos[i0:i1],
                pos[i1:n],
                acc[i0:i1],
                acc[i1:n],
                mG,
                r0_sq,
                tile_size,
            )


class CPUMPIBaseModel(GenericModel):
    """
    Base class for mpi4py-parallel naive O(N^2) CPU N-body solvers.

    Subclasses set two class attributes:
      * ``DECOMPOSITION``: ``"even"`` or ``"hilbert"``
      * ``SYMMETRIC_FORCES``: ``False`` (compute both F_IJ and F_JI)
        or ``True`` (compute each unordered pair once via Newton's 3rd law).
    """

    EXPECTED_COMPLEXITY = "O(N^2)"
    DECOMPOSITION: str = "even"
    SYMMETRIC_FORCES: bool = False

    def __init__(
        self,
        positions: np.ndarray,
        dt: float,
        n_timesteps: int,
        *,
        comm=None,
        hilbert_order: int = DEFAULT_HILBERT_ORDER,
        hilbert_rebalance_every: int = DEFAULT_HILBERT_REBALANCE_EVERY,
        tile_size: int = DEFAULT_TILE_SIZE,
        **kwargs,
    ):
        super().__init__(positions, dt, n_timesteps, **kwargs)
        self._comm = comm
        self.hilbert_order = hilbert_order
        self.hilbert_rebalance_every = hilbert_rebalance_every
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
        """
        Execute the MPI simulation with barrier-synchronized wall timing and
        root-only persistence/reporting.
        """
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
            print(f" Peak heap / rank    : {peak_heap_mb:.2f} MB")
            if _HAS_PSUTIL:
                print(f" Process RSS / rank  : {rss_end_mb:.2f} MB")
            print("─" * 52 + "\n")

        return self.metrics

    def _compute_ordering(self, pos_nx2: np.ndarray) -> np.ndarray:
        """Return body index permutation for the configured domain decomposition."""
        n = pos_nx2.shape[0]
        if self.DECOMPOSITION == "hilbert":
            keys = hilbert_indices_2d(pos_nx2.T, order=self.hilbert_order)
            return np.argsort(keys, kind="stable").astype(np.int64)
        return np.arange(n, dtype=np.int64)

    def _compute_acc_full(
        self,
        comm,
        local_pos: np.ndarray,
        all_pos: np.ndarray,
        recvcounts_2: tuple[int, ...],
        displs_2: tuple[int, ...],
    ) -> np.ndarray:
        """Gather all positions and evaluate full F_IJ & F_JI forces for owned bodies."""
        if comm.Get_size() == 1:
            all_pos[:] = local_pos
        else:
            comm.Allgatherv(
                np.ascontiguousarray(local_pos),
                [all_pos, recvcounts_2, displs_2, MPI.DOUBLE],
            )
        return _compute_full_tiled(
            local_pos, all_pos, self.mG, self.r0 * self.r0, self.tile_size
        )

    def _compute_acc_symmetric(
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
        """
        Compute gravitational accelerations evaluating every unordered pair {I, J}
        exactly once across MPI ranks using Newton's 3rd law (F_JI = -F_IJ).

        Gathers current positions via ``Allgatherv``, evaluates a load-balanced
        disjoint half-partition of block pairs (total N*(N-1)/2 pairs across all
        ranks), and sums/scatters owned accelerations via ``Reduce_scatter``.
        """
        n_local = local_pos.shape[0]
        mG = self.mG
        r0_sq = self.r0 * self.r0
        tile_size = self.tile_size

        if size == 1:
            local_acc = np.zeros((n_local, 2), dtype=np.float64)
            _compute_sym_intra_tiled(
                local_pos, local_acc, mG, r0_sq, tile_size, triu_cache
            )
            return local_acc

        comm.Allgatherv(
            np.ascontiguousarray(local_pos),
            [all_pos, recvcounts_2, displs_2, MPI.DOUBLE],
        )
        acc_buf.fill(0.0)

        start = int(displs[rank])
        end = start + n_local

        # 1. Intra-rank upper-triangle pairs
        if n_local > 1:
            _compute_sym_intra_tiled(
                all_pos[start:end],
                acc_buf[start:end],
                mG,
                r0_sq,
                tile_size,
                triu_cache,
            )

        # 2. Cross-rank half-pairs (each unordered rank pair {r, other} covered once)
        n_steps = size // 2
        for step in range(1, n_steps + 1):
            other = (rank + step) % size
            o_count = int(counts[other])
            if n_local == 0 or o_count == 0:
                continue
            o_start = int(displs[other])
            o_end = o_start + o_count

            if (size % 2 == 0) and (step == n_steps):
                # Final step for even P: split lower-rank block in half so both
                # ranks share B_low x B_high evenly without overlap.
                if rank < other:
                    mid = n_local // 2
                    if mid > 0:
                        _compute_sym_cross_tiled(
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
                        _compute_sym_cross_tiled(
                            all_pos[start:end],
                            all_pos[o_start + mid : o_end],
                            acc_buf[start:end],
                            acc_buf[o_start + mid : o_end],
                            mG,
                            r0_sq,
                            tile_size,
                        )
            else:
                _compute_sym_cross_tiled(
                    all_pos[start:end],
                    all_pos[o_start:o_end],
                    acc_buf[start:end],
                    acc_buf[o_start:o_end],
                    mG,
                    r0_sq,
                    tile_size,
                )

        local_acc = np.empty((n_local, 2), dtype=np.float64)
        comm.Reduce_scatter(
            [acc_buf, MPI.DOUBLE],
            [local_acc, MPI.DOUBLE],
            recvcounts=recvcounts_2,
            op=MPI.SUM,
        )
        return local_acc

    def _run_solver(self) -> None:
        comm = self._get_comm()
        rank = comm.Get_rank()
        size = comm.Get_size()

        N = self.n_bodies
        dt = self.dt
        n_steps = self.n_timesteps

        # Synchronize initial conditions from rank 0 so all ranks start identically
        pos0 = np.ascontiguousarray(self.Pos[:, :, 0].T, dtype=np.float64)
        vel0 = np.ascontiguousarray(self.Vel[:, :, 0].T, dtype=np.float64)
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

        # Initial domain decomposition (even index slice or Hilbert curve ordering)
        perm = self._compute_ordering(pos0)
        local_pos = np.ascontiguousarray(pos0[perm[start:end]], dtype=np.float64)
        local_vel = np.ascontiguousarray(vel0[perm[start:end]], dtype=np.float64)

        # Preallocate solver communication buffers
        all_pos = np.empty((N, 2), dtype=np.float64)
        all_vel = np.empty((N, 2), dtype=np.float64)
        all_acc = np.empty((N, 2), dtype=np.float64)
        acc_buf = np.empty((N, 2), dtype=np.float64)
        triu_cache: dict[int, tuple[np.ndarray, np.ndarray]] = {}

        def compute_acc(cur_local_pos: np.ndarray) -> np.ndarray:
            if self.SYMMETRIC_FORCES:
                return self._compute_acc_symmetric(
                    comm,
                    rank,
                    size,
                    cur_local_pos,
                    all_pos,
                    acc_buf,
                    counts,
                    displs,
                    recvcounts_2,
                    displs_2,
                    triu_cache,
                )
            return self._compute_acc_full(
                comm, cur_local_pos, all_pos, recvcounts_2, displs_2
            )

        do_rebalance = (
            self.DECOMPOSITION == "hilbert" and self.hilbert_rebalance_every > 0
        )
        max_seg = (
            min(self.hilbert_rebalance_every, n_steps) if do_rebalance else n_steps
        )
        seg_pos = np.empty((n_local, 2, max_seg), dtype=np.float64)
        seg_vel = np.empty((n_local, 2, max_seg), dtype=np.float64)

        def flush_segment(seg_start_t: int, seg_len: int, cur_perm: np.ndarray) -> None:
            if seg_len <= 0:
                return
            send_p = np.ascontiguousarray(seg_pos[:, :, :seg_len])
            send_v = np.ascontiguousarray(seg_vel[:, :, :seg_len])
            if size == 1:
                gathered_p = send_p
                gathered_v = send_v
            else:
                stride = 2 * seg_len
                rc = tuple(int(c * stride) for c in counts)
                dp = tuple(int(d * stride) for d in displs)
                gathered_p = np.empty((N, 2, seg_len), dtype=np.float64)
                gathered_v = np.empty((N, 2, seg_len), dtype=np.float64)
                comm.Allgatherv(send_p, [gathered_p, rc, dp, MPI.DOUBLE])
                comm.Allgatherv(send_v, [gathered_v, rc, dp, MPI.DOUBLE])

            t_slice = slice(seg_start_t, seg_start_t + seg_len)
            if self.DECOMPOSITION == "hilbert":
                inv_perm = np.argsort(cur_perm)
                self.Pos[:, :, t_slice] = gathered_p.transpose(1, 0, 2)[:, inv_perm, :]
                self.Vel[:, :, t_slice] = gathered_v.transpose(1, 0, 2)[:, inv_perm, :]
            else:
                self.Pos[:, :, t_slice] = gathered_p.transpose(1, 0, 2)
                self.Vel[:, :, t_slice] = gathered_v.transpose(1, 0, 2)

        # Initial acceleration at t = 0
        local_acc = compute_acc(local_pos)
        half_dt = 0.5 * dt
        half_dt2 = 0.5 * dt * dt

        seg_start_t = 1
        seg_idx = 0

        for step in range(n_steps):
            # Velocity-Verlet integration on owned bodies
            local_pos = local_pos + local_vel * dt + local_acc * half_dt2
            new_acc = compute_acc(local_pos)
            local_vel = local_vel + half_dt * (local_acc + new_acc)
            local_acc = new_acc

            seg_pos[:, :, seg_idx] = local_pos
            seg_vel[:, :, seg_idx] = local_vel
            seg_idx += 1

            # Periodic Hilbert curve rebalancing to preserve spatial locality
            if (
                do_rebalance
                and ((step + 1) % self.hilbert_rebalance_every == 0)
                and ((step + 1) < n_steps)
            ):
                flush_segment(seg_start_t, seg_idx, perm)

                # Gather current global state in current permutation order
                if size == 1:
                    all_pos[:] = local_pos
                    all_vel[:] = local_vel
                    all_acc[:] = local_acc
                else:
                    comm.Allgatherv(
                        np.ascontiguousarray(local_pos),
                        [all_pos, recvcounts_2, displs_2, MPI.DOUBLE],
                    )
                    comm.Allgatherv(
                        np.ascontiguousarray(local_vel),
                        [all_vel, recvcounts_2, displs_2, MPI.DOUBLE],
                    )
                    comm.Allgatherv(
                        np.ascontiguousarray(local_acc),
                        [all_acc, recvcounts_2, displs_2, MPI.DOUBLE],
                    )

                # Restore original body ordering, then recompute Hilbert ordering
                inv_perm = np.argsort(perm)
                orig_pos = all_pos[inv_perm]
                orig_vel = all_vel[inv_perm]
                orig_acc = all_acc[inv_perm]

                perm = self._compute_ordering(orig_pos)
                local_pos = np.ascontiguousarray(orig_pos[perm[start:end]], dtype=np.float64)
                local_vel = np.ascontiguousarray(orig_vel[perm[start:end]], dtype=np.float64)
                local_acc = np.ascontiguousarray(orig_acc[perm[start:end]], dtype=np.float64)

                seg_start_t = step + 2
                seg_idx = 0

        if seg_idx > 0:
            flush_segment(seg_start_t, seg_idx, perm)
