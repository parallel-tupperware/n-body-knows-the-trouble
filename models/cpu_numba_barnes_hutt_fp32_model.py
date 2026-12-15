"""
FP32 copy of ``CPUNumbaBarnesHuttModel``: Numba JIT-accelerated 2D Barnes-Hut
O(N log N) CPU solver using single-precision float32 throughout.
"""

from __future__ import annotations

import math
import numpy as np

try:
    from numba import njit, float32 as nb_f32
except ImportError:
    njit = None
    nb_f32 = np.float32

from .generic_model import GenericModel


_BH_FP32_KERNELS_WARMED = False


if njit is not None:

    @njit
    def _bh_grow_arrays_f32(
        cx: np.ndarray,
        cy: np.ndarray,
        size: np.ndarray,
        mass: np.ndarray,
        com_x: np.ndarray,
        com_y: np.ndarray,
        body_idx: np.ndarray,
        is_leaf: np.ndarray,
        children: np.ndarray,
        n_nodes: int,
    ):
        new_cap = cx.shape[0] * 2
        new_cx = np.empty(new_cap, dtype=np.float32)
        new_cy = np.empty(new_cap, dtype=np.float32)
        new_size = np.empty(new_cap, dtype=np.float32)
        new_mass = np.empty(new_cap, dtype=np.float32)
        new_com_x = np.empty(new_cap, dtype=np.float32)
        new_com_y = np.empty(new_cap, dtype=np.float32)
        new_body_idx = np.empty(new_cap, dtype=np.int64)
        new_is_leaf = np.empty(new_cap, dtype=np.int8)
        new_children = np.empty((new_cap, 4), dtype=np.int64)

        for k in range(n_nodes):
            new_cx[k] = cx[k]
            new_cy[k] = cy[k]
            new_size[k] = size[k]
            new_mass[k] = mass[k]
            new_com_x[k] = com_x[k]
            new_com_y[k] = com_y[k]
            new_body_idx[k] = body_idx[k]
            new_is_leaf[k] = is_leaf[k]
            new_children[k, 0] = children[k, 0]
            new_children[k, 1] = children[k, 1]
            new_children[k, 2] = children[k, 2]
            new_children[k, 3] = children[k, 3]

        return (
            new_cx,
            new_cy,
            new_size,
            new_mass,
            new_com_x,
            new_com_y,
            new_body_idx,
            new_is_leaf,
            new_children,
        )

    @njit
    def _bh_calc_acc_f32(
        xs: np.ndarray,
        ys: np.ndarray,
        acc_x: np.ndarray,
        acc_y: np.ndarray,
        mG: nb_f32,
        r0_sq: nb_f32,
        theta_sq: nb_f32,
        max_depth: int,
    ) -> None:
        zero = nb_f32(0.0)
        one = nb_f32(1.0)
        half_c = nb_f32(0.5)
        quarter_c = nb_f32(0.25)

        n = xs.shape[0]
        for i in range(n):
            acc_x[i] = zero
            acc_y[i] = zero
        if n <= 1:
            return

        x_min = xs[0]
        x_max = xs[0]
        y_min = ys[0]
        y_max = ys[0]
        for i in range(1, n):
            x_val = xs[i]
            y_val = ys[i]
            if x_val < x_min:
                x_min = x_val
            elif x_val > x_max:
                x_max = x_val
            if y_val < y_min:
                y_min = y_val
            elif y_val > y_max:
                y_max = y_val

        span_x = x_max - x_min
        span_y = y_max - y_min
        root_size = span_x if span_x >= span_y else span_y
        if root_size < nb_f32(1e-6):
            root_size = nb_f32(1e-6)
        root_size = nb_f32(root_size * nb_f32(1.0 + 1e-5))

        cap = 8 * n + 64
        if cap < 256:
            cap = 256
        cx = np.empty(cap, dtype=np.float32)
        cy = np.empty(cap, dtype=np.float32)
        size = np.empty(cap, dtype=np.float32)
        mass = np.empty(cap, dtype=np.float32)
        com_x = np.empty(cap, dtype=np.float32)
        com_y = np.empty(cap, dtype=np.float32)
        body_idx = np.empty(cap, dtype=np.int64)
        is_leaf = np.empty(cap, dtype=np.int8)
        children = np.empty((cap, 4), dtype=np.int64)

        cx[0] = half_c * (x_min + x_max)
        cy[0] = half_c * (y_min + y_max)
        size[0] = root_size
        mass[0] = zero
        com_x[0] = zero
        com_y[0] = zero
        body_idx[0] = -1
        is_leaf[0] = 1
        children[0, 0] = -1
        children[0, 1] = -1
        children[0, 2] = -1
        children[0, 3] = -1
        n_nodes = 1

        for idx in range(n):
            px = xs[idx]
            py = ys[idx]
            node = 0
            depth = 0

            while True:
                if is_leaf[node] == 1:
                    if mass[node] == zero:
                        mass[node] = one
                        com_x[node] = px
                        com_y[node] = py
                        body_idx[node] = idx
                        break

                    if depth >= max_depth:
                        mass[node] += one
                        com_x[node] += px
                        com_y[node] += py
                        body_idx[node] = -1
                        break

                    if n_nodes + 2 > cx.shape[0]:
                        (
                            cx,
                            cy,
                            size,
                            mass,
                            com_x,
                            com_y,
                            body_idx,
                            is_leaf,
                            children,
                        ) = _bh_grow_arrays_f32(
                            cx,
                            cy,
                            size,
                            mass,
                            com_x,
                            com_y,
                            body_idx,
                            is_leaf,
                            children,
                            n_nodes,
                        )

                    old_idx = body_idx[node]
                    old_x = com_x[node]
                    old_y = com_y[node]

                    is_leaf[node] = 0
                    body_idx[node] = -1
                    mass[node] += one
                    com_x[node] += px
                    com_y[node] += py

                    ncx = cx[node]
                    ncy = cy[node]
                    half = half_c * size[node]
                    quarter = quarter_c * size[node]

                    quad_old = (1 if old_x >= ncx else 0) + (2 if old_y >= ncy else 0)
                    child_old = n_nodes
                    n_nodes += 1
                    cx[child_old] = ncx + (quarter if (quad_old & 1) else -quarter)
                    cy[child_old] = ncy + (quarter if (quad_old & 2) else -quarter)
                    size[child_old] = half
                    mass[child_old] = one
                    com_x[child_old] = old_x
                    com_y[child_old] = old_y
                    body_idx[child_old] = old_idx
                    is_leaf[child_old] = 1
                    children[child_old, 0] = -1
                    children[child_old, 1] = -1
                    children[child_old, 2] = -1
                    children[child_old, 3] = -1
                    children[node, quad_old] = child_old

                    quad_new = (1 if px >= ncx else 0) + (2 if py >= ncy else 0)
                    if quad_new == quad_old:
                        node = child_old
                    else:
                        child_new = n_nodes
                        n_nodes += 1
                        cx[child_new] = ncx + (quarter if (quad_new & 1) else -quarter)
                        cy[child_new] = ncy + (quarter if (quad_new & 2) else -quarter)
                        size[child_new] = half
                        mass[child_new] = zero
                        com_x[child_new] = zero
                        com_y[child_new] = zero
                        body_idx[child_new] = -1
                        is_leaf[child_new] = 1
                        children[child_new, 0] = -1
                        children[child_new, 1] = -1
                        children[child_new, 2] = -1
                        children[child_new, 3] = -1
                        children[node, quad_new] = child_new
                        node = child_new
                    depth += 1
                else:
                    mass[node] += one
                    com_x[node] += px
                    com_y[node] += py

                    ncx = cx[node]
                    ncy = cy[node]
                    quad = (1 if px >= ncx else 0) + (2 if py >= ncy else 0)
                    child = children[node, quad]
                    if child == -1:
                        if n_nodes + 1 > cx.shape[0]:
                            (
                                cx,
                                cy,
                                size,
                                mass,
                                com_x,
                                com_y,
                                body_idx,
                                is_leaf,
                                children,
                            ) = _bh_grow_arrays_f32(
                                cx,
                                cy,
                                size,
                                mass,
                                com_x,
                                com_y,
                                body_idx,
                                is_leaf,
                                children,
                                n_nodes,
                            )
                        half = half_c * size[node]
                        quarter = quarter_c * size[node]
                        child = n_nodes
                        n_nodes += 1
                        cx[child] = ncx + (quarter if (quad & 1) else -quarter)
                        cy[child] = ncy + (quarter if (quad & 2) else -quarter)
                        size[child] = half
                        mass[child] = zero
                        com_x[child] = zero
                        com_y[child] = zero
                        body_idx[child] = -1
                        is_leaf[child] = 1
                        children[child, 0] = -1
                        children[child, 1] = -1
                        children[child, 2] = -1
                        children[child, 3] = -1
                        children[node, quad] = child
                    node = child
                    depth += 1

        for k in range(n_nodes):
            m = mass[k]
            if m > one:
                inv_m = one / m
                com_x[k] = nb_f32(com_x[k] * inv_m)
                com_y[k] = nb_f32(com_y[k] * inv_m)

        stack = np.empty(4 * (max_depth + 4), dtype=np.int64)
        for i in range(n):
            px = xs[i]
            py = ys[i]
            ax = zero
            ay = zero
            sp = 1
            stack[0] = 0

            while sp > 0:
                sp -= 1
                node = stack[sp]
                m = mass[node]
                if m == zero:
                    continue

                if is_leaf[node] == 1:
                    if body_idx[node] == i:
                        continue
                    dx = com_x[node] - px
                    dy = com_y[node] - py
                    r2 = dx * dx + dy * dy
                    if r2 >= r0_sq:
                        inv_r3 = nb_f32((m * mG) / (r2 * nb_f32(math.sqrt(r2))))
                        ax = nb_f32(ax + dx * inv_r3)
                        ay = nb_f32(ay + dy * inv_r3)
                else:
                    dx = com_x[node] - px
                    dy = com_y[node] - py
                    r2 = dx * dx + dy * dy
                    s = size[node]
                    if s * s < theta_sq * r2:
                        if r2 >= r0_sq:
                            inv_r3 = nb_f32((m * mG) / (r2 * nb_f32(math.sqrt(r2))))
                            ax = nb_f32(ax + dx * inv_r3)
                            ay = nb_f32(ay + dy * inv_r3)
                    else:
                        c0 = children[node, 0]
                        if c0 != -1:
                            stack[sp] = c0
                            sp += 1
                        c1 = children[node, 1]
                        if c1 != -1:
                            stack[sp] = c1
                            sp += 1
                        c2 = children[node, 2]
                        if c2 != -1:
                            stack[sp] = c2
                            sp += 1
                        c3 = children[node, 3]
                        if c3 != -1:
                            stack[sp] = c3
                            sp += 1

            acc_x[i] = ax
            acc_y[i] = ay

    @njit
    def _bh_run_verlet_f32(
        Pos: np.ndarray,
        Vel: np.ndarray,
        dt: nb_f32,
        n_timesteps: int,
        mG: nb_f32,
        r0_sq: nb_f32,
        theta_sq: nb_f32,
        max_depth: int,
    ) -> None:
        n = Pos.shape[1]
        pos_x = np.empty(n, dtype=np.float32)
        pos_y = np.empty(n, dtype=np.float32)
        vel_x = np.empty(n, dtype=np.float32)
        vel_y = np.empty(n, dtype=np.float32)
        acc_x = np.empty(n, dtype=np.float32)
        acc_y = np.empty(n, dtype=np.float32)
        new_acc_x = np.empty(n, dtype=np.float32)
        new_acc_y = np.empty(n, dtype=np.float32)

        for i in range(n):
            pos_x[i] = Pos[0, i, 0]
            pos_y[i] = Pos[1, i, 0]
            vel_x[i] = Vel[0, i, 0]
            vel_y[i] = Vel[1, i, 0]

        _bh_calc_acc_f32(pos_x, pos_y, acc_x, acc_y, mG, r0_sq, theta_sq, max_depth)

        half_dt = nb_f32(nb_f32(0.5) * dt)
        half_dt2 = nb_f32(half_dt * dt)

        for step in range(n_timesteps):
            for i in range(n):
                pos_x[i] = nb_f32(pos_x[i] + vel_x[i] * dt + acc_x[i] * half_dt2)
                pos_y[i] = nb_f32(pos_y[i] + vel_y[i] * dt + acc_y[i] * half_dt2)

            _bh_calc_acc_f32(pos_x, pos_y, new_acc_x, new_acc_y, mG, r0_sq, theta_sq, max_depth)

            for i in range(n):
                vel_x[i] = nb_f32(vel_x[i] + half_dt * (acc_x[i] + new_acc_x[i]))
                vel_y[i] = nb_f32(vel_y[i] + half_dt * (acc_y[i] + new_acc_y[i]))
                acc_x[i] = new_acc_x[i]
                acc_y[i] = new_acc_y[i]
                Pos[0, i, step + 1] = pos_x[i]
                Pos[1, i, step + 1] = pos_y[i]
                Vel[0, i, step + 1] = vel_x[i]
                Vel[1, i, step + 1] = vel_y[i]

else:
    _bh_grow_arrays_f32 = None
    _bh_calc_acc_f32 = None
    _bh_run_verlet_f32 = None


def _ensure_bh_fp32_kernels_compiled() -> None:
    """Trigger one-time Numba JIT compilation before timed execution."""
    global _BH_FP32_KERNELS_WARMED
    if _BH_FP32_KERNELS_WARMED or njit is None:
        return
    p = np.zeros((2, 2, 2), dtype=np.float32)
    p[0, 1, 0] = np.float32(1.0)
    v = np.zeros((2, 2, 2), dtype=np.float32)
    _bh_run_verlet_f32(
        p, v, np.float32(0.05), 1, np.float32(0.1), np.float32(0.0025), np.float32(0.25), 40
    )
    _BH_FP32_KERNELS_WARMED = True


class CPUNumbaBarnesHuttFP32Model(GenericModel):
    """
    FP32 copy of ``CPUNumbaBarnesHuttModel``: Numba JIT-accelerated CPU solver
    using a flat-array 2D Barnes-Hut quadtree and Velocity-Verlet in float32.
    """

    EXPECTED_COMPLEXITY = "O(N log N)"

    def __init__(
        self,
        positions: np.ndarray,
        dt: float,
        n_timesteps: int,
        *,
        theta: float = 0.5,
        max_depth: int = 40,
        **kwargs,
    ):
        super().__init__(positions, dt, n_timesteps, **kwargs)
        self.Pos = np.zeros((2, self.n_bodies, n_timesteps + 1), dtype=np.float32)
        self.Vel = np.zeros((2, self.n_bodies, n_timesteps + 1), dtype=np.float32)
        self.Pos[:, :, 0] = np.asarray(positions, dtype=np.float32)
        self.theta = float(theta)
        self.max_depth = max(1, int(max_depth))

    def evaluate(
        self, *, save: bool = False, verbose: bool = True
    ) -> dict[str, float | int | str]:
        if njit is None:
            raise ImportError(
                "numba is required to run CPUNumbaBarnesHuttFP32Model. "
                "Install it with `python install.py` or `pip install numba`."
            )
        _ensure_bh_fp32_kernels_compiled()
        return super().evaluate(save=save, verbose=verbose)

    def _run_solver(self) -> None:
        if njit is None:
            raise ImportError(
                "numba is required to run CPUNumbaBarnesHuttFP32Model. "
                "Install it with `python install.py` or `pip install numba`."
            )
        r0 = np.float32(self.r0)
        theta = np.float32(self.theta)
        _bh_run_verlet_f32(
            self.Pos,
            self.Vel,
            np.float32(self.dt),
            int(self.n_timesteps),
            np.float32(self.mG),
            np.float32(r0 * r0),
            np.float32(theta * theta),
            int(self.max_depth),
        )
