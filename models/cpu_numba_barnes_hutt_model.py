"""
Numba JIT-accelerated 2D Barnes-Hut O(N log N) CPU solver.

Uses flat Structure-of-Arrays (SoA) quadtree buffers and iterative stack
traversal compiled end-to-end with Numba ``@njit`` (zero Python node objects
or recursion overhead per timestep).
"""

from __future__ import annotations

import math
import numpy as np

try:
    from numba import njit
except ImportError:
    njit = None

from .generic_model import GenericModel


_BH_KERNELS_WARMED = False


if njit is not None:

    @njit
    def _bh_grow_arrays(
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
        new_cx = np.empty(new_cap, dtype=np.float64)
        new_cy = np.empty(new_cap, dtype=np.float64)
        new_size = np.empty(new_cap, dtype=np.float64)
        new_mass = np.empty(new_cap, dtype=np.float64)
        new_com_x = np.empty(new_cap, dtype=np.float64)
        new_com_y = np.empty(new_cap, dtype=np.float64)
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
    def _bh_calc_acc(
        xs: np.ndarray,
        ys: np.ndarray,
        acc_x: np.ndarray,
        acc_y: np.ndarray,
        mG: float,
        r0_sq: float,
        theta_sq: float,
        max_depth: int,
    ) -> None:
        n = xs.shape[0]
        for i in range(n):
            acc_x[i] = 0.0
            acc_y[i] = 0.0
        if n <= 1:
            return

        # Bounding box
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
        if root_size < 1e-6:
            root_size = 1e-6
        root_size *= 1.0 + 1e-9

        cap = 8 * n + 64
        if cap < 256:
            cap = 256
        cx = np.empty(cap, dtype=np.float64)
        cy = np.empty(cap, dtype=np.float64)
        size = np.empty(cap, dtype=np.float64)
        mass = np.empty(cap, dtype=np.float64)
        com_x = np.empty(cap, dtype=np.float64)
        com_y = np.empty(cap, dtype=np.float64)
        body_idx = np.empty(cap, dtype=np.int64)
        is_leaf = np.empty(cap, dtype=np.int8)
        children = np.empty((cap, 4), dtype=np.int64)

        # Initialize root node (id = 0)
        cx[0] = 0.5 * (x_min + x_max)
        cy[0] = 0.5 * (y_min + y_max)
        size[0] = root_size
        mass[0] = 0.0
        com_x[0] = 0.0
        com_y[0] = 0.0
        body_idx[0] = -1
        is_leaf[0] = 1
        children[0, 0] = -1
        children[0, 1] = -1
        children[0, 2] = -1
        children[0, 3] = -1
        n_nodes = 1

        # Iterative insertion of all bodies
        for idx in range(n):
            px = xs[idx]
            py = ys[idx]
            node = 0
            depth = 0

            while True:
                if is_leaf[node] == 1:
                    if mass[node] == 0.0:
                        mass[node] = 1.0
                        com_x[node] = px
                        com_y[node] = py
                        body_idx[node] = idx
                        break

                    if depth >= max_depth:
                        mass[node] += 1.0
                        com_x[node] += px
                        com_y[node] += py
                        body_idx[node] = -1
                        break

                    # Ensure capacity for up to 2 newly allocated children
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
                        ) = _bh_grow_arrays(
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
                    mass[node] += 1.0
                    com_x[node] += px
                    com_y[node] += py

                    ncx = cx[node]
                    ncy = cy[node]
                    half = 0.5 * size[node]
                    quarter = 0.25 * size[node]

                    # Allocate child for existing body
                    quad_old = (1 if old_x >= ncx else 0) + (2 if old_y >= ncy else 0)
                    child_old = n_nodes
                    n_nodes += 1
                    cx[child_old] = ncx + (quarter if (quad_old & 1) else -quarter)
                    cy[child_old] = ncy + (quarter if (quad_old & 2) else -quarter)
                    size[child_old] = half
                    mass[child_old] = 1.0
                    com_x[child_old] = old_x
                    com_y[child_old] = old_y
                    body_idx[child_old] = old_idx
                    is_leaf[child_old] = 1
                    children[child_old, 0] = -1
                    children[child_old, 1] = -1
                    children[child_old, 2] = -1
                    children[child_old, 3] = -1
                    children[node, quad_old] = child_old

                    # Descend to child for new body
                    quad_new = (1 if px >= ncx else 0) + (2 if py >= ncy else 0)
                    if quad_new == quad_old:
                        node = child_old
                    else:
                        child_new = n_nodes
                        n_nodes += 1
                        cx[child_new] = ncx + (quarter if (quad_new & 1) else -quarter)
                        cy[child_new] = ncy + (quarter if (quad_new & 2) else -quarter)
                        size[child_new] = half
                        mass[child_new] = 0.0
                        com_x[child_new] = 0.0
                        com_y[child_new] = 0.0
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
                    mass[node] += 1.0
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
                            ) = _bh_grow_arrays(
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
                        half = 0.5 * size[node]
                        quarter = 0.25 * size[node]
                        child = n_nodes
                        n_nodes += 1
                        cx[child] = ncx + (quarter if (quad & 1) else -quarter)
                        cy[child] = ncy + (quarter if (quad & 2) else -quarter)
                        size[child] = half
                        mass[child] = 0.0
                        com_x[child] = 0.0
                        com_y[child] = 0.0
                        body_idx[child] = -1
                        is_leaf[child] = 1
                        children[child, 0] = -1
                        children[child, 1] = -1
                        children[child, 2] = -1
                        children[child, 3] = -1
                        children[node, quad] = child
                    node = child
                    depth += 1

        # Normalize weighted coordinate sums into centers of mass
        for k in range(n_nodes):
            m = mass[k]
            if m > 1.0:
                inv_m = 1.0 / m
                com_x[k] *= inv_m
                com_y[k] *= inv_m

        # Iterative tree walk per particle
        stack = np.empty(4 * (max_depth + 4), dtype=np.int64)
        for i in range(n):
            px = xs[i]
            py = ys[i]
            ax = 0.0
            ay = 0.0
            sp = 1
            stack[0] = 0

            while sp > 0:
                sp -= 1
                node = stack[sp]
                m = mass[node]
                if m == 0.0:
                    continue

                if is_leaf[node] == 1:
                    if body_idx[node] == i:
                        continue
                    dx = com_x[node] - px
                    dy = com_y[node] - py
                    r2 = dx * dx + dy * dy
                    if r2 >= r0_sq:
                        inv_r3 = (m * mG) / (r2 * math.sqrt(r2))
                        ax += dx * inv_r3
                        ay += dy * inv_r3
                else:
                    dx = com_x[node] - px
                    dy = com_y[node] - py
                    r2 = dx * dx + dy * dy
                    s = size[node]
                    if s * s < theta_sq * r2:
                        if r2 >= r0_sq:
                            inv_r3 = (m * mG) / (r2 * math.sqrt(r2))
                            ax += dx * inv_r3
                            ay += dy * inv_r3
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
    def _bh_run_verlet(
        Pos: np.ndarray,
        Vel: np.ndarray,
        dt: float,
        n_timesteps: int,
        mG: float,
        r0_sq: float,
        theta_sq: float,
        max_depth: int,
    ) -> None:
        n = Pos.shape[1]
        pos_x = np.empty(n, dtype=np.float64)
        pos_y = np.empty(n, dtype=np.float64)
        vel_x = np.empty(n, dtype=np.float64)
        vel_y = np.empty(n, dtype=np.float64)
        acc_x = np.empty(n, dtype=np.float64)
        acc_y = np.empty(n, dtype=np.float64)
        new_acc_x = np.empty(n, dtype=np.float64)
        new_acc_y = np.empty(n, dtype=np.float64)

        for i in range(n):
            pos_x[i] = Pos[0, i, 0]
            pos_y[i] = Pos[1, i, 0]
            vel_x[i] = Vel[0, i, 0]
            vel_y[i] = Vel[1, i, 0]

        _bh_calc_acc(pos_x, pos_y, acc_x, acc_y, mG, r0_sq, theta_sq, max_depth)

        half_dt = 0.5 * dt
        half_dt2 = 0.5 * dt * dt

        for step in range(n_timesteps):
            for i in range(n):
                pos_x[i] = pos_x[i] + vel_x[i] * dt + acc_x[i] * half_dt2
                pos_y[i] = pos_y[i] + vel_y[i] * dt + acc_y[i] * half_dt2

            _bh_calc_acc(pos_x, pos_y, new_acc_x, new_acc_y, mG, r0_sq, theta_sq, max_depth)

            for i in range(n):
                vel_x[i] = vel_x[i] + half_dt * (acc_x[i] + new_acc_x[i])
                vel_y[i] = vel_y[i] + half_dt * (acc_y[i] + new_acc_y[i])
                acc_x[i] = new_acc_x[i]
                acc_y[i] = new_acc_y[i]
                Pos[0, i, step + 1] = pos_x[i]
                Pos[1, i, step + 1] = pos_y[i]
                Vel[0, i, step + 1] = vel_x[i]
                Vel[1, i, step + 1] = vel_y[i]

else:
    _bh_grow_arrays = None
    _bh_calc_acc = None
    _bh_run_verlet = None


def _ensure_bh_kernels_compiled() -> None:
    """Trigger one-time Numba JIT compilation before timed execution."""
    global _BH_KERNELS_WARMED
    if _BH_KERNELS_WARMED or njit is None:
        return
    p = np.zeros((2, 2, 2), dtype=np.float64)
    p[0, 1, 0] = 1.0
    v = np.zeros((2, 2, 2), dtype=np.float64)
    _bh_run_verlet(p, v, 0.05, 1, 0.1, 0.0025, 0.25, 40)
    _BH_KERNELS_WARMED = True


class CPUNumbaBarnesHuttModel(GenericModel):
    """
    Numba JIT-accelerated CPU solver using a flat-array 2D Barnes-Hut quadtree
    and Velocity-Verlet integration.

    Reduces force evaluation complexity from O(N^2) to O(N log N) while
    eliminating Python interpreter and object-allocation overhead.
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
        self.theta = float(theta)
        self.max_depth = max(1, int(max_depth))

    def evaluate(
        self, *, save: bool = False, verbose: bool = True
    ) -> dict[str, float | int | str]:
        if njit is None:
            raise ImportError(
                "numba is required to run CPUNumbaBarnesHuttModel. "
                "Install it with `python install.py` or `pip install numba`."
            )
        _ensure_bh_kernels_compiled()
        return super().evaluate(save=save, verbose=verbose)

    def _run_solver(self) -> None:
        if njit is None:
            raise ImportError(
                "numba is required to run CPUNumbaBarnesHuttModel. "
                "Install it with `python install.py` or `pip install numba`."
            )
        _bh_run_verlet(
            self.Pos,
            self.Vel,
            float(self.dt),
            int(self.n_timesteps),
            float(self.mG),
            float(self.r0) * float(self.r0),
            float(self.theta) * float(self.theta),
            int(self.max_depth),
        )
