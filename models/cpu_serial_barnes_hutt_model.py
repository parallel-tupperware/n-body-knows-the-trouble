import math
import numpy as np

from .generic_model import GenericModel


class _QuadNode:
    """Quadtree node for 2D Barnes-Hut force approximation."""

    __slots__ = (
        "cx",
        "cy",
        "size",
        "mass",
        "com_x",
        "com_y",
        "body_idx",
        "children",
        "is_leaf",
    )

    def __init__(self, cx: float, cy: float, size: float):
        self.cx = cx
        self.cy = cy
        self.size = size
        self.mass = 0.0
        self.com_x = 0.0
        self.com_y = 0.0
        self.body_idx = -1
        self.children: list[_QuadNode | None] | None = None
        self.is_leaf = True


class CPUSerialBarnesHuttModel(GenericModel):
    """
    Single-threaded CPU solver using a 2D Barnes-Hut quadtree and Velocity-Verlet integration.

    Reduces force evaluation complexity from O(N^2) to O(N log N) by grouping distant
    particles into hierarchical quadtree cells when ``size / distance < theta``.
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
        self.theta = theta
        self.max_depth = max_depth

    def _build_tree(self, pos: np.ndarray) -> _QuadNode:
        """Construct the Barnes-Hut quadtree for all particles at the current step."""
        xs = pos[0]
        ys = pos[1]
        n = self.n_bodies

        x_min = float(xs.min())
        x_max = float(xs.max())
        y_min = float(ys.min())
        y_max = float(ys.max())

        cx = 0.5 * (x_min + x_max)
        cy = 0.5 * (y_min + y_max)
        size = max(x_max - x_min, y_max - y_min, 1e-6) * (1.0 + 1e-9)

        root = _QuadNode(cx, cy, size)
        max_depth = self.max_depth

        for idx in range(n):
            px = float(xs[idx])
            py = float(ys[idx])
            self._insert(root, idx, px, py, 0, max_depth)

        return root

    def _insert(
        self,
        node: _QuadNode,
        idx: int,
        px: float,
        py: float,
        depth: int,
        max_depth: int,
    ) -> None:
        """Insert particle ``idx`` at ``(px, py)`` into the quadtree."""
        while True:
            if node.is_leaf:
                if node.mass == 0.0:
                    # Empty leaf: store particle here
                    node.mass = 1.0
                    node.com_x = px
                    node.com_y = py
                    node.body_idx = idx
                    return

                if depth >= max_depth:
                    # Coincident or ultra-close particles: aggregate in leaf
                    total_mass = node.mass + 1.0
                    node.com_x = (node.com_x * node.mass + px) / total_mass
                    node.com_y = (node.com_y * node.mass + py) / total_mass
                    node.mass = total_mass
                    node.body_idx = -1
                    return

                # Subdivide leaf and re-insert existing particle
                old_idx = node.body_idx
                old_x = node.com_x
                old_y = node.com_y
                node.is_leaf = False
                node.body_idx = -1
                node.children = [None, None, None, None]

                # Update center of mass incrementally as we pass through
                total_mass = node.mass + 1.0
                node.com_x = (node.com_x * node.mass + px) / total_mass
                node.com_y = (node.com_y * node.mass + py) / total_mass
                node.mass = total_mass

                # Re-insert existing body into appropriate child
                quad_old = (1 if old_x >= node.cx else 0) + (2 if old_y >= node.cy else 0)
                child_old = node.children[quad_old]
                if child_old is None:
                    half = 0.5 * node.size
                    quarter = 0.25 * node.size
                    child_cx = node.cx + (quarter if (quad_old & 1) else -quarter)
                    child_cy = node.cy + (quarter if (quad_old & 2) else -quarter)
                    child_old = _QuadNode(child_cx, child_cy, half)
                    node.children[quad_old] = child_old
                self._insert(child_old, old_idx, old_x, old_y, depth + 1, max_depth)

                # Continue iterative insertion for the new body
                quad_new = (1 if px >= node.cx else 0) + (2 if py >= node.cy else 0)
                child_new = node.children[quad_new]
                if child_new is None:
                    half = 0.5 * node.size
                    quarter = 0.25 * node.size
                    child_cx = node.cx + (quarter if (quad_new & 1) else -quarter)
                    child_cy = node.cy + (quarter if (quad_new & 2) else -quarter)
                    child_new = _QuadNode(child_cx, child_cy, half)
                    node.children[quad_new] = child_new
                node = child_new
                depth += 1
            else:
                # Internal node: update aggregate mass & COM, then descend
                total_mass = node.mass + 1.0
                node.com_x = (node.com_x * node.mass + px) / total_mass
                node.com_y = (node.com_y * node.mass + py) / total_mass
                node.mass = total_mass

                quad = (1 if px >= node.cx else 0) + (2 if py >= node.cy else 0)
                child = node.children[quad]
                if child is None:
                    half = 0.5 * node.size
                    quarter = 0.25 * node.size
                    child_cx = node.cx + (quarter if (quad & 1) else -quarter)
                    child_cy = node.cy + (quarter if (quad & 2) else -quarter)
                    child = _QuadNode(child_cx, child_cy, half)
                    node.children[quad] = child
                node = child
                depth += 1

    def _calc_acc(self, current_pos: np.ndarray) -> np.ndarray:
        """Compute gravitational acceleration for all particles via Barnes-Hut tree."""
        n = self.n_bodies
        mG = self.mG
        r0_sq = self.r0 * self.r0
        theta_sq = self.theta * self.theta

        acc = np.zeros((2, n), dtype=float)
        if n <= 1:
            return acc

        root = self._build_tree(current_pos)
        xs = current_pos[0]
        ys = current_pos[1]
        ax_arr = acc[0]
        ay_arr = acc[1]
        sqrt = math.sqrt

        for i in range(n):
            px = float(xs[i])
            py = float(ys[i])
            ax = 0.0
            ay = 0.0
            stack = [root]

            while stack:
                node = stack.pop()
                if node.mass == 0.0:
                    continue

                if node.is_leaf:
                    if node.body_idx == i:
                        continue
                    dx = node.com_x - px
                    dy = node.com_y - py
                    r2 = dx * dx + dy * dy
                    if r2 >= r0_sq:
                        inv_r3 = (node.mass * mG) / (r2 * sqrt(r2))
                        ax += dx * inv_r3
                        ay += dy * inv_r3
                else:
                    dx = node.com_x - px
                    dy = node.com_y - py
                    r2 = dx * dx + dy * dy
                    if node.size * node.size < theta_sq * r2:
                        if r2 >= r0_sq:
                            inv_r3 = (node.mass * mG) / (r2 * sqrt(r2))
                            ax += dx * inv_r3
                            ay += dy * inv_r3
                    else:
                        for child in node.children:
                            if child is not None:
                                stack.append(child)

            ax_arr[i] = ax
            ay_arr[i] = ay

        return acc

    def _run_solver(self) -> None:
        Pos = self.Pos
        Vel = self.Vel
        dt = self.dt
        half_dt = 0.5 * dt
        half_dt2 = 0.5 * dt * dt

        current_acc = self._calc_acc(Pos[:, :, 0])
        for i in range(self.n_timesteps):
            cur_pos = Pos[:, :, i]
            cur_vel = Vel[:, :, i]
            predicted_pos = cur_pos + cur_vel * dt + current_acc * half_dt2
            predicted_acc = self._calc_acc(predicted_pos)
            predicted_vel = cur_vel + half_dt * (current_acc + predicted_acc)

            Pos[:, :, i + 1] = predicted_pos
            Vel[:, :, i + 1] = predicted_vel
            current_acc = predicted_acc
