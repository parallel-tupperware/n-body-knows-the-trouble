import math
import numpy as np

from .generic_model import GenericModel


class _QuadNodeFP32:
    """Quadtree node for FP32 2D Barnes-Hut force approximation."""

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

    def __init__(self, cx: np.float32, cy: np.float32, size: np.float32):
        self.cx = np.float32(cx)
        self.cy = np.float32(cy)
        self.size = np.float32(size)
        self.mass = np.float32(0.0)
        self.com_x = np.float32(0.0)
        self.com_y = np.float32(0.0)
        self.body_idx = -1
        self.children: list[_QuadNodeFP32 | None] | None = None
        self.is_leaf = True


class CPUSerialBarnesHuttFP32Model(GenericModel):
    """
    FP32 copy of ``CPUSerialBarnesHuttModel``: single-threaded CPU solver using
    a 2D Barnes-Hut quadtree and Velocity-Verlet integration in float32.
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
        self.max_depth = max_depth

    def _build_tree(self, pos: np.ndarray) -> _QuadNodeFP32:
        """Construct the Barnes-Hut quadtree in FP32 for all particles at the current step."""
        xs = pos[0]
        ys = pos[1]
        n = self.n_bodies

        x_min = np.float32(xs.min())
        x_max = np.float32(xs.max())
        y_min = np.float32(ys.min())
        y_max = np.float32(ys.max())

        half = np.float32(0.5)
        cx = np.float32(half * (x_min + x_max))
        cy = np.float32(half * (y_min + y_max))
        size = np.float32(
            max(float(x_max - x_min), float(y_max - y_min), 1e-6) * (1.0 + 1e-5)
        )

        root = _QuadNodeFP32(cx, cy, size)
        max_depth = self.max_depth

        for idx in range(n):
            px = np.float32(xs[idx])
            py = np.float32(ys[idx])
            self._insert(root, idx, px, py, 0, max_depth)

        return root

    def _insert(
        self,
        node: _QuadNodeFP32,
        idx: int,
        px: np.float32,
        py: np.float32,
        depth: int,
        max_depth: int,
    ) -> None:
        """Insert particle ``idx`` at ``(px, py)`` into the FP32 quadtree."""
        one = np.float32(1.0)
        half_c = np.float32(0.5)
        quarter_c = np.float32(0.25)

        while True:
            if node.is_leaf:
                if node.mass == np.float32(0.0):
                    node.mass = one
                    node.com_x = px
                    node.com_y = py
                    node.body_idx = idx
                    return

                if depth >= max_depth:
                    total_mass = np.float32(node.mass + one)
                    node.com_x = np.float32((node.com_x * node.mass + px) / total_mass)
                    node.com_y = np.float32((node.com_y * node.mass + py) / total_mass)
                    node.mass = total_mass
                    node.body_idx = -1
                    return

                old_idx = node.body_idx
                old_x = node.com_x
                old_y = node.com_y
                node.is_leaf = False
                node.body_idx = -1
                node.children = [None, None, None, None]

                total_mass = np.float32(node.mass + one)
                node.com_x = np.float32((node.com_x * node.mass + px) / total_mass)
                node.com_y = np.float32((node.com_y * node.mass + py) / total_mass)
                node.mass = total_mass

                quad_old = (1 if old_x >= node.cx else 0) + (2 if old_y >= node.cy else 0)
                child_old = node.children[quad_old]
                if child_old is None:
                    half = np.float32(half_c * node.size)
                    quarter = np.float32(quarter_c * node.size)
                    child_cx = np.float32(node.cx + (quarter if (quad_old & 1) else -quarter))
                    child_cy = np.float32(node.cy + (quarter if (quad_old & 2) else -quarter))
                    child_old = _QuadNodeFP32(child_cx, child_cy, half)
                    node.children[quad_old] = child_old
                self._insert(child_old, old_idx, old_x, old_y, depth + 1, max_depth)

                quad_new = (1 if px >= node.cx else 0) + (2 if py >= node.cy else 0)
                child_new = node.children[quad_new]
                if child_new is None:
                    half = np.float32(half_c * node.size)
                    quarter = np.float32(quarter_c * node.size)
                    child_cx = np.float32(node.cx + (quarter if (quad_new & 1) else -quarter))
                    child_cy = np.float32(node.cy + (quarter if (quad_new & 2) else -quarter))
                    child_new = _QuadNodeFP32(child_cx, child_cy, half)
                    node.children[quad_new] = child_new
                node = child_new
                depth += 1
            else:
                total_mass = np.float32(node.mass + one)
                node.com_x = np.float32((node.com_x * node.mass + px) / total_mass)
                node.com_y = np.float32((node.com_y * node.mass + py) / total_mass)
                node.mass = total_mass

                quad = (1 if px >= node.cx else 0) + (2 if py >= node.cy else 0)
                child = node.children[quad]
                if child is None:
                    half = np.float32(half_c * node.size)
                    quarter = np.float32(quarter_c * node.size)
                    child_cx = np.float32(node.cx + (quarter if (quad & 1) else -quarter))
                    child_cy = np.float32(node.cy + (quarter if (quad & 2) else -quarter))
                    child = _QuadNodeFP32(child_cx, child_cy, half)
                    node.children[quad] = child
                node = child
                depth += 1

    def _calc_acc(self, current_pos: np.ndarray) -> np.ndarray:
        """Compute gravitational acceleration for all particles via FP32 Barnes-Hut tree."""
        n = self.n_bodies
        mG = np.float32(self.mG)
        r0 = np.float32(self.r0)
        r0_sq = np.float32(r0 * r0)
        theta = np.float32(self.theta)
        theta_sq = np.float32(theta * theta)
        zero = np.float32(0.0)

        acc = np.zeros((2, n), dtype=np.float32)
        if n <= 1:
            return acc

        root = self._build_tree(current_pos)
        xs = current_pos[0]
        ys = current_pos[1]
        ax_arr = acc[0]
        ay_arr = acc[1]
        sqrt = math.sqrt

        for i in range(n):
            px = np.float32(xs[i])
            py = np.float32(ys[i])
            ax = zero
            ay = zero
            stack = [root]

            while stack:
                node = stack.pop()
                if node.mass == zero:
                    continue

                if node.is_leaf:
                    if node.body_idx == i:
                        continue
                    dx = np.float32(node.com_x - px)
                    dy = np.float32(node.com_y - py)
                    r2 = np.float32(dx * dx + dy * dy)
                    if r2 >= r0_sq:
                        inv_r3 = np.float32((node.mass * mG) / (r2 * np.float32(sqrt(float(r2)))))
                        ax = np.float32(ax + dx * inv_r3)
                        ay = np.float32(ay + dy * inv_r3)
                else:
                    dx = np.float32(node.com_x - px)
                    dy = np.float32(node.com_y - py)
                    r2 = np.float32(dx * dx + dy * dy)
                    if np.float32(node.size * node.size) < np.float32(theta_sq * r2):
                        if r2 >= r0_sq:
                            inv_r3 = np.float32((node.mass * mG) / (r2 * np.float32(sqrt(float(r2)))))
                            ax = np.float32(ax + dx * inv_r3)
                            ay = np.float32(ay + dy * inv_r3)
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
        dt = np.float32(self.dt)
        half_dt = np.float32(np.float32(0.5) * dt)
        half_dt2 = np.float32(half_dt * dt)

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
