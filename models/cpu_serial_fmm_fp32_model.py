import math
import numpy as np

from .generic_model import GenericModel


class _FMMNodeFP32:
    """Adaptive quadtree node holding FP32 multipole (M) and local (L) Cartesian Taylor expansions."""

    __slots__ = (
        "cx",
        "cy",
        "size",
        "indices",
        "children",
        "is_leaf",
        "M",
        "L",
        "node_id",
    )

    def __init__(
        self,
        cx: np.float32,
        cy: np.float32,
        size: np.float32,
        indices: np.ndarray,
        n_terms: int,
        node_id: int,
    ):
        self.cx = np.float32(cx)
        self.cy = np.float32(cy)
        self.size = np.float32(size)
        self.indices = indices
        self.children: list[_FMMNodeFP32] = []
        self.is_leaf = True
        self.M = np.zeros(n_terms, dtype=np.float32)
        self.L: np.ndarray | None = None
        self.node_id = node_id


class CPUSerialFMMFP32Model(GenericModel):
    """
    FP32 copy of ``CPUSerialFMMModel``: single-threaded CPU solver using an
    adaptive 2D Fast Multipole Method (FMM) and Velocity-Verlet in float32.
    """

    EXPECTED_COMPLEXITY = "O(N)"

    def __init__(
        self,
        positions: np.ndarray,
        dt: float,
        n_timesteps: int,
        *,
        order: int = 5,
        max_leaf_size: int = 12,
        theta: float = 0.5,
        max_depth: int = 20,
        **kwargs,
    ):
        super().__init__(positions, dt, n_timesteps, **kwargs)
        self.Pos = np.zeros((2, self.n_bodies, n_timesteps + 1), dtype=np.float32)
        self.Vel = np.zeros((2, self.n_bodies, n_timesteps + 1), dtype=np.float32)
        self.Pos[:, :, 0] = np.asarray(positions, dtype=np.float32)
        self.order = order
        self.max_leaf_size = max_leaf_size
        self.theta = float(theta)
        self.max_depth = max_depth
        self._init_fmm_tables(order)

    def _init_fmm_tables(self, p: int) -> None:
        """Precompute FP32 index mappings and coefficient matrices for order-p 2D Taylor FMM."""
        pairs = [(a, b) for a in range(p + 1) for b in range(p + 1 - a)]
        K = len(pairs)
        self._n_terms = K

        self._alpha_arr = np.array([a for a, _ in pairs], dtype=int)
        self._beta_arr = np.array([b for _, b in pairs], dtype=int)

        binom = np.zeros((p + 1, p + 1), dtype=np.float32)
        for n in range(p + 1):
            for k in range(n + 1):
                binom[n, k] = np.float32(math.comb(n, k))

        U_m2l = np.zeros((K, K), dtype=int)
        V_m2l = np.zeros((K, K), dtype=int)
        C_m2l = np.zeros((K, K), dtype=np.float32)
        for i, (g, d) in enumerate(pairs):
            for j, (a, b) in enumerate(pairs):
                if a + b + g + d <= p:
                    U_m2l[i, j] = a + g
                    V_m2l[i, j] = b + d
                    sign = np.float32(-1.0) if ((a + b) & 1) else np.float32(1.0)
                    C_m2l[i, j] = np.float32(sign * binom[a + g, a] * binom[b + d, b])
        self._U_m2l = U_m2l
        self._V_m2l = V_m2l
        self._C_m2l = C_m2l

        px_m2m = np.zeros((K, K), dtype=int)
        py_m2m = np.zeros((K, K), dtype=int)
        C_m2m = np.zeros((K, K), dtype=np.float32)
        for i, (a, b) in enumerate(pairs):
            for j, (al, be) in enumerate(pairs):
                if al <= a and be <= b:
                    px_m2m[i, j] = a - al
                    py_m2m[i, j] = b - be
                    C_m2m[i, j] = np.float32(binom[a, al] * binom[b, be])
        self._px_m2m = px_m2m
        self._py_m2m = py_m2m
        self._C_m2m = C_m2m

        px_l2l = np.zeros((K, K), dtype=int)
        py_l2l = np.zeros((K, K), dtype=int)
        C_l2l = np.zeros((K, K), dtype=np.float32)
        for i, (g, d) in enumerate(pairs):
            for j, (a, b) in enumerate(pairs):
                if a >= g and b >= d:
                    px_l2l[i, j] = a - g
                    py_l2l[i, j] = b - d
                    C_l2l[i, j] = np.float32(binom[a, g] * binom[b, d])
        self._px_l2l = px_l2l
        self._py_l2l = py_l2l
        self._C_l2l = C_l2l

        x_idx = [i for i, (g, _) in enumerate(pairs) if g >= 1]
        y_idx = [i for i, (_, d) in enumerate(pairs) if d >= 1]
        self._l2p_x_idx = np.array(x_idx, dtype=int)
        self._l2p_x_g = np.array([pairs[i][0] for i in x_idx], dtype=np.float32)
        self._l2p_x_px = np.array([pairs[i][0] - 1 for i in x_idx], dtype=int)
        self._l2p_x_py = np.array([pairs[i][1] for i in x_idx], dtype=int)

        self._l2p_y_idx = np.array(y_idx, dtype=int)
        self._l2p_y_d = np.array([pairs[i][1] for i in y_idx], dtype=np.float32)
        self._l2p_y_px = np.array([pairs[i][0] for i in y_idx], dtype=int)
        self._l2p_y_py = np.array([pairs[i][1] - 1 for i in y_idx], dtype=int)

    def _calc_G_batch(self, dx: np.ndarray, dy: np.ndarray) -> np.ndarray:
        """Vectorized FP32 computation of reduced Taylor coefficients G[:, u, v]."""
        p = self.order
        m = len(dx)
        r2 = dx * dx + dy * dy
        r = np.sqrt(r2, dtype=np.float32)
        inv_r2 = np.float32(1.0) / r2
        G = np.zeros((m, p + 1, p + 1), dtype=np.float32)
        G[:, 0, 0] = np.float32(1.0) / r

        for k in range(1, p + 1):
            val = np.float32(-(2 * k - 1)) * dy * G[:, 0, k - 1]
            if k >= 2:
                val = val - np.float32(k - 1) * G[:, 0, k - 2]
            G[:, 0, k] = val * (inv_r2 / np.float32(k))

            for u in range(1, k + 1):
                v = k - u
                val = np.float32(-(2 * u - 1)) * dx * G[:, u - 1, v]
                if v >= 1:
                    val = val - np.float32(2 * u) * dy * G[:, u, v - 1]
                if u >= 2:
                    val = val - np.float32(u - 1) * G[:, u - 2, v]
                if v >= 2:
                    val = val - np.float32(u) * G[:, u, v - 2]
                G[:, u, v] = val * (inv_r2 / np.float32(u))

        return G

    def _build_tree_and_upward(self, pos: np.ndarray) -> tuple[_FMMNodeFP32, list[_FMMNodeFP32]]:
        xs = pos[0]
        ys = pos[1]
        n = self.n_bodies

        x_min, x_max = np.float32(xs.min()), np.float32(xs.max())
        y_min, y_max = np.float32(ys.min()), np.float32(ys.max())
        cx = np.float32(np.float32(0.5) * (x_min + x_max))
        cy = np.float32(np.float32(0.5) * (y_min + y_max))
        size = np.float32(
            max(float(x_max - x_min), float(y_max - y_min), 1e-6) * (1.0 + 1e-5)
        )

        nodes: list[_FMMNodeFP32] = []
        root = _FMMNodeFP32(cx, cy, size, np.arange(n, dtype=int), self._n_terms, 0)
        nodes.append(root)
        self._build_node(root, xs, ys, 0, nodes)
        return root, nodes

    def _build_node(
        self,
        node: _FMMNodeFP32,
        xs: np.ndarray,
        ys: np.ndarray,
        depth: int,
        nodes: list[_FMMNodeFP32],
    ) -> None:
        idx = node.indices
        if len(idx) <= self.max_leaf_size or depth >= self.max_depth:
            dx = (xs[idx] - node.cx).astype(np.float32, copy=False)
            dy = (ys[idx] - node.cy).astype(np.float32, copy=False)
            pows_x = np.power(dx[:, None], self._alpha_arr[None, :], dtype=np.float32)
            pows_y = np.power(dy[:, None], self._beta_arr[None, :], dtype=np.float32)
            node.M = np.sum(pows_x * pows_y, axis=0, dtype=np.float32)
            return

        node.is_leaf = False
        px = xs[idx]
        py = ys[idx]
        east = px >= node.cx
        north = py >= node.cy

        half = np.float32(np.float32(0.5) * node.size)
        quarter = np.float32(np.float32(0.25) * node.size)
        neg_quarter = np.float32(-quarter)
        p_arr = np.arange(self.order + 1, dtype=int)

        quad_specs = (
            (idx[(~east) & (~north)], np.float32(node.cx - quarter), np.float32(node.cy - quarter), neg_quarter, neg_quarter),
            (idx[east & (~north)], np.float32(node.cx + quarter), np.float32(node.cy - quarter), quarter, neg_quarter),
            (idx[(~east) & north], np.float32(node.cx - quarter), np.float32(node.cy + quarter), neg_quarter, quarter),
            (idx[east & north], np.float32(node.cx + quarter), np.float32(node.cy + quarter), quarter, quarter),
        )

        for c_idx, ccx, ccy, shift_x, shift_y in quad_specs:
            if len(c_idx) == 0:
                continue
            child = _FMMNodeFP32(ccx, ccy, half, c_idx, self._n_terms, len(nodes))
            nodes.append(child)
            node.children.append(child)
            self._build_node(child, xs, ys, depth + 1, nodes)

            dx_pows = np.power(shift_x, p_arr, dtype=np.float32)
            dy_pows = np.power(shift_y, p_arr, dtype=np.float32)
            shift_mat = self._C_m2m * dx_pows[self._px_m2m] * dy_pows[self._py_m2m]
            node.M = (node.M + shift_mat @ child.M).astype(np.float32, copy=False)

    def _calc_acc(self, current_pos: np.ndarray) -> np.ndarray:
        """Compute gravitational acceleration for all particles via FP32 2D FMM."""
        n = self.n_bodies
        acc = np.zeros((2, n), dtype=np.float32)
        if n <= 1:
            return acc

        xs = current_pos[0]
        ys = current_pos[1]
        root, nodes = self._build_tree_and_upward(current_pos)

        mG = np.float32(self.mG)
        r0 = np.float32(self.r0)
        r0_sq = np.float32(r0 * r0)
        theta = np.float32(self.theta)
        theta_sq = np.float32(theta * theta)

        m2l_trg_ids: list[int] = []
        m2l_src_ids: list[int] = []
        m2l_dx: list[np.float32] = []
        m2l_dy: list[np.float32] = []

        stack: list[tuple[_FMMNodeFP32, _FMMNodeFP32]] = [(root, root)]
        while stack:
            trg, src = stack.pop()

            if trg is not src:
                dx = np.float32(trg.cx - src.cx)
                dy = np.float32(trg.cy - src.cy)
                r2 = np.float32(dx * dx + dy * dy)
                s_max = trg.size if trg.size >= src.size else src.size
                if np.float32(s_max * s_max) <= np.float32(theta_sq * r2):
                    m2l_trg_ids.append(trg.node_id)
                    m2l_src_ids.append(src.node_id)
                    m2l_dx.append(dx)
                    m2l_dy.append(dy)
                    continue

            if trg.is_leaf and src.is_leaf:
                t_idx = trg.indices
                s_idx = src.indices
                dx_mat = xs[s_idx][None, :] - xs[t_idx][:, None]
                dy_mat = ys[s_idx][None, :] - ys[t_idx][:, None]
                r2_mat = dx_mat * dx_mat + dy_mat * dy_mat
                valid = r2_mat >= r0_sq
                if r0_sq == np.float32(0.0):
                    valid &= r2_mat > np.float32(0.0)
                inv_r3 = np.zeros_like(r2_mat, dtype=np.float32)
                inv_r3[valid] = mG / (r2_mat[valid] * np.sqrt(r2_mat[valid], dtype=np.float32))
                acc[0, t_idx] += np.sum(dx_mat * inv_r3, axis=1, dtype=np.float32)
                acc[1, t_idx] += np.sum(dy_mat * inv_r3, axis=1, dtype=np.float32)
            elif trg.is_leaf or (not src.is_leaf and src.size >= trg.size):
                for c in src.children:
                    stack.append((trg, c))
            else:
                for c in trg.children:
                    stack.append((c, src))

        if m2l_trg_ids:
            n_m2l = len(m2l_trg_ids)
            L_all = np.zeros((len(nodes), self._n_terms), dtype=np.float32)
            chunk_size = 512
            trg_ids_arr = np.asarray(m2l_trg_ids, dtype=int)
            src_ids_arr = np.asarray(m2l_src_ids, dtype=int)
            dx_all = np.asarray(m2l_dx, dtype=np.float32)
            dy_all = np.asarray(m2l_dy, dtype=np.float32)

            for start in range(0, n_m2l, chunk_size):
                end = min(start + chunk_size, n_m2l)
                G_batch = self._calc_G_batch(dx_all[start:end], dy_all[start:end])
                src_M = np.stack([nodes[sid].M for sid in src_ids_arr[start:end]], axis=0)
                kernels = self._C_m2l[None, :, :] * G_batch[:, self._U_m2l, self._V_m2l]
                L_contribs = np.einsum("mij,mj->mi", kernels, src_M).astype(np.float32, copy=False)
                np.add.at(L_all, trg_ids_arr[start:end], L_contribs)

            for nid, node in enumerate(nodes):
                if np.any(L_all[nid]):
                    node.L = L_all[nid]

        p_arr = np.arange(self.order + 1, dtype=int)
        down_stack: list[_FMMNodeFP32] = [root]
        while down_stack:
            node = down_stack.pop()
            if node.is_leaf:
                if node.L is not None:
                    idx = node.indices
                    dx = (xs[idx] - node.cx).astype(np.float32, copy=False)
                    dy = (ys[idx] - node.cy).astype(np.float32, copy=False)
                    dx_pows = np.power(dx[:, None], p_arr[None, :], dtype=np.float32)
                    dy_pows = np.power(dy[:, None], p_arr[None, :], dtype=np.float32)

                    wx = mG * self._l2p_x_g * node.L[self._l2p_x_idx]
                    wy = mG * self._l2p_y_d * node.L[self._l2p_y_idx]
                    acc[0, idx] += (dx_pows[:, self._l2p_x_px] * dy_pows[:, self._l2p_x_py]) @ wx
                    acc[1, idx] += (dx_pows[:, self._l2p_y_px] * dy_pows[:, self._l2p_y_py]) @ wy
            else:
                if node.L is not None:
                    for child in node.children:
                        shift_x = np.float32(child.cx - node.cx)
                        shift_y = np.float32(child.cy - node.cy)
                        dx_pows = np.power(shift_x, p_arr, dtype=np.float32)
                        dy_pows = np.power(shift_y, p_arr, dtype=np.float32)
                        l2l_mat = self._C_l2l * dx_pows[self._px_l2l] * dy_pows[self._py_l2l]
                        contrib = (l2l_mat @ node.L).astype(np.float32, copy=False)
                        if child.L is None:
                            child.L = contrib
                        else:
                            child.L = (child.L + contrib).astype(np.float32, copy=False)
                for child in node.children:
                    down_stack.append(child)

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
