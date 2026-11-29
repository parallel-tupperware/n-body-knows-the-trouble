import math
import numpy as np

from .generic_model import GenericModel


class _FMMNode:
    """Adaptive quadtree node holding multipole (M) and local (L) Cartesian Taylor expansions."""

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

    def __init__(self, cx: float, cy: float, size: float, indices: np.ndarray, n_terms: int, node_id: int):
        self.cx = cx
        self.cy = cy
        self.size = size
        self.indices = indices
        self.children: list[_FMMNode] = []
        self.is_leaf = True
        self.M = np.zeros(n_terms, dtype=float)
        self.L: np.ndarray | None = None
        self.node_id = node_id


class CPUSerialFMMModel(GenericModel):
    """
    Single-threaded CPU solver using an adaptive 2D Fast Multipole Method (FMM)
    with Cartesian Taylor expansions of the 1/r kernel and Velocity-Verlet integration.

    Complexity: O(N) per timestep for uniform/well-balanced particle distributions.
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
        self.order = order
        self.max_leaf_size = max_leaf_size
        self.theta = theta
        self.max_depth = max_depth
        self._init_fmm_tables(order)

    def _init_fmm_tables(self, p: int) -> None:
        """Precompute index mappings and coefficient matrices for order-p 2D Taylor FMM."""
        pairs = [(a, b) for a in range(p + 1) for b in range(p + 1 - a)]
        K = len(pairs)
        self._n_terms = K

        self._alpha_arr = np.array([a for a, _ in pairs], dtype=int)
        self._beta_arr = np.array([b for _, b in pairs], dtype=int)

        binom = np.zeros((p + 1, p + 1), dtype=float)
        for n in range(p + 1):
            for k in range(n + 1):
                binom[n, k] = math.comb(n, k)

        # M2L precomputed matrices: L = (C_m2l * G[U_m2l, V_m2l]) @ M
        U_m2l = np.zeros((K, K), dtype=int)
        V_m2l = np.zeros((K, K), dtype=int)
        C_m2l = np.zeros((K, K), dtype=float)
        for i, (g, d) in enumerate(pairs):
            for j, (a, b) in enumerate(pairs):
                if a + b + g + d <= p:
                    U_m2l[i, j] = a + g
                    V_m2l[i, j] = b + d
                    sign = -1.0 if ((a + b) & 1) else 1.0
                    C_m2l[i, j] = sign * binom[a + g, a] * binom[b + d, b]
        self._U_m2l = U_m2l
        self._V_m2l = V_m2l
        self._C_m2l = C_m2l

        # M2M precomputed matrices: M_p += (C_m2m * dx^px * dy^py) @ M_c
        px_m2m = np.zeros((K, K), dtype=int)
        py_m2m = np.zeros((K, K), dtype=int)
        C_m2m = np.zeros((K, K), dtype=float)
        for i, (a, b) in enumerate(pairs):
            for j, (al, be) in enumerate(pairs):
                if al <= a and be <= b:
                    px_m2m[i, j] = a - al
                    py_m2m[i, j] = b - be
                    C_m2m[i, j] = binom[a, al] * binom[b, be]
        self._px_m2m = px_m2m
        self._py_m2m = py_m2m
        self._C_m2m = C_m2m

        # L2L precomputed matrices: L_c += (C_l2l * dx^px * dy^py) @ L_p
        px_l2l = np.zeros((K, K), dtype=int)
        py_l2l = np.zeros((K, K), dtype=int)
        C_l2l = np.zeros((K, K), dtype=float)
        for i, (g, d) in enumerate(pairs):
            for j, (a, b) in enumerate(pairs):
                if a >= g and b >= d:
                    px_l2l[i, j] = a - g
                    py_l2l[i, j] = b - d
                    C_l2l[i, j] = binom[a, g] * binom[b, d]
        self._px_l2l = px_l2l
        self._py_l2l = py_l2l
        self._C_l2l = C_l2l

        # L2P derivative indices
        x_idx = [i for i, (g, _) in enumerate(pairs) if g >= 1]
        y_idx = [i for i, (_, d) in enumerate(pairs) if d >= 1]
        self._l2p_x_idx = np.array(x_idx, dtype=int)
        self._l2p_x_g = np.array([pairs[i][0] for i in x_idx], dtype=float)
        self._l2p_x_px = np.array([pairs[i][0] - 1 for i in x_idx], dtype=int)
        self._l2p_x_py = np.array([pairs[i][1] for i in x_idx], dtype=int)

        self._l2p_y_idx = np.array(y_idx, dtype=int)
        self._l2p_y_d = np.array([pairs[i][1] for i in y_idx], dtype=float)
        self._l2p_y_px = np.array([pairs[i][0] for i in y_idx], dtype=int)
        self._l2p_y_py = np.array([pairs[i][1] - 1 for i in y_idx], dtype=int)

    def _calc_G_batch(self, dx: np.ndarray, dy: np.ndarray) -> np.ndarray:
        """Vectorized computation of reduced Taylor coefficients G[:, u, v] for all M2L pairs."""
        p = self.order
        m = len(dx)
        r2 = dx * dx + dy * dy
        r = np.sqrt(r2)
        inv_r2 = 1.0 / r2
        G = np.zeros((m, p + 1, p + 1), dtype=float)
        G[:, 0, 0] = 1.0 / r

        for k in range(1, p + 1):
            val = -(2 * k - 1) * dy * G[:, 0, k - 1]
            if k >= 2:
                val -= (k - 1) * G[:, 0, k - 2]
            G[:, 0, k] = val * (inv_r2 / k)

            for u in range(1, k + 1):
                v = k - u
                val = -(2 * u - 1) * dx * G[:, u - 1, v]
                if v >= 1:
                    val -= 2 * u * dy * G[:, u, v - 1]
                if u >= 2:
                    val -= (u - 1) * G[:, u - 2, v]
                if v >= 2:
                    val -= u * G[:, u, v - 2]
                G[:, u, v] = val * (inv_r2 / u)

        return G

    def _build_tree_and_upward(self, pos: np.ndarray) -> tuple[_FMMNode, list[_FMMNode]]:
        """Build adaptive quadtree via vectorized splits and compute P2M + M2M upward pass."""
        xs = pos[0]
        ys = pos[1]
        n = self.n_bodies

        x_min, x_max = float(xs.min()), float(xs.max())
        y_min, y_max = float(ys.min()), float(ys.max())
        cx = 0.5 * (x_min + x_max)
        cy = 0.5 * (y_min + y_max)
        size = max(x_max - x_min, y_max - y_min, 1e-6) * (1.0 + 1e-9)

        nodes: list[_FMMNode] = []
        root = _FMMNode(cx, cy, size, np.arange(n, dtype=int), self._n_terms, 0)
        nodes.append(root)
        self._build_node(root, xs, ys, 0, nodes)
        return root, nodes

    def _build_node(
        self,
        node: _FMMNode,
        xs: np.ndarray,
        ys: np.ndarray,
        depth: int,
        nodes: list[_FMMNode],
    ) -> None:
        idx = node.indices
        if len(idx) <= self.max_leaf_size or depth >= self.max_depth:
            dx = xs[idx] - node.cx
            dy = ys[idx] - node.cy
            pows_x = np.power(dx[:, None], self._alpha_arr[None, :])
            pows_y = np.power(dy[:, None], self._beta_arr[None, :])
            node.M = np.sum(pows_x * pows_y, axis=0)
            return

        node.is_leaf = False
        px = xs[idx]
        py = ys[idx]
        east = px >= node.cx
        north = py >= node.cy

        half = 0.5 * node.size
        quarter = 0.25 * node.size
        p_arr = np.arange(self.order + 1, dtype=int)

        quad_specs = (
            (idx[(~east) & (~north)], node.cx - quarter, node.cy - quarter, -quarter, -quarter),
            (idx[east & (~north)], node.cx + quarter, node.cy - quarter, quarter, -quarter),
            (idx[(~east) & north], node.cx - quarter, node.cy + quarter, -quarter, quarter),
            (idx[east & north], node.cx + quarter, node.cy + quarter, quarter, quarter),
        )

        for c_idx, ccx, ccy, shift_x, shift_y in quad_specs:
            if len(c_idx) == 0:
                continue
            child = _FMMNode(ccx, ccy, half, c_idx, self._n_terms, len(nodes))
            nodes.append(child)
            node.children.append(child)
            self._build_node(child, xs, ys, depth + 1, nodes)

            dx_pows = shift_x ** p_arr
            dy_pows = shift_y ** p_arr
            shift_mat = self._C_m2m * dx_pows[self._px_m2m] * dy_pows[self._py_m2m]
            node.M += shift_mat @ child.M

    def _calc_acc(self, current_pos: np.ndarray) -> np.ndarray:
        """Compute gravitational acceleration for all particles via 2D FMM."""
        n = self.n_bodies
        acc = np.zeros((2, n), dtype=float)
        if n <= 1:
            return acc

        xs = current_pos[0]
        ys = current_pos[1]
        root, nodes = self._build_tree_and_upward(current_pos)

        mG = self.mG
        r0_sq = self.r0 * self.r0
        theta_sq = self.theta * self.theta

        # Dual-tree traversal: collect batched M2L pairs and apply P2P on adjacent leaves
        m2l_trg_ids: list[int] = []
        m2l_src_ids: list[int] = []
        m2l_dx: list[float] = []
        m2l_dy: list[float] = []

        stack: list[tuple[_FMMNode, _FMMNode]] = [(root, root)]
        while stack:
            trg, src = stack.pop()

            if trg is not src:
                dx = trg.cx - src.cx
                dy = trg.cy - src.cy
                r2 = dx * dx + dy * dy
                s_max = trg.size if trg.size >= src.size else src.size
                if s_max * s_max <= theta_sq * r2:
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
                if r0_sq == 0.0:
                    valid &= r2_mat > 0.0
                inv_r3 = np.zeros_like(r2_mat)
                inv_r3[valid] = mG / (r2_mat[valid] * np.sqrt(r2_mat[valid]))
                acc[0, t_idx] += np.sum(dx_mat * inv_r3, axis=1)
                acc[1, t_idx] += np.sum(dy_mat * inv_r3, axis=1)
            elif trg.is_leaf or (not src.is_leaf and src.size >= trg.size):
                for c in src.children:
                    stack.append((trg, c))
            else:
                for c in trg.children:
                    stack.append((c, src))

        # Batched vectorized M2L evaluation (chunked to keep O(N) memory footprint)
        if m2l_trg_ids:
            n_m2l = len(m2l_trg_ids)
            L_all = np.zeros((len(nodes), self._n_terms), dtype=float)
            chunk_size = 512
            trg_ids_arr = np.asarray(m2l_trg_ids, dtype=int)
            src_ids_arr = np.asarray(m2l_src_ids, dtype=int)
            dx_all = np.asarray(m2l_dx, dtype=float)
            dy_all = np.asarray(m2l_dy, dtype=float)

            for start in range(0, n_m2l, chunk_size):
                end = min(start + chunk_size, n_m2l)
                G_batch = self._calc_G_batch(dx_all[start:end], dy_all[start:end])
                src_M = np.stack([nodes[sid].M for sid in src_ids_arr[start:end]], axis=0)
                kernels = self._C_m2l[None, :, :] * G_batch[:, self._U_m2l, self._V_m2l]
                L_contribs = np.einsum("mij,mj->mi", kernels, src_M)
                np.add.at(L_all, trg_ids_arr[start:end], L_contribs)

            for nid, node in enumerate(nodes):
                if np.any(L_all[nid]):
                    node.L = L_all[nid]

        # Downward pass: L2L + L2P
        p_arr = np.arange(self.order + 1, dtype=int)
        down_stack: list[_FMMNode] = [root]
        while down_stack:
            node = down_stack.pop()
            if node.is_leaf:
                if node.L is not None:
                    idx = node.indices
                    dx = xs[idx] - node.cx
                    dy = ys[idx] - node.cy
                    dx_pows = np.power(dx[:, None], p_arr[None, :])
                    dy_pows = np.power(dy[:, None], p_arr[None, :])

                    wx = mG * self._l2p_x_g * node.L[self._l2p_x_idx]
                    wy = mG * self._l2p_y_d * node.L[self._l2p_y_idx]
                    acc[0, idx] += (dx_pows[:, self._l2p_x_px] * dy_pows[:, self._l2p_x_py]) @ wx
                    acc[1, idx] += (dx_pows[:, self._l2p_y_px] * dy_pows[:, self._l2p_y_py]) @ wy
            else:
                if node.L is not None:
                    for child in node.children:
                        shift_x = child.cx - node.cx
                        shift_y = child.cy - node.cy
                        dx_pows = shift_x ** p_arr
                        dy_pows = shift_y ** p_arr
                        l2l_mat = self._C_l2l * dx_pows[self._px_l2l] * dy_pows[self._py_l2l]
                        if child.L is None:
                            child.L = l2l_mat @ node.L
                        else:
                            child.L += l2l_mat @ node.L
                for child in node.children:
                    down_stack.append(child)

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
