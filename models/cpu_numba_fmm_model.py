"""
Numba JIT-accelerated Adaptive 2D Fast Multipole Method (FMM) O(N) CPU solver.

Uses BFS flat-array adaptive quadtree construction (in-place 4-way counting
partition on a permutation array), compact sparse Cartesian Taylor M2M/M2L/L2L
operators, and inline dual-tree M2L + P2P traversal compiled end-to-end with
Numba ``@njit``.
"""

from __future__ import annotations

import math
import numpy as np

try:
    from numba import njit
except ImportError:
    njit = None

from .generic_model import GenericModel


_FMM_KERNELS_WARMED = False


def build_fmm_sparse_tables(order: int) -> dict[str, np.ndarray | int]:
    """
    Precompute compact sparse index/coefficient tables for order-``p`` 2D
    Cartesian Taylor FMM (P2M, M2M, M2L, L2L, L2P).
    """
    p = int(order)
    if p < 1:
        raise ValueError(f"FMM expansion order must be >= 1, got {p}")

    pairs = [(a, b) for a in range(p + 1) for b in range(p + 1 - a)]
    n_terms = len(pairs)

    alpha_arr = np.array([a for a, _ in pairs], dtype=np.int64)
    beta_arr = np.array([b for _, b in pairs], dtype=np.int64)

    binom = np.zeros((p + 1, p + 1), dtype=np.float64)
    for n in range(p + 1):
        for k in range(n + 1):
            binom[n, k] = float(math.comb(n, k))

    # M2L sparse entries: a + b + g + d <= p
    m2l_i, m2l_j, m2l_u, m2l_v, m2l_c = [], [], [], [], []
    for i, (g, d) in enumerate(pairs):
        for j, (a, b) in enumerate(pairs):
            if a + b + g + d <= p:
                sign = -1.0 if ((a + b) & 1) else 1.0
                m2l_i.append(i)
                m2l_j.append(j)
                m2l_u.append(a + g)
                m2l_v.append(b + d)
                m2l_c.append(sign * binom[a + g, a] * binom[b + d, b])

    # M2M sparse entries: al <= a and be <= b
    m2m_i, m2m_j, m2m_px, m2m_py, m2m_c = [], [], [], [], []
    for i, (a, b) in enumerate(pairs):
        for j, (al, be) in enumerate(pairs):
            if al <= a and be <= b:
                m2m_i.append(i)
                m2m_j.append(j)
                m2m_px.append(a - al)
                m2m_py.append(b - be)
                m2m_c.append(binom[a, al] * binom[b, be])

    # L2L sparse entries: a >= g and b >= d
    l2l_i, l2l_j, l2l_px, l2l_py, l2l_c = [], [], [], [], []
    for i, (g, d) in enumerate(pairs):
        for j, (a, b) in enumerate(pairs):
            if a >= g and b >= d:
                l2l_i.append(i)
                l2l_j.append(j)
                l2l_px.append(a - g)
                l2l_py.append(b - d)
                l2l_c.append(binom[a, g] * binom[b, d])

    # L2P derivative tables
    x_idx = [i for i, (g, _) in enumerate(pairs) if g >= 1]
    y_idx = [i for i, (_, d) in enumerate(pairs) if d >= 1]

    return {
        "order": p,
        "n_terms": n_terms,
        "alpha_arr": alpha_arr,
        "beta_arr": beta_arr,
        "m2l_i": np.array(m2l_i, dtype=np.int64),
        "m2l_j": np.array(m2l_j, dtype=np.int64),
        "m2l_u": np.array(m2l_u, dtype=np.int64),
        "m2l_v": np.array(m2l_v, dtype=np.int64),
        "m2l_c": np.array(m2l_c, dtype=np.float64),
        "m2m_i": np.array(m2m_i, dtype=np.int64),
        "m2m_j": np.array(m2m_j, dtype=np.int64),
        "m2m_px": np.array(m2m_px, dtype=np.int64),
        "m2m_py": np.array(m2m_py, dtype=np.int64),
        "m2m_c": np.array(m2m_c, dtype=np.float64),
        "l2l_i": np.array(l2l_i, dtype=np.int64),
        "l2l_j": np.array(l2l_j, dtype=np.int64),
        "l2l_px": np.array(l2l_px, dtype=np.int64),
        "l2l_py": np.array(l2l_py, dtype=np.int64),
        "l2l_c": np.array(l2l_c, dtype=np.float64),
        "l2p_x_idx": np.array(x_idx, dtype=np.int64),
        "l2p_x_g": np.array([pairs[i][0] for i in x_idx], dtype=np.float64),
        "l2p_x_px": np.array([pairs[i][0] - 1 for i in x_idx], dtype=np.int64),
        "l2p_x_py": np.array([pairs[i][1] for i in x_idx], dtype=np.int64),
        "l2p_y_idx": np.array(y_idx, dtype=np.int64),
        "l2p_y_d": np.array([pairs[i][1] for i in y_idx], dtype=np.float64),
        "l2p_y_px": np.array([pairs[i][0] for i in y_idx], dtype=np.int64),
        "l2p_y_py": np.array([pairs[i][1] - 1 for i in y_idx], dtype=np.int64),
    }


if njit is not None:

    @njit
    def _fmm_grow_nodes(
        cx: np.ndarray,
        cy: np.ndarray,
        size: np.ndarray,
        n_start: np.ndarray,
        n_end: np.ndarray,
        depth_arr: np.ndarray,
        is_leaf: np.ndarray,
        children: np.ndarray,
        n_children: np.ndarray,
        n_nodes: int,
    ):
        new_cap = cx.shape[0] * 2
        new_cx = np.empty(new_cap, dtype=np.float64)
        new_cy = np.empty(new_cap, dtype=np.float64)
        new_size = np.empty(new_cap, dtype=np.float64)
        new_start = np.empty(new_cap, dtype=np.int64)
        new_end = np.empty(new_cap, dtype=np.int64)
        new_depth = np.empty(new_cap, dtype=np.int64)
        new_leaf = np.empty(new_cap, dtype=np.int8)
        new_children = np.empty((new_cap, 4), dtype=np.int64)
        new_n_children = np.empty(new_cap, dtype=np.int64)

        for k in range(n_nodes):
            new_cx[k] = cx[k]
            new_cy[k] = cy[k]
            new_size[k] = size[k]
            new_start[k] = n_start[k]
            new_end[k] = n_end[k]
            new_depth[k] = depth_arr[k]
            new_leaf[k] = is_leaf[k]
            new_children[k, 0] = children[k, 0]
            new_children[k, 1] = children[k, 1]
            new_children[k, 2] = children[k, 2]
            new_children[k, 3] = children[k, 3]
            new_n_children[k] = n_children[k]

        return (
            new_cx,
            new_cy,
            new_size,
            new_start,
            new_end,
            new_depth,
            new_leaf,
            new_children,
            new_n_children,
        )

    @njit
    def _fmm_grow_pair_stack(
        stack_trg: np.ndarray,
        stack_src: np.ndarray,
        sp: int,
    ):
        new_cap = stack_trg.shape[0] * 2
        new_trg = np.empty(new_cap, dtype=np.int64)
        new_src = np.empty(new_cap, dtype=np.int64)
        for k in range(sp):
            new_trg[k] = stack_trg[k]
            new_src[k] = stack_src[k]
        return new_trg, new_src

    @njit
    def _fmm_fill_pows(val: float, p: int, out: np.ndarray) -> None:
        out[0] = 1.0
        for k in range(1, p + 1):
            out[k] = out[k - 1] * val

    @njit
    def _fmm_calc_G_single(
        dx: float,
        dy: float,
        r2: float,
        p: int,
        G: np.ndarray,
    ) -> None:
        inv_r2 = 1.0 / r2
        G[0, 0] = 1.0 / math.sqrt(r2)

        for k in range(1, p + 1):
            val = -(2 * k - 1) * dy * G[0, k - 1]
            if k >= 2:
                val -= (k - 1) * G[0, k - 2]
            G[0, k] = val * (inv_r2 / k)

            for u in range(1, k + 1):
                v = k - u
                val = -(2 * u - 1) * dx * G[u - 1, v]
                if v >= 1:
                    val -= 2 * u * dy * G[u, v - 1]
                if u >= 2:
                    val -= (u - 1) * G[u - 2, v]
                if v >= 2:
                    val -= u * G[u, v - 2]
                G[u, v] = val * (inv_r2 / u)

    @njit
    def _fmm_calc_acc(
        xs: np.ndarray,
        ys: np.ndarray,
        acc_x: np.ndarray,
        acc_y: np.ndarray,
        mG: float,
        r0_sq: float,
        theta_sq: float,
        order: int,
        n_terms: int,
        max_leaf_size: int,
        max_depth: int,
        alpha_arr: np.ndarray,
        beta_arr: np.ndarray,
        m2l_i: np.ndarray,
        m2l_j: np.ndarray,
        m2l_u: np.ndarray,
        m2l_v: np.ndarray,
        m2l_c: np.ndarray,
        m2m_i: np.ndarray,
        m2m_j: np.ndarray,
        m2m_px: np.ndarray,
        m2m_py: np.ndarray,
        m2m_c: np.ndarray,
        l2l_i: np.ndarray,
        l2l_j: np.ndarray,
        l2l_px: np.ndarray,
        l2l_py: np.ndarray,
        l2l_c: np.ndarray,
        l2p_x_idx: np.ndarray,
        l2p_x_g: np.ndarray,
        l2p_x_px: np.ndarray,
        l2p_x_py: np.ndarray,
        l2p_y_idx: np.ndarray,
        l2p_y_d: np.ndarray,
        l2p_y_px: np.ndarray,
        l2p_y_py: np.ndarray,
    ) -> None:
        n = xs.shape[0]
        for i in range(n):
            acc_x[i] = 0.0
            acc_y[i] = 0.0
        if n <= 1:
            return

        # 1. Bounding box
        x_min = xs[0]
        x_max = xs[0]
        y_min = ys[0]
        y_max = ys[0]
        for i in range(1, n):
            xv = xs[i]
            yv = ys[i]
            if xv < x_min:
                x_min = xv
            elif xv > x_max:
                x_max = xv
            if yv < y_min:
                y_min = yv
            elif yv > y_max:
                y_max = yv

        span_x = x_max - x_min
        span_y = y_max - y_min
        root_size = span_x if span_x >= span_y else span_y
        if root_size < 1e-6:
            root_size = 1e-6
        root_size *= 1.0 + 1e-9

        # 2. BFS adaptive quadtree construction via in-place 4-way counting partition
        perm = np.arange(n, dtype=np.int64)
        tmp_perm = np.empty(n, dtype=np.int64)

        cap = 4 * n + 64
        if cap < 256:
            cap = 256
        cx = np.empty(cap, dtype=np.float64)
        cy = np.empty(cap, dtype=np.float64)
        size = np.empty(cap, dtype=np.float64)
        n_start = np.empty(cap, dtype=np.int64)
        n_end = np.empty(cap, dtype=np.int64)
        depth_arr = np.empty(cap, dtype=np.int64)
        is_leaf = np.empty(cap, dtype=np.int8)
        children = np.empty((cap, 4), dtype=np.int64)
        n_children = np.empty(cap, dtype=np.int64)

        cx[0] = 0.5 * (x_min + x_max)
        cy[0] = 0.5 * (y_min + y_max)
        size[0] = root_size
        n_start[0] = 0
        n_end[0] = n
        depth_arr[0] = 0
        is_leaf[0] = 1
        n_children[0] = 0
        n_nodes = 1

        counts = np.empty(4, dtype=np.int64)
        offsets = np.empty(4, dtype=np.int64)

        q_head = 0
        while q_head < n_nodes:
            nid = q_head
            q_head += 1
            s = n_start[nid]
            e = n_end[nid]
            d = depth_arr[nid]

            if (e - s) <= max_leaf_size or d >= max_depth:
                is_leaf[nid] = 1
                n_children[nid] = 0
                continue

            is_leaf[nid] = 0
            ncx = cx[nid]
            ncy = cy[nid]

            counts[0] = 0
            counts[1] = 0
            counts[2] = 0
            counts[3] = 0
            for pos in range(s, e):
                idx = perm[pos]
                q = (1 if xs[idx] >= ncx else 0) + (2 if ys[idx] >= ncy else 0)
                counts[q] += 1

            offsets[0] = s
            offsets[1] = offsets[0] + counts[0]
            offsets[2] = offsets[1] + counts[1]
            offsets[3] = offsets[2] + counts[2]

            cursor0 = offsets[0]
            cursor1 = offsets[1]
            cursor2 = offsets[2]
            cursor3 = offsets[3]
            for pos in range(s, e):
                idx = perm[pos]
                q = (1 if xs[idx] >= ncx else 0) + (2 if ys[idx] >= ncy else 0)
                if q == 0:
                    tmp_perm[cursor0] = idx
                    cursor0 += 1
                elif q == 1:
                    tmp_perm[cursor1] = idx
                    cursor1 += 1
                elif q == 2:
                    tmp_perm[cursor2] = idx
                    cursor2 += 1
                else:
                    tmp_perm[cursor3] = idx
                    cursor3 += 1

            for pos in range(s, e):
                perm[pos] = tmp_perm[pos]

            if n_nodes + 4 > cx.shape[0]:
                (
                    cx,
                    cy,
                    size,
                    n_start,
                    n_end,
                    depth_arr,
                    is_leaf,
                    children,
                    n_children,
                ) = _fmm_grow_nodes(
                    cx,
                    cy,
                    size,
                    n_start,
                    n_end,
                    depth_arr,
                    is_leaf,
                    children,
                    n_children,
                    n_nodes,
                )

            half = 0.5 * size[nid]
            quarter = 0.25 * size[nid]
            c_cnt = 0
            for q in range(4):
                if counts[q] == 0:
                    continue
                cid = n_nodes
                n_nodes += 1
                cx[cid] = ncx + (quarter if (q & 1) else -quarter)
                cy[cid] = ncy + (quarter if (q & 2) else -quarter)
                size[cid] = half
                n_start[cid] = offsets[q]
                n_end[cid] = offsets[q] + counts[q]
                depth_arr[cid] = d + 1
                is_leaf[cid] = 1
                n_children[cid] = 0
                children[nid, c_cnt] = cid
                c_cnt += 1
            n_children[nid] = c_cnt

        # 3. Upward pass (reverse BFS = exact post-order): P2M + M2M
        M_all = np.zeros((n_nodes, n_terms), dtype=np.float64)
        L_all = np.zeros((n_nodes, n_terms), dtype=np.float64)
        has_L = np.zeros(n_nodes, dtype=np.int8)

        dx_pows = np.empty(order + 1, dtype=np.float64)
        dy_pows = np.empty(order + 1, dtype=np.float64)
        n_m2m = m2m_i.shape[0]
        n_m2l = m2l_i.shape[0]
        n_l2l = l2l_i.shape[0]

        for nid in range(n_nodes - 1, -1, -1):
            if is_leaf[nid] == 1:
                ncx = cx[nid]
                ncy = cy[nid]
                for pos in range(n_start[nid], n_end[nid]):
                    idx = perm[pos]
                    _fmm_fill_pows(xs[idx] - ncx, order, dx_pows)
                    _fmm_fill_pows(ys[idx] - ncy, order, dy_pows)
                    for t in range(n_terms):
                        M_all[nid, t] += dx_pows[alpha_arr[t]] * dy_pows[beta_arr[t]]
            else:
                ncx = cx[nid]
                ncy = cy[nid]
                for c_idx in range(n_children[nid]):
                    cid = children[nid, c_idx]
                    _fmm_fill_pows(cx[cid] - ncx, order, dx_pows)
                    _fmm_fill_pows(cy[cid] - ncy, order, dy_pows)
                    for k in range(n_m2m):
                        M_all[nid, m2m_i[k]] += (
                            m2m_c[k]
                            * dx_pows[m2m_px[k]]
                            * dy_pows[m2m_py[k]]
                            * M_all[cid, m2m_j[k]]
                        )

        # 4. Dual-tree traversal: inline M2L + P2P
        stack_cap = 16 * n_nodes + 64
        if stack_cap < 4096:
            stack_cap = 4096
        stack_trg = np.empty(stack_cap, dtype=np.int64)
        stack_src = np.empty(stack_cap, dtype=np.int64)
        stack_trg[0] = 0
        stack_src[0] = 0
        sp = 1

        G = np.zeros((order + 1, order + 1), dtype=np.float64)

        while sp > 0:
            sp -= 1
            trg = stack_trg[sp]
            src = stack_src[sp]

            if trg != src:
                dx = cx[trg] - cx[src]
                dy = cy[trg] - cy[src]
                r2 = dx * dx + dy * dy
                s_trg = size[trg]
                s_src = size[src]
                s_max = s_trg if s_trg >= s_src else s_src
                if s_max * s_max <= theta_sq * r2:
                    _fmm_calc_G_single(dx, dy, r2, order, G)
                    for k in range(n_m2l):
                        L_all[trg, m2l_i[k]] += (
                            m2l_c[k] * G[m2l_u[k], m2l_v[k]] * M_all[src, m2l_j[k]]
                        )
                    has_L[trg] = 1
                    continue

            if is_leaf[trg] == 1 and is_leaf[src] == 1:
                t_s = n_start[trg]
                t_e = n_end[trg]
                s_s = n_start[src]
                s_e = n_end[src]
                for tp in range(t_s, t_e):
                    ti = perm[tp]
                    tx = xs[ti]
                    ty = ys[ti]
                    ax = 0.0
                    ay = 0.0
                    for sp_i in range(s_s, s_e):
                        si = perm[sp_i]
                        dx = xs[si] - tx
                        dy = ys[si] - ty
                        r2 = dx * dx + dy * dy
                        if r2 >= r0_sq and r2 > 0.0:
                            inv_r3 = mG / (r2 * math.sqrt(r2))
                            ax += dx * inv_r3
                            ay += dy * inv_r3
                    acc_x[ti] += ax
                    acc_y[ti] += ay
            elif is_leaf[trg] == 1 or (is_leaf[src] == 0 and size[src] >= size[trg]):
                nc = n_children[src]
                if sp + nc > stack_trg.shape[0]:
                    stack_trg, stack_src = _fmm_grow_pair_stack(stack_trg, stack_src, sp)
                for c_idx in range(nc):
                    stack_trg[sp] = trg
                    stack_src[sp] = children[src, c_idx]
                    sp += 1
            else:
                nc = n_children[trg]
                if sp + nc > stack_trg.shape[0]:
                    stack_trg, stack_src = _fmm_grow_pair_stack(stack_trg, stack_src, sp)
                for c_idx in range(nc):
                    stack_trg[sp] = children[trg, c_idx]
                    stack_src[sp] = src
                    sp += 1

        # 5. Downward pass (forward BFS = exact pre-order): L2L + L2P
        n_l2p_x = l2p_x_idx.shape[0]
        n_l2p_y = l2p_y_idx.shape[0]
        wx = np.empty(n_l2p_x, dtype=np.float64)
        wy = np.empty(n_l2p_y, dtype=np.float64)

        for nid in range(n_nodes):
            if has_L[nid] == 0:
                continue

            if is_leaf[nid] == 1:
                for k in range(n_l2p_x):
                    wx[k] = mG * l2p_x_g[k] * L_all[nid, l2p_x_idx[k]]
                for k in range(n_l2p_y):
                    wy[k] = mG * l2p_y_d[k] * L_all[nid, l2p_y_idx[k]]

                ncx = cx[nid]
                ncy = cy[nid]
                for pos in range(n_start[nid], n_end[nid]):
                    idx = perm[pos]
                    _fmm_fill_pows(xs[idx] - ncx, order, dx_pows)
                    _fmm_fill_pows(ys[idx] - ncy, order, dy_pows)
                    ax = 0.0
                    for k in range(n_l2p_x):
                        ax += dx_pows[l2p_x_px[k]] * dy_pows[l2p_x_py[k]] * wx[k]
                    ay = 0.0
                    for k in range(n_l2p_y):
                        ay += dx_pows[l2p_y_px[k]] * dy_pows[l2p_y_py[k]] * wy[k]
                    acc_x[idx] += ax
                    acc_y[idx] += ay
            else:
                ncx = cx[nid]
                ncy = cy[nid]
                for c_idx in range(n_children[nid]):
                    cid = children[nid, c_idx]
                    _fmm_fill_pows(cx[cid] - ncx, order, dx_pows)
                    _fmm_fill_pows(cy[cid] - ncy, order, dy_pows)
                    for k in range(n_l2l):
                        L_all[cid, l2l_i[k]] += (
                            l2l_c[k]
                            * dx_pows[l2l_px[k]]
                            * dy_pows[l2l_py[k]]
                            * L_all[nid, l2l_j[k]]
                        )
                    has_L[cid] = 1

    @njit
    def _fmm_run_verlet(
        Pos: np.ndarray,
        Vel: np.ndarray,
        dt: float,
        n_timesteps: int,
        mG: float,
        r0_sq: float,
        theta_sq: float,
        order: int,
        n_terms: int,
        max_leaf_size: int,
        max_depth: int,
        alpha_arr: np.ndarray,
        beta_arr: np.ndarray,
        m2l_i: np.ndarray,
        m2l_j: np.ndarray,
        m2l_u: np.ndarray,
        m2l_v: np.ndarray,
        m2l_c: np.ndarray,
        m2m_i: np.ndarray,
        m2m_j: np.ndarray,
        m2m_px: np.ndarray,
        m2m_py: np.ndarray,
        m2m_c: np.ndarray,
        l2l_i: np.ndarray,
        l2l_j: np.ndarray,
        l2l_px: np.ndarray,
        l2l_py: np.ndarray,
        l2l_c: np.ndarray,
        l2p_x_idx: np.ndarray,
        l2p_x_g: np.ndarray,
        l2p_x_px: np.ndarray,
        l2p_x_py: np.ndarray,
        l2p_y_idx: np.ndarray,
        l2p_y_d: np.ndarray,
        l2p_y_px: np.ndarray,
        l2p_y_py: np.ndarray,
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

        _fmm_calc_acc(
            pos_x, pos_y, acc_x, acc_y, mG, r0_sq, theta_sq,
            order, n_terms, max_leaf_size, max_depth,
            alpha_arr, beta_arr,
            m2l_i, m2l_j, m2l_u, m2l_v, m2l_c,
            m2m_i, m2m_j, m2m_px, m2m_py, m2m_c,
            l2l_i, l2l_j, l2l_px, l2l_py, l2l_c,
            l2p_x_idx, l2p_x_g, l2p_x_px, l2p_x_py,
            l2p_y_idx, l2p_y_d, l2p_y_px, l2p_y_py,
        )

        half_dt = 0.5 * dt
        half_dt2 = 0.5 * dt * dt

        for step in range(n_timesteps):
            for i in range(n):
                pos_x[i] = pos_x[i] + vel_x[i] * dt + acc_x[i] * half_dt2
                pos_y[i] = pos_y[i] + vel_y[i] * dt + acc_y[i] * half_dt2

            _fmm_calc_acc(
                pos_x, pos_y, new_acc_x, new_acc_y, mG, r0_sq, theta_sq,
                order, n_terms, max_leaf_size, max_depth,
                alpha_arr, beta_arr,
                m2l_i, m2l_j, m2l_u, m2l_v, m2l_c,
                m2m_i, m2m_j, m2m_px, m2m_py, m2m_c,
                l2l_i, l2l_j, l2l_px, l2l_py, l2l_c,
                l2p_x_idx, l2p_x_g, l2p_x_px, l2p_x_py,
                l2p_y_idx, l2p_y_d, l2p_y_px, l2p_y_py,
            )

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
    _fmm_grow_nodes = None
    _fmm_grow_pair_stack = None
    _fmm_fill_pows = None
    _fmm_calc_G_single = None
    _fmm_calc_acc = None
    _fmm_run_verlet = None


def _ensure_fmm_kernels_compiled(tables: dict[str, np.ndarray | int]) -> None:
    """Trigger one-time Numba JIT compilation before timed execution."""
    global _FMM_KERNELS_WARMED
    if _FMM_KERNELS_WARMED or njit is None:
        return
    p = np.zeros((2, 2, 2), dtype=np.float64)
    p[0, 1, 0] = 1.0
    v = np.zeros((2, 2, 2), dtype=np.float64)
    _fmm_run_verlet(
        p, v, 0.05, 1, 0.1, 0.0025, 0.25,
        int(tables["order"]), int(tables["n_terms"]), 12, 20,
        tables["alpha_arr"], tables["beta_arr"],
        tables["m2l_i"], tables["m2l_j"], tables["m2l_u"], tables["m2l_v"], tables["m2l_c"],
        tables["m2m_i"], tables["m2m_j"], tables["m2m_px"], tables["m2m_py"], tables["m2m_c"],
        tables["l2l_i"], tables["l2l_j"], tables["l2l_px"], tables["l2l_py"], tables["l2l_c"],
        tables["l2p_x_idx"], tables["l2p_x_g"], tables["l2p_x_px"], tables["l2p_x_py"],
        tables["l2p_y_idx"], tables["l2p_y_d"], tables["l2p_y_px"], tables["l2p_y_py"],
    )
    _FMM_KERNELS_WARMED = True


class CPUNumbaFMMModel(GenericModel):
    """
    Numba JIT-accelerated CPU solver using an adaptive 2D Fast Multipole Method
    (FMM) with Cartesian Taylor expansions of the 1/r kernel and Velocity-Verlet.

    Complexity: O(N) per timestep for uniform/well-balanced particle distributions,
    with flat-array BFS quadtree and sparse compiled M2M/M2L/L2L kernels.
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
        self.order = int(order)
        self.max_leaf_size = max(1, int(max_leaf_size))
        self.theta = float(theta)
        self.max_depth = max(1, int(max_depth))
        self._tables = build_fmm_sparse_tables(self.order)

    def evaluate(
        self, *, save: bool = False, verbose: bool = True
    ) -> dict[str, float | int | str]:
        if njit is None:
            raise ImportError(
                "numba is required to run CPUNumbaFMMModel. "
                "Install it with `python install.py` or `pip install numba`."
            )
        _ensure_fmm_kernels_compiled(self._tables)
        return super().evaluate(save=save, verbose=verbose)

    def _run_solver(self) -> None:
        if njit is None:
            raise ImportError(
                "numba is required to run CPUNumbaFMMModel. "
                "Install it with `python install.py` or `pip install numba`."
            )
        t = self._tables
        _fmm_run_verlet(
            self.Pos,
            self.Vel,
            float(self.dt),
            int(self.n_timesteps),
            float(self.mG),
            float(self.r0) * float(self.r0),
            float(self.theta) * float(self.theta),
            int(t["order"]),
            int(t["n_terms"]),
            int(self.max_leaf_size),
            int(self.max_depth),
            t["alpha_arr"],
            t["beta_arr"],
            t["m2l_i"],
            t["m2l_j"],
            t["m2l_u"],
            t["m2l_v"],
            t["m2l_c"],
            t["m2m_i"],
            t["m2m_j"],
            t["m2m_px"],
            t["m2m_py"],
            t["m2m_c"],
            t["l2l_i"],
            t["l2l_j"],
            t["l2l_px"],
            t["l2l_py"],
            t["l2l_c"],
            t["l2p_x_idx"],
            t["l2p_x_g"],
            t["l2p_x_px"],
            t["l2p_x_py"],
            t["l2p_y_idx"],
            t["l2p_y_d"],
            t["l2p_y_px"],
            t["l2p_y_py"],
        )
