#!/usr/bin/env python3
"""
Solve the Joint Route-Ordering + Direction-Flip Weighted Minimum Linear Arrangement (W-MinLA)
as an Integer Linear Program (via HiGHS / scipy.optimize.milp).

Formulation (n routes, paired directions (r, 0) and (r, 1) kept adjacent as a block):
  - y_{u,v} in {0, 1} for u < v : 1 iff route block u precedes route block v
  - z_u     in {0, 1} for each u: 1 iff (u, 0) precedes (u, 1) inside block u
  - d_e     >= 0      for each coupled directed pair e = ((u, d1), (v, d2)), u < v

Block start:
  S_u = sum_{v < u} L_v * y_{v,u} + sum_{v > u} L_v * (1 - y_{u,v})
Directed half-route token midpoints:
  p_{u,0} = S_u + L_{u,0}/2 + L_{u,1} * (1 - z_u)
  p_{u,1} = S_u + L_{u,1}/2 + L_{u,0} * z_u

Objective:
  min sum_{e} w_e * |p_{u,d1} - p_{v,d2}|

Within each (route, dir), stations are ordered via directed DFS on directed_adj
(starting from lowest in-degree / earliest route_pos) so branching lines (A, 2, 4, 5)
stay contiguous instead of zipper-interleaving.

Usage (from src/):
    python serialization/solve_route_ilp.py --graph tensors_out/graph.npz --out tensors_out/ilp_route_order.json
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import lil_matrix
from scipy.sparse.csgraph import connected_components


def directed_route_dfs(idx, d_adj, route_pos):
    """Order nodes of a single (route, dir) via directed DFS on directed_adj."""
    if len(idx) <= 1:
        return [int(i) for i in idx]

    sub = d_adj[np.ix_(idx, idx)]
    in_deg = sub.sum(axis=0)
    pos = route_pos[idx]

    # Prefer true start terminals (in_deg == 0), ordered by route_pos
    start_order = sorted(range(len(idx)), key=lambda k: (in_deg[k] > 0, float(pos[k]), k))
    visited = np.zeros(len(idx), dtype=bool)
    local_order = []

    for start in start_order:
        if visited[start]:
            continue
        stack = [start]
        while stack:
            u = stack.pop()
            if visited[u]:
                continue
            visited[u] = True
            local_order.append(u)
            nbrs = [int(v) for v in np.nonzero(sub[u])[0] if not visited[v]]
            # Visit closest-in-pos neighbor first (push in reverse onto LIFO stack)
            nbrs.sort(key=lambda v: (float(pos[v]), v), reverse=True)
            for v in nbrs:
                stack.append(v)

    return [int(idx[k]) for k in local_order]


def compute_directed_route_weights(
    adj, node_station, node_route, node_direction, unique_routes,
    w_same_st_same_dir=2.0, w_same_st_opp_dir=1.0, w_transfer=0.25,
):
    """
    Build directed pair weights w[(u, d1), (v, d2)] for u < v between different routes.
    """
    r2i = {r: i for i, r in enumerate(unique_routes)}
    N = len(node_route)
    weights = {}

    # Pre-index station sets per (route_idx, dir)
    st_sets = {}
    node_lists = {}
    for i in range(N):
        key = (r2i[str(node_route[i])], int(str(node_direction[i]) == "1"))
        st_sets.setdefault(key, set()).add(str(node_station[i]))
        node_lists.setdefault(key, []).append(i)

    n_routes = len(unique_routes)
    for u in range(n_routes):
        for v in range(u + 1, n_routes):
            for d1 in (0, 1):
                nodes_u = node_lists.get((u, d1), [])
                if not nodes_u:
                    continue
                st_u = st_sets[(u, d1)]
                for d2 in (0, 1):
                    nodes_v = node_lists.get((v, d2), [])
                    if not nodes_v:
                        continue
                    st_v = st_sets[(v, d2)]

                    shared_st = len(st_u & st_v)
                    w = 0.0
                    if shared_st > 0:
                        w += shared_st * (w_same_st_same_dir if d1 == d2 else w_same_st_opp_dir)

                    if w_transfer > 0:
                        # Count transfer-only edges (adjacent in adj, different physical stations)
                        sub_adj = adj[np.ix_(nodes_u, nodes_v)]
                        if sub_adj.any():
                            r_u, c_v = np.nonzero(sub_adj)
                            n_tr = sum(
                                1 for a_i, b_j in zip(r_u, c_v)
                                if node_station[nodes_u[a_i]] != node_station[nodes_v[b_j]]
                            )
                            w += n_tr * w_transfer

                    if w > 0.0:
                        weights[(u, d1, v, d2)] = float(w)

    return weights, node_lists


def eval_wminla(route_perm, dir_flips, L, weights):
    """Evaluate exact token-midpoint W-MinLA objective for a given (route_perm, dir_flips)."""
    pos = {}
    cursor = 0.0
    for u in route_perm:
        l0, l1 = L[u, 0], L[u, 1]
        if dir_flips[u] == 1:  # (u, 0) then (u, 1)
            pos[(u, 0)] = cursor + 0.5 * l0
            pos[(u, 1)] = cursor + l0 + 0.5 * l1
        else:                  # (u, 1) then (u, 0)
            pos[(u, 1)] = cursor + 0.5 * l1
            pos[(u, 0)] = cursor + l1 + 0.5 * l0
        cursor += l0 + l1

    return float(sum(w * abs(pos[(u, d1)] - pos[(v, d2)]) for (u, d1, v, d2), w in weights.items()))


def solve_joint_ilp(L, weights, time_limit=60.0, mip_gap=0.01):
    """
    Solve the joint Linear-Ordering + Direction-Flip W-MinLA ILP using HiGHS.
    """
    n = L.shape[0]
    L_tot = L.sum(axis=1)

    # Variable layout:
    #   [0 .. n_y - 1]                 : y_{u,v} for 0 <= u < v < n  (binary)
    #   [n_y .. n_y + n - 1]           : z_u     for 0 <= u < n      (binary)
    #   [n_y + n .. n_y + n + n_e - 1] : d_e     for each edge e     (continuous >= 0)
    y_idx = {}
    cnt = 0
    for u in range(n):
        for v in range(u + 1, n):
            y_idx[(u, v)] = cnt
            cnt += 1
    n_y = cnt
    z_off = n_y
    d_off = n_y + n

    edges = list(weights.items())
    n_e = len(edges)
    n_vars = n_y + n + n_e

    c = np.zeros(n_vars, dtype=np.float64)
    for e_i, (_, w) in enumerate(edges):
        c[d_off + e_i] = w

    integrality = np.zeros(n_vars, dtype=np.int8)
    integrality[:n_y + n] = 1  # y and z are binary

    lb = np.zeros(n_vars, dtype=np.float64)
    ub = np.full(n_vars, np.inf, dtype=np.float64)
    ub[:n_y + n] = 1.0

    # Symmetry breaking: fix route 0 before route 1 (reversing the whole 1D order has identical cost)
    if n >= 2:
        lb[y_idx[(0, 1)]] = 1.0
        ub[y_idx[(0, 1)]] = 1.0

    # Constraints:
    #   2 * C(n, 3) transitivity constraints
    # + 2 * n_e     distance linearization constraints
    n_tri = n * (n - 1) * (n - 2) // 6
    n_rows = 2 * n_tri + 2 * n_e
    A = lil_matrix((n_rows, n_vars), dtype=np.float64)
    rhs_u = np.full(n_rows, np.inf, dtype=np.float64)
    rhs_l = np.full(n_rows, -np.inf, dtype=np.float64)

    row = 0
    for u in range(n):
        for v in range(u + 1, n):
            y_uv = y_idx[(u, v)]
            for w in range(v + 1, n):
                y_vw = y_idx[(v, w)]
                y_uw = y_idx[(u, w)]
                # y_uv + y_vw - y_uw <= 1
                A[row, y_uv] = 1.0
                A[row, y_vw] = 1.0
                A[row, y_uw] = -1.0
                rhs_u[row] = 1.0
                row += 1
                # -y_uv - y_vw + y_uw <= 0  <=>  y_vu + y_wv - y_wu <= 1
                A[row, y_uv] = -1.0
                A[row, y_vw] = -1.0
                A[row, y_uw] = 1.0
                rhs_u[row] = 0.0
                row += 1

    def midpoint_expr(u, d):
        """Return (coeffs_dict, const) for p_{u,d} = S_u + offset(z_u)."""
        coeffs = {}
        const = 0.0
        # S_u = sum_{k < u} L_tot[k] * y_{k,u} + sum_{k > u} L_tot[k] * (1 - y_{u,k})
        for k in range(n):
            if k < u:
                coeffs[y_idx[(k, u)]] = coeffs.get(y_idx[(k, u)], 0.0) + L_tot[k]
            elif k > u:
                const += L_tot[k]
                coeffs[y_idx[(u, k)]] = coeffs.get(y_idx[(u, k)], 0.0) - L_tot[k]
        if d == 0:
            # p_{u,0} = S_u + L[u,0]/2 + L[u,1] * (1 - z_u)
            const += 0.5 * L[u, 0] + L[u, 1]
            coeffs[z_off + u] = -L[u, 1]
        else:
            # p_{u,1} = S_u + L[u,1]/2 + L[u,0] * z_u
            const += 0.5 * L[u, 1]
            coeffs[z_off + u] = L[u, 0]
        return coeffs, const

    mid_cache = {(u, d): midpoint_expr(u, d) for u in range(n) for d in (0, 1)}

    for e_i, ((u, d1, v, d2), _) in enumerate(edges):
        c1, k1 = mid_cache[(u, d1)]
        c2, k2 = mid_cache[(v, d2)]
        diff_const = k1 - k2

        # Collect combined coefficients for (p_{u,d1} - p_{v,d2})
        diff_coeffs = dict(c1)
        for var, val in c2.items():
            diff_coeffs[var] = diff_coeffs.get(var, 0.0) - val

        # (1) (p1 - p2) - d_e <= 0  =>  sum(diff_coeffs * x) - d_e <= -diff_const
        for var, val in diff_coeffs.items():
            if abs(val) > 1e-12:
                A[row, var] = val
        A[row, d_off + e_i] = -1.0
        rhs_u[row] = -diff_const
        row += 1

        # (2) (p2 - p1) - d_e <= 0  =>  sum(-diff_coeffs * x) - d_e <= diff_const
        for var, val in diff_coeffs.items():
            if abs(val) > 1e-12:
                A[row, var] = -val
        A[row, d_off + e_i] = -1.0
        rhs_u[row] = diff_const
        row += 1

    print(
        f"ILP size: {n} routes | {n_y + n} binaries ({n_y} precedence + {n} flips) | "
        f"{n_e} weighted edges | {n_rows} constraints"
    )
    t0 = time.time()
    res = milp(
        c=c,
        integrality=integrality,
        bounds=Bounds(lb, ub),
        constraints=LinearConstraint(A.tocsc(), rhs_l, rhs_u),
        options={"time_limit": time_limit, "mip_rel_gap": mip_gap, "disp": False},
    )
    elapsed = time.time() - t0

    if res.x is None:
        raise RuntimeError(f"ILP failed to find a feasible solution (status={res.status}: {res.message})")

    # Extract route permutation from in-degree (number of routes preceding u)
    y_sol = np.rint(res.x[:n_y]).astype(int)
    z_sol = np.rint(res.x[z_off:z_off + n]).astype(int)

    rank = np.zeros(n, dtype=int)
    for u in range(n):
        for v in range(n):
            if v < u and y_sol[y_idx[(v, u)]] == 1:
                rank[u] += 1
            elif v > u and y_sol[y_idx[(u, v)]] == 0:
                rank[u] += 1

    route_perm = [int(u) for u in np.argsort(rank)]
    dir_flips = {u: int(z_sol[u]) for u in range(n)}
    return route_perm, dir_flips, res, elapsed


def solve_held_karp_exact(L, weights):
    """
    Exact O(n * 2^n) Held-Karp subset DP for Joint Token-Midpoint W-MinLA + Direction Flips.

    When placing route u immediately after prefix subset S (with R = V \\ (S U {u})):
      Delta(S, u, z_u) = L_u * cut(S, R)
                       + sum_d left(u, d, z_u)  * W_left(S, u, d)
                       + sum_d right(u, d, z_u) * W_right(R, u, d)
    which depends ONLY on (S, u, z_u) and not on the internal order/flips of S.
    Vectorized over masks by popcount in NumPy -> proves exact 0.0% optimality for n <= 20 in <1s.
    """
    n = L.shape[0]
    L_tot = L.sum(axis=1)
    n_masks = 1 << n

    # Directed route-to-half weights: W_pair[v, u, d] = sum_{d'} w((v, d'), (u, d))
    W_pair = np.zeros((n, n, 2), dtype=np.float64)
    W_sym = np.zeros((n, n), dtype=np.float64)
    for (u, d1, v, d2), w in weights.items():
        W_pair[v, u, d1] += w
        W_pair[u, v, d2] += w
        W_sym[u, v] += w
        W_sym[v, u] += w

    W_tot_half = W_pair.sum(axis=0)  # (n, 2): total weight incident to (u, d)
    W_tot_route = W_sym.sum(axis=1)  # (n,): total weight incident to route u

    # Precompute left(u, d, z) and right(u, d, z) for z in {0, 1}
    # z=1: (u,0) then (u,1);  z=0: (u,1) then (u,0)
    left_c = np.zeros((n, 2, 2), dtype=np.float64)
    right_c = np.zeros((n, 2, 2), dtype=np.float64)
    for u in range(n):
        l0, l1 = L[u, 0], L[u, 1]
        # z = 0: (u, 1) first, (u, 0) second
        left_c[u, 1, 0], right_c[u, 1, 0] = 0.5 * l1, 0.5 * l1 + l0
        left_c[u, 0, 0], right_c[u, 0, 0] = l1 + 0.5 * l0, 0.5 * l0
        # z = 1: (u, 0) first, (u, 1) second
        left_c[u, 0, 1], right_c[u, 0, 1] = 0.5 * l0, 0.5 * l0 + l1
        left_c[u, 1, 1], right_c[u, 1, 1] = l0 + 0.5 * l1, 0.5 * l1

    # Precompute cut_S[mask] = cut(S, V \ S) for all masks in O(n * 2^n)
    # Using lowest set bit: cut(S U {u}) = cut(S) + W_tot_route[u] - 2 * sum_{v in S} W_sym[v, u]
    # Even simpler & vectorized: build W_to_S[mask, u] for each u via bit-doubling!
    t0 = time.time()
    all_masks = np.arange(n_masks, dtype=np.int32)
    popcounts = np.zeros(n_masks, dtype=np.int8)
    for b in range(n):
        popcounts += ((all_masks >> b) & 1).astype(np.int8)

    # Precompute W_left_half[mask, u, d] = sum_{v in mask} W_pair[v, u, d]
    # To keep RAM small for n=17 (131k * 17 * 2 * 8B = 35 MB), compute via bit-doubling!
    W_left = np.zeros((n_masks, n, 2), dtype=np.float64)
    for v in range(n):
        bit = 1 << v
        W_left[bit:2 * bit] = W_left[:bit] + W_pair[v][None, :, :]

    # cut_S[mask] = sum_{u in mask} (W_tot_route[u] - sum_{v in mask} W_sym[v, u])
    W_left_route = W_left.sum(axis=2)  # (n_masks, n): sum_{v in S} W_sym[v, u]
    cut_S = np.zeros(n_masks, dtype=np.float64)
    for u in range(n):
        bit = 1 << u
        in_mask = (all_masks & bit) != 0
        cut_S[in_mask] += W_tot_route[u] - W_left_route[in_mask, u]

    # DP arrays
    dp = np.full(n_masks, np.inf, dtype=np.float64)
    parent_u = np.full(n_masks, -1, dtype=np.int8)
    parent_z = np.full(n_masks, -1, dtype=np.int8)
    dp[0] = 0.0

    # Group masks by popcount so we transition layer-by-layer (vectorized over all S of size k)
    for k in range(n):
        layer = all_masks[popcounts == k]
        dp_layer = dp[layer]
        cut_layer = cut_S[layer]
        for u in range(n):
            bit = 1 << u
            sel = (layer & bit) == 0
            if not np.any(sel):
                continue
            S = layer[sel]
            nxt = S | bit
            wl0 = W_left[S, u, 0]
            wl1 = W_left[S, u, 1]
            wr0 = W_tot_half[u, 0] - wl0
            wr1 = W_tot_half[u, 1] - wl1
            cut_SR = cut_layer[sel] - (wl0 + wl1)

            base = dp_layer[sel] + L_tot[u] * cut_SR
            c_z0 = base + left_c[u, 0, 0] * wl0 + left_c[u, 1, 0] * wl1 + right_c[u, 0, 0] * wr0 + right_c[u, 1, 0] * wr1
            c_z1 = base + left_c[u, 0, 1] * wl0 + left_c[u, 1, 1] * wl1 + right_c[u, 0, 1] * wr0 + right_c[u, 1, 1] * wr1

            use_z1 = c_z1 <= c_z0
            best_c = np.where(use_z1, c_z1, c_z0)
            best_z = use_z1.astype(np.int8)

            better = best_c < dp[nxt]
            if np.any(better):
                upd = nxt[better]
                dp[upd] = best_c[better]
                parent_u[upd] = u
                parent_z[upd] = best_z[better]

    # Backtrack optimal permutation and direction flips
    full = n_masks - 1
    opt_cost = float(dp[full])
    perm_rev = []
    dir_flips = {}
    cur = full
    while cur > 0:
        u = int(parent_u[cur])
        z = int(parent_z[cur])
        perm_rev.append(u)
        dir_flips[u] = z
        cur ^= (1 << u)
    route_perm = list(reversed(perm_rev))
    elapsed = time.time() - t0
    return route_perm, dir_flips, opt_cost, elapsed


def local_search_wminla(L, weights, n_restarts=15, seed=42):
    """
    Fast multi-start 2-opt / relocate / direction-flip local search for W-MinLA.
    Produces a strong upper bound in <1s and serves as a sanity check / fallback
    if the ILP hits its time limit before closing the gap.
    """
    n = L.shape[0]
    rng = np.random.default_rng(seed)

    # Start from alphabetical + random restarts
    best_perm = list(range(n))
    best_flips = {u: 1 for u in range(n)}
    best_cost = eval_wminla(best_perm, best_flips, L, weights)

    for r_i in range(n_restarts):
        if r_i == 0:
            perm = list(range(n))
        else:
            perm = rng.permutation(n).tolist()
        flips = {u: int(rng.integers(0, 2)) for u in range(n)}
        cost = eval_wminla(perm, flips, L, weights)

        improved = True
        while improved:
            improved = False
            # 1) Try relocating route at position i to position j
            for i in range(n):
                u = perm[i]
                base = perm[:i] + perm[i + 1:]
                best_j, best_j_cost = i, cost
                for j in range(n):
                    if j == i:
                        continue
                    cand = base[:j] + [u] + base[j:]
                    c_val = eval_wminla(cand, flips, L, weights)
                    if c_val + 1e-9 < best_j_cost:
                        best_j_cost = c_val
                        best_j = j
                if best_j != i:
                    perm = base[:best_j] + [u] + base[best_j:]
                    cost = best_j_cost
                    improved = True
            # 2) Try swapping pairs (i, j)
            for i in range(n):
                for j in range(i + 1, n):
                    perm[i], perm[j] = perm[j], perm[i]
                    c_val = eval_wminla(perm, flips, L, weights)
                    if c_val + 1e-9 < cost:
                        cost = c_val
                        improved = True
                    else:
                        perm[i], perm[j] = perm[j], perm[i]
            # 3) Try flipping each route's direction order
            for u in range(n):
                flips[u] = 1 - flips[u]
                c_val = eval_wminla(perm, flips, L, weights)
                if c_val + 1e-9 < cost:
                    cost = c_val
                    improved = True
                else:
                    flips[u] = 1 - flips[u]

        if cost < best_cost:
            best_cost = cost
            best_perm = list(perm)
            best_flips = dict(flips)

    return best_perm, best_flips, best_cost


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--graph", default="tensors_out/graph.npz", help="path to graph.npz from build_tensors.py")
    ap.add_argument("--out", default="tensors_out/ilp_route_order.json", help="output JSON path for serialization.py")
    ap.add_argument("--solver", default="auto", choices=["auto", "held_karp", "ilp", "local_search"],
                    help="exact solver: auto uses exact Held-Karp DP for component n<=20, else HiGHS ILP")
    ap.add_argument("--time-limit", type=float, default=60.0, help="HiGHS time limit in seconds (when using ILP)")
    ap.add_argument("--mip-gap", type=float, default=0.0, help="relative MIP optimality gap tolerance")
    ap.add_argument("--w-same-dir", type=float, default=2.0, help="weight per shared station (same direction)")
    ap.add_argument("--w-opp-dir", type=float, default=1.0, help="weight per shared station (opposite direction)")
    ap.add_argument("--w-transfer", type=float, default=0.0, help="weight per transfer-only edge (0 keeps quotient graph sparse)")
    a = ap.parse_args()

    g = np.load(a.graph, allow_pickle=True)
    adj = g["adj"].astype(int)
    d_adj = g["directed_adj"].astype(int)
    nodes = g["nodes"]
    node_station = g["node_station"]
    node_route = g["node_route"]
    node_direction = g["node_direction"]
    route_pos = g["route_pos"]

    unique_routes = sorted(set(str(r) for r in node_route))
    n = len(unique_routes)

    weights, node_lists = compute_directed_route_weights(
        adj, node_station, node_route, node_direction, unique_routes,
        w_same_st_same_dir=a.w_same_dir,
        w_same_st_opp_dir=a.w_opp_dir,
        w_transfer=a.w_transfer,
    )

    L = np.zeros((n, 2), dtype=np.float64)
    for u in range(n):
        L[u, 0] = len(node_lists.get((u, 0), []))
        L[u, 1] = len(node_lists.get((u, 1), []))

    # Baseline: alphabetical route_chain with (r, 0) then (r, 1)
    alpha_cost = eval_wminla(list(range(n)), {u: 1 for u in range(n)}, L, weights)

    # Decompose route quotient graph into exact independent connected components
    comp_adj = np.zeros((n, n), dtype=np.int8)
    for (u, _, v, _) in weights:
        comp_adj[u, v] = 1
        comp_adj[v, u] = 1
    n_comp, comp_labels = connected_components(comp_adj, directed=False)
    components = [sorted(i for i in range(n) if comp_labels[i] == c) for c in range(n_comp)]
    # Order components from largest to smallest (arbitrary since zero inter-component edges)
    components.sort(key=lambda c: (-len(c), c[0]))
    print(f"Decomposed {n} routes into {n_comp} independent connected components: {[len(c) for c in components]}")

    route_perm = []
    dir_flips = {}
    total_ilp_time = 0.0
    total_ilp_cost = 0.0
    total_ls_cost = 0.0
    all_proven_optimal = True
    comp_reports = []

    for c_idx, comp in enumerate(components):
        comp_names = [unique_routes[u] for u in comp]
        m = len(comp)
        if m == 1:
            u = comp[0]
            route_perm.append(u)
            dir_flips[u] = 1
            comp_reports.append({
                "routes": comp_names, "n": 1, "proven_optimal": True,
                "solve_time_sec": 0.0, "cost": 0.0,
            })
            continue

        g2l = {u: idx for idx, u in enumerate(comp)}
        L_sub = L[comp]
        w_sub = {}
        for (u, d1, v, d2), w in weights.items():
            if u in g2l and v in g2l:
                lu, lv = g2l[u], g2l[v]
                if lu < lv:
                    w_sub[(lu, d1, lv, d2)] = w
                else:
                    w_sub[(lv, d2, lu, d1)] = w

        ls_perm_s, ls_flips_s, ls_cost_s = local_search_wminla(L_sub, w_sub, n_restarts=15)
        use_hk = (a.solver == "held_karp") or (a.solver == "auto" and m <= 20)

        if use_hk:
            exact_perm_s, exact_flips_s, dp_cost_s, dt_s = solve_held_karp_exact(L_sub, w_sub)
            exact_cost_s = eval_wminla(exact_perm_s, exact_flips_s, L_sub, w_sub)
            assert abs(exact_cost_s - dp_cost_s) < 1e-4, f"Held-Karp cost mismatch: {dp_cost_s} vs {exact_cost_s}"
            proven = True
            solver_label = "Held-Karp DP"
            status_str = "PROVEN EXACT OPTIMAL"
        elif a.solver == "local_search":
            exact_perm_s, exact_flips_s, exact_cost_s, dt_s = ls_perm_s, ls_flips_s, ls_cost_s, 0.0
            proven = False
            solver_label = "LocalSearch"
            status_str = "heuristic"
        else:
            exact_perm_s, exact_flips_s, res_s, dt_s = solve_joint_ilp(
                L_sub, w_sub, time_limit=a.time_limit, mip_gap=a.mip_gap
            )
            exact_cost_s = eval_wminla(exact_perm_s, exact_flips_s, L_sub, w_sub)
            proven = (res_s.status == 0)
            solver_label = "HiGHS ILP"
            status_str = "PROVEN EXACT OPTIMAL" if proven else f"status={res_s.status} ({res_s.message})"

        all_proven_optimal = all_proven_optimal and proven
        total_ilp_time += dt_s
        total_ls_cost += ls_cost_s
        total_ilp_cost += exact_cost_s

        print(
            f"  Component {c_idx} (n={m:2d}, {comp_names}): "
            f"{solver_label}={exact_cost_s:,.1f} vs LS={ls_cost_s:,.1f} in {dt_s:.3f}s [{status_str}]"
        )

        if exact_cost_s <= ls_cost_s + 1e-6:
            chosen_perm, chosen_flips, chosen_cost = exact_perm_s, exact_flips_s, exact_cost_s
        else:
            chosen_perm, chosen_flips, chosen_cost = ls_perm_s, ls_flips_s, ls_cost_s

        for lu in chosen_perm:
            gu = comp[lu]
            route_perm.append(gu)
            dir_flips[gu] = chosen_flips[lu]

        comp_reports.append({
            "routes": comp_names, "n": m, "solver": solver_label, "proven_optimal": proven,
            "solve_time_sec": round(dt_s, 4), "exact_cost": exact_cost_s,
            "ls_cost": ls_cost_s, "selected_cost": chosen_cost,
        })

    best_cost = eval_wminla(route_perm, dir_flips, L, weights)
    winner = "ilp_exact" if all_proven_optimal else ("ilp" if total_ilp_cost <= total_ls_cost else "local_search_hybrid")
    elapsed = total_ilp_time
    res_status = 0 if all_proven_optimal else 1
    res_msg = "All components proven optimal" if all_proven_optimal else "At least one component hit time limit"

    print(f"\nTotal ILP time: {elapsed:.2f}s | {res_msg}")
    print(f"Alphabetical W-MinLA cost : {alpha_cost:,.1f}")
    print(f"Selected     W-MinLA cost : {best_cost:,.1f} ({(1.0 - best_cost / max(alpha_cost, 1e-9)):.1%} reduction)")

    # Expand into full 1D vertex ordering using directed DFS within each (route, dir)
    route_dir_order = []
    node_order = []
    for u in route_perm:
        r = unique_routes[u]
        d_seq = (0, 1) if dir_flips[u] == 1 else (1, 0)
        for d in d_seq:
            idx = np.asarray(node_lists.get((u, d), []), dtype=np.int64)
            if len(idx) == 0:
                continue
            route_dir_order.append([r, str(d)])
            node_order.extend(directed_route_dfs(idx, d_adj, route_pos))

    assert len(node_order) == len(nodes) and len(set(node_order)) == len(nodes), "Order must be a valid permutation"

    consec_dir = sum(d_adj[node_order[i], node_order[i + 1]] for i in range(len(node_order) - 1))
    consec_undir = sum(adj[node_order[i], node_order[i + 1]] for i in range(len(node_order) - 1))
    print(
        f"Expanded 1D locality: {consec_dir}/{len(node_order)-1} ({consec_dir/(len(node_order)-1):.1%}) "
        f"direct track edges, {consec_undir}/{len(node_order)-1} ({consec_undir/(len(node_order)-1):.1%}) graph edges"
    )
    print("Route-dir sequence:")
    print("  " + " -> ".join(f"{r}({d})" for r, d in route_dir_order))

    out_path = Path(a.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "method": "ilp_route_wminla",
        "selected_solver": winner,
        "num_nodes": len(nodes),
        "num_routes": n,
        "solve_time_sec": round(elapsed, 3),
        "solver_status": int(res_status),
        "solver_message": str(res_msg),
        "all_proven_optimal": all_proven_optimal,
        "alpha_wminla_cost": alpha_cost,
        "local_search_wminla_cost": total_ls_cost,
        "ilp_wminla_cost": total_ilp_cost,
        "selected_wminla_cost": best_cost,
        "components": comp_reports,
        "weights_config": {
            "w_same_dir": a.w_same_dir,
            "w_opp_dir": a.w_opp_dir,
            "w_transfer": a.w_transfer,
        },
        "route_order": [unique_routes[u] for u in route_perm],
        "route_dir_order": route_dir_order,
        "node_order": node_order,
        "nodes_ordered": [str(nodes[i]) for i in node_order],
    }
    with open(out_path, "w") as f:
        json.dump(payload, f, indent=2)
    print(f"Saved ILP ordering to {out_path}")


if __name__ == "__main__":
    main()
