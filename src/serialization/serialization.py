"""
Graph serialization utilities for SubMamba.
Converts the (N, N) subway adjacency matrix into a 1D vertex traversal order
for Mamba2 sequence scanning (`apply_graph_order` in Mamba2_encoder/decoder).
"""
from collections import deque
from pathlib import Path
import numpy as np
import torch


def _dfs_order(adj: np.ndarray) -> list[int]:
    n = adj.shape[0]
    visited = np.zeros(n, dtype=bool)
    order = []
    # Start components from lowest-degree terminal stations (end-of-line stops)
    degrees = adj.sum(axis=1)
    start_nodes = np.argsort(degrees)

    for start in start_nodes:
        if visited[start]:
            continue
        stack = [int(start)]
        while stack:
            u = stack.pop()
            if visited[u]:
                continue
            visited[u] = True
            order.append(u)
            neighbors = np.nonzero(adj[u])[0]
            # Push in reverse sorted order so lower-index/degree neighbors pop first
            for v in reversed(neighbors):
                if not visited[v]:
                    stack.append(int(v))
    return order


def _bfs_order(adj: np.ndarray) -> list[int]:
    n = adj.shape[0]
    visited = np.zeros(n, dtype=bool)
    order = []
    degrees = adj.sum(axis=1)
    start_nodes = np.argsort(degrees)

    for start in start_nodes:
        if visited[start]:
            continue
        visited[start] = True
        queue = deque([int(start)])
        while queue:
            u = queue.popleft()
            order.append(u)
            for v in np.nonzero(adj[u])[0]:
                v = int(v)
                if not visited[v]:
                    visited[v] = True
                    queue.append(v)
    return order


def _shortest_path_greedy_order(adj: np.ndarray) -> list[int]:
    """
    Greedy nearest-neighbor walk using unweighted shortest-path hop distances
    (minimizes spatial jumps along the 1D Mamba scan sequence).
    """
    from scipy.sparse.csgraph import shortest_path

    n = adj.shape[0]
    dist = shortest_path(adj, directed=False, unweighted=True)
    visited = np.zeros(n, dtype=bool)
    order = []
    degrees = adj.sum(axis=1)

    curr = int(np.argmin(degrees))
    for _ in range(n):
        visited[curr] = True
        order.append(curr)
        if len(order) == n:
            break
        d_curr = np.where(visited, np.inf, dist[curr])
        nxt = int(np.argmin(d_curr))
        if np.isinf(d_curr[nxt]):
            # Jump to lowest-degree unvisited node in a disconnected component
            unvisited = np.nonzero(~visited)[0]
            nxt = int(unvisited[np.argmin(degrees[unvisited])])
        curr = nxt
    return order


def _route_chain_order(graph_npz) -> list[int]:
    """
    Order (station, route_id, direction_id) nodes sequentially along each
    directed subway line (route_id, direction_id, route_pos) so Mamba scans
    directly along train trajectories.
    """
    routes = graph_npz["node_route"]
    dirs = graph_npz["node_direction"]
    pos = graph_npz["route_pos"]
    keys = [(str(r), str(d), float(p), i) for i, (r, d, p) in enumerate(zip(routes, dirs, pos))]
    keys.sort()
    return [k[3] for k in keys]


def get_graph_vertex_order(
    method: str = "route_chain",
    num_nodes: int = 472,
    graph_path: str | Path = "tensors_out/graph.npz",
    adj: np.ndarray | None = None,
) -> torch.Tensor:
    graph_npz = None
    if adj is None:
        gpath = Path(graph_path)
        if not gpath.exists():
            raise FileNotFoundError(
                f"Graph file {gpath} not found. Run build_tensors.py first."
            )
        graph_npz = np.load(gpath, allow_pickle=True)
        adj = graph_npz["adj"]

    if adj.shape[0] != num_nodes:
        raise ValueError(
            f"Graph has {adj.shape[0]} nodes, but config.n_points is {num_nodes}. "
            f"Align --n_points and grouping_size in config.py to {adj.shape[0]}."
        )

    method = method.lower()
    if method == "route_chain":
        if graph_npz is not None and "node_route" in graph_npz and "route_pos" in graph_npz:
            order = _route_chain_order(graph_npz)
        else:
            order = _dfs_order(adj)
    elif method == "dfs":
        order = _dfs_order(adj)
    elif method == "bfs":
        order = _bfs_order(adj)
    elif method in ("shortest_path", "greedy"):
        order = _shortest_path_greedy_order(adj)
    elif method == "identity":
        order = list(range(num_nodes))
    else:
        raise ValueError(f"Unknown graph_vertex_order method: {method}")

    return torch.tensor(order, dtype=torch.long)