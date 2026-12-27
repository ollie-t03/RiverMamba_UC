"""
Graph WaveNet baseline adapted for SubMamba's directed NYC Subway multigraph.
Reference: Wu et al., "Graph WaveNet for Deep Spatial-Temporal Graph Modeling", IJCAI 2019.

Supports separate sparse physical graph supports:
  - P_f: downstream within-route transition matrix  D_out^{-1} A_dir
  - P_b: upstream within-route transition matrix    D_in^{-1} A_dir^T
  - P_t: same-station / transfer coupling matrix    D_t^{-1} A_transfer
plus an optional learned self-adaptive adjacency matrix:
  - A_adp = softmax(ReLU(E1 @ E2^T), dim=-1)

Input/output contract matches SubMamba (train.py):
  x_dynamic : [B, delta_t, N, in_dynamic]
  x_static  : [B, N, in_static]
  x_sched   : [B, delta_t_f, N, in_sched] (optional)
  returns   : [B, N, delta_t_f]
"""

from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def _row_normalize_to_sparse(adj: np.ndarray, device: torch.device) -> torch.Tensor:
    """Row-normalize a dense 2D adjacency matrix and convert to a coalesced sparse COO tensor."""
    adj = adj.astype(np.float32, copy=False)
    rowsum = adj.sum(axis=1)
    rows, cols = np.nonzero(adj)
    if len(rows) == 0:
        idx = torch.zeros((2, 0), dtype=torch.long, device=device)
        vals = torch.zeros((0,), dtype=torch.float32, device=device)
        return torch.sparse_coo_tensor(idx, vals, size=adj.shape, device=device).coalesce()

    vals = adj[rows, cols] / np.maximum(rowsum[rows], 1e-12)
    idx = torch.tensor(np.vstack([rows, cols]), dtype=torch.long, device=device)
    vals_t = torch.tensor(vals, dtype=torch.float32, device=device)
    return torch.sparse_coo_tensor(idx, vals_t, size=adj.shape, device=device).coalesce()


def build_supports(
    graph_path: str | Path,
    mode: str = "fwd_bwd_transfer",
    device: str | torch.device = "cpu",
) -> list[torch.Tensor]:
    """
    Build normalized sparse support matrices from tensors_out/graph.npz.

    Supported modes:
      - 'identity'         : [] (no static graph; useful for adaptive-only or temporal-only)
      - 'fwd'              : [P_f]
      - 'fwd_bwd'          : [P_f, P_b]
      - 'fwd_bwd_transfer' : [P_f, P_b, P_t]  (default, fair multi-relation subway graph)
      - 'track_sym'        : [P_track_sym]
      - 'adj_sym'          : [P_adj_sym]
    """
    device = torch.device(device)
    mode = mode.lower()
    if mode == "identity":
        return []

    g = np.load(graph_path, allow_pickle=True)
    adj = g["adj"].astype(np.float32)
    directed_adj = g["directed_adj"].astype(np.float32)
    np.fill_diagonal(adj, 0.0)
    np.fill_diagonal(directed_adj, 0.0)

    if mode == "fwd":
        return [_row_normalize_to_sparse(directed_adj, device)]
    if mode == "fwd_bwd":
        return [
            _row_normalize_to_sparse(directed_adj, device),
            _row_normalize_to_sparse(directed_adj.T, device),
        ]
    if mode == "fwd_bwd_transfer":
        track_sym = np.maximum(directed_adj, directed_adj.T)
        transfer = np.clip(adj - track_sym, 0.0, 1.0)
        return [
            _row_normalize_to_sparse(directed_adj, device),
            _row_normalize_to_sparse(directed_adj.T, device),
            _row_normalize_to_sparse(transfer, device),
        ]
    if mode == "track_sym":
        track_sym = np.maximum(directed_adj, directed_adj.T)
        return [_row_normalize_to_sparse(track_sym, device)]
    if mode == "adj_sym":
        return [_row_normalize_to_sparse(adj, device)]

    raise ValueError(f"Unknown graph mode: {mode}")


def _graph_propagate(x: torch.Tensor, support: torch.Tensor) -> torch.Tensor:
    """
    Multiply node axis N of x ([B, C, N, T]) by support ([N, N]).
    Uses a single batched sparse matmul for sparse supports and runs in fp32
    when inside autocast for CUDA kernel compatibility.
    """
    B, C, N, T = x.shape
    if support.is_sparse:
        x_2d = x.permute(2, 0, 1, 3).reshape(N, B * C * T)
        with torch.amp.autocast(device_type=x.device.type, enabled=False):
            out_2d = torch.sparse.mm(support.float(), x_2d.float())
        out = out_2d.to(x.dtype).reshape(N, B, C, T).permute(1, 2, 0, 3).contiguous()
        return out
    return torch.einsum("vw,bcwt->bcvt", support.to(x.dtype), x)


class DiffusionGCN(nn.Module):
    """Multi-support diffusion graph convolution (Graph WaveNet Eq. 4 & 6)."""

    def __init__(
        self,
        c_in: int,
        c_out: int,
        support_len: int,
        order: int = 2,
        dropout: float = 0.3,
    ):
        super().__init__()
        self.order = order
        self.c_total = (order * support_len + 1) * c_in
        self.mlp = nn.Conv2d(self.c_total, c_out, kernel_size=(1, 1))
        self.dropout = dropout

    def forward(self, x: torch.Tensor, supports: list[torch.Tensor]) -> torch.Tensor:
        out = [x]
        for a in supports:
            x1 = _graph_propagate(x, a)
            out.append(x1)
            for _ in range(2, self.order + 1):
                x2 = _graph_propagate(x1, a)
                out.append(x2)
                x1 = x2

        h = torch.cat(out, dim=1)
        h = self.mlp(h)
        h = F.dropout(h, p=self.dropout, training=self.training)
        return h


class GraphWaveNet(nn.Module):
    """
    Graph WaveNet with sparse multi-relational supports and optional adaptive adjacency.
    """

    def __init__(
        self,
        num_nodes: int,
        in_dynamic: int = 5,
        in_static: int = 0,
        in_sched: int = 3,
        delta_t_f: int = 16,
        supports: list[torch.Tensor] | None = None,
        add_adaptive: bool = True,
        adp_emb_dim: int = 10,
        use_sched: bool = True,
        residual_channels: int = 32,
        dilation_channels: int = 32,
        skip_channels: int = 64,
        end_channels: int = 128,
        kernel_size: int = 2,
        blocks: int = 4,
        layers: int = 2,
        gcn_order: int = 2,
        dropout: float = 0.3,
    ):
        super().__init__()
        self.num_nodes = num_nodes
        self.in_dynamic = in_dynamic
        self.in_static = in_static
        self.in_sched = in_sched
        self.delta_t_f = delta_t_f
        self.add_adaptive = add_adaptive
        self.use_sched = use_sched and (in_sched > 0)
        self.dropout = dropout
        self.blocks = blocks
        self.layers = layers

        # Store static sparse supports without putting them inside ParameterDict
        self._static_supports = supports if supports is not None else []
        support_len = len(self._static_supports) + (1 if add_adaptive else 0)
        if support_len == 0:
            self.use_gcn = False
        else:
            self.use_gcn = True

        if add_adaptive:
            self.nodevec1 = nn.Parameter(torch.randn(num_nodes, adp_emb_dim) * 0.1)
            self.nodevec2 = nn.Parameter(torch.randn(adp_emb_dim, num_nodes) * 0.1)
        else:
            self.nodevec1 = None
            self.nodevec2 = None

        self.start_conv = nn.Conv2d(in_dynamic + in_static, residual_channels, kernel_size=(1, 1))

        self.filter_convs = nn.ModuleList()
        self.gate_convs = nn.ModuleList()
        self.residual_convs = nn.ModuleList()
        self.skip_convs = nn.ModuleList()
        self.norms = nn.ModuleList()
        self.gcns = nn.ModuleList()

        receptive_field = 1
        for _ in range(blocks):
            additional_scope = kernel_size - 1
            new_dilation = 1
            for _ in range(layers):
                self.filter_convs.append(
                    nn.Conv2d(
                        residual_channels,
                        dilation_channels,
                        kernel_size=(1, kernel_size),
                        dilation=(1, new_dilation),
                    )
                )
                self.gate_convs.append(
                    nn.Conv2d(
                        residual_channels,
                        dilation_channels,
                        kernel_size=(1, kernel_size),
                        dilation=(1, new_dilation),
                    )
                )
                self.residual_convs.append(
                    nn.Conv2d(dilation_channels, residual_channels, kernel_size=(1, 1))
                )
                self.skip_convs.append(
                    nn.Conv2d(dilation_channels, skip_channels, kernel_size=(1, 1))
                )
                self.norms.append(nn.GroupNorm(1, residual_channels))
                if self.use_gcn:
                    self.gcns.append(
                        DiffusionGCN(
                            dilation_channels,
                            residual_channels,
                            support_len=support_len,
                            order=gcn_order,
                            dropout=dropout,
                        )
                    )
                new_dilation *= 2
                receptive_field += additional_scope
                additional_scope *= 2

        self.receptive_field = receptive_field

        self.end_conv_1 = nn.Conv2d(skip_channels, end_channels, kernel_size=(1, 1))
        if self.use_sched:
            # Project hidden state per node -> end_channels, fuse with future schedule features per lead time
            self.sched_proj = nn.Linear(end_channels + in_sched, end_channels)
            self.out_proj = nn.Linear(end_channels, 1)
        else:
            self.end_conv_2 = nn.Conv2d(end_channels, delta_t_f, kernel_size=(1, 1))

    def to(self, *args, **kwargs):
        res = super().to(*args, **kwargs)
        device = next(self.parameters()).device
        self._static_supports = [s.to(device) for s in self._static_supports]
        return res

    def _get_supports(self) -> list[torch.Tensor]:
        supports = list(self._static_supports)
        if self.add_adaptive:
            adp = F.softmax(F.relu(torch.mm(self.nodevec1, self.nodevec2)), dim=-1)
            supports.append(adp)
        return supports

    def forward(
        self,
        x_dynamic: torch.Tensor,
        x_static: torch.Tensor | None = None,
        x_sched: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """
        Args:
            x_dynamic : [B, T, N, in_dynamic]
            x_static  : [B, N, in_static] (optional if in_static == 0)
            x_sched   : [B, delta_t_f, N, in_sched] (optional)
        Returns:
            pred      : [B, N, delta_t_f]
        """
        B, T, N, _ = x_dynamic.shape

        if self.in_static > 0:
            if x_static is None:
                raise ValueError("x_static is required when in_static > 0")
            xs = x_static.unsqueeze(1).expand(B, T, N, self.in_static)
            x = torch.cat([x_dynamic, xs], dim=-1)
        else:
            x = x_dynamic

        # [B, T, N, C] -> [B, C, N, T]
        x = x.permute(0, 3, 2, 1).contiguous()

        # Left-pad if input length is shorter than receptive field
        if T < self.receptive_field:
            x = F.pad(x, (self.receptive_field - T, 0, 0, 0))

        x = self.start_conv(x)
        skip = None
        supports = self._get_supports() if self.use_gcn else []

        for i in range(self.blocks * self.layers):
            residual = x
            flt = torch.tanh(self.filter_convs[i](residual))
            gate = torch.sigmoid(self.gate_convs[i](residual))
            h = flt * gate

            s = self.skip_convs[i](h)
            if skip is None:
                skip = s
            else:
                skip = skip[..., -s.size(3):] + s

            if self.use_gcn:
                h = self.gcns[i](h, supports)
            else:
                h = self.residual_convs[i](h)

            x = h + residual[..., -h.size(3):]
            x = self.norms[i](x)

        # Keep the last time step [B, skip_channels, N, 1]
        out = F.relu(skip[..., -1:])
        out = F.relu(self.end_conv_1(out))  # [B, end_channels, N, 1]

        if self.use_sched:
            if x_sched is None:
                raise ValueError("x_sched is required when use_sched=True")
            h_node = out.squeeze(-1).permute(0, 2, 1)  # [B, N, end_channels]
            h_exp = h_node.unsqueeze(2).expand(B, N, self.delta_t_f, -1)
            xs_f = x_sched.permute(0, 2, 1, 3)         # [B, N, delta_t_f, in_sched]
            h_cat = F.relu(self.sched_proj(torch.cat([h_exp, xs_f], dim=-1)))
            pred = self.out_proj(h_cat).squeeze(-1)    # [B, N, delta_t_f]
        else:
            pred = self.end_conv_2(out).squeeze(-1).permute(0, 2, 1).contiguous()

        return pred
