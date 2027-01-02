"""
STGCN baseline adapted for SubMamba evaluation.
Reference: Yu et al., "Spatio-Temporal Graph Convolutional Networks: A Deep Learning
Framework for Traffic Forecasting", IJCAI 2018.

Supports two symmetric graph options from tensors_out/graph.npz:
  - 'track_sym' (default): symmetrized directed_adj only (uniform edge meaning:
                           adjacent stops along the same (route, direction) chain)
  - 'adj_sym'            : full symmetric adj (includes same-station & transfer edges)

Input/output contract matches SubMamba (train.py) and GraphWaveNet:
  x_dynamic : [B, delta_t, N, in_dynamic]
  x_static  : [B, N, in_static] (optional)
  x_sched   : [B, delta_t_f, N, in_sched] (optional)
  returns   : [B, N, delta_t_f]
"""

from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def build_cheb_polynomials(
    graph_path: str | Path,
    mode: str = "track_sym",
    k: int = 3,
    device: str | torch.device = "cpu",
) -> list[torch.Tensor]:
    """
    Build Chebyshev polynomial basis [T_0(L_tilde), ..., T_{k-1}(L_tilde)]
    from the symmetric normalized Laplacian L = I - D^{-1/2} W D^{-1/2}.

    Supported modes:
      - 'track_sym' : max(directed_adj, directed_adj.T)  (no same-station/transfer edges)
      - 'adj_sym'   : full adj                           (with same-station/transfer edges)
    """
    device = torch.device(device)
    mode = mode.lower()
    g = np.load(graph_path, allow_pickle=True)

    if mode == "track_sym":
        d_adj = g["directed_adj"].astype(np.float32)
        w = np.maximum(d_adj, d_adj.T)
    elif mode == "adj_sym":
        w = g["adj"].astype(np.float32)
    else:
        raise ValueError(f"STGCN supports graph_mode 'track_sym' or 'adj_sym', got '{mode}'")

    np.fill_diagonal(w, 0.0)
    n = w.shape[0]
    deg = w.sum(axis=1)
    d_inv_sqrt = np.where(deg > 0, np.power(np.maximum(deg, 1e-12), -0.5), 0.0)
    # Normalized Laplacian L = I - D^{-1/2} W D^{-1/2}
    l_norm = np.eye(n, dtype=np.float32) - (w * d_inv_sqrt[:, None]) * d_inv_sqrt[None, :]
    # Standard assumption lambda_max ~= 2 (Yu et al., Section 3.2 Eq. 4) -> L_tilde = L - I
    l_tilde = l_norm - np.eye(n, dtype=np.float32)

    cheb = [np.eye(n, dtype=np.float32)]
    if k >= 2:
        cheb.append(l_tilde)
    for i in range(2, k):
        cheb.append(2.0 * (l_tilde @ cheb[-1]) - cheb[-2])

    return [torch.tensor(t, dtype=torch.float32, device=device).contiguous() for t in cheb]


class TemporalGatedConv(nn.Module):
    """Causal 1D convolution along time with GLU gating (Yu et al., Eq. 7)."""

    def __init__(self, c_in: int, c_out: int, kernel_size: int = 3):
        super().__init__()
        self.kernel_size = kernel_size
        self.conv = nn.Conv2d(c_in, 2 * c_out, kernel_size=(1, kernel_size))
        self.res_proj = nn.Conv2d(c_in, c_out, kernel_size=(1, 1)) if c_in != c_out else None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, C, N, T]
        p, q = self.conv(x).chunk(2, dim=1)
        res = x[..., self.kernel_size - 1:]
        if self.res_proj is not None:
            res = self.res_proj(res)
        return (p + res) * torch.sigmoid(q)


class ChebGraphConv(nn.Module):
    """Chebyshev spectral graph convolution (Yu et al., Eq. 3 & 6) using dense Tensor Core mm."""

    def __init__(self, c_in: int, c_out: int, k: int = 3):
        super().__init__()
        self.k = k
        self.proj = nn.Conv2d(k * c_in, c_out, kernel_size=(1, 1))

    def forward(self, x: torch.Tensor, cheb_polys: list[torch.Tensor]) -> torch.Tensor:
        # x: [B, C, N, T]
        B, C, N, T = x.shape
        x_2d = x.permute(2, 0, 1, 3).reshape(N, B * C * T)
        outs = []
        for poly in cheb_polys:
            outs.append(torch.mm(poly.to(x_2d.dtype), x_2d))
        h = torch.stack(outs, dim=0)                              # [K, N, B*C*T]
        h = h.view(len(outs), N, B, C, T).permute(2, 0, 3, 1, 4)  # [B, K, C, N, T]
        h = h.reshape(B, self.k * C, N, T).contiguous()
        return self.proj(h)


class STConvBlock(nn.Module):
    """Sandwich block: TemporalGatedConv -> ChebGraphConv -> TemporalGatedConv (Yu et al., Eq. 8)."""

    def __init__(
        self,
        c_in: int,
        c_spatial: int,
        c_out: int,
        cheb_k: int = 3,
        kernel_size: int = 3,
        dropout: float = 0.2,
    ):
        super().__init__()
        self.temp1 = TemporalGatedConv(c_in, c_out, kernel_size=kernel_size)
        self.gcn = ChebGraphConv(c_out, c_spatial, k=cheb_k)
        self.gcn_expand = nn.Conv2d(c_spatial, c_out, kernel_size=(1, 1))
        self.temp2 = TemporalGatedConv(c_out, c_out, kernel_size=kernel_size)
        self.norm = nn.GroupNorm(1, c_out)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, cheb_polys: list[torch.Tensor]) -> torch.Tensor:
        h = self.temp1(x)
        h = F.relu(self.gcn(h, cheb_polys))
        h = self.gcn_expand(h)
        h = self.temp2(h)
        h = self.norm(h)
        return self.dropout(h)


class STGCN(nn.Module):
    """
    Two-block STGCN matching SubMamba's [B, delta_t, N, C] -> [B, N, delta_t_f] interface.
    """

    def __init__(
        self,
        in_dynamic: int = 5,
        in_static: int = 0,
        in_sched: int = 3,
        delta_t_f: int = 16,
        cheb_polys: list[torch.Tensor] | None = None,
        cheb_k: int = 3,
        hidden_channels: int = 64,
        spatial_channels: int = 16,
        kernel_size: int = 3,
        num_blocks: int = 2,
        dropout: float = 0.2,
        use_sched: bool = True,
    ):
        super().__init__()
        self.in_dynamic = in_dynamic
        self.in_static = in_static
        self.in_sched = in_sched
        self.delta_t_f = delta_t_f
        self.use_sched = use_sched and (in_sched > 0)
        self._cheb_polys = cheb_polys if cheb_polys is not None else []
        k = len(self._cheb_polys) if self._cheb_polys else cheb_k

        self.start_conv = nn.Conv2d(in_dynamic + in_static, hidden_channels, kernel_size=(1, 1))
        self.blocks = nn.ModuleList([
            STConvBlock(
                c_in=hidden_channels,
                c_spatial=spatial_channels,
                c_out=hidden_channels,
                cheb_k=k,
                kernel_size=kernel_size,
                dropout=dropout,
            )
            for _ in range(num_blocks)
        ])
        # Minimum time length needed so stacked unpadded causal convs produce T >= 1
        self.min_time_len = 1 + num_blocks * 2 * (kernel_size - 1)
        self.end_temp = TemporalGatedConv(hidden_channels, hidden_channels, kernel_size=1)
        self.end_norm = nn.GroupNorm(1, hidden_channels)

        if self.use_sched:
            self.sched_proj = nn.Linear(hidden_channels + in_sched, hidden_channels)
            self.out_proj = nn.Linear(hidden_channels, 1)
        else:
            self.out_fc = nn.Linear(hidden_channels, delta_t_f)

    def to(self, *args, **kwargs):
        res = super().to(*args, **kwargs)
        device = next(self.parameters()).device
        self._cheb_polys = [p.to(device) for p in self._cheb_polys]
        return res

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
        if T < self.min_time_len:
            x = F.pad(x, (self.min_time_len - T, 0, 0, 0))

        h = self.start_conv(x)
        for blk in self.blocks:
            h = blk(h, self._cheb_polys)

        # Take the most recent time step [B, C, N, 1] -> [B, N, C]
        h = self.end_norm(self.end_temp(h[..., -1:]))
        h_node = h.squeeze(-1).permute(0, 2, 1).contiguous()

        if self.use_sched:
            if x_sched is None:
                raise ValueError("x_sched is required when use_sched=True")
            h_exp = h_node.unsqueeze(2).expand(B, N, self.delta_t_f, -1)
            xs_f = x_sched.permute(0, 2, 1, 3)       # [B, N, delta_t_f, in_sched]
            h_cat = F.relu(self.sched_proj(torch.cat([h_exp, xs_f], dim=-1)))
            pred = self.out_proj(h_cat).squeeze(-1)  # [B, N, delta_t_f]
        else:
            pred = self.out_fc(h_node)               # [B, N, delta_t_f]

        return pred
