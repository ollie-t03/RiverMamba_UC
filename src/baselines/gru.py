"""
Temporal-only GRU baseline adapted for SubMamba evaluation.
Shared weights across all N nodes (no graph edges), giving a clean ablation to isolate
temporal dynamics vs. spatial network propagation.

Input/output contract matches SubMamba (train.py) and GraphWaveNet:
  x_dynamic : [B, delta_t, N, in_dynamic]
  x_static  : [B, N, in_static] (optional)
  x_sched   : [B, delta_t_f, N, in_sched] (optional)
  returns   : [B, N, delta_t_f]
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class GRUBaseline(nn.Module):
    def __init__(
        self,
        in_dynamic: int = 5,
        in_static: int = 0,
        in_sched: int = 3,
        delta_t_f: int = 16,
        hidden_dim: int = 128,
        num_layers: int = 2,
        dropout: float = 0.2,
        use_sched: bool = True,
    ):
        super().__init__()
        self.in_dynamic = in_dynamic
        self.in_static = in_static
        self.in_sched = in_sched
        self.delta_t_f = delta_t_f
        self.hidden_dim = hidden_dim
        self.use_sched = use_sched and (in_sched > 0)

        in_dim = in_dynamic + in_static
        self.in_proj = nn.Linear(in_dim, hidden_dim)
        self.gru = nn.GRU(
            input_size=hidden_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.norm = nn.LayerNorm(hidden_dim)
        self.dropout = nn.Dropout(dropout)

        if self.use_sched:
            self.sched_proj = nn.Linear(hidden_dim + in_sched, hidden_dim)
            self.out_proj = nn.Linear(hidden_dim, 1)
        else:
            self.head = nn.Sequential(
                nn.Linear(hidden_dim, hidden_dim),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim, delta_t_f),
            )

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

        # Treat (B, N) as batch dimension: [B*N, T, C]
        x = x.permute(0, 2, 1, 3).reshape(B * N, T, -1)
        x = F.gelu(self.in_proj(x))
        _, h_last = self.gru(x)                      # h_last: [num_layers, B*N, H]
        h = self.dropout(self.norm(h_last[-1]))      # [B*N, H]
        h = h.view(B, N, self.hidden_dim)

        if self.use_sched:
            if x_sched is None:
                raise ValueError("x_sched is required when use_sched=True")
            h_exp = h.unsqueeze(2).expand(B, N, self.delta_t_f, self.hidden_dim)
            xs_f = x_sched.permute(0, 2, 1, 3)       # [B, N, delta_t_f, in_sched]
            h_cat = F.relu(self.sched_proj(torch.cat([h_exp, xs_f], dim=-1)))
            pred = self.out_proj(h_cat).squeeze(-1)  # [B, N, delta_t_f]
        else:
            pred = self.head(h)                      # [B, N, delta_t_f]

        return pred
