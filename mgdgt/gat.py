"""Spatial graph attention encoder (Section 3.4).

A graph attention layer whose attention coefficients are gated by the learned
adjacency, implementing Equations (10)-(11):

    alpha_ij = exp(LeakyReLU(a^T [W x_i || W x_j])) * A_ij
               / sum_{j' in N_i} exp(LeakyReLU(a^T [W x_i || W x_j'])) * A_ij'

with ``N_i = {j : A_ij > 0}``.  Because ``A_ii = 1`` by construction, a node
whose neighbourhood is emptied by sparsification still attends to itself.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class GraphAttentionLayer(nn.Module):
    """One adjacency-gated multi-head graph attention layer.

    Args:
        in_dim: input feature dimension.
        out_dim: output dimension per head.
        heads: number of attention heads ``H``.
        concat: concatenate the heads (intermediate layers) or average them
            (final layer, which is what keeps the output dimension fixed as
            ``H`` varies in the sensitivity study).
        dropout: dropout on attention coefficients and on the input features.
        negative_slope: slope of the LeakyReLU inside the attention score.
    """

    def __init__(
        self,
        in_dim: int,
        out_dim: int,
        heads: int = 8,
        concat: bool = False,
        dropout: float = 0.1,
        negative_slope: float = 0.2,
    ):
        super().__init__()
        self.in_dim = in_dim
        self.out_dim = out_dim
        self.heads = heads
        self.concat = concat
        self.negative_slope = negative_slope

        self.weight = nn.Parameter(torch.empty(heads, in_dim, out_dim))
        self.att_src = nn.Parameter(torch.empty(heads, out_dim))
        self.att_dst = nn.Parameter(torch.empty(heads, out_dim))
        self.dropout = nn.Dropout(dropout)
        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.xavier_uniform_(self.weight)
        nn.init.xavier_uniform_(self.att_src.unsqueeze(0))
        nn.init.xavier_uniform_(self.att_dst.unsqueeze(0))

    @property
    def output_dim(self) -> int:
        return self.out_dim * self.heads if self.concat else self.out_dim

    def forward(self, x: torch.Tensor, adj: torch.Tensor) -> torch.Tensor:
        """Aggregate node features over the learned graph.

        Args:
            x: ``(B, T, N, in_dim)`` node features.
            adj: ``(B, T, N, N)`` adjacency, gating and masking the attention.

        Returns:
            ``(B, T, N, output_dim)`` joint embeddings.
        """
        b, t, n, _ = x.shape
        h = torch.einsum("btnd,hdo->bthno", self.dropout(x), self.weight)  # (B,T,H,N,O)

        # a^T [W x_i || W x_j] decomposes into the two halves of the attention
        # vector, which avoids materialising the concatenated pair features.
        src = (h * self.att_src.view(1, 1, self.heads, 1, self.out_dim)).sum(-1)
        dst = (h * self.att_dst.view(1, 1, self.heads, 1, self.out_dim)).sum(-1)
        e = F.leaky_relu(src.unsqueeze(-1) + dst.unsqueeze(-2), self.negative_slope)

        a = adj.unsqueeze(2)                                   # (B,T,1,N,N)
        active = a > 0
        e = e.masked_fill(~active, float("-inf"))
        e = e - e.amax(dim=-1, keepdim=True).clamp_min(-1e30).detach()
        num = torch.exp(e).masked_fill(~active, 0.0) * a       # gate by A_ij
        alpha = num / num.sum(-1, keepdim=True).clamp_min(1e-12)
        alpha = self.dropout(alpha)

        out = torch.einsum("bthij,bthjo->bthio", alpha, h)     # (B,T,H,N,O)
        out = out.permute(0, 1, 3, 2, 4)                       # (B,T,N,H,O)
        if self.concat:
            return out.reshape(b, t, n, self.heads * self.out_dim)
        return out.mean(dim=3)


class SpatialGraphEncoder(nn.Module):
    """Stack of ``num_layers`` graph attention layers (depth study, Table 8).

    Intermediate layers concatenate their heads and the final layer averages
    them (Section 3.4), so the encoder output is always ``d_out``-dimensional.
    The paper uses ``num_layers = 1``, for which the two head-merging rules
    coincide.

    Args:
        concat_hidden: head merging in intermediate layers.  ``True`` follows
            the concatenation rule stated in Section 3.4; ``False`` averages
            them, which is the variant consistent with the cost figures of the
            depth study ("a second layer takes 128-dimensional inputs"), and is
            considerably cheaper.  Irrelevant when ``num_layers == 1``.
    """

    def __init__(
        self,
        in_dim: int,
        out_dim: int = 128,
        heads: int = 8,
        num_layers: int = 1,
        dropout: float = 0.1,
        concat_hidden: bool = True,
    ):
        super().__init__()
        layers = []
        d = in_dim
        for i in range(num_layers):
            last = i == num_layers - 1
            concat = concat_hidden and not last
            layer = GraphAttentionLayer(d, out_dim, heads=heads, concat=concat, dropout=dropout)
            layers.append(layer)
            d = layer.output_dim
        self.layers = nn.ModuleList(layers)
        self.out_dim = out_dim

    def forward(self, x: torch.Tensor, adj: torch.Tensor) -> torch.Tensor:
        for i, layer in enumerate(self.layers):
            x = layer(x, adj)
            if i < len(self.layers) - 1:
                x = F.elu(x)
        return x
