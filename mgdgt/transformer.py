"""Temporal Transformer encoder and classification head (Section 3.5).

Pre-norm Transformer encoder with a learnable ``[CLS]`` token and learnable
positional embeddings, followed by the two-layer MLP classifier of
Equation (14).
"""

from __future__ import annotations

import torch
import torch.nn as nn


class TransformerEncoderLayer(nn.Module):
    """Pre-norm encoder layer: multi-head self-attention plus a GELU FFN."""

    def __init__(self, dim: int, heads: int = 8, mlp_ratio: int = 4, dropout: float = 0.1):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(dim, heads, dropout=dropout, batch_first=True)
        self.drop1 = nn.Dropout(dropout)
        self.norm2 = nn.LayerNorm(dim)
        self.ffn = nn.Sequential(
            nn.Linear(dim, mlp_ratio * dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(mlp_ratio * dim, dim),
        )
        self.drop2 = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, key_padding_mask: torch.Tensor | None = None) -> torch.Tensor:
        h = self.norm1(x)
        attn, _ = self.attn(h, h, h, key_padding_mask=key_padding_mask, need_weights=False)
        x = x + self.drop1(attn)
        x = x + self.drop2(self.ffn(self.norm2(x)))
        return x


class TemporalTransformer(nn.Module):
    """Transformer encoder over the sequence of frame descriptors.

    The ``T`` frame descriptors are projected to the latent dimension ``D``,
    given learnable positional embeddings, prefixed with a ``[CLS]`` token, and
    processed by ``L`` identical layers.  The updated ``[CLS]`` token is the
    aggregate representation of the sequence.

    Args:
        in_dim: dimension of a frame descriptor, ``N * d_out``.
        dim: latent dimension ``D``.
        depth: number of encoder layers ``L``.
        heads: self-attention heads.
        max_len: capacity of the positional embedding table.
    """

    def __init__(
        self,
        in_dim: int,
        dim: int = 256,
        depth: int = 8,
        heads: int = 8,
        mlp_ratio: int = 4,
        dropout: float = 0.1,
        max_len: int = 128,
    ):
        super().__init__()
        self.proj = nn.Linear(in_dim, dim)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, dim))
        self.pos_embed = nn.Parameter(torch.zeros(1, max_len, dim))
        self.drop = nn.Dropout(dropout)
        self.layers = nn.ModuleList(
            [TransformerEncoderLayer(dim, heads, mlp_ratio, dropout) for _ in range(depth)]
        )
        self.norm = nn.LayerNorm(dim)
        nn.init.trunc_normal_(self.cls_token, std=0.02)
        nn.init.trunc_normal_(self.pos_embed, std=0.02)

    def forward(self, frames: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        """Args:
            frames: ``(B, T, in_dim)`` flattened frame descriptors.
            mask: optional ``(B, T)`` boolean mask, ``True`` for padded frames.

        Returns:
            ``(B, D)`` sequence representation taken from the ``[CLS]`` token.
        """
        b, t, _ = frames.shape
        if t > self.pos_embed.shape[1]:
            raise ValueError(f"sequence length {t} exceeds positional table of {self.pos_embed.shape[1]}")
        z = self.proj(frames) + self.pos_embed[:, :t]
        cls = self.cls_token.expand(b, -1, -1)
        z = self.drop(torch.cat([cls, z], dim=1))

        pad = None
        if mask is not None:
            pad = torch.cat([torch.zeros(b, 1, dtype=torch.bool, device=mask.device), mask], dim=1)

        for layer in self.layers:
            z = layer(z, key_padding_mask=pad)
        return self.norm(z)[:, 0]


class MLPClassifier(nn.Module):
    """Classification head of Equation (14): one hidden layer, GELU, dropout."""

    def __init__(self, dim: int, num_classes: int, hidden: int | None = None, dropout: float = 0.1):
        super().__init__()
        hidden = hidden or dim
        self.net = nn.Sequential(
            nn.Linear(dim, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)
