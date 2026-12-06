"""One-layer transformer for sequences [a, b, =]; the answer is read at '='.

One embedding matrix serves both input positions. This matters: a residue that
appears only as b in training still gets a trained embedding.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class OneLayerTransformer(nn.Module):
    def __init__(self, p: int, d_model: int = 128, n_heads: int = 4, d_mlp: int = 512):
        super().__init__()
        self.p, self.d_model, self.n_heads = p, d_model, n_heads
        self.d_head = d_model // n_heads
        self.embed = nn.Parameter(torch.randn(p + 1, d_model) / math.sqrt(d_model))
        self.pos = nn.Parameter(torch.randn(3, d_model) / math.sqrt(d_model))
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.attn_out = nn.Linear(d_model, d_model, bias=False)
        self.mlp_in = nn.Linear(d_model, d_mlp)
        self.mlp_out = nn.Linear(d_mlp, d_model)
        self.unembed = nn.Linear(d_model, p, bias=False)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        # Only the '=' position is read, and there is one layer, so the
        # attention query and the MLP are computed for that position only.
        # The output is identical to running all three positions.
        x = self.embed[tokens] + self.pos                         # (B, 3, d)
        b, t, d = x.shape
        q, k, v = self.qkv(x).view(b, t, 3, self.n_heads, self.d_head).unbind(dim=2)
        q = q[:, -1]                                              # (B, H, dh)
        k, v = k.transpose(1, 2), v.transpose(1, 2)               # (B, H, 3, dh)
        att = (q.unsqueeze(2) @ k.transpose(-1, -2)) / math.sqrt(self.d_head)
        att = att.softmax(dim=-1)                                 # (B, H, 1, 3)
        y = (att @ v).reshape(b, d)                               # (B, d)
        h = x[:, -1] + self.attn_out(y)
        h = h + self.mlp_out(F.relu(self.mlp_in(h)))
        return self.unembed(h)


def make_batch(p: int, pairs) -> tuple[torch.Tensor, torch.Tensor]:
    a = torch.tensor([q[0] for q in pairs])
    b = torch.tensor([q[1] for q in pairs])
    eq = torch.full_like(a, p)
    return torch.stack([a, b, eq], dim=1), (a * b) % p
