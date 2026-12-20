import math
import torch
import torch.nn as nn
import torch.nn.functional as F


def rope(x: torch.Tensor, pos: torch.Tensor) -> torch.Tensor:
    """1D Rotary Position Embedding: (B, heads, N, d) x (N,) -> (B, heads, N, d)."""
    d = x.shape[-1]
    freq = 10000 ** -(torch.arange(0, d, 2, device=x.device) / d)
    angle = pos[:, None].float() * freq
    cos, sin = angle.cos(), angle.sin()
    a, b = x[..., 0::2], x[..., 1::2]
    return torch.stack([a * cos - b * sin, a * sin + b * cos], dim=-1).flatten(-2)


def rope_2d(x: torch.Tensor, row: torch.Tensor, col: torch.Tensor) -> torch.Tensor:
    """2D Axial RoPE (Heo et al. ECCV 2024): rotate first half by row, second half by col."""
    xr, xc = x.chunk(2, dim=-1)
    return torch.cat([rope(xr, row), rope(xc, col)], dim=-1)


class Block(nn.Module):
    """Pre-RMSNorm Transformer block with QK-Norm, 1D/2D RoPE, SwiGLU, KV-memory, and adaLN-Zero hooks."""

    def __init__(self, dim: int, heads: int, head_dim: int, learnable_temp: bool = False):
        super().__init__()
        self.heads, self.head_dim = heads, head_dim
        self.norm1 = nn.RMSNorm(dim)
        self.qkv = nn.Linear(dim, 3 * heads * head_dim, bias=False)
        self.q_norm = nn.RMSNorm(head_dim)
        self.k_norm = nn.RMSNorm(head_dim)
        # Learnable log-scale (Henry et al. 2020 / SwinV2 2022) lifts QK-Norm's fixed sqrt(d) logit ceiling.
        self.log_scale = nn.Parameter(torch.full((1, heads, 1, 1), math.log(1.5))) if learnable_temp else None
        self.out = nn.Linear(heads * head_dim, dim, bias=False)
        self.norm2 = nn.RMSNorm(dim)
        self.up = nn.Linear(dim, 4 * dim, bias=False)
        self.down = nn.Linear(2 * dim, dim, bias=False)

    def forward(self, x, pos, mask=None, memory=None, mod=None):
        s1, g1, s2, g2 = (0, 1, 0, 1) if mod is None else mod
        B, N, _ = x.shape
        q, k, v = self.qkv(self.norm1(x) * (1 + s1)).view(B, N, 3, self.heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k = self.q_norm(q), self.k_norm(k)
        if self.log_scale is not None:
            q = q * self.log_scale.clamp(max=math.log(10.0)).exp()
        q, k = (rope_2d(q, *pos), rope_2d(k, *pos)) if isinstance(pos, tuple) else (rope(q, pos), rope(k, pos))
        kv = (k, v)  # snapshot own KV before prepending cross-tower memory
        if memory is not None:
            k = torch.cat([memory[0], k], dim=2)
            v = torch.cat([memory[1], v], dim=2)
        h = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        x = x + g1 * self.out(h.transpose(1, 2).reshape(B, N, -1))
        a, b = self.up(self.norm2(x) * (1 + s2)).chunk(2, dim=-1)
        return x + g2 * self.down(F.silu(a) * b), kv
