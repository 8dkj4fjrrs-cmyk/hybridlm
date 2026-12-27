from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-5):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        dtype = x.dtype
        x = x.float()
        x = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)
        return (x * self.weight.float()).to(dtype)


class GatedRMSNorm(RMSNorm):
    """RMSNorm(x) * silu(gate), as in Gated DeltaNet / Mamba-2."""

    def forward(self, x, gate):
        return super().forward(x) * F.silu(gate.float()).to(x.dtype)


class SwiGLU(nn.Module):
    def __init__(self, d: int, hidden: int):
        super().__init__()
        self.gate = nn.Linear(d, hidden, bias=False)
        self.up = nn.Linear(d, hidden, bias=False)
        self.down = nn.Linear(hidden, d, bias=False)
        self.down._is_residual_out = True

    def forward(self, x):
        return self.down(F.silu(self.gate(x)) * self.up(x))


class ShortConv(nn.Module):
    """Causal depthwise conv1d with SiLU, with a rolling state for decoding."""

    def __init__(self, channels: int, kernel_size: int = 4):
        super().__init__()
        self.k = kernel_size
        self.weight = nn.Parameter(torch.empty(channels, 1, kernel_size))
        nn.init.kaiming_uniform_(self.weight, a=5 ** 0.5)

    def forward(self, x, state: torch.Tensor | None = None):
        """x: [B, T, C]; state: [B, k-1, C] of previous inputs (or None). Returns (y, new_state)."""
        B, T, C = x.shape
        prev = x.new_zeros(B, self.k - 1, C) if state is None else state.to(x.dtype)
        xx = torch.cat([prev, x], dim=1)  # [B, T+k-1, C]
        y = F.conv1d(xx.transpose(1, 2), self.weight.to(x.dtype), groups=C).transpose(1, 2)
        new_state = xx[:, -(self.k - 1):] if self.k > 1 else xx[:, :0]
        return F.silu(y), new_state


class Rotary(nn.Module):
    def __init__(self, head_dim: int, theta: float = 10000.0):
        super().__init__()
        inv = 1.0 / (theta ** (torch.arange(0, head_dim, 2).float() / head_dim))
        self.register_buffer("inv_freq", inv, persistent=False)

    def forward(self, x, pos):
        """x: [B, H, T, D], pos: [T] absolute positions, or [B, T] per-sequence positions."""
        f = pos.float()[..., None] * self.inv_freq.to(pos.device)  # [T, D/2] or [B, T, D/2]
        cos, sin = f.cos().to(x.dtype), f.sin().to(x.dtype)
        cos, sin = (cos[None, None], sin[None, None]) if pos.dim() == 1 else (cos[:, None], sin[:, None])
        x1, x2 = x[..., ::2], x[..., 1::2]
        out = torch.stack([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1)
        return out.flatten(-2)
