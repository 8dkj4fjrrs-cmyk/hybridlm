"""Recurrent token mixers: Gated DeltaNet (reference + fla kernels) and an RWKV-7 wrapper."""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..ops.delta_rule import gated_delta_rule
from .common import GatedRMSNorm, ShortConv


class GatedDeltaNet(nn.Module):
    """Gated DeltaNet layer (Yang, Kautz and Hatamizadeh, ICLR 2025).

    Mirrors ``fla.layers.GatedDeltaNet`` (projections, short convolutions, L2-normalised
    q/k, Mamba-2 style decay, gated RMSNorm output) so that results match the library,
    but runs anywhere: the core recurrence goes to fla's Triton kernels on CUDA and to
    the PyTorch chunkwise reference elsewhere.
    """

    def __init__(self, cfg, large_state: bool = False):
        super().__init__()
        d = cfg.d_model
        hk = cfg.rec_large_head_dim if large_state else cfg.rec_head_dim
        nh = cfg.rec_num_heads if not large_state else max(1, cfg.rec_num_heads * cfg.rec_head_dim // hk)
        hv = int(hk * cfg.rec_expand_v)
        self.nh, self.hk, self.hv = nh, hk, hv
        self.kernel = cfg.kernel
        self.chunk_size = cfg.chunk_size
        self.allow_neg_eigval = cfg.allow_neg_eigval
        self.q_proj = nn.Linear(d, nh * hk, bias=False)
        self.k_proj = nn.Linear(d, nh * hk, bias=False)
        self.v_proj = nn.Linear(d, nh * hv, bias=False)
        self.a_proj = nn.Linear(d, nh, bias=False)
        self.b_proj = nn.Linear(d, nh, bias=False)
        self.g_proj = nn.Linear(d, nh * hv, bias=False)
        self.o_proj = nn.Linear(nh * hv, d, bias=False)
        self.o_proj._is_residual_out = True
        self.q_conv = ShortConv(nh * hk, cfg.conv_size)
        self.k_conv = ShortConv(nh * hk, cfg.conv_size)
        self.v_conv = ShortConv(nh * hv, cfg.conv_size)
        self.o_norm = GatedRMSNorm(hv, eps=cfg.norm_eps)
        self.A_log = nn.Parameter(torch.empty(nh))
        self.dt_bias = nn.Parameter(torch.empty(nh))
        self.A_log._no_weight_decay = True
        self.dt_bias._no_weight_decay = True
        self.reset_special_parameters()

    def reset_special_parameters(self):
        if self.A_log.is_meta:
            return
        with torch.no_grad():
            self.A_log.copy_(torch.empty(self.nh).uniform_(0, 16).clamp_min(1e-4).log())
            dt = torch.exp(torch.rand(self.nh) * (math.log(0.1) - math.log(0.001)) + math.log(0.001)).clamp_min(1e-4)
            self.dt_bias.copy_(dt + torch.log(-torch.expm1(-dt)))

    def forward(self, x, cache: dict | None = None, resets=None, **_):
        """cache: decode cache, or the carried training state (PM-1); updated in place.
        resets: optional [B, T] bool, True where a new document starts (state dropped there)."""
        B, T, _ = x.shape
        c = cache if cache is not None else {}
        q, c_q = self.q_conv(self.q_proj(x), c.get("conv_q"), resets)
        k, c_k = self.k_conv(self.k_proj(x), c.get("conv_k"), resets)
        v, c_v = self.v_conv(self.v_proj(x), c.get("conv_v"), resets)
        dt = v.dtype  # the compute dtype (bf16 under autocast)
        q = F.normalize(q.view(B, T, self.nh, self.hk).float(), dim=-1).to(dt)
        k = F.normalize(k.view(B, T, self.nh, self.hk).float(), dim=-1).to(dt)
        v = v.view(B, T, self.nh, self.hv)
        beta = self.b_proj(x).float().sigmoid()
        if self.allow_neg_eigval:
            beta = beta * 2
        g = -self.A_log.float().exp() * F.softplus(self.a_proj(x).float() + self.dt_bias.float())
        o, S = gated_delta_rule(q, k, v, g, beta,
                                initial_state=c.get("S"), output_final_state=cache is not None,
                                backend=self.kernel, chunk_size=self.chunk_size, resets=resets)
        if cache is not None:
            cache.update(S=S, conv_q=c_q, conv_k=c_k, conv_v=c_v)
        gate = self.g_proj(x).view(B, T, self.nh, self.hv)
        o = self.o_norm(o.to(x.dtype), gate).reshape(B, T, self.nh * self.hv)
        return self.o_proj(o)


class RWKV7(nn.Module):
    """RWKV-7 time mixing via ``fla.layers.RWKV7Attention`` (CUDA only).

    Used only for the stage-1 backbone pilot. Decoding with a cache is not wired
    up; ``HybridLM.generate`` recomputes the prefix for models that contain it.
    """

    supports_cache = False

    def __init__(self, cfg, layer_idx: int):
        super().__init__()
        try:
            from fla.layers import RWKV7Attention
        except Exception as e:  # pragma: no cover
            raise RuntimeError("RWKV-7 layers need flash-linear-attention on a CUDA machine") from e
        self.inner = RWKV7Attention(hidden_size=cfg.d_model, head_dim=cfg.rec_head_dim,
                                    layer_idx=layer_idx, num_hidden_layers=cfg.n_layers)

    def forward(self, x, cache=None, v_first=None, **_):
        o, _, _, v_first_out = self.inner(x, v_first=v_first)
        return o, v_first_out
