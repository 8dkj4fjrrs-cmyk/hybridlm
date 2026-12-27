"""Attention token mixers for variants T, B and C.

kind = "full"       causal softmax attention (T, B1, B2, the middle layer of B3)
       "window"     sliding-window attention (B3)
       "sparse"     block-selection sparse attention (C1, reference version)
       "selective"  attention whose KV cache holds only tokens a learned gate writes (C2)
       "routed"     attention whose query runs only for tokens a router picks (C3)

All kinds share one masked-attention path that works with or without a cache, so
the cached decode path computes exactly what the training path computes. The
cache is a dict with keys k, v, pos (and, for "selective", per-key log-gate
biases), and stores keys after rotary embedding.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .common import Rotary

NEG_INF = float("-inf")


class Attention(nn.Module):
    def __init__(self, cfg, kind: str = "full"):
        super().__init__()
        assert kind in ("full", "window", "sparse", "selective", "routed")
        self.kind = kind
        d = cfg.d_model
        self.nh, self.nkv, self.hd = cfg.attn_heads, cfg.attn_kv_heads, cfg.attn_head_dim
        self.q_proj = nn.Linear(d, self.nh * self.hd, bias=False)
        self.k_proj = nn.Linear(d, self.nkv * self.hd, bias=False)
        self.v_proj = nn.Linear(d, self.nkv * self.hd, bias=False)
        self.o_proj = nn.Linear(self.nh * self.hd, d, bias=False)
        self.o_proj._is_residual_out = True
        self.rope = Rotary(self.hd, cfg.rope_theta)
        self.window = cfg.window
        self.sparse_block, self.sparse_topk, self.sparse_window = cfg.sparse_block, cfg.sparse_topk, cfg.sparse_window
        self.write_budget, self.write_local_window = cfg.write_budget, cfg.write_local_window
        self.write_hard = cfg.write_hard
        self.write_budget_loss = getattr(cfg, "write_budget_loss", "hard")
        self.route_budget, self.route_hard = cfg.route_budget, cfg.route_hard
        if kind == "selective":
            self.write_gate = nn.Linear(d, 1, bias=True)
            self._gate_init_bias = cfg.write_gate_init_bias
        if kind == "routed":
            self.router = nn.Linear(d, 1, bias=True)
        self.aux_loss = None  # set on each training forward for selective / routed
        self.stats = {}

    def reset_special_parameters(self):
        if self.kind == "selective" and not self.write_gate.weight.is_meta:
            nn.init.zeros_(self.write_gate.weight)
            nn.init.constant_(self.write_gate.bias, self._gate_init_bias)
        if self.kind == "routed" and not self.router.weight.is_meta:
            nn.init.zeros_(self.router.weight)
            nn.init.constant_(self.router.bias, 1.0)

    # ------------------------------------------------------------------
    def forward(self, x, cache: dict | None = None, **_):
        B, T, _ = x.shape
        start = 0 if cache is None else cache.get("n", 0)
        pos = torch.arange(start, start + T, device=x.device)
        q = self.q_proj(x).view(B, T, self.nh, self.hd).transpose(1, 2)
        k = self.k_proj(x).view(B, T, self.nkv, self.hd).transpose(1, 2)
        v = self.v_proj(x).view(B, T, self.nkv, self.hd).transpose(1, 2)
        q, k = self.rope(q, pos), self.rope(k, pos)

        if self.kind == "selective":
            o = self._selective(x, q, k, v, pos, cache)
        else:
            o = self._standard(q, k, v, pos, cache)

        if self.kind == "routed":
            r = torch.sigmoid(self.router(x).float()).squeeze(-1)  # [B, T]
            if self.route_hard:
                m = (r > 0.5).float()
                scale = m + r - r.detach()  # straight-through
            else:
                scale = r
            self.stats["route_rate"] = (r > 0.5).float().mean().item()
            if self.training:
                self.aux_loss = (r.mean() - self.route_budget) ** 2
            # Note: the reference computes every query and masks the output. A real
            # implementation skips the attention for unrouted queries.
            o = o * scale.to(o.dtype)[:, None, :, None]

        o = o.transpose(1, 2).reshape(B, T, self.nh * self.hd)
        if cache is not None:
            cache["n"] = start + T
        return self.o_proj(o)

    # ------------------------------------------------------------------
    def _expand(self, t):
        rep = self.nh // self.nkv
        return t if rep == 1 else t.repeat_interleave(rep, dim=1)

    def _standard(self, q, k, v, pos, cache):
        if cache is not None and "k" in cache:
            k_all = torch.cat([cache["k"], k], dim=2)
            v_all = torch.cat([cache["v"], v], dim=2)
            kpos = torch.cat([cache["pos"], pos])
        else:
            k_all, v_all, kpos = k, v, pos
        if cache is not None:
            if self.kind == "window":  # store only what future queries can still see
                keep = kpos > pos[-1] - self.window
                cache.update(k=k_all[:, :, keep], v=v_all[:, :, keep], pos=kpos[keep])
            else:
                cache.update(k=k_all, v=v_all, pos=kpos)
        K, V = self._expand(k_all), self._expand(v_all)

        if self.kind in ("full", "routed"):
            if kpos.numel() == pos.numel():  # no past: fast causal path
                return F.scaled_dot_product_attention(q, K, V, is_causal=True)
            if pos.numel() == 1:
                return F.scaled_dot_product_attention(q, K, V)
            mask = kpos[None, :] <= pos[:, None]
            return F.scaled_dot_product_attention(q, K, V, attn_mask=mask)
        if self.kind == "window":
            mask = (kpos[None, :] <= pos[:, None]) & (kpos[None, :] > pos[:, None] - self.window)
            return F.scaled_dot_product_attention(q, K, V, attn_mask=mask)
        if self.kind == "sparse":
            mask = self._sparse_mask(q, K, pos, kpos)
            return F.scaled_dot_product_attention(q, K, V, attn_mask=mask)
        raise AssertionError(self.kind)

    def _sparse_mask(self, q, K, pos, kpos):
        """Each query sees a local window plus the top-k earlier key blocks, chosen by
        the dot product of the query with each block's mean key (per head).

        Reference version for CPU tests: it builds a dense [B, H, T, L] mask. It keeps
        NSA's selection and window branches but not its compressed branch; GPU runs at
        scale should swap in ``fla.layers.NativeSparseAttention``.
        """
        bs = self.sparse_block
        L = kpos.numel()
        nb = L // bs  # complete blocks only
        causal = kpos[None, :] <= pos[:, None]
        local = causal & (kpos[None, :] > pos[:, None] - self.sparse_window)
        if nb == 0:
            return local[None, None]
        Kb = K[:, :, : nb * bs].reshape(K.shape[0], K.shape[1], nb, bs, -1).mean(3)  # [B,H,nb,D]
        scores = torch.einsum("bhtd,bhnd->bhtn", q.float(), Kb.float())
        block_end = kpos[: nb * bs].view(nb, bs)[:, -1]  # last position in each block
        ok = block_end[None, :] < pos[:, None]  # only fully past blocks
        scores = scores.masked_fill(~ok[None, None], NEG_INF)
        kk = min(self.sparse_topk, nb)
        top = scores.topk(kk, dim=-1).indices  # [B,H,T,kk]
        sel = torch.zeros_like(scores, dtype=torch.bool).scatter_(-1, top, True) & ok[None, None]
        blk = torch.arange(L, device=K.device) // bs
        in_blk = torch.zeros(K.shape[0], K.shape[1], pos.numel(), L, dtype=torch.bool, device=K.device)
        in_blk[..., : nb * bs] = sel.gather(-1, blk[None, None, None, : nb * bs].expand(*sel.shape[:3], -1))
        return (in_blk & causal[None, None]) | local[None, None]

    # ------------------------------------------------------------------
    def _selective(self, x, q, k, v, pos, cache):
        """C2. Key j is visible to query i if j <= i and either the gate wrote j to the
        KV cache (p_j > 0.5) or i - j < write_local_window. Visible keys get the bias
        log p_j, so the gate is trained through the attention weights of the tokens it
        keeps, and the budget loss pulls the fraction of written tokens (p_j > 0.5)
        towards write_budget, through a straight-through gradient on p.
        In soft mode (write_hard=False) every past key is visible; use it as a warm-up.
        """
        B, T = x.shape[:2]
        p = torch.sigmoid(self.write_gate(x).float()).squeeze(-1)  # [B, T]
        bias = torch.log(p.clamp_min(1e-6))
        written = (p > 0.5) if self.write_hard else torch.ones_like(p, dtype=torch.bool)
        self.stats["write_rate"] = (p > 0.5).float().mean().item()
        if self.training:
            if self.write_budget_loss == "mean":
                self.aux_loss = (p.mean() - self.write_budget) ** 2
            else:
                # straight-through: the value is the hard write rate, the gradient is d mean(p)
                hard = (p > 0.5).float()
                rate = (hard + p - p.detach()).mean()
                self.aux_loss = ((rate - self.write_budget) / self.write_budget) ** 2
        W = self.write_local_window

        if cache is not None and "k" in cache:
            assert B == 1, "selective-write cache supports batch size 1"
            k_all = torch.cat([cache["k"], k], 2)
            v_all = torch.cat([cache["v"], v], 2)
            b_all = torch.cat([cache["bias"], bias], 1)
            w_all = torch.cat([cache["written"], written], 1)
            kpos = torch.cat([cache["pos"], pos])
        else:
            k_all, v_all, b_all, w_all, kpos = k, v, bias, written, pos

        vis = (kpos[None, :] <= pos[:, None])[None] & (
            w_all[:, None, :] | (kpos[None, :] > pos[:, None] - W)[None])  # [B, T, L]
        mask = torch.where(vis, b_all[:, None, :].to(q.dtype), torch.tensor(NEG_INF, dtype=q.dtype, device=q.device))
        o = F.scaled_dot_product_attention(q, self._expand(k_all), self._expand(v_all), attn_mask=mask[:, None])

        if cache is not None:
            assert B == 1, "selective-write cache supports batch size 1"
            # keep written keys plus the unwritten keys still inside the local window
            keep = w_all[0] | (kpos > pos[-1] - W)
            cache.update(k=k_all[:, :, keep], v=v_all[:, :, keep], bias=b_all[:, keep],
                         written=w_all[:, keep], pos=kpos[keep])
            cache["n_written"] = cache.get("n_written", 0) + int(written[0].sum().item())
        return o


def cache_entries(cache: dict) -> int:
    """Number of key/value entries held in an attention cache."""
    return 0 if "k" not in cache else cache["k"].shape[2]
