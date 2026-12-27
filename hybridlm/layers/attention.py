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
        self.route_threshold = getattr(cfg, "route_threshold", 0.5)
        self.route_probe_frac = getattr(cfg, "route_probe_frac", 0.0)
        self.route_backend = getattr(cfg, "route_backend", "auto")
        self.route_pack_multiple = getattr(cfg, "route_pack_multiple", 128)
        self.route_block = getattr(cfg, "route_block", 128)
        self._route_init_bias = getattr(cfg, "route_init_bias", 2.0)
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
            nn.init.constant_(self.router.bias, self._route_init_bias)

    # ------------------------------------------------------------------
    def forward(self, x, cache: dict | None = None, **_):
        B, T, _ = x.shape
        start = 0 if cache is None else cache.get("n", 0)
        pos = torch.arange(start, start + T, device=x.device)
        k = self.k_proj(x).view(B, T, self.nkv, self.hd).transpose(1, 2)
        v = self.v_proj(x).view(B, T, self.nkv, self.hd).transpose(1, 2)
        k = self.rope(k, pos)
        if self.kind == "routed":  # queries are computed inside, only for routed tokens
            out = self._routed(x, k, v, pos, cache)
            if cache is not None:
                cache["n"] = start + T
            return out
        q = self.rope(self.q_proj(x).view(B, T, self.nh, self.hd).transpose(1, 2), pos)

        if self.kind == "selective":
            o = self._selective(x, q, k, v, pos, cache)
        else:
            o = self._standard(q, k, v, pos, cache)

        o = o.transpose(1, 2).reshape(B, T, self.nh * self.hd)
        if cache is not None:
            cache["n"] = start + T
        return self.o_proj(o)

    # ------------------------------------------------------------------
    def _routed(self, x, k, v, pos, cache):
        """C3. y_t = m_t * r_t * W_o Attn(q_t, K_<=t, V_<=t), with r_t = sigmoid(w.x_t + b) and
        m_t = [r_t > threshold]. Only routed tokens (plus, in training, a few probe tokens
        whose contribution is exactly zero in the forward pass) get a query: they are
        gathered into a packed tensor, attend to all earlier keys, and are scattered back.
        Unrouted tokens add nothing; the residual stream carries them unchanged.
        Keys and values are computed and cached for every token.
        """
        B, T, d = x.shape
        r = torch.sigmoid(self.router(x).float()).squeeze(-1)  # [B, T]
        m = r > self.route_threshold  # the routing decision: causal, same in training and decoding
        run = m if self.route_hard else torch.ones_like(m)  # soft warm-up: every query runs

        if cache is not None and "k" in cache:
            k_all, v_all = torch.cat([cache["k"], k], 2), torch.cat([cache["v"], v], 2)
            kpos = torch.cat([cache["pos"], pos])
        else:
            k_all, v_all, kpos = k, v, pos
        if cache is not None:
            cache.update(k=k_all, v=v_all, pos=kpos)

        if self.training and self.route_hard and self.route_probe_frac > 0:
            # probe: a few unrouted tokens are computed with scale r - sg(r), which is 0 in the
            # forward pass but gives their router logit the gradient it would get if routed
            probe = (~run) & (torch.rand(B, T, device=x.device) < self.route_probe_frac)
            sel = run | probe
            scale = torch.where(run, r, r - r.detach())
        else:
            sel = run
            scale = torch.where(run, r, torch.zeros_like(r))

        if self.training:
            hard = m.float()
            rate = (hard + r - r.detach()).mean()  # value: hard route rate; gradient: d mean(r)
            self.aux_loss = ((rate - self.route_budget) / self.route_budget) ** 2
        n = sel.sum(1)
        n_max = int(n.max().item())
        L = kpos.numel()
        # (query, key) pairs a causal kernel needs if every query runs, as in B1
        causal_pairs = int((kpos[None, :] <= pos[:, None]).sum().item()) * B
        self.stats.update(route_rate=m.float().mean().item(), computed_frac=sel.float().mean().item())

        backend = self.route_backend
        if backend == "auto":
            backend = "flex" if x.is_cuda else "blocked"
        if n_max == 0:
            self.stats.update(attn_pairs=0, attn_pairs_causal=causal_pairs)
            return x.new_zeros(B, T, d) * scale[..., None].to(x.dtype)  # keeps the router in the graph

        if backend == "dense":  # reference: every query computed, then masked; saves nothing
            q = self.rope(self.q_proj(x).view(B, T, self.nh, self.hd).transpose(1, 2), pos)
            o = F.scaled_dot_product_attention(q, self._expand(k_all), self._expand(v_all),
                                               attn_mask=kpos[None, :] <= pos[:, None])
            o = self.o_proj(o.transpose(1, 2).reshape(B, T, self.nh * self.hd))
            self.stats.update(attn_pairs=B * T * L, attn_pairs_causal=causal_pairs)
            return o * (scale * sel).to(o.dtype)[..., None]

        # flex: pad the packed length to a multiple, so a compiled model sees few distinct shapes
        mult = max(1, self.route_pack_multiple) if backend == "flex" else 1
        npad = min(T, -(-n_max // mult) * mult)
        ar = torch.arange(T, device=x.device)
        order = torch.argsort(torch.where(sel, ar, ar + T), dim=1)  # selected positions first, in order
        idx = order[:, :npad]  # [B, npad]
        valid = torch.arange(npad, device=x.device)[None, :] < n[:, None]
        qpos = pos[idx]
        # padded rows attend only to the first key, so they cost almost nothing; their output is zeroed
        qpos_eff = torch.where(valid, qpos, kpos[0].expand_as(qpos))
        xs = x.gather(1, idx[..., None].expand(-1, -1, d))
        q = self.rope(self.q_proj(xs).view(B, npad, self.nh, self.hd).transpose(1, 2), qpos)
        o, pairs = self._packed_attention(q, self._expand(k_all), self._expand(v_all), qpos_eff, kpos, backend)
        o = self.o_proj(o.transpose(1, 2).reshape(B, npad, self.nh * self.hd))
        s = scale.gather(1, idx) * valid
        o = o * s.to(o.dtype)[..., None]
        out = o.new_zeros(B, T, d).scatter_add(1, idx[..., None].expand(-1, -1, d), o)
        self.stats.update(attn_pairs=pairs, attn_pairs_causal=causal_pairs, packed_len=npad)
        return out

    def _packed_attention(self, q, K, V, qpos, kpos, backend):
        """q: [B, H, n, D] packed queries at positions qpos [B, n] (ascending per row);
        K, V: [B, H, L, D] at positions kpos [L] (ascending). Query i sees key j iff
        kpos[j] <= qpos[i]. Returns the output and the number of (query, key) pairs
        the backend actually computes."""
        B, H, n, _ = q.shape
        L = K.shape[2]
        if backend == "flex":
            from torch.nn.attention.flex_attention import create_block_mask, flex_attention

            def mask_mod(b, h, qi, ki):
                return kpos[ki] <= qpos[b, qi]

            bm = create_block_mask(mask_mod, B=B, H=None, Q_LEN=n, KV_LEN=L, device=q.device)
            o = flex_attention(q, K, V, block_mask=bm)
            # blocks that are fully masked are skipped by the compiled kernel
            pairs = int(round((1 - bm.sparsity() / 100) * B * n * L))
            return o, pairs
        if backend == "blocked":
            outs, pairs, bq = [], 0, max(1, self.route_block)
            # each block of bq packed queries attends only to keys up to its last position, so
            # the work is close to (routed fraction) x (causal work) plus about bq / 2 keys per query
            for j in range(0, n, bq):
                qb, pb = q[:, :, j:j + bq], qpos[:, j:j + bq]
                kend = int(torch.searchsorted(kpos, pb.max(), right=True).item())  # keys after this are unseen
                mask = kpos[None, None, None, :kend] <= pb[:, None, :, None]
                outs.append(F.scaled_dot_product_attention(qb, K[:, :, :kend], V[:, :, :kend], attn_mask=mask))
                pairs += B * qb.shape[2] * kend
            return torch.cat(outs, 2), pairs
        raise ValueError(f"unknown route_backend {backend}")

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

        if self.kind == "full":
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
