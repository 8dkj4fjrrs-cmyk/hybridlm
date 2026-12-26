"""Gated delta rule: reference PyTorch implementations and optional fla kernels.

Recurrence, per head, with the state S of shape [K, V]:

    S_t = exp(g_t) * S_{t-1}
    S_t = S_t + beta_t * k_t (v_t - S_t^T k_t)^T        (delta-rule write)
    o_t = S_t^T (scale * q_t)

All tensors use the layout [B, T, H, D] (the same as flash-linear-attention),
g and beta are [B, T, H], g is the log decay (<= 0), beta is in (0, 1) (or
(0, 2) with negative eigenvalues allowed). q and k are expected to be
L2-normalised already.

Two pure PyTorch paths are provided:

* ``recurrent_gated_delta_rule``: a step-by-step loop. Exact and simple; the
  ground truth for tests and the decode path at batch size 1.
* ``chunk_gated_delta_rule_torch``: the chunkwise (WY / UT-transform) form,
  parallel within chunks. Runs on CPU and Apple MPS fast enough for tiny models.

On CUDA with flash-linear-attention installed, ``gated_delta_rule`` dispatches
to fla's Triton kernels.
"""
from __future__ import annotations

import math

import torch

try:  # optional, CUDA only
    from fla.ops.gated_delta_rule import chunk_gated_delta_rule as _fla_chunk
    from fla.ops.gated_delta_rule import fused_recurrent_gated_delta_rule as _fla_recurrent

    HAS_FLA = True
except Exception:  # pragma: no cover - depends on environment
    HAS_FLA = False


def recurrent_gated_delta_rule(q, k, v, g, beta, scale=None, initial_state=None, output_final_state=False):
    B, T, H, K = q.shape
    V = v.shape[-1]
    scale = K ** -0.5 if scale is None else scale
    dtype = v.dtype
    q, k, v, g, beta = (x.float() for x in (q, k, v, g, beta))
    S = q.new_zeros(B, H, K, V) if initial_state is None else initial_state.float().clone()
    out = q.new_empty(B, T, H, V)
    for t in range(T):
        S = S * g[:, t].exp()[..., None, None]
        kt = k[:, t]  # [B,H,K]
        pred = torch.einsum("bhk,bhkv->bhv", kt, S)
        u = beta[:, t, :, None] * (v[:, t] - pred)
        S = S + kt[..., :, None] * u[..., None, :]
        out[:, t] = torch.einsum("bhk,bhkv->bhv", q[:, t] * scale, S)
    return out.to(dtype), (S if output_final_state else None)


def chunk_gated_delta_rule_torch(q, k, v, g, beta, scale=None, initial_state=None, output_final_state=False,
                                 chunk_size: int = 64):
    B, T, H, K = q.shape
    V = v.shape[-1]
    scale = K ** -0.5 if scale is None else scale
    dtype = v.dtype
    C = chunk_size
    pad = (C - T % C) % C
    # -> [B, H, T, D] float32
    q, k, v = (x.transpose(1, 2).float() for x in (q, k, v))
    g, beta = (x.transpose(1, 2).float() for x in (g, beta))
    if pad:
        q, k, v = (torch.nn.functional.pad(x, (0, 0, 0, pad)) for x in (q, k, v))
        g, beta = (torch.nn.functional.pad(x, (0, pad)) for x in (g, beta))
    Tp = T + pad
    N = Tp // C
    q = q * scale
    k_beta = k * beta[..., None]
    v_beta = v * beta[..., None]
    q, k, k_beta, v_beta = (x.reshape(B, H, N, C, -1) for x in (q, k, k_beta, v_beta))
    g = g.reshape(B, H, N, C).cumsum(-1)

    tri_incl = torch.triu(torch.ones(C, C, dtype=torch.bool, device=q.device), diagonal=0)
    tri_strict = torch.triu(torch.ones(C, C, dtype=torch.bool, device=q.device), diagonal=1)
    # decay[i, j] = exp(g_i - g_j) for j <= i
    diff = g[..., :, None] - g[..., None, :]
    decay = diff.masked_fill(tri_strict, float("-inf")).exp()

    # UT transform: A = (I + strictly_lower(diag(beta) K K^T * decay))^-1, a unit lower-triangular solve.
    L = (k_beta @ k.transpose(-1, -2) * decay).masked_fill(tri_incl, 0)
    eye = torch.eye(C, device=q.device, dtype=L.dtype)
    attn = torch.linalg.solve_triangular(L + eye, eye.expand_as(L), upper=False, unitriangular=True)
    w = attn @ (k_beta * g.exp()[..., None])  # effect of the incoming state
    u = attn @ v_beta

    S = q.new_zeros(B, H, K, V) if initial_state is None else initial_state.float()
    outs = []
    for n in range(N):
        qn, kn, un, wn, gn, dn = q[:, :, n], k[:, :, n], u[:, :, n], w[:, :, n], g[:, :, n], decay[:, :, n]
        local = (qn @ kn.transpose(-1, -2) * dn).masked_fill(tri_strict, 0)
        v_new = un - wn @ S
        o = (qn * gn.exp()[..., None]) @ S + local @ v_new
        outs.append(o)
        g_last = gn[..., -1]
        S = S * g_last.exp()[..., None, None] + (kn * (g_last[..., None] - gn).exp()[..., None]).transpose(-1, -2) @ v_new
    o = torch.stack(outs, dim=2).reshape(B, H, Tp, V)[:, :, :T]
    return o.transpose(1, 2).to(dtype).contiguous(), (S if output_final_state else None)


def gated_delta_rule(q, k, v, g, beta, scale=None, initial_state=None, output_final_state=False,
                     backend: str = "auto", chunk_size: int = 64):
    """Dispatch to the fastest available implementation.

    backend: "auto" (fla on CUDA if installed, else torch), "fla", "torch", "recurrent".
    """
    T = q.shape[1]
    if backend == "auto":
        backend = "fla" if (HAS_FLA and q.is_cuda) else "torch"
    if backend == "fla":
        if not HAS_FLA:
            raise RuntimeError("backend='fla' needs flash-linear-attention installed on a CUDA machine")
        fn = _fla_recurrent if T == 1 else _fla_chunk
        beta = beta.to(q.dtype)  # fla expects beta in the input dtype and g in float32
        g = g.float()
        o, s = fn(q, k, v, g, beta, scale=scale, initial_state=initial_state, output_final_state=output_final_state)
        return o, s
    if backend == "recurrent" or T <= 4:
        return recurrent_gated_delta_rule(q, k, v, g, beta, scale, initial_state, output_final_state)
    return chunk_gated_delta_rule_torch(q, k, v, g, beta, scale, initial_state, output_final_state, chunk_size)
