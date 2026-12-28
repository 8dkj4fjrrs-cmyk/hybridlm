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

Document boundaries: every function takes an optional ``resets`` [B, T] bool. A reset
at t starts a new document there: the state carried into t is dropped (exactly as if
exp(g_t) were 0), so S_t = beta_t k_t v_t^T and nothing before t can affect t or later.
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


def recurrent_gated_delta_rule(q, k, v, g, beta, scale=None, initial_state=None, output_final_state=False,
                               resets=None):
    B, T, H, K = q.shape
    V = v.shape[-1]
    scale = K ** -0.5 if scale is None else scale
    dtype = v.dtype
    q, k, v, g, beta = (x.float() for x in (q, k, v, g, beta))
    S = q.new_zeros(B, H, K, V) if initial_state is None else initial_state.float().clone()
    out = q.new_empty(B, T, H, V)
    keep = None if resets is None else (~resets).float()  # [B, T]
    for t in range(T):
        S = S * g[:, t].exp()[..., None, None]
        if keep is not None:
            S = S * keep[:, t, None, None, None]
        kt = k[:, t]  # [B,H,K]
        pred = torch.einsum("bhk,bhkv->bhv", kt, S)
        u = beta[:, t, :, None] * (v[:, t] - pred)
        S = S + kt[..., :, None] * u[..., None, :]
        out[:, t] = torch.einsum("bhk,bhkv->bhv", q[:, t] * scale, S)
    return out.to(dtype), (S if output_final_state else None)


def chunk_gated_delta_rule_torch(q, k, v, g, beta, scale=None, initial_state=None, output_final_state=False,
                                 chunk_size: int = 64, resets=None):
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
    # segments within each chunk: seg = number of resets at or before each position. Token i
    # sees token j only in the same segment, and sees the incoming state only in segment 0.
    if resets is not None:
        r = resets.float()
        if pad:
            r = torch.nn.functional.pad(r, (0, pad))
        seg = r.reshape(B, 1, N, C).cumsum(-1)  # [B, 1, N, C]
        decay = decay * (seg[..., :, None] == seg[..., None, :])
        from_state = (seg == 0).float()  # [B, 1, N, C]
    else:
        seg = from_state = None

    # UT transform: A = (I + strictly_lower(diag(beta) K K^T * decay))^-1, a unit lower-triangular solve.
    L = (k_beta @ k.transpose(-1, -2) * decay).masked_fill(tri_incl, 0)
    eye = torch.eye(C, device=q.device, dtype=L.dtype)
    attn = torch.linalg.solve_triangular(L + eye, eye.expand_as(L), upper=False, unitriangular=True)
    gx = g.exp() if from_state is None else g.exp() * from_state
    w = attn @ (k_beta * gx[..., None])  # effect of the incoming state
    u = attn @ v_beta

    S = q.new_zeros(B, H, K, V) if initial_state is None else initial_state.float()
    outs = []
    for n in range(N):
        qn, kn, un, wn, gn, dn = q[:, :, n], k[:, :, n], u[:, :, n], w[:, :, n], g[:, :, n], decay[:, :, n]
        local = (qn @ kn.transpose(-1, -2) * dn).masked_fill(tri_strict, 0)
        v_new = un - wn @ S
        g_last = gn[..., -1]
        carry_in = gn.exp()  # decay from the chunk start to each position
        carry_out = (g_last[..., None] - gn).exp()  # decay from each position to the chunk end
        carry_S = g_last.exp()
        if seg is not None:
            sn = seg[:, :, n]
            carry_in = carry_in * (sn == 0)
            carry_out = carry_out * (sn == sn[..., -1:])
            carry_S = carry_S * (sn[..., -1] == 0)
        o = (qn * carry_in[..., None]) @ S + local @ v_new
        outs.append(o)
        S = S * carry_S[..., None, None] + (kn * carry_out[..., None]).transpose(-1, -2) @ v_new
    o = torch.stack(outs, dim=2).reshape(B, H, Tp, V)[:, :, :T]
    return o.transpose(1, 2).to(dtype).contiguous(), (S if output_final_state else None)


def gated_delta_rule(q, k, v, g, beta, scale=None, initial_state=None, output_final_state=False,
                     backend: str = "auto", chunk_size: int = 64, resets=None):
    """Dispatch to the fastest available implementation.

    backend: "auto" (fla on CUDA if installed, else torch), "fla", "torch", "recurrent".
    resets: optional [B, T] bool, True where a new document starts (see the module docstring).
    """
    T = q.shape[1]
    if resets is not None:
        if initial_state is not None:  # a reset at t = 0 drops the carried state
            initial_state = initial_state * (~resets[:, 0]).to(initial_state.dtype)[:, None, None, None]
        if not bool(resets[:, 1:].any()):
            resets = None  # no boundary inside the window: the ordinary path is exact
    if backend == "auto":
        backend = "fla" if (HAS_FLA and q.is_cuda) else "torch"
    if backend == "fla":
        if not HAS_FLA:
            raise RuntimeError("backend='fla' needs flash-linear-attention installed on a CUDA machine")
        beta = beta.to(q.dtype)  # fla expects beta in the input dtype and g in float32
        g = g.float()
        if resets is not None:
            return _fla_varlen(q, k, v, g, beta, scale, initial_state, output_final_state, resets)
        fn = _fla_recurrent if T == 1 else _fla_chunk
        o, s = fn(q, k, v, g, beta, scale=scale, initial_state=initial_state, output_final_state=output_final_state)
        return o, s
    if backend == "recurrent" or T <= 4:
        return recurrent_gated_delta_rule(q, k, v, g, beta, scale, initial_state, output_final_state, resets)
    return chunk_gated_delta_rule_torch(q, k, v, g, beta, scale, initial_state, output_final_state, chunk_size,
                                        resets)


def _fla_varlen(q, k, v, g, beta, scale, initial_state, output_final_state, resets):
    """Boundaries inside the window on CUDA: flatten the batch into one sequence and give fla
    one variable-length segment per document piece (cu_seqlens). The first piece of each row
    starts from that row's carried state; every other piece starts from zero."""
    B, T, H, K = q.shape
    V = v.shape[-1]
    starts = resets.clone()
    starts[:, 0] = True
    flat = starts.reshape(-1).nonzero().squeeze(-1)  # segment starts in the flattened sequence
    cu = torch.cat([flat, flat.new_tensor([B * T])]).to(torch.int32)
    nseg = flat.numel()
    seg_row = flat // T
    first = (flat % T) == 0  # pieces that begin a row
    h0 = q.new_zeros(nseg, H, K, V, dtype=torch.float32)
    if initial_state is not None:
        h0[first] = initial_state.float()[seg_row[first]]
    o, s = _fla_chunk(*(x.reshape(1, B * T, *x.shape[2:]) for x in (q, k, v, g, beta)), scale=scale,
                      initial_state=h0, output_final_state=True, cu_seqlens=cu)
    o = o.reshape(B, T, H, V)
    if not output_final_state:
        return o, None
    last = torch.cat([first[1:], first.new_ones(1)])  # the piece just before each row start ends a row
    return o, s[last]
