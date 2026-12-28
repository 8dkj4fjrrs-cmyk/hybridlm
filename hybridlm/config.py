"""Model configuration and the named variants of the proposal.

A model is a stack of blocks. Each block is one token mixer followed by an MLP.
The mixer of each layer is given by one character of ``layout``:

    R  recurrent Gated DeltaNet layer (head size ``rec_head_dim``)
    L  recurrent Gated DeltaNet layer with a larger state (head size ``rec_large_head_dim``)
    K  recurrent RWKV-7 layer (needs flash-linear-attention on CUDA)
    A  full causal softmax attention
    W  sliding-window attention (window ``window``)
    N  sparse block-selection attention (variant C1)
    S  attention with selective KV writes: a learned gate decides which tokens
       enter the KV cache (variant C2)
    Q  attention on demand: a router decides per token whether the query runs (C3)

Variant names follow the proposal: T (Transformer baseline), A0, A1, B1, B2,
B3, C1, C2, C3. ``make_config`` builds one at a given size and adjusts the
MLP width so that every variant at that size has the same parameter count
(within 2%) as the reference A0 model.
"""
from __future__ import annotations

import dataclasses
import json
from dataclasses import dataclass, field


@dataclass
class ModelConfig:
    vocab_size: int = 16384
    d_model: int = 256
    n_layers: int = 8
    layout: str = "RRRRRRRR"
    mlp_hidden: int | None = None  # default: about 8/3 * d_model, multiple of 32
    norm_eps: float = 1e-5
    tie_embeddings: bool = True
    init_std: float = 0.02

    # recurrent (Gated DeltaNet)
    rec_head_dim: int = 64
    rec_large_head_dim: int = 128
    rec_num_heads: int | None = None  # default: 0.75 * d_model / head_dim, as in fla
    rec_expand_v: float = 2.0
    conv_size: int = 4
    allow_neg_eigval: bool = False
    chunk_size: int = 64

    # attention
    attn_heads: int | None = None  # default: d_model // 64
    attn_kv_heads: int | None = None  # default: attn_heads (no GQA)
    attn_head_dim: int = 64
    rope_theta: float = 10000.0
    window: int = 1024  # W layers

    # C1: block-selection sparse attention
    sparse_block: int = 64
    sparse_topk: int = 8
    sparse_window: int = 256

    # C2: selective KV writes
    write_budget: float = 1 / 16  # target fraction of tokens written to the KV cache
    write_local_window: int = 64  # the most recent tokens are always visible
    write_gate_init_bias: float = 0.0
    write_hard: bool = True  # hard mask (train == inference); False = soft log-gate bias only
    # what the budget loss constrains: "hard" = the fraction of tokens actually written
    # (p > 0.5), with a straight-through gradient, relative to the budget; "mean" = the
    # mean gate value (the Stage 1 pilot setting, which let every p settle near the
    # budget, below 0.5, so nothing was written)
    write_budget_loss: str = "hard"

    # PM-2: a bounded persistent KV bank in every C2 ("S") layer. 0 = off. At the end of
    # each window the tokens the write gate wrote enter the bank; when it is full the slot
    # with the lowest usage (decayed attention mass) is replaced, ties to the oldest. Queries
    # read the bank by content (keys stored before RoPE) plus a learned per-head bias and a
    # per-head bias over log-spaced age buckets, in one softmax with the window's keys.
    bank_size: int = 0
    bank_scope: str = "doc"  # "doc": cleared at document starts; "repo": at repository changes; "session"
    bank_usage_decay: float = 0.99
    bank_age_buckets: int = 8
    bank_store_inputs: bool = False  # also keep each entry's layer input, to measure staleness

    # C3: attention on demand. Token t runs its query, attention and output projection
    # only if r_t = sigmoid(w.x_t + b) > route_threshold. The decision uses x_t alone, so it
    # is causal and identical in training and decoding. Keys and values are computed for
    # every token. route_budget is the target fraction of routed tokens, enforced in
    # training by a straight-through loss on the hard rate (not by the decision).
    route_budget: float = 0.5
    route_hard: bool = True  # False = soft warm-up: every query runs, output scaled by r
    route_threshold: float = 0.5
    route_init_bias: float = 2.0  # r = 0.88 at init: every query routed until the budget loss acts
    route_probe_frac: float = 1 / 32  # unrouted tokens also computed for router gradient (zero in forward)
    # "auto" = FlexAttention with a block mask on CUDA, "blocked" elsewhere;
    # "blocked" = query blocks attend only to keys up to their last position (skips work in eager);
    # "dense" = reference: every query computed, then masked (for tests only, saves nothing)
    route_backend: str = "auto"
    route_pack_multiple: int = 128  # flex backend: packed query length padded to a multiple of this
    route_block: int = 64  # query block size for the "blocked" backend

    aux_loss_weight: float = 0.01  # weight of the C2/C3 budget losses

    # Document isolation inside a window (stage 2, every newly trained run). True: key j is
    # visible to query i only if both belong to the same document, in every attention kind,
    # and recurrent state and convolution inputs are reset at document starts. Documents come
    # from doc_ids, else resets, else the eos_id tokens of input_ids (an eos token belongs to
    # the document it ends). False is the stage-1 pilot behaviour (no boundary handling).
    # Decoding (a cache) is one document per session and is not masked.
    doc_mask: bool = False
    eos_id: int | None = None
    # masked full attention: "auto" = FlexAttention on CUDA, SDPA with a boolean mask elsewhere
    attn_mask_backend: str = "auto"

    # kernels: "auto" uses flash-linear-attention on CUDA when installed
    kernel: str = "auto"

    def __post_init__(self):
        if len(self.layout) != self.n_layers:
            raise ValueError(f"layout {self.layout!r} has {len(self.layout)} layers, n_layers={self.n_layers}")
        bad = set(self.layout) - set("RLKAWNSQ")
        if bad:
            raise ValueError(f"unknown layer types {bad} in layout")
        if self.bank_scope not in ("doc", "repo", "session"):
            raise ValueError(f"bank_scope must be doc, repo or session, not {self.bank_scope!r}")
        if self.attn_mask_backend not in ("auto", "flex", "sdpa"):
            raise ValueError(f"attn_mask_backend must be auto, flex or sdpa, not {self.attn_mask_backend!r}")
        if self.mlp_hidden is None:
            self.mlp_hidden = _round(8 * self.d_model / 3, 32)
        if self.attn_heads is None:
            self.attn_heads = max(1, self.d_model // self.attn_head_dim)
        if self.attn_kv_heads is None:
            self.attn_kv_heads = self.attn_heads
        if self.rec_num_heads is None:
            self.rec_num_heads = max(1, round(0.75 * self.d_model / self.rec_head_dim))

    def to_dict(self):
        return dataclasses.asdict(self)

    def to_json(self):
        return json.dumps(self.to_dict(), indent=2)

    @classmethod
    def from_dict(cls, d):
        names = {f.name for f in dataclasses.fields(cls)}
        return cls(**{k: v for k, v in d.items() if k in names})

    # ---- memory accounting -------------------------------------------------
    def kv_cache_bytes(self, context: int, bytes_per_elem: int = 2, write_rate: float | None = None) -> int:
        """KV-cache bytes at a given context for batch size 1 (recurrent state excluded)."""
        per_tok = 2 * self.attn_kv_heads * self.attn_head_dim * bytes_per_elem
        total = 0
        for c in self.layout:
            if c in "AQN":
                total += per_tok * context
            elif c == "W":
                total += per_tok * min(context, self.window)
            elif c == "S":
                rate = self.write_budget if write_rate is None else write_rate
                total += per_tok * (int(context * rate) + min(context, self.write_local_window))
        return total

    def recurrent_state_bytes(self, bytes_per_elem: int = 4) -> int:
        total = 0
        for c in self.layout:
            if c in "RL":
                hk = self.rec_head_dim if c == "R" else self.rec_large_head_dim
                nh = self.rec_num_heads if c == "R" else max(1, self.rec_num_heads * self.rec_head_dim // hk)
                hv = int(hk * self.rec_expand_v)
                total += nh * hk * hv * bytes_per_elem
            elif c == "K":
                total += self.d_model * self.rec_head_dim * bytes_per_elem
        return total


def _round(x, m):
    return max(m, int(round(x / m)) * m)


# ---------------------------------------------------------------------------
# Sizes and variants
# ---------------------------------------------------------------------------

SIZES = {
    # name: (d_model, n_layers, vocab)
    "tiny": (128, 8, 4096),  # ~2.7M, unit tests and Mac smoke runs
    "mac": (256, 8, 8192),  # ~9M, largest sensible size to train on the M4
    "20m": (384, 8, 16384),  # stage 1 pilot: ~22M with embeddings, ~16M without
    # 16 layers rather than the usual 12, so that B2 (1 attention layer in 8) has exactly
    # half the attention layers of B1 (1 in 4) and the B2-vs-C2 equal-memory test is clean.
    "125m": (704, 16, 32768),  # stage 2
    "350m": (1024, 24, 32768),  # stage 3
}


def variant_layout(name: str, n_layers: int) -> str:
    n = n_layers
    every = {"B1": 4, "C1": 4, "C2": 4, "C3": 4, "B2": 8}
    if name == "T":
        return "A" * n
    if name == "A0":
        return "R" * n
    if name == "A1":
        # larger state in every 4th layer (the positions B1 would give to attention)
        return "".join("L" if (i + 1) % 4 == 0 else "R" for i in range(n))
    if name == "A0-rwkv7":
        return "K" * n
    if name in every:
        k = every[name]
        sym = {"B1": "A", "B2": "A", "C1": "N", "C2": "S", "C3": "Q"}[name]
        lay = "".join(sym if (i + 1) % k == 0 else "R" for i in range(n))
        if sym not in lay:  # very shallow model: put one attention layer last
            lay = lay[:-1] + sym
        return lay
    if name == "B3":
        # sliding-window attention every 4th layer, with one full-attention layer in the middle
        idx = [i for i in range(n) if (i + 1) % 4 == 0]
        mid = idx[len(idx) // 2] if idx else n - 1
        return "".join(("A" if i == mid else "W") if i in idx else "R" for i in range(n))
    raise ValueError(f"unknown variant {name!r}")


VARIANTS = ["T", "A0", "A1", "B1", "B2", "B3", "C1", "C2", "C3"]


def make_config(variant: str, size: str = "tiny", match_params: bool = True, **overrides) -> ModelConfig:
    d, n, vocab = SIZES[size]
    base = dict(d_model=d, n_layers=n, vocab_size=vocab)
    base.update({k: v for k, v in overrides.items() if k in ("d_model", "n_layers", "vocab_size")})
    rest = {k: v for k, v in overrides.items() if k not in ("d_model", "n_layers", "vocab_size")}
    lay = rest.pop("layout", None) or variant_layout(variant, base["n_layers"])
    cfg = ModelConfig(**base, layout=lay, **rest)
    if match_params and variant != "A0" and "mlp_hidden" not in overrides:
        ref = ModelConfig(**base, layout=variant_layout("A0", base["n_layers"]), **rest)
        cfg = match_mlp_to(cfg, count_params(ref))
    return cfg


def count_params(cfg: ModelConfig, non_embedding: bool = False) -> int:
    from .model import HybridLM  # local import to avoid a cycle

    import torch

    with torch.device("meta"):
        m = HybridLM(cfg)
    n = sum(p.numel() for p in m.parameters())
    if non_embedding:
        n -= m.embed.weight.numel()
    return n


def match_mlp_to(cfg: ModelConfig, target: int, multiple: int | None = None) -> ModelConfig:
    """Pick the MLP width that brings the parameter count closest to ``target``."""
    d = cfg.d_model
    multiple = multiple or (8 if d < 512 else 32)
    per_unit = 3 * d * cfg.n_layers  # SwiGLU: gate, up, down
    cur = count_params(cfg)
    h = cfg.mlp_hidden + (target - cur) / per_unit
    h = max(multiple, int(round(h / multiple)) * multiple)
    return dataclasses.replace(cfg, mlp_hidden=h)
