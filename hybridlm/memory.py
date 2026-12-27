"""PM-2: a bounded persistent KV bank for the selective (C2) attention layers.

Each C2 layer keeps, per batch row (a training lane, or one decoding session), m slots. A
slot holds a key (before RoPE) and a value, the write-gate value p at write time, a usage
score, an age in windows, a write sequence number and document / repository tags. The bank
lives in the layer's entry of the model state (``HybridLM.new_state``), next to PM-1's
recurrent state, as flat tensors named ``bank_*``:

    bank_k, bank_v    [B, n_kv_heads, m, head_dim]   keys before RoPE, values
    bank_p            [B, m]  write-gate value when written
    bank_usage        [B, m]  fp32, decayed attention mass received
    bank_age          [B, m]  windows since written (1 = written in the previous window)
    bank_seq          [B, m]  write order (larger = newer); breaks usage ties
    bank_doc, bank_repo [B, m] scope tags
    bank_valid        [B, m]  bool
    bank_counter      [B]     writes so far (for bank_seq)
    bank_cur_doc      [B]     running document counter, used when no doc ids are given
    bank_h            [B, m, d] (only with bank_store_inputs) the layer input at write time,
                      kept to measure how stale stored keys become as weights change.
                      DIAGNOSTIC ONLY: no inference path reads it, it is not part of the
                      inference bank, and save_banks leaves it out unless asked.

Memory accounting (manifest revision 3, section 6): ``bank_memory`` counts the inference
bank (every bank_* tensor but bank_h) and the diagnostic bytes separately;
``commit_buffer_bytes`` counts what a decoding session holds until ``end_session``.

Bank tensors never require gradients. All updates happen under no_grad at the end of a
window (training) or of a session (decoding), so a window always reads the bank as it was
when the window started.
"""
from __future__ import annotations

import hashlib
import math

import torch

SCOPES = ("doc", "repo", "session")
FORMAT = "hybridlm-bank/1"


DIAGNOSTIC_KEYS = ("bank_h",)


def bank_keys(bank: dict, diagnostics: bool = True):
    """The bank tensors in a state entry; diagnostics=False: the inference bank only."""
    return [k for k in bank if k.startswith("bank_") and (diagnostics or k not in DIAGNOSTIC_KEYS)]


def _nbytes(t) -> int:
    return t.numel() * t.element_size() if torch.is_tensor(t) else 0


def bank_memory(state) -> dict:
    """Bytes of every persistent bank tensor in a state (all layers, all rows): the inference
    bank (keys, values and all metadata) and, separately, the diagnostic-only inputs."""
    inf, diag, per_layer = 0, 0, {}
    for i, st in enumerate(state):
        if st is None or "bank_k" not in st:
            continue
        a = sum(_nbytes(st[k]) for k in bank_keys(st, diagnostics=False))
        b = sum(_nbytes(st[k]) for k in DIAGNOSTIC_KEYS if k in st)
        per_layer[i] = {"inference_bytes": a, "diagnostic_bytes": b}
        inf, diag = inf + a, diag + b
    return {"inference_bytes": inf, "diagnostic_bytes": diag, "layers": per_layer}


# entries of a C2 decode cache that C2 without a bank holds too (its KV cache)
_C2_CACHE_KEYS = ("k", "v", "bias", "written", "pos", "n", "n_written", "bank")


def commit_buffer_bytes(cache) -> int:
    """Bytes a PM-2 decoding session holds for the end-of-session commit, beyond C2's own KV
    cache and the bank itself: pre-RoPE keys, gate decisions, attention mass, tags and (with
    bank_store_inputs) inputs. It grows with the session; read it at the end for its peak."""
    total = 0
    for c in cache:
        if "bank" not in c:
            continue
        total += sum(_nbytes(v) for k, v in c.items() if k not in _C2_CACHE_KEYS)
    return total


def ensure_bank(bank: dict, B: int, m: int, nkv: int, hd: int, device, dtype, d_inputs: int | None = None):
    """Allocate an empty bank in place if the state dict has none yet."""
    if "bank_k" in bank:
        assert bank["bank_k"].shape[0] == B and bank["bank_k"].shape[2] == m, "bank shape does not match the batch"
        return bank
    z = lambda *s, dt=torch.long: torch.zeros(*s, dtype=dt, device=device)
    bank.update(
        bank_k=torch.zeros(B, nkv, m, hd, dtype=dtype, device=device),
        bank_v=torch.zeros(B, nkv, m, hd, dtype=dtype, device=device),
        bank_p=z(B, m, dt=torch.float32), bank_usage=z(B, m, dt=torch.float32),
        bank_age=z(B, m), bank_seq=z(B, m), bank_doc=z(B, m), bank_repo=z(B, m),
        bank_valid=z(B, m, dt=torch.bool), bank_counter=z(B), bank_cur_doc=z(B))
    if d_inputs:
        bank["bank_h"] = torch.zeros(B, m, d_inputs, dtype=dtype, device=device)
    return bank


def age_bucket(age: torch.Tensor, n_buckets: int = 8) -> torch.Tensor:
    """Log-spaced buckets over the age in windows: 1, 2, 3-4, 5-8, ..., and the last one open."""
    a = age.clamp_min(1).float()
    return torch.ceil(torch.log2(a)).long().clamp(0, n_buckets - 1)


def token_tags(bank: dict, B: int, T: int, device, resets=None, doc_ids=None, repo_ids=None):
    """Document and repository tag of every token of the window, [B, T] each.

    Without explicit doc ids, documents are numbered by a per-row counter that a reset
    advances, so entries written before a reset never match tokens after it."""
    if doc_ids is None:
        inc = resets.long().cumsum(1) if resets is not None else torch.zeros(B, T, dtype=torch.long, device=device)
        doc_ids = bank["bank_cur_doc"][:, None] + inc
    if repo_ids is None:
        repo_ids = torch.zeros(B, T, dtype=torch.long, device=device)
    return doc_ids.long(), repo_ids.long()


def visibility(bank: dict, doc_tok, repo_tok, scope: str) -> torch.Tensor:
    """[B, T, m] bool: which bank slots each query may read. Entries of another document
    (scope doc) or repository (scope repo) are masked from the first token that changes it."""
    vis = bank["bank_valid"][:, None, :]
    if scope == "doc":
        vis = vis & (bank["bank_doc"][:, None, :] == doc_tok[:, :, None])
    elif scope == "repo":
        vis = vis & (bank["bank_repo"][:, None, :] == repo_tok[:, :, None])
    return vis.expand(-1, doc_tok.shape[1], -1)


@torch.no_grad()
def commit(bank: dict, mass_bank, cand: dict, last_doc, last_repo, scope: str, decay: float,
           n_tokens: int | None = None):
    """End-of-window update, in place.

    1. Usage of the existing slots: decay * usage + attention mass received in this window.
    2. Slots whose tag no longer matches the window's last token are removed (doc / repo scope).
    3. Every candidate (a token the gate wrote, p > 0.5, in scope) enters; if there are more
       than m, the m most recent. A new entry starts with the attention mass it received
       inside its own window as its usage.
    4. When the bank is full, the slots replaced are those with the lowest usage, ties going
       to the oldest (smallest write sequence number).
    5. Every kept slot's age goes up by one window.

    cand: k, v [B, nkv, T, hd]; p, mass [B, T]; valid [B, T] bool; doc, repo [B, T];
    optionally h [B, T, d], and pos [T], each candidate's position in the window (default
    0..T-1) with n_tokens the window's length (default T); write sequence numbers come from
    these, so a decoding session and a training window over the same tokens agree.
    """
    valid = bank["bank_valid"].clone()
    B, m = valid.shape
    T = cand["valid"].shape[1]
    dev = valid.device
    usage = torch.where(valid, bank["bank_usage"] * decay + mass_bank.float(), torch.zeros_like(bank["bank_usage"]))
    cval = cand["valid"].clone()
    if scope == "doc":
        valid &= bank["bank_doc"] == last_doc[:, None]
        cval &= cand["doc"] == last_doc[:, None]
    elif scope == "repo":
        valid &= bank["bank_repo"] == last_repo[:, None]
        cval &= cand["repo"] == last_repo[:, None]
    from_end = cval.flip(1).long().cumsum(1).flip(1)  # candidates at or after t
    cval &= from_end <= m

    cpos = cand.get("pos", torch.arange(T, device=dev))
    n_tokens = T if n_tokens is None else n_tokens
    seq_new = bank["bank_counter"][:, None] + cpos.to(dev).long()[None] + 1
    group = torch.cat([valid.long(), 2 * cval.long()], 1)  # new entries first, then old, then empty
    use = torch.cat([usage, torch.zeros(B, T, device=dev)], 1)
    seq = torch.cat([bank["bank_seq"], seq_new], 1)
    # lexicographic, descending: group, then usage, then newest first
    order = torch.argsort(seq, dim=1, descending=True, stable=True)
    order = order.gather(1, torch.argsort(use.gather(1, order), dim=1, descending=True, stable=True))
    order = order.gather(1, torch.argsort(group.gather(1, order), dim=1, descending=True, stable=True))
    sel = order[:, :m]  # [B, m]

    def pick(old, new, dim=1):
        both = torch.cat([old, new.to(old.dtype)], dim)
        shape = [1] * both.dim()
        shape[0], shape[dim] = B, m
        idx = sel.view(B, *([1] * (dim - 1)), m, *([1] * (both.dim() - dim - 1)))
        out_shape = list(both.shape)
        out_shape[dim] = m
        return both.gather(dim, idx.expand(*out_shape))

    keep = group.gather(1, sel) > 0
    fresh = group.gather(1, sel) == 2
    kf = keep.float()
    bank["bank_k"] = pick(bank["bank_k"], cand["k"], 2) * keep[:, None, :, None].to(bank["bank_k"].dtype)
    bank["bank_v"] = pick(bank["bank_v"], cand["v"], 2) * keep[:, None, :, None].to(bank["bank_v"].dtype)
    bank["bank_p"] = pick(bank["bank_p"], cand["p"]) * kf
    bank["bank_usage"] = torch.cat([usage, cand["mass"].float()], 1).gather(1, sel) * kf
    bank["bank_age"] = torch.where(keep, torch.where(fresh, 0, bank["bank_age"].gather(1, sel.clamp_max(m - 1))) + 1, 0)
    bank["bank_seq"] = torch.where(keep, seq.gather(1, sel), 0)
    bank["bank_doc"] = torch.where(keep, pick(bank["bank_doc"], cand["doc"]), 0)
    bank["bank_repo"] = torch.where(keep, pick(bank["bank_repo"], cand["repo"]), 0)
    bank["bank_valid"] = keep
    bank["bank_counter"] = bank["bank_counter"] + n_tokens
    bank["bank_cur_doc"] = last_doc.clone()
    if "bank_h" in bank and "h" in cand:
        bank["bank_h"] = pick(bank["bank_h"], cand["h"]) * keep[:, :, None].to(bank["bank_h"].dtype)
    return bank


# ----------------------------------------------------------------------------
# saving and loading
def model_fingerprint(model) -> str:
    """sha256 over the model config and every parameter and buffer, bit for bit."""
    h = hashlib.sha256(model.cfg.to_json().encode())
    for name, t in sorted(model.state_dict().items()):
        h.update(name.encode())
        t = t.detach().cpu().contiguous().reshape(-1)
        h.update(str(t.dtype).encode())
        h.update(t.view(torch.uint8).numpy().tobytes())
    return h.hexdigest()


def save_banks(model, state, path, row: int = 0, diagnostics: bool = False):
    """Save the inference bank of one batch row (a session) with the model's fingerprint:
    keys, values and all metadata. diagnostics=True also saves bank_h (staleness inputs),
    which inference never reads; keep such a file apart from the inference bank."""
    layers = {}
    for i, (blk, st) in enumerate(zip(model.blocks, state)):
        if st is not None and "bank_k" in st:
            layers[i] = {k: st[k][row:row + 1].detach().cpu().clone() for k in bank_keys(st, diagnostics)}
    torch.save({"format": FORMAT, "fingerprint": model_fingerprint(model), "scope": model.cfg.bank_scope,
                "bank_size": model.cfg.bank_size, "diagnostics": diagnostics, "layers": layers}, path)


def load_banks(model, path, device=None):
    """A new model state holding the saved banks (recurrent state empty). Refuses a file
    written by a model with another config or other weights."""
    ck = torch.load(path, map_location="cpu", weights_only=True)
    if ck.get("format") != FORMAT:
        raise ValueError(f"{path} is not a {FORMAT} file")
    if ck["fingerprint"] != model_fingerprint(model):
        raise ValueError(f"{path} was saved from a model with a different config or weights; "
                         "a bank written by other weights is meaningless to this model")
    if ck["scope"] != model.cfg.bank_scope or ck["bank_size"] != model.cfg.bank_size:
        raise ValueError(f"{path} has scope {ck['scope']} and size {ck['bank_size']}, the model "
                         f"{model.cfg.bank_scope} and {model.cfg.bank_size}")
    dev = device or next(model.parameters()).device
    state = model.new_state()
    for i, d in ck["layers"].items():
        state[int(i)].update({k: v.to(dev) for k, v in d.items()})
    return state


# ----------------------------------------------------------------------------
@torch.no_grad()
def staleness(model, state) -> dict:
    """How far stored keys and values have drifted from what the current weights would
    compute from the same layer input. Needs bank_store_inputs=True. Per C2 layer and age
    bucket: mean cosine similarity and mean relative L2 error of keys and values, and the RMS
    change of content logits caused by the stale key, relative to the logits' spread.

    This measures the projections only: the stored layer input is itself from older weights
    (the layers below have moved too), which this does not capture."""
    out = {}
    for i, (blk, st) in enumerate(zip(model.blocks, state)):
        if st is None or "bank_h" not in st:
            continue
        att = blk.mixer
        valid = st["bank_valid"]
        if not valid.any():
            continue
        h = st["bank_h"].to(att.k_proj.weight.dtype)  # [B, m, d]
        B, m, _ = h.shape
        k_now = att.k_proj(h).view(B, m, att.nkv, att.hd).transpose(1, 2).float()
        v_now = att.v_proj(h).view(B, m, att.nkv, att.hd).transpose(1, 2).float()
        bucket = age_bucket(st["bank_age"], model.cfg.bank_age_buckets)
        # logit drift: how much a stale key moves the content logit of realistic queries (the
        # queries the stored inputs themselves make), relative to the spread of those logits
        q = att.q_proj(h).view(B, m, att.nh, att.hd).transpose(1, 2).float()  # [B, H, m, hd]
        q = q[:, :: att.nh // att.nkv] if att.nh != att.nkv else q
        s = 1 / math.sqrt(att.hd)
        lg_now = (q @ k_now.transpose(-1, -2)) * s  # [B, H, m(queries), m(keys)]
        lg_old = (q @ st["bank_k"].float().transpose(-1, -2)) * s
        pair = valid[:, None, :, None] & valid[:, None, None, :]
        spread = lg_now[pair.expand_as(lg_now)].std().clamp_min(1e-8)
        drift = ((lg_old - lg_now).pow(2) * pair).sum((1, 2)) / pair.sum((1, 2)).clamp_min(1) / q.shape[1]
        drift = drift.sqrt() / spread  # [B, m keys]
        rec = {}
        for name, old, now in (("k", st["bank_k"].float(), k_now), ("v", st["bank_v"].float(), v_now)):
            cos = torch.nn.functional.cosine_similarity(old, now, dim=-1).mean(1)  # [B, m]
            rel = ((old - now).norm(dim=-1) / now.norm(dim=-1).clamp_min(1e-8)).mean(1)
            for b in range(model.cfg.bank_age_buckets):
                sel = valid & (bucket == b)
                if sel.any():
                    rec.setdefault(b, {})[f"{name}_cos"] = cos[sel].mean().item()
                    rec[b][f"{name}_rel_err"] = rel[sel].mean().item()
                    rec[b]["n"] = int(sel.sum())
                    rec[b]["logit_drift"] = drift[sel].mean().item()
        out[f"L{i}"] = rec
    return out
