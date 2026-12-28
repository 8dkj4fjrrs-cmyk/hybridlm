"""How much cross-document context a training window holds (manifest revision 3, S0).

For each loader ("random": the pilot's random windows; "lanes": document lanes), over
n windows of the training split:
  windows_with_boundary   fraction of windows that contain a document start after token 0
  tokens_after_boundary   fraction of tokens whose document started inside their window
                          (the tokens whose causal context includes another document)
  cross_doc_key_frac      mean over tokens of (causally visible keys from another document)
                          / (causally visible keys): what unmasked attention could read
                          from other documents. 0 with doc_mask, by construction.
Also, per validation split: tokens at document offset >= 2048 and >= 8192, and documents of
at least 16384 tokens (how much of the data the long-context metrics rest on).

    python scripts/boundary_stats.py --data data/mix16k --windows 2000 --out boundary.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from hybridlm.data import LaneLoader, MixedLoader, TokenBin, doc_index, read_meta


def window_stats(x: torch.Tensor, resets: torch.Tensor):
    """x [B, T], resets [B, T] (True at a document's first token)."""
    B, T = x.shape
    r = resets.clone()
    r[:, 0] = False  # the window's first token: its document started at or before it
    seg = r.long().cumsum(1)
    pos = torch.arange(T).expand(B, T)
    # start of each token's document inside the window (0 if it started before)
    start = torch.where(r, pos, torch.zeros_like(pos))
    start = torch.cummax(start, 1).values
    visible = pos + 1
    other = start  # keys before the document's start
    return {"windows_with_boundary": float((r.any(1)).float().mean()),
            "tokens_after_boundary": float((seg > 0).float().mean()),
            "cross_doc_key_frac": float((other.float() / visible.float()).mean())}


def resets_from_eos(x, eos):
    r = torch.zeros_like(x, dtype=torch.bool)
    r[:, 1:] = x[:, :-1] == eos
    return r


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True)
    p.add_argument("--windows", type=int, default=2000)
    p.add_argument("--seq-len", type=int, default=2048)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--out")
    a = p.parse_args()
    meta = read_meta(a.data)
    eos = meta["eos_id"]
    mix = {"text": 0.5, "code": 0.5}
    res = {}
    steps = max(1, a.windows // a.batch_size)
    acc = []
    ml = MixedLoader(a.data, "train", mix, a.seq_len, a.batch_size, seed=0)
    for s in range(steps):
        x, _ = ml.get(s)
        acc.append(window_stats(x, resets_from_eos(x, eos)))
    res["random"] = {k: float(np.mean([d[k] for d in acc])) for k in acc[0]}
    acc = []
    ll = LaneLoader(a.data, "train", mix, a.seq_len, a.batch_size, 1, seed=0)
    for s in range(steps):
        b = ll.get(s, 0)
        acc.append(window_stats(b["x"], b["resets"]))
    res["lanes"] = {k: float(np.mean([d[k] for d in acc])) for k in acc[0]}
    res["windows"] = steps * a.batch_size
    for name in ("code", "text"):
        b = TokenBin(Path(a.data) / f"val_{name}.bin", np.dtype(meta["dtype"]))
        _, lens = doc_index(b, eos)
        lens = lens.astype(np.int64)
        res[f"val_{name}"] = {"tokens": int(lens.sum()), "docs": int(lens.size),
                              "tokens_at_offset_ge_2048": int(np.clip(lens - 2048, 0, None).sum()),
                              "tokens_at_offset_ge_8192": int(np.clip(lens - 8192, 0, None).sum()),
                              "docs_ge_16384": int((lens >= 16384).sum())}
    print(json.dumps(res, indent=1))
    if a.out:
        Path(a.out).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
