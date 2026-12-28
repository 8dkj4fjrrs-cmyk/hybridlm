"""C3 route rate per validation document (manifest revision 3, E3).

1. The first ``n_docs`` validation code documents of at least ``min_len`` tokens, each cut to
   its first ``max_len`` tokens (the eos is not included).
2. One forward pass per document (eval mode, batch 1). For each routed layer l:
   rate(d, l) = tokens with r > threshold / tokens in d.
3. rate(d) = mean of rate(d, l) over the routed layers.
4. Reported: mean of rate(d) and its 5th and 95th percentiles (numpy's default, linear
   interpolation), and the same statistics per layer for information.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from ..data import TokenBin, doc_index, read_meta

BANDS = {"mean": (0.45, 0.55), "p5": (0.375, 0.625), "p95": (0.375, 0.625)}  # at route_budget 0.5


def route_decisions(model, x):
    """[n_routed_layers, T] bool routing decisions of one forward pass over x [1, T]."""
    layers = [b.mixer for b in model.blocks if b.kind == "Q"]
    rec = []
    hooks = [m.router.register_forward_hook(
        lambda mod, inp, out, m=m: rec.append(torch.sigmoid(out.float()).squeeze(-1)[0] > m.route_threshold))
        for m in layers]
    try:
        with torch.no_grad():
            model(x)
    finally:
        for h in hooks:
            h.remove()
    return torch.stack(rec)


def route_rate_by_document(model, data_dir, n_docs=256, min_len=2048, max_len=16384, device=None, budget=0.5):
    device = device or next(model.parameters()).device
    meta = read_meta(data_dir)
    b = TokenBin(Path(data_dir) / "val_code.bin", np.dtype(meta["dtype"]))
    starts, lens = doc_index(b, meta["eos_id"])
    was = model.training
    model.eval()
    rates = []
    for s0, n in zip(starts, lens):
        if n - 1 < min_len:  # length without the eos
            continue
        L = min(int(n) - 1, max_len)
        x = torch.from_numpy(np.asarray(b.data[int(s0):int(s0) + L]).astype(np.int64))[None].to(device)
        rates.append(route_decisions(model, x).float().mean(1).cpu().numpy())  # [layers]
        if len(rates) == n_docs:
            break
    model.train(was)
    r = np.stack(rates)  # [docs, layers]
    per_doc = r.mean(1)
    scale = budget / 0.5
    bands = {k: (lo * scale, hi * scale) for k, (lo, hi) in BANDS.items()}
    out = {"n_docs": int(r.shape[0]), "mean": float(per_doc.mean()), "p5": float(np.percentile(per_doc, 5)),
           "p95": float(np.percentile(per_doc, 95)),
           "per_layer": [{"mean": float(c.mean()), "p5": float(np.percentile(c, 5)), "p95": float(np.percentile(c, 95))}
                         for c in r.T],
           "bands": bands}
    out["in_bands"] = all(bands[k][0] <= out[k] <= bands[k][1] for k in bands)
    return out
