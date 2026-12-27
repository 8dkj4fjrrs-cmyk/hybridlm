"""How stale do PM-2 bank entries get as the weights change during training?

Trains a small C2 + bank model on document-contiguous lanes (PM-1 loader, carried state)
and, every --every steps, measures for the entries in the bank how far each stored key and
value is from what the current weights compute from the same stored layer input, grouped by
age bucket (1, 2, 3-4, 5-8, ... windows). Each lane advances one window per optimizer step,
so an entry of age a was written a optimizer steps ago.

At inference the weights are fixed, so a bank is never stale there (and load_banks refuses
a bank written by other weights). Staleness is a training-time effect: in training, the
model reads keys made by older weights, which it never does at inference.

Synthetic data by default (documents that repeat their own identifiers), so it runs on CPU
in minutes. --data takes a prepared data dir instead.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from hybridlm import memory  # noqa: E402
from hybridlm.config import make_config  # noqa: E402
from hybridlm.data import LaneLoader  # noqa: E402
from hybridlm.model import HybridLM  # noqa: E402
from hybridlm.train import lr_at, param_groups, TrainConfig  # noqa: E402


def synthetic_docs(path: Path, n_docs=400, vocab=2048, eos=2, seed=0, min_len=300, max_len=1500):
    """Documents of Zipf-distributed filler with 16 document-specific identifiers repeated
    throughout, so that reading earlier windows of the same document helps."""
    rng = np.random.default_rng(seed)
    path.mkdir(parents=True, exist_ok=True)
    zipf = 1 / np.arange(1, vocab - 100 + 1)
    zipf /= zipf.sum()
    splits = {}
    for split, nd in (("train", n_docs), ("val", 20)):
        docs = []
        for _ in range(nd):
            L = int(rng.integers(min_len, max_len))
            d = rng.choice(np.arange(100, vocab), size=L, p=zipf)
            ids = rng.integers(3, 100, size=16)
            at = rng.random(L) < 0.15
            d[at] = rng.choice(ids, size=int(at.sum()))
            docs.append(np.append(d, eos))
        arr = np.concatenate(docs).astype(np.uint16)
        arr.tofile(path / f"{split}_code.bin")
        splits.setdefault("code", {})[f"{split}_tokens"] = int(arr.size)
    (path / "meta.json").write_text(json.dumps({"vocab_size": vocab, "eos_id": eos, "dtype": "uint16",
                                                "splits": splits}))
    return path


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default=None)
    ap.add_argument("--size", default="tiny")
    ap.add_argument("--seq-len", type=int, default=64)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--bank-size", type=int, default=128)
    ap.add_argument("--steps", type=int, default=400)
    ap.add_argument("--every", type=int, default=25)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--warmup", type=int, default=40)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="runs/staleness.json")
    a = ap.parse_args()
    torch.manual_seed(a.seed)
    data = Path(a.data) if a.data else synthetic_docs(Path(a.out).with_suffix("") / "data")
    meta = json.loads((data / "meta.json").read_text())
    cfg = make_config("C2", a.size, vocab_size=meta["vocab_size"], bank_size=a.bank_size, bank_scope="doc",
                      bank_store_inputs=True, write_budget=0.25)
    model = HybridLM(cfg).train()
    tc = TrainConfig(lr=a.lr, warmup_steps=a.warmup, steps=a.steps)
    opt = torch.optim.AdamW(param_groups(model, tc.weight_decay), lr=a.lr, betas=(tc.beta1, tc.beta2))
    loader = LaneLoader(data, "train", {n: 1.0 for n in meta["splits"]}, a.seq_len, a.batch_size, seed=a.seed)
    st, last_doc, records = model.new_state(), None, []
    for step in range(a.steps):
        for g in opt.param_groups:
            g["lr"] = lr_at(step, tc, a.steps)
        b = loader.get(step)
        if last_doc is not None:
            bad = ~(b["resets"][:, 0] | (b["doc_first"] == last_doc))
            assert not bad.any()
        o = model(b["x"], labels=b["y"], state=st, resets=b["resets"], doc_ids=b["doc_ids"])
        o["total"].backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        opt.zero_grad(set_to_none=True)
        st, last_doc = model.detach_state(st), b["doc_last"]
        if (step + 1) % a.every == 0:
            rec = {"step": step + 1, "loss": o["loss"].item(), "staleness": memory.staleness(model, st),
                   "gates": model.gate_stats()}
            records.append(rec)
            worst = {L: {k: round(v["k_cos"], 4) for k, v in r.items()} for L, r in rec["staleness"].items()}
            print(f"step {step + 1} loss {rec['loss']:.3f} k_cos by age bucket {worst}", flush=True)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps({"args": vars(a), "records": records}, indent=1))


if __name__ == "__main__":
    main()
