"""Run the evaluation suite on a trained checkpoint and write one JSON file.

    python scripts/run_evals.py --ckpt runs/b1_125m/final.pt --data data/mix16k \
        --suites loss,recall,identifier,synthetic,efficiency --out runs/b1_125m/evals.json

Suites (the proposal's list):
    loss        validation loss on held-out text and held-out code
    recall      passkey (needle in a haystack), kv_code (multi-fact recall in code), copy_code
    identifier  identifier recall on real code: names and signatures defined far earlier
    synthetic   MQAR and state tracking (Dyck brackets, S5), only meaningful for models
                trained on those tasks; pass --synthetic-ckpt-task to pick one
    efficiency  training tokens/s, prefill and decode tokens/s at batch 1, KV bytes and
                peak memory at 4k, 16k, 64k (use on the GPU, and on the Mac with --device mps)
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from hybridlm.config import ModelConfig  # noqa: E402
from hybridlm.data import read_meta, val_batches  # noqa: E402
from hybridlm.evals import efficiency, synthetic  # noqa: E402
from hybridlm.evals.text_recall import load_items, score_items  # noqa: E402
from hybridlm.model import HybridLM  # noqa: E402
from hybridlm.train import pick_device  # noqa: E402


def load_model(path, device):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    cfg = ModelConfig.from_dict(ck["model_cfg"])
    m = HybridLM(cfg)
    m.load_state_dict(ck["model"])
    return m.to(device).eval()


@torch.no_grad()
def val_loss(model, data, seq_len, batch_size, n_batches, device, per_doc=None):
    """Mean loss on the fixed validation windows. per_doc: filled with {split: {doc: [nll
    sum, tokens]}}, documents numbered by the eos tokens before each target in the stream
    (the windows are consecutive from the start of val_<split>.bin)."""
    import torch.nn.functional as F

    eos = read_meta(data)["eos_id"]
    res = {}
    for name in ("text", "code"):
        tot, n, docs_seen = 0.0, 0, 0
        acc = per_doc.setdefault(name, {}) if per_doc is not None else None
        for x, y in val_batches(data, name, seq_len, batch_size, n_batches):
            logits = model(x.to(device))["logits"].float()
            nll = F.cross_entropy(logits.flatten(0, 1), y.to(device).flatten(), reduction="none").view(y.shape).cpu()
            tot += nll.sum().item()
            n += nll.numel()
            if acc is not None:
                # target y[t] belongs to the document of x[t]'s successor: count eos in the inputs
                xy = torch.cat([x, y[:, -1:]], 1)
                for row in range(xy.shape[0]):
                    doc = docs_seen + torch.cumsum((xy[row, :-1] == eos).long(), 0)  # doc of each target
                    docs_seen = int(doc[-1]) + int(xy[row, -1] == eos)
                    for dd in torch.unique(doc).tolist():
                        sel = doc == dd
                        e = acc.setdefault(int(dd), [0.0, 0])
                        e[0] += nll[row][sel].sum().item()
                        e[1] += int(sel.sum())
        if n:
            res[name] = tot / n
    return res


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ckpt", required=True)
    p.add_argument("--data")
    p.add_argument("--suites", default="loss,recall,identifier,efficiency")
    p.add_argument("--out")
    p.add_argument("--device", default="auto")
    p.add_argument("--seq-len", type=int, default=2048)
    p.add_argument("--max-len", type=int, default=16384 + 512, help="skip recall items longer than this")
    p.add_argument("--limit", type=int, default=0, help="score at most this many items per suite (debugging)")
    p.add_argument("--contexts", default="4096,16384,65536", help="efficiency contexts")
    p.add_argument("--synthetic-task", default="mqar")
    p.add_argument("--synthetic-lens", default="256,1024")
    p.add_argument("--window", type=int, default=0,
                   help="PM-1/PM-2: score recall items in consecutive windows of this many tokens")
    p.add_argument("--no-carry", action="store_true", help="with --window: zero the state at every window")
    p.add_argument("--no-bank", action="store_true", help="with --window: carry recurrent state but no KV bank")
    p.add_argument("--lane-windows", type=int, default=0,
                   help="also report validation loss on document lanes over this many windows")
    p.add_argument("--per-unit", action="store_true",
                   help="also save per-item recall records and per-document losses (for evals.stats)")
    a = p.parse_args()

    device = pick_device(a.device)
    model = load_model(a.ckpt, device)
    suites = a.suites.split(",")
    res = {"window": a.window, "carry": not a.no_carry, "bank": not a.no_bank, "ckpt": a.ckpt, "layout": model.cfg.layout, "params": model.num_params(), "device": str(device)}
    amp = torch.autocast("cuda", dtype=torch.bfloat16) if device.type == "cuda" else torch.autocast("cpu", enabled=False)

    with amp:
        if "loss" in suites:
            pd = {} if a.per_unit else None
            res["val_loss"] = val_loss(model, a.data, a.seq_len, 8, 50, device, per_doc=pd)
            if pd is not None:
                res["val_loss_per_doc"] = {k: {str(d): v for d, v in m.items()} for k, m in pd.items()}
            print("val_loss", res["val_loss"], flush=True)
        for s, fname in (("recall", "recall.jsonl"), ("identifier", "identifier.jsonl")):
            if s in suites:
                items = load_items(Path(a.data) / "evals" / fname)
                if a.limit:
                    items = items[: a.limit]
                recs = [] if a.per_unit else None
                res[s] = score_items(model, items, max_len=a.max_len, device=device, window=a.window,
                                     carry=not a.no_carry, banks=not a.no_bank, per_item=recs)
                if recs is not None:
                    res[s + "_items"] = recs
                print(s, {k: v["exact"] for k, v in res[s].items() if "/" not in k}, flush=True)
        if a.lane_windows:
            from hybridlm.train import evaluate_lanes
            pd = {} if a.per_unit else None
            res["lane_loss"] = evaluate_lanes(model, a.data, {"text": 0.5, "code": 0.5}, a.seq_len, 8,
                                              a.lane_windows, device, carry=not a.no_carry, banks=not a.no_bank,
                                              per_doc=pd)
            if pd is not None:
                res["lane_loss_per_doc"] = {k: {str(d): v for d, v in m.items()} for k, m in pd.items()}
            print("lane_loss", res["lane_loss"], flush=True)
        if "routing" in suites and "Q" in model.cfg.layout:
            from hybridlm.evals.routing import route_rate_by_document
            res["routing"] = route_rate_by_document(model, a.data, device=device, budget=model.cfg.route_budget)
            print("routing", {k: res["routing"][k] for k in ("n_docs", "mean", "p5", "p95", "in_bands")}, flush=True)
        if "synthetic" in suites:
            res["synthetic"] = [synthetic.evaluate(model, a.synthetic_task, int(L), model.cfg.vocab_size)
                                for L in a.synthetic_lens.split(",")]
            print("synthetic", res["synthetic"], flush=True)
    if "efficiency" in suites:
        prompt_fn = None
        if a.data:  # real code as the prompt, so C2's write rate is realistic
            meta = read_meta(a.data)
            from hybridlm.evals.text_recall import join_documents
            from hybridlm.tokenizer import load_tokenizer

            tspec = meta.get("tokenizer", "bytes")
            tok = load_tokenizer(Path(a.data) / tspec) if tspec != "bytes" else load_tokenizer(None)
            raw = np.memmap(Path(a.data) / "val_code.bin", dtype=np.dtype(meta["dtype"]), mode="r")
            # one document per session, as in the recall prompts: eos tokens become blank lines
            code = join_documents(raw[: 2 * max(int(c) for c in a.contexts.split(",")) + 1], meta["eos_id"],
                                  tok.encode("\n\n\n"))
            prompt_fn = lambda L: torch.from_numpy(code[:L].astype(np.int64))[None].to(device)  # noqa: E731
        ctx = [int(x) for x in a.contexts.split(",")]
        res["efficiency"] = efficiency.suite(model, contexts=ctx, prompt_fn=prompt_fn)
        print("efficiency", json.dumps(res["efficiency"], indent=1), flush=True)
    res["gate_stats"] = model.gate_stats()
    out = a.out or str(Path(a.ckpt).with_suffix(".evals.json"))
    Path(out).write_text(json.dumps(res, indent=2))
    print("wrote", out)


if __name__ == "__main__":
    main()
