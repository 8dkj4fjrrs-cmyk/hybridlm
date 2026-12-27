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
def val_loss(model, data, seq_len, batch_size, n_batches, device):
    res = {}
    for name in ("text", "code"):
        ls = [model(x.to(device), labels=y.to(device))["loss"].item()
              for x, y in val_batches(data, name, seq_len, batch_size, n_batches)]
        if ls:
            res[name] = float(np.mean(ls))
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
    a = p.parse_args()

    device = pick_device(a.device)
    model = load_model(a.ckpt, device)
    suites = a.suites.split(",")
    res = {"window": a.window, "carry": not a.no_carry, "bank": not a.no_bank, "ckpt": a.ckpt, "layout": model.cfg.layout, "params": model.num_params(), "device": str(device)}
    amp = torch.autocast("cuda", dtype=torch.bfloat16) if device.type == "cuda" else torch.autocast("cpu", enabled=False)

    with amp:
        if "loss" in suites:
            res["val_loss"] = val_loss(model, a.data, a.seq_len, 8, 50, device)
            print("val_loss", res["val_loss"], flush=True)
        for s, fname in (("recall", "recall.jsonl"), ("identifier", "identifier.jsonl")):
            if s in suites:
                items = load_items(Path(a.data) / "evals" / fname)
                if a.limit:
                    items = items[: a.limit]
                res[s] = score_items(model, items, max_len=a.max_len, device=device, window=a.window,
                                     carry=not a.no_carry, banks=not a.no_bank)
                print(s, {k: v["exact"] for k, v in res[s].items() if "/" not in k}, flush=True)
        if a.lane_windows:
            from hybridlm.train import evaluate_lanes
            res["lane_loss"] = evaluate_lanes(model, a.data, {"text": 0.5, "code": 0.5}, a.seq_len, 8,
                                              a.lane_windows, device, carry=not a.no_carry, banks=not a.no_bank)
            print("lane_loss", res["lane_loss"], flush=True)
        if "synthetic" in suites:
            res["synthetic"] = [synthetic.evaluate(model, a.synthetic_task, int(L), model.cfg.vocab_size)
                                for L in a.synthetic_lens.split(",")]
            print("synthetic", res["synthetic"], flush=True)
    if "efficiency" in suites:
        prompt_fn = None
        if a.data:  # real code as the prompt, so C2's write rate is realistic
            meta = read_meta(a.data)
            code = np.memmap(Path(a.data) / "val_code.bin", dtype=np.dtype(meta["dtype"]), mode="r")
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
