"""Build the fixed recall item sets for a data directory, once per tokenizer.

    python scripts/build_eval_sets.py --data data/mix16k

Writes <data>/evals/recall.jsonl (passkey, kv_code, copy_code) and
<data>/evals/identifier.jsonl. Every variant is then scored on identical prompts.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from hybridlm.data import read_meta  # noqa: E402
from hybridlm.evals.identifier import build_identifier_items, load_files  # noqa: E402
from hybridlm.evals.text_recall import build_suite, save_items  # noqa: E402
from hybridlm.tokenizer import load_tokenizer  # noqa: E402


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True)
    p.add_argument("--n", type=int, default=50, help="items per cell")
    p.add_argument("--contexts", default="1024,4096,16384")
    p.add_argument("--distances", default="512,2048,4096,16384")
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()
    d = Path(a.data)
    meta = read_meta(d)
    tok = load_tokenizer(d / meta["tokenizer"]) if meta["tokenizer"] != "bytes" else load_tokenizer(None)
    dt = np.dtype(meta["dtype"])
    text_ids = np.memmap(d / "val_text.bin", dtype=dt, mode="r")
    code_ids = np.memmap(d / "val_code.bin", dtype=dt, mode="r")
    contexts = [int(x) for x in a.contexts.split(",")]
    items = build_suite(tok, text_ids, code_ids, seed=a.seed, n=a.n, contexts=contexts)
    save_items(items, d / "evals" / "recall.jsonl")
    print(f"recall items: {len(items)}")
    files = load_files(d / "val_code_files.jsonl")
    dists = [int(x) for x in a.distances.split(",")]
    ident = build_identifier_items(tok, files, code_ids, distances=dists, n_per=a.n * 2, seed=a.seed)
    save_items(ident, d / "evals" / "identifier.jsonl")
    from collections import Counter

    print("identifier items:", dict(Counter((i["mode"], i["distance"]) for i in ident)))


if __name__ == "__main__":
    main()
