"""Training data: pre-tokenised binary shards mixed by weight, or synthetic tasks.

Data directory layout (written by scripts/prepare_data.py):

    meta.json            tokenizer path, vocab size, dtype, eos id, sources, token counts
    train_text.bin       uint16/uint32 token stream, documents separated by eos
    val_text.bin
    train_code.bin
    val_code.bin
    val_code_files.jsonl held-out raw source files, for identifier-recall evals

Sampling is stateless: batch ``step`` is drawn from a generator seeded with
(seed, step), so a resumed run sees exactly the batches it would have seen.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch


class TokenBin:
    def __init__(self, path, dtype):
        self.path = Path(path)
        self.data = np.memmap(self.path, dtype=dtype, mode="r")

    def __len__(self):
        return len(self.data)

    def window(self, start, length):
        return torch.from_numpy(self.data[start:start + length].astype(np.int64))

    def sample(self, rng, n, length):
        starts = rng.integers(0, len(self.data) - length - 1, size=n)
        return torch.stack([self.window(s, length + 1) for s in starts])


def read_meta(data_dir):
    return json.loads((Path(data_dir) / "meta.json").read_text())


class MixedLoader:
    """Random windows from several token streams, mixed by weight (e.g. text 0.5, code 0.5)."""

    def __init__(self, data_dir, split: str, weights: dict[str, float], seq_len: int, batch_size: int, seed: int = 0):
        meta = read_meta(data_dir)
        dtype = np.dtype(meta["dtype"])
        self.bins = {name: TokenBin(Path(data_dir) / f"{split}_{name}.bin", dtype) for name in weights}
        names = list(weights)
        p = np.array([weights[n] for n in names], dtype=float)
        self.names, self.p = names, p / p.sum()
        self.seq_len, self.batch_size, self.seed = seq_len, batch_size, seed
        self.split = split

    def get(self, step: int):
        rng = np.random.default_rng([self.seed, step, 0 if self.split == "train" else 1])
        src = rng.choice(len(self.names), size=self.batch_size, p=self.p)
        rows = []
        for i in range(len(self.names)):
            n = int((src == i).sum())
            if n:
                rows.append(self.bins[self.names[i]].sample(rng, n, self.seq_len))
        xy = torch.cat(rows)[torch.from_numpy(rng.permutation(self.batch_size))]
        return xy[:, :-1].contiguous(), xy[:, 1:].contiguous()


class SyntheticLoader:
    """Batches from a synthetic task in hybridlm.evals.synthetic (for small recall models)."""

    def __init__(self, task: str, seq_len: int, batch_size: int, vocab_size: int, seed: int = 0, **task_kwargs):
        from .evals.synthetic import TASKS

        self.fn = TASKS[task]
        self.seq_len, self.batch_size, self.vocab_size = seq_len, batch_size, vocab_size
        self.seed, self.kw = seed, task_kwargs

    def get(self, step: int, split: str = "train"):
        rng = np.random.default_rng([self.seed, step, 0 if split == "train" else 1])
        return self.fn(rng, self.batch_size, self.seq_len, self.vocab_size, **self.kw)


def val_batches(data_dir, name: str, seq_len: int, batch_size: int, n_batches: int):
    """Fixed, non-overlapping validation windows from the start of val_<name>.bin."""
    meta = read_meta(data_dir)
    b = TokenBin(Path(data_dir) / f"val_{name}.bin", np.dtype(meta["dtype"]))
    total = len(b) // (seq_len + 1)
    n = min(n_batches * batch_size, total)
    for i in range(0, n - batch_size + 1, batch_size):
        xy = torch.stack([b.window((i + j) * (seq_len + 1), seq_len + 1) for j in range(batch_size)])
        yield xy[:, :-1], xy[:, 1:]
