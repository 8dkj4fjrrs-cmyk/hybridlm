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


def doc_index(bin_: TokenBin, eos_id: int, chunk: int = 1 << 26):
    """Start offsets and lengths of the documents in a token stream. Each document ends with
    (and includes) an eos token; tokens after the last eos are not a complete document."""
    ends = []
    for i in range(0, len(bin_), chunk):
        ends.append(np.flatnonzero(np.asarray(bin_.data[i:i + chunk]) == eos_id) + i + 1)
    ends = np.concatenate(ends) if ends else np.zeros(0, dtype=np.int64)
    starts = np.concatenate([[0], ends[:-1]]).astype(np.int64)
    return starts, (ends - starts).astype(np.int64)


class LaneLoader:
    """PM-1: document-contiguous lanes, so recurrent state can be carried across windows.

    There are batch_size x grad_accum lanes. Micro-batch ``micro`` of every step always uses
    lanes micro*B .. micro*B + B - 1, and row i of that micro-batch is always the same lane.
    Each lane owns a fixed share of one source's documents (sources split by the mix weights)
    and reads them as one stream: documents in an order reshuffled every epoch, read whole and
    in order, never started in the middle. Window ``step`` of a lane is stream[step*T :
    step*T + T + 1], so consecutive steps continue each other exactly, and the loader is
    stateless: a resumed run sees exactly the windows it would have seen.

    get() returns x, y [B, T], resets [B, T] (True at the first token of each document),
    doc_ids [B, T] (the document of every input token, for PM-2's bank scope),
    doc_first [B] (document of x[:, 0]) and doc_last [B] (document of x[:, -1]). Document ids
    are global: source index * 2**40 + document number.
    """

    def __init__(self, data_dir, split: str, weights: dict[str, float], seq_len: int, batch_size: int,
                 grad_accum: int = 1, seed: int = 0):
        meta = read_meta(data_dir)
        dtype = np.dtype(meta["dtype"])
        eos = meta["eos_id"]
        self.names = [n for n in weights if weights[n] > 0]
        self.bins = {n: TokenBin(Path(data_dir) / f"{split}_{n}.bin", dtype) for n in self.names}
        self.seq_len, self.batch_size, self.grad_accum, self.seed = seq_len, batch_size, grad_accum, seed
        self.split_key = 0 if split == "train" else 1
        n_lanes = batch_size * grad_accum
        p = np.array([weights[n] for n in self.names], dtype=float)
        raw = p / p.sum() * n_lanes
        count = np.floor(raw).astype(int)
        for i in np.argsort(-(raw - count))[: n_lanes - count.sum()]:  # largest remainder
            count[i] += 1
        lane_src = np.repeat(np.arange(len(self.names)), count)
        lane_src = lane_src[np.random.default_rng([seed, self.split_key, 1]).permutation(n_lanes)]
        self.lane_src = lane_src
        self.docs = {}
        self.lanes = []  # per lane: (source index, doc numbers, doc starts, doc lengths, total)
        for si, n in enumerate(self.names):
            starts, lens = doc_index(self.bins[n], eos)
            assert len(starts) > 0, f"no complete documents in {split}_{n}.bin"
            self.docs[n] = (starts, lens)
        for si, n in enumerate(self.names):
            starts, lens = self.docs[n]
            mine = np.flatnonzero(lane_src == si)
            share = np.random.default_rng([seed, self.split_key, 2, si]).permutation(len(starts))
            for rank, lane in enumerate(mine):
                ids = np.sort(share[rank::len(mine)])
                assert len(ids) > 0, f"source {n} has fewer documents than lanes"
                self._set_lane(lane, (si, ids, starts[ids], lens[ids], int(lens[ids].sum())))
        self._order_cache = {}

    def _set_lane(self, lane, info):
        while len(self.lanes) <= lane:
            self.lanes.append(None)
        self.lanes[lane] = info

    def _epoch(self, lane, epoch):
        key = (lane, epoch)
        if key not in self._order_cache:
            if len(self._order_cache) > 4 * len(self.lanes):
                self._order_cache.clear()
            si, ids, starts, lens, _ = self.lanes[lane]
            order = np.random.default_rng([self.seed, self.split_key, 3, lane, epoch]).permutation(len(ids))
            cum = np.concatenate([[0], np.cumsum(lens[order])])
            self._order_cache[key] = (order, cum)
        return self._order_cache[key]

    def read(self, lane: int, start: int, n: int):
        """n tokens of the lane's stream from offset start: tokens, resets, document ids."""
        si, ids, starts, lens, total = self.lanes[lane]
        data = self.bins[self.names[si]].data
        toks, resets, docs = [], [], []
        pos, left = start, n
        while left > 0:
            epoch, off = divmod(pos, total)
            order, cum = self._epoch(lane, epoch)
            j = int(np.searchsorted(cum, off, side="right") - 1)
            d = order[j]
            within = off - int(cum[j])
            take = min(left, int(lens[d]) - within)
            a = int(starts[d]) + within
            toks.append(np.asarray(data[a:a + take], dtype=np.int64))
            r = np.zeros(take, dtype=bool)
            r[0] = within == 0
            resets.append(r)
            docs.append(np.full(take, (si << 40) + int(ids[d]), dtype=np.int64))
            pos, left = pos + take, left - take
        return np.concatenate(toks), np.concatenate(resets), np.concatenate(docs)

    def lane_ids(self, micro: int = 0):
        return list(range(micro * self.batch_size, (micro + 1) * self.batch_size))

    def get(self, step: int, micro: int = 0):
        T = self.seq_len
        rows = [self.read(l, step * T, T + 1) for l in self.lane_ids(micro)]
        toks = torch.from_numpy(np.stack([r[0] for r in rows]))
        res = torch.from_numpy(np.stack([r[1][:T] for r in rows]))
        doc = torch.from_numpy(np.stack([r[2] for r in rows]))
        return dict(x=toks[:, :-1].contiguous(), y=toks[:, 1:].contiguous(), resets=res,
                    doc_ids=doc[:, :T].contiguous(), doc_first=doc[:, 0].clone(), doc_last=doc[:, T - 1].clone())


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
