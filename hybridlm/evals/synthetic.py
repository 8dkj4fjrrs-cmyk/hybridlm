"""Synthetic token-level tasks, used both to train small recall models and to evaluate.

Every task returns (inputs, labels), both [B, T] int64; labels are next-token
targets with -100 everywhere except the positions that are scored. Scoring is
teacher-forced argmax: a sample counts as exactly right when every scored token
is right, which is the same as greedy decoding getting the whole answer.

Token ids 0..15 are reserved (0 pad, 1 separator, 2 query marker, 3..14 task
symbols); task content uses ids from 16 up to ``vocab``.

    mqar     multi-query associative recall (Arora et al., Zoology): key-value pairs,
             then queries of earlier keys; scored on the values.
    copy     copy a random token string after a separator (Jelassi et al. 2024).
    needle   one key-value needle inside random haystack tokens, queried at the end.
    dyck     a random bracket prefix with up to 4 bracket types; the model must emit
             the closing brackets that balance it (needs a stack).
    s5       running composition of permutations of 5 elements; scored at every position.
"""
from __future__ import annotations

import itertools

import numpy as np
import torch

PAD, SEP, QRY = 0, 1, 2
FIRST = 16


def _out(x, y):
    return torch.from_numpy(np.asarray(x, dtype=np.int64)), torch.from_numpy(np.asarray(y, dtype=np.int64))


def mqar(rng, B, T, vocab, num_kv: int = 16, **_):
    """[k1 v1 ... kn vn] [noise ...] then queries 'k v' with v scored. Keys and values use
    disjoint halves of the vocabulary. Queries are placed in the second half of the sequence,
    so recall distance grows with T."""
    half = (vocab - FIRST) // 2
    x = np.full((B, T), PAD, dtype=np.int64)
    y = np.full((B, T), -100, dtype=np.int64)
    assert 2 * num_kv * 2 <= T, "sequence too short for num_kv"
    for b in range(B):
        keys = rng.choice(half, size=num_kv, replace=False) + FIRST
        vals = rng.integers(0, half, size=num_kv) + FIRST + half
        ctx = np.stack([keys, vals], 1).reshape(-1)
        x[b, : len(ctx)] = ctx
        nq = num_kv
        start = max(len(ctx), T - 2 * nq)
        # filler between context and queries, from reserved ids so it never looks like a key
        fill = rng.integers(11, FIRST, size=start - len(ctx))
        x[b, len(ctx):start] = fill
        order = rng.permutation(num_kv)[: (T - start) // 2]
        for i, qi in enumerate(order):
            p = start + 2 * i
            x[b, p], x[b, p + 1] = keys[qi], vals[qi]
            y[b, p] = vals[qi]  # predicting the value from the key token
    return _out(x, y)


def copy(rng, B, T, vocab, length: int | None = None, **_):
    L = length or (T - 1) // 2
    assert 2 * L + 1 <= T
    x = np.full((B, T), PAD, dtype=np.int64)
    y = np.full((B, T), -100, dtype=np.int64)
    s = rng.integers(FIRST, vocab, size=(B, L))
    x[:, :L] = s
    x[:, L] = SEP
    x[:, L + 1: 2 * L + 1] = s
    y[:, L: 2 * L] = s  # position L (separator) predicts s[0], and so on
    return _out(x, y)


def needle(rng, B, T, vocab, value_len: int = 4, depth: float | None = None, **_):
    """haystack ... [QRY key v1..vm] ... haystack [QRY key] -> v1..vm"""
    x = rng.integers(FIRST, vocab, size=(B, T)).astype(np.int64)
    y = np.full((B, T), -100, dtype=np.int64)
    m = value_len
    for b in range(B):
        key = rng.integers(FIRST, vocab)
        val = rng.integers(FIRST, vocab, size=m)
        span = T - (m + 2) - (m + 2)
        d = rng.random() if depth is None else depth
        p = int(d * span)
        x[b, p], x[b, p + 1], x[b, p + 2: p + 2 + m] = QRY, key, val
        q = T - (m + 2)
        x[b, q], x[b, q + 1], x[b, q + 2: q + 2 + m] = QRY, key, val
        y[b, q + 1: q + 1 + m] = val
    return _out(x, y)


OPEN = [3, 4, 5, 6]
CLOSE = [7, 8, 9, 10]


def dyck(rng, B, T, vocab=None, types: int = 4, max_depth: int = 16, **_):
    x = np.full((B, T), PAD, dtype=np.int64)
    y = np.full((B, T), -100, dtype=np.int64)
    for b in range(B):
        seq, stack = [], []
        budget = T - 1 - max_depth  # leave room for the closing answer
        n = rng.integers(budget // 2, budget + 1)
        while len(seq) < n:
            if stack and (len(stack) >= max_depth or rng.random() < 0.45):
                seq.append(CLOSE[stack.pop()])
            else:
                t = rng.integers(types)
                stack.append(t)
                seq.append(OPEN[t])
        ans = [CLOSE[t] for t in reversed(stack)]
        full = seq + [SEP] + ans
        x[b, : len(full)] = full
        y[b, len(seq): len(seq) + len(ans)] = ans
        if not ans:  # nothing open: the answer is "end" (separator again)
            x[b, len(seq) + 1] = SEP
            y[b, len(seq)] = SEP
    return _out(x, y)


_PERMS = list(itertools.permutations(range(5)))
_PIDX = {p: i for i, p in enumerate(_PERMS)}
_COMPOSE = np.array([[_PIDX[tuple(a[i] for i in b)] for b in _PERMS] for a in _PERMS])


def s5(rng, B, T, vocab=None, **_):
    """Inputs are permutations (ids FIRST..FIRST+119); label t is the composition of inputs 0..t."""
    p = rng.integers(0, 120, size=(B, T))
    acc = np.zeros((B, T), dtype=np.int64)
    acc[:, 0] = p[:, 0]
    for t in range(1, T):
        acc[:, t] = _COMPOSE[acc[:, t - 1], p[:, t]]
    return _out(p + FIRST, acc + FIRST)


TASKS = {"mqar": mqar, "copy": copy, "needle": needle, "dyck": dyck, "s5": s5}
MIN_VOCAB = {"s5": FIRST + 120, "dyck": FIRST}


@torch.no_grad()
def score(model, x, y, device=None):
    """Teacher-forced accuracy: (token accuracy, exact-match rate over samples)."""
    device = device or next(model.parameters()).device
    was = model.training
    model.eval()
    logits = model(x.to(device))["logits"]
    model.train(was)
    pred = logits.argmax(-1).cpu()
    m = y != -100
    correct = (pred == y) & m
    tok = correct.sum().item() / max(1, m.sum().item())
    has = m.any(1)
    exact = ((correct | ~m).all(1) & has).sum().item() / max(1, has.sum().item())
    return tok, exact


def evaluate(model, task: str, seq_len: int, vocab: int, n: int = 256, batch: int = 32, seed: int = 1234, **kw):
    rng = np.random.default_rng(seed)
    toks, exs = [], []
    for _ in range(max(1, n // batch)):
        x, y = TASKS[task](rng, batch, seq_len, vocab, **kw)
        t, e = score(model, x, y)
        toks.append(t)
        exs.append(e)
    return {"task": task, "seq_len": seq_len, **kw, "token_acc": float(np.mean(toks)), "exact": float(np.mean(exs))}
