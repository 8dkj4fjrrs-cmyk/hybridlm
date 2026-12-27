"""Exact-recall evals for language models trained on text and code.

Each item is a token prompt plus the exact answer tokens. Scoring is teacher-forced
argmax over the answer span: an item is exactly right when every answer token is the
model's top prediction, which is the same as greedy decoding producing the answer.

    passkey        needle in a haystack: a number hidden in prose, asked for at the end
    kv_code        multi-fact recall in code: ``name = 4821`` assignments spread through
                   real code, then ``assert name == `` (more facts than the state can hold)
    copy_code      reproduce a block of random code-like lines exactly (copying)
    identifier     see hybridlm.evals.identifier (names and signatures from real files)

Build item sets once per tokenizer with scripts/build_eval_sets.py so every variant
is scored on identical prompts.
"""
from __future__ import annotations

import json
import string
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch


def _rand_ident(rng, parts=(2, 3)):
    words = ["cfg", "max", "num", "buf", "idx", "tmp", "user", "file", "path", "node", "item", "key", "val",
             "count", "size", "total", "next", "prev", "cache", "token", "batch", "state", "parse", "load"]
    n = rng.integers(parts[0], parts[1] + 1)
    w = [words[i] for i in rng.choice(len(words), size=n, replace=False)]
    suffix = "".join(rng.choice(list(string.ascii_lowercase + string.digits), size=3))
    return "_".join(w) + "_" + suffix


def _filler(rng, filler_ids: np.ndarray, n: int) -> list[int]:
    if n <= 0:
        return []
    s = rng.integers(0, len(filler_ids) - n - 1)
    return filler_ids[s:s + n].astype(np.int64).tolist()


def build_passkey(tok, filler_ids, rng, ctx_len: int, depth: float):
    num = str(rng.integers(10000, 99999))
    needle = tok.encode(f"\nThe pass key is {num}. Remember it. {num} is the pass key.\n")
    q = tok.encode("\nWhat is the pass key? The pass key is")
    ans = tok.encode(f" {num}.")
    room = ctx_len - len(needle) - len(q) - len(ans)
    before = int(room * depth)
    prompt = _filler(rng, filler_ids, before) + needle + _filler(rng, filler_ids, room - before) + q
    return {"task": "passkey", "ctx": ctx_len, "depth": depth, "prompt": prompt, "answer": ans}


def build_kv_code(tok, filler_ids, rng, ctx_len: int, n_facts: int):
    names = []
    while len(names) < n_facts:
        nm = _rand_ident(rng)
        if nm not in names:
            names.append(nm)
    vals = [str(rng.integers(1000, 9999)) for _ in names]
    facts = [tok.encode(f"\n{n} = {v}\n") for n, v in zip(names, vals)]
    qi = int(rng.integers(n_facts))
    q = tok.encode(f"\nassert {names[qi]} ==")
    ans = tok.encode(f" {vals[qi]}\n")
    room = ctx_len - sum(map(len, facts)) - len(q) - len(ans)
    if room < 0:
        return None
    cuts = np.sort(rng.integers(0, room + 1, size=n_facts))
    prompt, prev = [], 0
    chunks = _filler(rng, filler_ids, room)
    for c, f in zip(cuts, facts):
        prompt += chunks[prev:c] + f
        prev = c
    prompt += chunks[prev:] + q
    dist = len(prompt) - (sum(map(len, facts[: qi + 1])) + int(cuts[qi]))
    return {"task": "kv_code", "ctx": ctx_len, "n_facts": n_facts, "distance": dist, "prompt": prompt, "answer": ans}


def build_copy_code(tok, filler_ids, rng, n_lines: int, gap: int = 0):
    lines = []
    for _ in range(n_lines):
        a, b = _rand_ident(rng), _rand_ident(rng, (1, 2))
        lines.append(f"{a} = {b}({rng.integers(0, 100)}, \"{''.join(rng.choice(list(string.ascii_letters), 4))}\")\n")
    block = "".join(lines)
    prompt = tok.encode(block) + _filler(rng, filler_ids, gap) + tok.encode("\n# the same lines again, exactly:\n")
    ans = tok.encode(block)
    return {"task": "copy_code", "n_lines": n_lines, "gap": gap, "ctx": len(prompt) + len(ans), "prompt": prompt, "answer": ans}


def build_suite(tok, text_ids, code_ids, seed: int = 0, n: int = 50, contexts=(1024, 4096, 16384)):
    """The standard item set. ``n`` items per cell."""
    rng = np.random.default_rng(seed)
    items = []
    for L in contexts:
        for depth in (0.1, 0.5, 0.9):
            items += [build_passkey(tok, text_ids, rng, L, depth) for _ in range(max(1, n // 3))]
        for nf in (8, 32, 128):
            items += [it for it in (build_kv_code(tok, code_ids, rng, L, nf) for _ in range(n)) if it]
    for nl in (4, 16, 64):
        items += [build_copy_code(tok, code_ids, rng, nl) for _ in range(n)]
        items += [build_copy_code(tok, code_ids, rng, nl, gap=2048) for _ in range(n)]
    return items


def save_items(items, path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        for it in items:
            f.write(json.dumps(it) + "\n")


def load_items(path):
    return [json.loads(l) for l in open(path)]


@torch.no_grad()
def score_item(model, item, device, window: int = 0, carry: bool = True, banks: bool = True):
    """Exact match and token accuracy of the answer, teacher-forced.

    window > 0 (PM-1 / PM-2): the sequence is fed in consecutive windows of that many tokens,
    as in training with document lanes. carry=True carries the state (recurrent state and,
    with banks=True, the KV banks) from window to window; carry=False starts every window
    from zero (the E4-c control). With window = 0 the whole sequence is one forward pass."""
    ids = torch.tensor(item["prompt"] + item["answer"], device=device)[None]
    a = len(item["answer"])
    inp = ids[:, :-1]
    if window and inp.shape[1] > window:
        st = model.new_state(banks=banks)
        keep = []
        for s0 in range(0, inp.shape[1], window):
            if not carry:
                st = model.new_state(banks=banks)
            keep.append(model(inp[:, s0:s0 + window], state=st)["logits"][0])
            keep = keep[-2:]  # the answer lies in the last window or straddles the last two
        logits = torch.cat(keep, 0)
    else:
        logits = model(inp)["logits"][0]
    pred = logits[-a:].argmax(-1)
    tgt = ids[0, -a:]
    correct = (pred == tgt).float()
    return correct.mean().item(), bool(correct.all().item())


GROUP_KEYS = {  # the settings each task's scores are broken down by
    "passkey": ("ctx", "depth"),
    "kv_code": ("ctx", "n_facts"),
    "copy_code": ("n_lines", "gap"),
    "identifier": ("mode", "distance"),
}


def score_items(model, items, max_len: int | None = None, device=None, progress=False, **window_kw):
    """Returns {group: {"exact": .., "token_acc": .., "n": ..}} with groups by task and setting."""
    device = device or next(model.parameters()).device
    was = model.training
    model.eval()
    acc = defaultdict(list)
    for i, it in enumerate(items):
        if max_len and len(it["prompt"]) + len(it["answer"]) > max_len:
            continue
        t, e = score_item(model, it, device, **window_kw)
        key = "/".join(f"{k}={it[k]}" for k in GROUP_KEYS.get(it["task"], ()) if k in it)
        acc[f"{it['task']}/{key}"].append((t, e))
        acc[it["task"]].append((t, e))
        if progress and i % 50 == 0:
            print(f"  {i}/{len(items)}", flush=True)
    model.train(was)
    return {k: {"exact": float(np.mean([e for _, e in v])), "token_acc": float(np.mean([t for t, _ in v])), "n": len(v)}
            for k, v in sorted(acc.items())}
