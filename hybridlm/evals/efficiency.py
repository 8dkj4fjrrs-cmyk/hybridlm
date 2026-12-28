"""Efficiency measurements: training throughput, prefill, decoding speed and memory.

Numbers are only meaningful on the target hardware with the real kernels (fla on
CUDA). On CPU and MPS they exercise the code path but reflect the PyTorch reference
implementations. C2's cache is genuinely smaller (only written tokens are stored),
but the reference decode path concatenates tensors every step, so its decode speed
on this code is not representative of a tuned kernel.
"""
from __future__ import annotations

import time

import numpy as np
import torch

from .. import memory
from ..model import HybridLM


def _sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize()
    elif device.type == "mps":
        torch.mps.synchronize()


def _reset_peak(device):
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()


def _peak(device):
    if device.type == "cuda":
        return torch.cuda.max_memory_allocated()
    if device.type == "mps":
        return torch.mps.driver_allocated_memory()
    return None


def train_throughput(model, seq_len, batch_size, steps=5, warmup=2, dtype=torch.bfloat16):
    device = next(model.parameters()).device
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4)
    x = torch.randint(0, model.cfg.vocab_size, (batch_size, seq_len + 1), device=device)
    model.train()
    _reset_peak(device)
    for i in range(warmup + steps):
        if i == warmup:
            _sync(device)
            t0 = time.perf_counter()
        with torch.autocast(device.type, dtype=dtype, enabled=device.type == "cuda"):
            out = model(x[:, :-1], labels=x[:, 1:])
        out["total"].backward()
        opt.step()
        opt.zero_grad(set_to_none=True)
    _sync(device)
    dt = time.perf_counter() - t0
    return {"train_tokens_per_s": steps * batch_size * seq_len / dt, "seq_len": seq_len, "batch_size": batch_size,
            "peak_mem_bytes": _peak(device)}


@torch.no_grad()
def decode_speed(model, context: int, new_tokens: int = 64, dtype=torch.bfloat16, prompt=None,
                 prefill_chunk: int = 4096, repeats: int = 1, warmup_tokens: int = 0, state=None):
    """Prefill ``context`` tokens at batch size 1 (in chunks, so masked attention variants
    do not build a context x context mask), then time greedy decoding of ``new_tokens``,
    each token synchronised and timed on its own (after ``warmup_tokens`` untimed ones).
    repeats > 1 repeats prefill and decoding from a fresh cache; latencies are reported per
    repeat (median and 95th percentile) and as their median, with the min-max range.
    state (PM-2): a session state with banks; the bank bytes, the commit buffer at its peak
    (the end of the session) and the peak allocated memory are reported."""
    device = next(model.parameters()).device
    model.eval()
    x = prompt if prompt is not None else torch.randint(0, model.cfg.vocab_size, (1, context), device=device)
    runs = []
    for _ in range(repeats):
        _reset_peak(device)
        base = torch.cuda.memory_allocated() if device.type == "cuda" else None
        with torch.autocast(device.type, dtype=dtype, enabled=device.type == "cuda"):
            st = None if state is None else [None if e is None else dict(e) for e in state]
            cache = model.new_cache(st)
            _sync(device)
            t0 = time.perf_counter()
            for i in range(0, x.shape[1], prefill_chunk):
                logits = model(x[:, i:i + prefill_chunk], cache=cache)["logits"][:, -1]
            _sync(device)
            t1 = time.perf_counter()
            lat = []
            for j in range(warmup_tokens + new_tokens):
                nxt = logits.argmax(-1, keepdim=True)
                ts = time.perf_counter()
                logits = model(nxt, cache=cache)["logits"][:, -1]
                _sync(device)
                if j >= warmup_tokens:
                    lat.append(time.perf_counter() - ts)
        lat = np.asarray(lat)
        peak = _peak(device)
        runs.append({"prefill_s": t1 - t0, "latency_median_s": float(np.median(lat)),
                     "latency_p95_s": float(np.quantile(lat, 0.95)), "decode_tokens_per_s": float(len(lat) / lat.sum()),
                     "peak_mem_bytes": peak, "peak_incremental_bytes": None if base is None else peak - base})
    rep = HybridLM.cache_report(cache, model.cfg)
    med = lambda k: float(np.median([r[k] for r in runs]))  # noqa: E731
    out = {"context": context, "repeats": repeats, "runs": runs,
           "prefill_s": med("prefill_s"), "prefill_tokens_per_s": context / med("prefill_s"),
           "decode_tokens_per_s": med("decode_tokens_per_s"),
           "latency_median_s": med("latency_median_s"), "latency_p95_s": med("latency_p95_s"),
           "latency_median_range_s": [min(r["latency_median_s"] for r in runs), max(r["latency_median_s"] for r in runs)],
           "kv_bytes": rep["kv_bytes"], "kv_entries_per_layer": rep["kv_entries_per_layer"],
           "recurrent_state_bytes": rep["recurrent_state_bytes"], "peak_mem_bytes": runs[-1]["peak_mem_bytes"],
           "param_bytes_bf16": 2 * model.num_params()}
    if any(b.kind == "S" for b in model.blocks) and model.cfg.bank_size:
        banks = [c.get("bank") for c in cache]
        bm = memory.bank_memory(banks)
        out.update(bank_inference_bytes=bm["inference_bytes"], bank_diagnostic_bytes=bm["diagnostic_bytes"],
                   commit_buffer_bytes=memory.commit_buffer_bytes(cache))
    return out


def suite(model, contexts=(4096, 16384, 65536), train_seq=2048, train_batch=8, new_tokens=256, prompt_fn=None,
          repeats=5, warmup_tokens=32):
    """Run the proposal's efficiency measurements. ``prompt_fn(L)`` can supply real text
    (needed for C2, whose write rate depends on the content). Decoding: ``repeats`` timed
    runs of ``new_tokens`` after ``warmup_tokens``, per-token latency (stage 2: 5, 256, 32).
    A model with a PM-2 bank decodes as a session with an (empty) bank state."""
    res = {"train": None, "decode": []}
    try:
        res["train"] = train_throughput(model, train_seq, train_batch)
    except torch.OutOfMemoryError as e:  # pragma: no cover
        res["train"] = {"error": str(e)[:200]}
    for L in contexts:
        try:
            p = prompt_fn(L) if prompt_fn else None
            st = model.new_state() if model.cfg.bank_size else None
            res["decode"].append(decode_speed(model, L, new_tokens, prompt=p, repeats=repeats,
                                              warmup_tokens=warmup_tokens, state=st))
        except torch.OutOfMemoryError as e:  # pragma: no cover
            res["decode"].append({"context": L, "error": "out of memory"})
            if next(model.parameters()).is_cuda:
                torch.cuda.empty_cache()
    return res
