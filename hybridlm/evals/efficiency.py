"""Efficiency measurements: training throughput, prefill, decoding speed and memory.

Numbers are only meaningful on the target hardware with the real kernels (fla on
CUDA). On CPU and MPS they exercise the code path but reflect the PyTorch reference
implementations. C2's cache is genuinely smaller (only written tokens are stored),
but the reference decode path concatenates tensors every step, so its decode speed
on this code is not representative of a tuned kernel.
"""
from __future__ import annotations

import time

import torch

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
                 prefill_chunk: int = 4096):
    """Prefill ``context`` tokens at batch size 1 (in chunks, so masked attention variants
    do not build a context x context mask), then time greedy decoding of ``new_tokens``."""
    device = next(model.parameters()).device
    model.eval()
    x = prompt if prompt is not None else torch.randint(0, model.cfg.vocab_size, (1, context), device=device)
    _reset_peak(device)
    with torch.autocast(device.type, dtype=dtype, enabled=device.type == "cuda"):
        cache = model.new_cache()
        _sync(device)
        t0 = time.perf_counter()
        for i in range(0, x.shape[1], prefill_chunk):
            logits = model(x[:, i:i + prefill_chunk], cache=cache)["logits"][:, -1]
        _sync(device)
        t1 = time.perf_counter()
        for _ in range(new_tokens):
            nxt = logits.argmax(-1, keepdim=True)
            logits = model(nxt, cache=cache)["logits"][:, -1]
        _sync(device)
        t2 = time.perf_counter()
    rep = HybridLM.cache_report(cache, model.cfg)
    return {"context": context, "prefill_s": t1 - t0, "prefill_tokens_per_s": context / (t1 - t0),
            "decode_tokens_per_s": new_tokens / (t2 - t1), "kv_bytes": rep["kv_bytes"],
            "kv_entries_per_layer": rep["kv_entries_per_layer"],
            "recurrent_state_bytes": rep["recurrent_state_bytes"], "peak_mem_bytes": _peak(device),
            "param_bytes_bf16": 2 * model.num_params()}


def suite(model, contexts=(4096, 16384, 65536), train_seq=2048, train_batch=8, new_tokens=64, prompt_fn=None):
    """Run the proposal's efficiency measurements. ``prompt_fn(L)`` can supply real text
    (needed for C2, whose write rate depends on the content)."""
    res = {"train": None, "decode": []}
    try:
        res["train"] = train_throughput(model, train_seq, train_batch)
    except torch.OutOfMemoryError as e:  # pragma: no cover
        res["train"] = {"error": str(e)[:200]}
    for L in contexts:
        try:
            p = prompt_fn(L) if prompt_fn else None
            res["decode"].append(decode_speed(model, L, new_tokens, prompt=p))
        except torch.OutOfMemoryError as e:  # pragma: no cover
            res["decode"].append({"context": L, "error": "out of memory"})
            if next(model.parameters()).is_cuda:
                torch.cuda.empty_cache()
    return res
