"""Profile how much attention computation C3 routing actually executes.

For one attention layer at a given model size, compares:
  full      ordinary causal attention (what B1's attention layers run)
  C3        routed attention, "blocked" backend, with the router set so a chosen fraction
            of tokens is routed
and reports, per setting: measured route rate, executed (query, key) pairs, FLOPs split into
linear projections (counted by torch FlopCounterMode) and attention (4 x pairs x heads x head
dim, from the pairs each kernel computes), and median wall time of a forward pass. Runs on whatever device is given; on CPU the wall times are only indicative.

    python scripts/profile_c3.py --size 20m --lens 2048,8192 --rates 0.25,0.5,1.0
"""
from __future__ import annotations

import argparse
import json
import statistics
import time

import torch
from torch.utils.flop_counter import FlopCounterMode

from hybridlm.config import make_config
from hybridlm.layers.attention import Attention


def linear_flops(layer, x):
    """Executed FLOPs of the linear projections, counted by torch (aten.mm / addmm)."""
    with FlopCounterMode(display=False) as fc, torch.no_grad():
        layer(x)
    counts = fc.get_flop_counts()["Global"]
    return sum(v for k, v in counts.items() if str(k).split(".")[1] in ("mm", "addmm"))


def attn_flops(pairs, cfg):
    """QK^T and AV: 2 multiply-adds per (query, key) pair per head dimension, for each."""
    return 4 * pairs * cfg.attn_heads * cfg.attn_head_dim


def wall(layer, x, reps):
    ts = []
    with torch.no_grad():
        layer(x)  # warm-up
        for _ in range(reps):
            if x.is_cuda:
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            layer(x)
            if x.is_cuda:
                torch.cuda.synchronize()
            ts.append(time.perf_counter() - t0)
    return statistics.median(ts)


def router_for_rate(layer, x, rate):
    """Set the router bias so that the given fraction of these tokens is routed."""
    with torch.no_grad():
        z = layer.router(x).float().flatten()
        if rate >= 1:
            b = -z.min().item() + 1.0
        else:
            b = -torch.quantile(z, 1 - rate).item()
        layer.router.bias += b


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--size", default="20m")
    p.add_argument("--lens", default="2048,8192")
    p.add_argument("--rates", default="0.25,0.5,1.0")
    p.add_argument("--backend", default="blocked")
    p.add_argument("--block", type=int, default=64)
    p.add_argument("--reps", type=int, default=5)
    p.add_argument("--device", default="cpu")
    p.add_argument("--out")
    a = p.parse_args()
    torch.manual_seed(0)
    cfg = make_config("C3", a.size, route_backend=a.backend, route_block=a.block)
    rows = []
    for T in map(int, a.lens.split(",")):
        x = torch.randn(1, T, cfg.d_model, device=a.device)
        full = Attention(cfg, "full").to(a.device).eval()
        # a causal kernel needs the lower triangle: T(T+1)/2 pairs (flash skips the rest)
        pairs = T * (T + 1) // 2
        rows.append(dict(layer="full", T=T, rate=1.0, attn_pairs=pairs, linear_flops=linear_flops(full, x),
                         attn_flops=attn_flops(pairs, cfg), wall_s=wall(full, x, a.reps)))
        for rate in map(float, a.rates.split(",")):
            c3 = Attention(cfg, "routed").to(a.device).eval()
            c3.load_state_dict(full.state_dict(), strict=False)
            torch.nn.init.normal_(c3.router.weight, std=0.02)
            torch.nn.init.zeros_(c3.router.bias)
            router_for_rate(c3, x, rate)
            lin = linear_flops(c3, x)
            pairs = c3.stats["attn_pairs"]  # what the blocked backend actually computes
            rows.append(dict(layer="C3", T=T, rate=round(c3.stats["route_rate"], 4), attn_pairs=pairs,
                             linear_flops=lin, attn_flops=attn_flops(pairs, cfg), wall_s=wall(c3, x, a.reps)))
    base = {r["T"]: r for r in rows if r["layer"] == "full"}
    print(f"{'layer':5} {'T':>6} {'rate':>6} {'pairs/full':>10} {'attnFLOP/full':>13} {'linFLOP/full':>12} "
          f"{'totalFLOP/full':>14} {'wall/full':>9}")
    for r in rows:
        b = base[r["T"]]
        r.update(pairs_vs_full=r["attn_pairs"] / b["attn_pairs"], attn_flops_vs_full=r["attn_flops"] / b["attn_flops"],
                 linear_flops_vs_full=r["linear_flops"] / b["linear_flops"],
                 total_flops_vs_full=(r["attn_flops"] + r["linear_flops"]) / (b["attn_flops"] + b["linear_flops"]),
                 wall_vs_full=r["wall_s"] / b["wall_s"])
        print(f"{r['layer']:5} {r['T']:>6} {r['rate']:>6.3f} {r['pairs_vs_full']:>10.3f} {r['attn_flops_vs_full']:>13.3f} "
              f"{r['linear_flops_vs_full']:>12.3f} {r['total_flops_vs_full']:>14.3f} {r['wall_vs_full']:>9.3f}")
    if a.out:
        with open(a.out, "w") as f:
            json.dump(dict(size=a.size, device=a.device, backend=a.backend, block=a.block,
                           torch=torch.__version__, rows=rows), f, indent=1)


if __name__ == "__main__":
    main()
