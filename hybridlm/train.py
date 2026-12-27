"""Training loop. One process, one GPU (or the Mac / CPU), resumable.

    python -m hybridlm.train --variant B1 --size 20m --data data/mix16k --out runs/b1_20m \
        --tokens 1e9 --seq-len 2048 --batch-size 32 --lr 3e-3

    python -m hybridlm.train --variant A0 --size tiny --data synthetic:mqar --out runs/mqar_a0 \
        --steps 2000 --seq-len 256 --batch-size 64

The proposal runs many small independent jobs rather than one multi-GPU job, so
there is no DDP here. If ``<out>/ckpt.pt`` exists the run resumes from it, with
the same data order, which makes rented spot machines safe to use.
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import math
import os
import time
from dataclasses import dataclass, field
from pathlib import Path

import torch

from .config import ModelConfig, make_config
from .data import LaneLoader, MixedLoader, SyntheticLoader, read_meta, val_batches
from .model import HybridLM


@dataclass
class TrainConfig:
    out: str = "runs/debug"
    variant: str = "A0"
    size: str = "tiny"
    model_overrides: dict = field(default_factory=dict)
    data: str = "synthetic:mqar"  # a data dir from prepare_data.py, or synthetic:<task>
    mix: dict = field(default_factory=lambda: {"text": 0.5, "code": 0.5})
    task_kwargs: dict = field(default_factory=dict)
    seq_len: int = 512
    batch_size: int = 16
    grad_accum: int = 1
    steps: int = 0  # 0: derive from tokens
    tokens: float = 0.0
    lr: float = 3e-3
    min_lr_ratio: float = 0.1
    warmup_steps: int = 200
    schedule: str = "cosine"  # cosine | wsd (warmup-stable-decay, last 20% decays)
    weight_decay: float = 0.1
    beta1: float = 0.9
    beta2: float = 0.95
    grad_clip: float = 1.0
    seed: int = 0
    device: str = "auto"
    dtype: str = "bf16"  # autocast dtype on CUDA; CPU/MPS run in float32
    compile: bool = False
    soft_gate_frac: float = 0.1  # C2/C3: soft gates (every key visible / every query run) for this fraction of steps
    log_every: int = 10
    eval_every: int = 500
    eval_batches: int = 20
    ckpt_every: int = 500
    synth_eval_lens: list = field(default_factory=list)  # synthetic: extra eval lengths (length generalisation)
    stop_after: int = 0  # stop (with a checkpoint) after this many steps in this process; 0 = run to the end
    # PM-1. loader "random": independent random windows (the stage-1 setting). "lanes":
    # document-contiguous lanes (data.LaneLoader), with resets at document boundaries.
    loader: str = "random"
    # with loader "lanes": carry each lane's recurrent state (detached) into its next window.
    # False is the E4-c control: same lanes and resets, state zeroed at every window start.
    carry_state: bool = True
    # with loader "lanes": also evaluate on validation lanes over this many windows (0 = off)
    eval_lane_windows: int = 0
    # C3 guard: stop (with a checkpoint) if a routed layer's hard route rate stays outside
    # [budget / 2, 2 x budget] for this many consecutive steps after the soft warm-up (0 = off)
    route_guard_steps: int = 500


def pick_device(name):
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def lr_at(step, tc: TrainConfig, total):
    if step < tc.warmup_steps:
        return tc.lr * (step + 1) / tc.warmup_steps
    lo = tc.lr * tc.min_lr_ratio
    if tc.schedule == "wsd":
        decay_start = int(0.8 * total)
        if step < decay_start:
            return tc.lr
        f = (step - decay_start) / max(1, total - decay_start)
        return lo + (tc.lr - lo) * (1 - f)
    f = (step - tc.warmup_steps) / max(1, total - tc.warmup_steps)
    return lo + 0.5 * (tc.lr - lo) * (1 + math.cos(math.pi * min(1.0, f)))


def param_groups(model, wd):
    decay, no_decay = [], []
    for n, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if p.ndim < 2 or getattr(p, "_no_weight_decay", False) or "embed" in n:
            no_decay.append(p)
        else:
            decay.append(p)
    return [{"params": decay, "weight_decay": wd}, {"params": no_decay, "weight_decay": 0.0}]


def set_soft_gates(model, soft: bool):
    """Soft warm-up for C2 (every key visible) and C3 (every query computed, scaled by r)."""
    for b in model.blocks:
        if b.kind == "S":
            b.mixer.write_hard = (not soft) and model.cfg.write_hard
        if b.kind == "Q":
            b.mixer.route_hard = (not soft) and model.cfg.route_hard


class Logger:
    def __init__(self, path):
        self.f = open(path, "a")

    def log(self, **kw):
        kw["time"] = time.time()
        self.f.write(json.dumps(kw) + "\n")
        self.f.flush()


@torch.no_grad()
def evaluate(model, tc, data_dir, device, amp):
    model.eval()
    res = {}
    for name in tc.mix:
        losses = []
        for x, y in val_batches(data_dir, name, tc.seq_len, tc.batch_size, tc.eval_batches):
            with amp:
                losses.append(model(x.to(device), labels=y.to(device))["loss"].item())
        if losses:
            res[f"val_loss_{name}"] = sum(losses) / len(losses)
    model.train()
    return res


@torch.no_grad()
def evaluate_lanes(model, data_dir, mix, seq_len, batch_size, n_windows, device, carry=True, banks=True,
                   seed=0, amp=None, per_doc=None):
    """PM-1 / PM-2 validation: the val split read as document lanes (fresh lanes, never the
    training ones), n_windows consecutive windows. carry=False zeroes the state at every
    window (E4-c / E5-c style). Loss is reported overall and by the token's offset within
    its document, in multiples of the window T: [0, T), [T, 2T), [2T, 4T), [4T, 8T), 8T and
    up, and "later" (offset >= T), where only carried memory can help.
    per_doc: a dict to fill with {bucket: {doc id: [nll sum, tokens]}}, the per-document
    sums that the paired cluster bootstrap (evals.stats) resamples."""
    import torch.nn.functional as F

    was = model.training
    model.eval()
    loader = LaneLoader(data_dir, "val", mix, seq_len, batch_size, 1, seed=seed)
    st = model.new_state(banks=banks)
    offset = torch.full((batch_size,), -1, dtype=torch.long)
    T = seq_len
    buckets = {"all": (0, None), "later": (T, None), "0_1T": (0, T), "1T_2T": (T, 2 * T), "2T_4T": (2 * T, 4 * T),
               "4T_8T": (4 * T, 8 * T), "8T_up": (8 * T, None)}
    sums = {k: [0.0, 0] for k in buckets}
    amp = amp or torch.autocast("cpu", enabled=False)
    for w in range(n_windows):
        b = loader.get(w)
        if not carry:
            st = model.new_state(banks=banks)
        with amp:
            o = model(b["x"].to(device), state=st, resets=b["resets"].to(device), doc_ids=b["doc_ids"].to(device))
        nll = F.cross_entropy(o["logits"].float().flatten(0, 1), b["y"].to(device).flatten(), reduction="none")
        nll = nll.view(batch_size, seq_len).cpu()
        r = b["resets"]
        off = torch.empty(batch_size, seq_len, dtype=torch.long)
        cur = offset.clone()  # offset of the previous token (-1 before the first window)
        for t in range(seq_len):  # each token's offset within its document
            cur = torch.where(r[:, t], torch.zeros_like(cur), cur + 1)
            off[:, t] = cur
        offset = cur
        for name, (lo, hi) in buckets.items():
            sel = (off >= lo) & ((off < hi) if hi is not None else True)
            sums[name][0] += nll[sel].sum().item()
            sums[name][1] += int(sel.sum())
            if per_doc is not None and sel.any():
                docs = b["doc_ids"][sel]
                d_u, inv = torch.unique(docs, return_inverse=True)
                s_ = torch.zeros(len(d_u), dtype=torch.float64).index_add_(0, inv, nll[sel].double())
                n_ = torch.bincount(inv, minlength=len(d_u))
                acc = per_doc.setdefault(name, {})
                for dd, ss, nn in zip(d_u.tolist(), s_.tolist(), n_.tolist()):
                    e = acc.setdefault(int(dd), [0.0, 0])
                    e[0] += ss
                    e[1] += int(nn)
        st = model.detach_state(st)
    model.train(was)
    return {f"loss_{k}": (v[0] / v[1] if v[1] else None) for k, v in sums.items()} | \
           {f"tokens_{k}": v[1] for k, v in sums.items()}


def train(tc: TrainConfig):
    out = Path(tc.out)
    out.mkdir(parents=True, exist_ok=True)
    device = pick_device(tc.device)
    torch.manual_seed(tc.seed)

    synthetic = tc.data.startswith("synthetic:")
    overrides = dict(tc.model_overrides)
    if synthetic:
        task = tc.data.split(":", 1)[1]
        from .evals.synthetic import MIN_VOCAB

        overrides.setdefault("vocab_size", max(MIN_VOCAB.get(task, 0), 256))
        cfg = make_config(tc.variant, tc.size, **overrides)
        loader = SyntheticLoader(task, tc.seq_len, tc.batch_size, cfg.vocab_size, seed=tc.seed, **tc.task_kwargs)
    else:
        meta = read_meta(tc.data)
        overrides.setdefault("vocab_size", meta["vocab_size"])
        overrides.setdefault("eos_id", meta.get("eos_id"))  # doc_mask: boundaries on the random loader
        cfg = make_config(tc.variant, tc.size, **overrides)
        if tc.loader == "lanes":
            loader = LaneLoader(tc.data, "train", tc.mix, tc.seq_len, tc.batch_size, tc.grad_accum, seed=tc.seed)
        else:
            assert tc.loader == "random", tc.loader
            loader = MixedLoader(tc.data, "train", tc.mix, tc.seq_len, tc.batch_size, seed=tc.seed)
    lanes = tc.loader == "lanes" and not synthetic

    model = HybridLM(cfg).to(device)
    tokens_per_step = tc.batch_size * tc.grad_accum * tc.seq_len
    total = tc.steps or int(math.ceil(tc.tokens / tokens_per_step))
    assert total > 0, "set --steps or --tokens"
    opt = torch.optim.AdamW(param_groups(model, tc.weight_decay), lr=tc.lr, betas=(tc.beta1, tc.beta2),
                            fused=device.type == "cuda")
    step = 0
    # PM-1 lane state, one entry per micro-batch: the carried recurrent state (detached) and
    # the document each row's last token belonged to
    lane_state = [None] * tc.grad_accum
    lane_doc = [None] * tc.grad_accum
    lane_mismatch = 0  # rows whose stored document did not continue: reset (should stay 0)
    ckpt_path = out / "ckpt.pt"
    if ckpt_path.exists():
        ck = torch.load(ckpt_path, map_location=device, weights_only=False)
        if lanes != ("lanes" in ck):
            raise RuntimeError(
                f"{ckpt_path} was written by a run with loader={'lanes' if 'lanes' in ck else 'random'}; "
                f"it cannot resume a run with loader={tc.loader}")
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        step = ck["step"]
        if lanes:
            ln = ck["lanes"]
            if ln["carry_state"] != tc.carry_state or ln["grad_accum"] != tc.grad_accum:
                raise RuntimeError(f"{ckpt_path}: lane settings differ from this run")
            to_dev = lambda st: None if st is None else [None if d is None else {k: v.to(device) for k, v in d.items()}
                                                         for d in st]
            lane_state = [to_dev(st) for st in ln["state"]]
            lane_doc = [None if d is None else d.clone() for d in ln["doc"]]
            lane_mismatch = ln["mismatch"]
        print(f"resumed from step {step}")
    (out / "config.json").write_text(json.dumps({"train": dataclasses.asdict(tc), "model": cfg.to_dict(),
                                                 "params": model.num_params(),
                                                 "params_non_embedding": model.num_params(True),
                                                 "total_steps": total}, indent=2))
    print(f"{tc.variant} layout={cfg.layout} params={model.num_params() / 1e6:.2f}M device={device} steps={total}")

    fwd = torch.compile(model) if tc.compile else model
    amp_dtype = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": None}[tc.dtype]
    use_amp = device.type == "cuda" and amp_dtype is not None
    amp = torch.autocast("cuda", dtype=amp_dtype) if use_amp else torch.autocast("cpu", enabled=False)
    log = Logger(out / "log.jsonl")
    soft_until = int(tc.soft_gate_frac * total) if ("S" in cfg.layout or "Q" in cfg.layout) else 0

    def save():
        tmp = out / "ckpt.pt.tmp"
        ck = {"model": model.state_dict(), "opt": opt.state_dict(), "step": step, "model_cfg": cfg.to_dict(),
              "train_cfg": dataclasses.asdict(tc)}
        if lanes:
            to_cpu = lambda st: None if st is None else [None if d is None else {k: v.cpu() for k, v in d.items()}
                                                         for d in st]
            ck["lanes"] = {"state": [to_cpu(st) for st in lane_state], "doc": lane_doc, "mismatch": lane_mismatch,
                           "carry_state": tc.carry_state, "grad_accum": tc.grad_accum}
        torch.save(ck, tmp)
        os.replace(tmp, ckpt_path)

    model.train()
    t0, tok_count = time.perf_counter(), 0
    start_step = step
    route_off = 0  # consecutive steps with a C3 route rate out of range
    while step < total:
        if tc.stop_after and step - start_step >= tc.stop_after:
            save()
            print(f"stopping at step {step} (stop_after={tc.stop_after})")
            return model
        set_soft_gates(model, step < soft_until)
        lr = lr_at(step, tc, total)
        for g in opt.param_groups:
            g["lr"] = lr
        stats = {"loss": 0.0, "aux": 0.0}
        for micro in range(tc.grad_accum):
            if lanes:
                b = loader.get(step, micro)
                x, y = b["x"].to(device, non_blocking=True), b["y"].to(device, non_blocking=True)
                resets = b["resets"].to(device)
                st = lane_state[micro] if (tc.carry_state and lane_state[micro] is not None) else model.new_state()
                if tc.carry_state and lane_doc[micro] is not None:
                    # the carried state is valid only if this window continues the same document
                    # (or starts a new one, which the reset at t = 0 handles inside the layers)
                    bad = ~(b["resets"][:, 0] | (b["doc_first"] == lane_doc[micro]))
                    if bad.any():
                        lane_mismatch += int(bad.sum())
                        st = model.reset_state_rows(st, bad.to(device))
                with amp:
                    o = fwd(x, labels=y, state=st, resets=resets, doc_ids=b["doc_ids"].to(device))
                lane_state[micro] = model.detach_state(st) if tc.carry_state else None
                lane_doc[micro] = b["doc_last"]
            else:
                x, y = loader.get(step * tc.grad_accum + micro)
                x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
                with amp:
                    o = fwd(x, labels=y)
            (o["total"] / tc.grad_accum).backward()
            stats["loss"] += o["loss"].item() / tc.grad_accum
            if o["aux_loss"] is not None:
                stats["aux"] += o["aux_loss"].item() / tc.grad_accum
        if tc.route_guard_steps and "Q" in cfg.layout and step >= soft_until:
            rho = cfg.route_budget
            off = any(not (rho / 2 <= b.mixer.stats.get("route_rate", rho) <= 2 * rho)
                      for b in model.blocks if b.kind == "Q")
            route_off = route_off + 1 if off else 0
            if route_off >= tc.route_guard_steps:
                save()
                raise RuntimeError(f"C3 route rate outside [{rho / 2}, {2 * rho}] for {route_off} steps "
                                   f"at step {step}: {model.gate_stats()}")
        gn = torch.nn.utils.clip_grad_norm_(model.parameters(), tc.grad_clip).item()
        opt.step()
        opt.zero_grad(set_to_none=True)
        step += 1
        tok_count += tokens_per_step

        if step % tc.log_every == 0 or step == total:
            if device.type == "cuda":
                torch.cuda.synchronize()
            dt = time.perf_counter() - t0
            rec = dict(step=step, lr=lr, grad_norm=gn, tokens=step * tokens_per_step, tok_per_s=tok_count / dt, **stats)
            if lanes:
                rec["lane_mismatch"] = lane_mismatch
            gs = model.gate_stats()
            if gs:
                rec["gates"] = gs
            log.log(**rec)
            print(f"step {step}/{total} loss {stats['loss']:.4f} lr {lr:.2e} gn {gn:.2f} {tok_count / dt:,.0f} tok/s",
                  flush=True)
            t0, tok_count = time.perf_counter(), 0
        if step % tc.eval_every == 0 or step == total:
            if synthetic:
                from .evals.synthetic import evaluate as synth_eval

                res = {}
                for L in [tc.seq_len] + list(tc.synth_eval_lens):
                    r = synth_eval(model, loader.fn.__name__, L, cfg.vocab_size, n=256, **tc.task_kwargs)
                    res[f"len{L}_exact"], res[f"len{L}_token_acc"] = r["exact"], r["token_acc"]
            else:
                res = evaluate(model, tc, tc.data, device, amp)
                if lanes and tc.eval_lane_windows:
                    res["lanes"] = evaluate_lanes(model, tc.data, tc.mix, tc.seq_len, tc.batch_size,
                                                  tc.eval_lane_windows, device, carry=tc.carry_state,
                                                  seed=tc.seed, amp=amp)
            log.log(step=step, eval=res)
            print(f"eval step {step}: {res}", flush=True)
        if step % tc.ckpt_every == 0 or step == total:
            save()
    torch.save({"model": model.state_dict(), "model_cfg": cfg.to_dict()}, out / "final.pt")
    return model


def parse_args(argv=None) -> TrainConfig:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", help="JSON file with TrainConfig fields; command-line flags override it")
    for f in dataclasses.fields(TrainConfig):
        flag = "--" + f.name.replace("_", "-")
        if f.type in ("dict", "list") or f.name in ("model_overrides", "mix", "task_kwargs", "synth_eval_lens"):
            p.add_argument(flag, type=json.loads, default=None, help="JSON")
        elif f.type == "bool" or isinstance(f.default, bool):
            p.add_argument(flag, type=lambda s: s.lower() in ("1", "true", "yes"), default=None)
        else:
            typ = type(f.default) if f.default is not None else str
            p.add_argument(flag, type=typ if typ is not float else float, default=None)
    a = p.parse_args(argv)
    base = json.loads(Path(a.config).read_text()) if a.config else {}
    for f in dataclasses.fields(TrainConfig):
        v = getattr(a, f.name)
        if v is not None:
            base[f.name] = v
    return TrainConfig(**base)


if __name__ == "__main__":
    train(parse_args())
