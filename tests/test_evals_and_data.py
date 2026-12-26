import json

import numpy as np
import pytest
import torch

from hybridlm.config import make_config
from hybridlm.evals import synthetic
from hybridlm.evals.identifier import _functions, build_identifier_items
from hybridlm.evals.text_recall import build_suite, score_items
from hybridlm.model import HybridLM
from hybridlm.tokenizer import ByteTokenizer
from hybridlm.train import TrainConfig, lr_at, parse_args, train


@pytest.mark.parametrize("task", list(synthetic.TASKS))
def test_synthetic_tasks_are_well_formed(task):
    rng = np.random.default_rng(0)
    x, y = synthetic.TASKS[task](rng, 4, 128, 256)
    assert x.shape == y.shape == (4, 128)
    m = y != -100
    assert m.any(1).all()
    # labels are next-token targets: wherever a label is set, the next input equals it
    # (except S5, whose labels are the running product, not the next input)
    if task != "s5":
        nxt = torch.cat([x[:, 1:], torch.zeros(4, 1, dtype=x.dtype)], 1)
        assert (nxt[m] == y[m]).all()


def test_dyck_answer_balances_prefix():
    rng = np.random.default_rng(1)
    x, y = synthetic.dyck(rng, 8, 64)
    pairs = dict(zip(synthetic.OPEN, synthetic.CLOSE))
    for b in range(8):
        seq = x[b].tolist()
        stack = []
        for t in seq[: seq.index(synthetic.SEP)]:
            if t in pairs:
                stack.append(pairs[t])
            else:
                assert stack.pop() == t
        ans = [t for t in y[b].tolist() if t != -100]
        assert ans == (list(reversed(stack)) or [synthetic.SEP])


def test_s5_composition_is_a_group_action():
    rng = np.random.default_rng(0)
    x, y = synthetic.s5(rng, 2, 10)
    P = synthetic._PERMS
    for b in range(2):
        acc = tuple(range(5))
        for t in range(10):
            p = P[x[b, t].item() - synthetic.FIRST]
            acc = tuple(acc[i] for i in p)
            assert P[y[b, t].item() - synthetic.FIRST] == acc


def test_score_perfect_oracle():
    class Oracle(torch.nn.Module):
        def __init__(self, y):
            super().__init__()
            self.y = y
            self.p = torch.nn.Parameter(torch.zeros(1))

        def forward(self, x):
            lg = torch.zeros(*x.shape, 300)
            lg.scatter_(-1, self.y.clamp_min(0)[..., None], 1.0)
            return {"logits": lg}

    rng = np.random.default_rng(0)
    x, y = synthetic.mqar(rng, 4, 64, 256, num_kv=8)
    assert synthetic.score(Oracle(y), x, y) == (1.0, 1.0)


PY = '''
import os

def compute_total_price(items, tax_rate=0.2, *, discount=None):
    total = sum(i.price for i in items)
    return total * (1 + tax_rate)


class Basket:
    def add_item_to_basket(self, item, quantity=1):
        self.items.append((item, quantity))
'''


def test_identifier_items_are_unambiguous():
    tok = ByteTokenizer()
    filler = np.array(tok.encode("x = 1\ny = 2\n" * 400), dtype=np.int64)
    items = build_identifier_items(tok, [PY] * 4, filler, distances=(64, 256), n_per=2, seed=0)
    assert items
    for it in items:
        prompt = tok.decode(it["prompt"])
        ans = tok.decode(it["answer"])
        assert prompt.count(it["name"]) == (1 if it["mode"] == "name" else 2)
        if it["mode"] == "signature":
            assert ans in PY and ans.endswith(":")
        else:
            assert (prompt.split("result =")[-1].strip() + ans).startswith(it["name"])


def test_recall_suite_builds_and_scores():
    tok = ByteTokenizer()
    ids = np.array(tok.encode(PY * 200), dtype=np.int64)
    items = build_suite(tok, ids, ids, n=3, contexts=(512,))
    assert {i["task"] for i in items} == {"passkey", "kv_code", "copy_code"}
    for it in items:
        if it["task"] != "copy_code":
            assert abs(len(it["prompt"]) + len(it["answer"]) - it["ctx"]) <= 2
    m = HybridLM(make_config("B1", "tiny", vocab_size=tok.vocab_size)).eval()
    res = score_items(m, items[:6], max_len=4096)
    assert all(0.0 <= v["exact"] <= 1.0 for v in res.values())


def test_lr_schedules():
    tc = TrainConfig(lr=1.0, warmup_steps=10, min_lr_ratio=0.1)
    assert lr_at(0, tc, 100) == pytest.approx(0.1)
    assert lr_at(10, tc, 100) == pytest.approx(1.0)
    assert lr_at(100, tc, 100) == pytest.approx(0.1)
    tc.schedule = "wsd"
    assert lr_at(50, tc, 100) == 1.0 and lr_at(100, tc, 100) == pytest.approx(0.1)


def test_cli_parsing():
    tc = parse_args(["--variant", "C2", "--tokens", "1e9", "--mix", '{"code": 1.0}', "--compile", "true"])
    assert tc.variant == "C2" and tc.tokens == 1e9 and tc.mix == {"code": 1.0} and tc.compile is True


def test_train_resume_is_exact(tmp_path):
    kw = dict(variant="C2", size="tiny", data="synthetic:mqar", seq_len=64, batch_size=4, lr=1e-3,
              warmup_steps=2, log_every=1, eval_every=1000, device="cpu", task_kwargs={"num_kv": 4},
              model_overrides={"write_local_window": 8})
    a = train(TrainConfig(out=str(tmp_path / "a"), steps=6, ckpt_every=6, **kw))
    # interrupted run: stops after 3 steps (as a preempted machine would), then resumes
    train(TrainConfig(out=str(tmp_path / "b"), steps=6, ckpt_every=3, stop_after=3, **kw))
    assert torch.load(tmp_path / "b" / "ckpt.pt", weights_only=False)["step"] == 3
    b = train(TrainConfig(out=str(tmp_path / "b"), steps=6, ckpt_every=3, **kw))
    for (n, p), (_, q) in zip(a.state_dict().items(), b.state_dict().items()):
        torch.testing.assert_close(p, q, msg=n)
    logs = [json.loads(l) for l in open(tmp_path / "b" / "log.jsonl")]
    assert any("gates" in r for r in logs)
