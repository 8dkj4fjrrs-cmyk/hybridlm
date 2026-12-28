"""PM-1: recurrent state carried across consecutive training windows.

The eight tests from the design (carry equals one long pass, boundary reset, detachment,
lane isolation, loader invariants, state unchanged by the optimizer step, exact resume,
old checkpoints refused), plus the reset path in the delta rule, the convolution and the
fla kernel (CUDA only).
"""
import json

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from hybridlm.config import make_config
from hybridlm.data import LaneLoader, doc_index, TokenBin
from hybridlm.layers.common import ShortConv
from hybridlm.model import HybridLM
from hybridlm.ops.delta_rule import chunk_gated_delta_rule_torch, recurrent_gated_delta_rule
from hybridlm.train import TrainConfig, train

EOS = 2


def _model(v="A0", seed=0, **kw):
    torch.manual_seed(seed)
    return HybridLM(make_config(v, "tiny", **kw)).eval()


def _write_data(path, n_docs=(60, 40), seed=0, vocab=4096):
    """A tiny data dir: train/val streams of documents of random length, each ending in eos."""
    rng = np.random.default_rng(seed)
    path.mkdir(parents=True, exist_ok=True)
    splits = {}
    for name, nd in zip(("text", "code"), n_docs):
        for split, k in (("train", nd), ("val", 8)):
            docs = [np.append(rng.integers(3, vocab, size=int(rng.integers(5, 120))), EOS) for _ in range(k)]
            arr = np.concatenate(docs).astype(np.uint16)
            arr.tofile(path / f"{split}_{name}.bin")
            splits.setdefault(name, {})[f"{split}_tokens"] = int(arr.size)
    (path / "meta.json").write_text(json.dumps({"vocab_size": vocab, "eos_id": EOS, "dtype": "uint16",
                                                "splits": splits}))
    return path


# ---------------------------------------------------------------- reset primitives
def test_delta_rule_resets_chunk_matches_recurrent_and_fresh_start():
    torch.manual_seed(0)
    B, T, H, K, V = 2, 150, 3, 16, 32
    q, k = (F.normalize(torch.randn(B, T, H, K), dim=-1) for _ in range(2))
    v, g, beta, s0 = torch.randn(B, T, H, V), -torch.rand(B, T, H) * 0.5, torch.rand(B, T, H), torch.randn(B, H, K, V)
    r = torch.zeros(B, T, dtype=torch.bool)
    r[0, [0, 40, 63, 64, 100]] = True
    r[1, [5, 130]] = True
    o1, s1 = recurrent_gated_delta_rule(q, k, v, g, beta, initial_state=s0, output_final_state=True, resets=r)
    for C in (16, 32, 64):
        o2, s2 = chunk_gated_delta_rule_torch(q, k, v, g, beta, initial_state=s0, output_final_state=True,
                                              chunk_size=C, resets=r)
        torch.testing.assert_close(o1, o2, atol=1e-5, rtol=1e-4)
        torch.testing.assert_close(s1, s2, atol=1e-5, rtol=1e-4)
    o3, _ = recurrent_gated_delta_rule(*(x[:1, 100:] for x in (q, k, v, g, beta)))
    torch.testing.assert_close(o1[:1, 100:], o3)


def test_short_conv_reset_cuts_inputs_from_the_previous_document():
    torch.manual_seed(0)
    conv = ShortConv(8, 4)
    x, prev = torch.randn(2, 20, 8), torch.randn(2, 3, 8)
    r = torch.zeros(2, 20, dtype=torch.bool)
    r[0, 9] = True
    y, tail = conv(x, prev, r)
    y_b, _ = conv(x[:1, 9:], None)  # document B alone, from zero
    torch.testing.assert_close(y[:1, 9:], y_b)
    y_ref, tail_ref = conv(x, prev)
    torch.testing.assert_close(y[1:], y_ref[1:])  # no reset in row 1: unchanged
    torch.testing.assert_close(tail, tail_ref)
    r2 = torch.zeros(1, 20, dtype=torch.bool)
    r2[0, 18] = True
    _, t2 = conv(x[:1], prev[:1], r2)  # the tail keeps only the last document's inputs
    assert (t2[0, 0] == 0).all() and torch.equal(t2[0, 1:], x[0, 18:])


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_fla_varlen_resets_match_reference():
    pytest.importorskip("fla")
    from hybridlm.ops.delta_rule import gated_delta_rule

    torch.manual_seed(0)
    B, T, H, K, V = 2, 300, 2, 64, 128
    q, k = (F.normalize(torch.randn(B, T, H, K), dim=-1).cuda() for _ in range(2))
    v, g, beta = torch.randn(B, T, H, V).cuda(), (-torch.rand(B, T, H) * 0.5).cuda(), torch.rand(B, T, H).cuda()
    s0 = torch.randn(B, H, K, V).cuda()
    r = torch.zeros(B, T, dtype=torch.bool, device="cuda")
    r[0, [0, 77, 200]] = True
    r[1, 150] = True
    o1, s1 = recurrent_gated_delta_rule(q, k, v, g, beta, initial_state=s0, output_final_state=True, resets=r)
    o2, s2 = gated_delta_rule(q, k, v, g, beta, initial_state=s0, output_final_state=True, backend="fla", resets=r)
    torch.testing.assert_close(o1, o2.float(), atol=2e-3, rtol=2e-3)
    torch.testing.assert_close(s1, s2.float(), atol=2e-3, rtol=2e-3)


# ---------------------------------------------------------------- 1. carry equals one long pass
def test_1_carry_equals_one_long_pass():
    m = _model()
    x = torch.randint(3, m.cfg.vocab_size, (2, 256))
    with torch.no_grad():
        full = m(x)["logits"]
        st = m.new_state()
        a = m(x[:, :128], state=st)["logits"]
        st = m.detach_state(st)
        b = m(x[:, 128:], state=st)["logits"]
    torch.testing.assert_close(torch.cat([a, b], 1), full, atol=1e-4, rtol=1e-4)


# ---------------------------------------------------------------- 2. boundary reset
def test_2_boundary_reset_isolates_documents():
    m = _model()
    V = m.cfg.vocab_size
    a_doc, b_doc = torch.randint(3, V, (1, 70)), torch.randint(3, V, (1, 58))
    x = torch.cat([a_doc, b_doc], 1)
    r = torch.zeros(1, 128, dtype=torch.bool)
    r[0, 70] = True
    carried = m.new_state()
    with torch.no_grad():
        m(torch.randint(3, V, (1, 64)), state=carried)  # some unrelated state carried in
        carried = m.detach_state(carried)
        out = m(x, state=carried, resets=r)["logits"]
        alone = m(b_doc)["logits"]
        torch.testing.assert_close(out[:, 70:], alone, atol=1e-4, rtol=1e-4)
        x2 = x.clone()
        x2[:, :70] = torch.randint(3, V, (1, 70))  # change all of document A
        out2 = m(x2, state=m.detach_state(carried), resets=r)["logits"]
    torch.testing.assert_close(out2[:, 70:], out[:, 70:], atol=1e-5, rtol=1e-5)


# ---------------------------------------------------------------- 3. detachment
def test_3_carried_state_is_detached():
    m = _model().train()
    V = m.cfg.vocab_size
    x = torch.randint(3, V, (2, 129))
    st = m.new_state()
    m(x[:, :64], labels=x[:, 1:65], state=st)["total"].backward()
    st = m.detach_state(st)
    tensors = [t for d in st if d is not None for t in d.values()]
    assert tensors and all(t.grad_fn is None and not t.requires_grad for t in tensors)
    # the second window's backward must not reach into the first (already freed) graph
    m(x[:, 64:128], labels=x[:, 65:129], state=st)["total"].backward()
    st2 = m.detach_state(st)
    assert all(t.grad_fn is None for d in st2 if d is not None for t in d.values())


# ---------------------------------------------------------------- 4. lanes are isolated
def test_4_lanes_are_isolated():
    m = _model()
    V = m.cfg.vocab_size
    x = torch.randint(3, V, (3, 96))
    with torch.no_grad():
        st_a = m.new_state()
        out_a = m(x, state=st_a)["logits"]
        x2 = x.clone()
        x2[0] = torch.randint(3, V, (96,))
        st_b = m.new_state()
        out_b = m(x2, state=st_b)["logits"]
    torch.testing.assert_close(out_a[1:], out_b[1:], atol=1e-5, rtol=1e-5)
    for da, db in zip(st_a, st_b):
        if da is not None:
            for k in da:
                torch.testing.assert_close(da[k][1:], db[k][1:])
    st = m.reset_state_rows(st_a, torch.tensor([False, True, False]))
    for d0, d in zip(st_a, st):
        if d is not None:
            for k in d:
                assert (d[k][1] == 0).all() and torch.equal(d[k][0], d0[k][0])


# ---------------------------------------------------------------- 5. loader invariants
def test_5_lane_loader_invariants(tmp_path):
    data = _write_data(tmp_path / "d")
    B, A, T = 2, 2, 32
    ld = LaneLoader(data, "train", {"text": 0.5, "code": 0.5}, T, B, A, seed=0)
    meta_docs = {}
    for si, n in enumerate(ld.names):
        starts, lens = doc_index(TokenBin(data / f"train_{n}.bin", np.uint16), EOS)
        meta_docs[si] = (starts, lens)
    # each lane owns a disjoint share of its source's documents, and together they cover it
    owned = {}
    for lane, (si, ids, *_rest) in enumerate(ld.lanes):
        for d in ids:
            assert (si, d) not in owned, "a document is assigned to two lanes"
            owned[(si, d)] = lane
    for si, (starts, _) in meta_docs.items():
        assert sum(1 for k in owned if k[0] == si) == len(starts)
    # windows continue each other exactly; resets mark exactly the document starts
    n_lanes = B * A
    streams = {l: [] for l in range(n_lanes)}
    for step in range(40):
        for micro in range(A):
            b = ld.get(step, micro)
            for i, lane in enumerate(ld.lane_ids(micro)):
                streams[lane].append((b["x"][i], b["y"][i], b["resets"][i], b["doc_first"][i], b["doc_last"][i]))
    for lane, ws in streams.items():
        si, ids, starts, lens, total = ld.lanes[lane]
        toks, res, docs = ld.read(lane, 0, 40 * T + 1)
        for w, (x, y, r, df, dl) in enumerate(ws):
            assert torch.equal(x, torch.from_numpy(toks[w * T:(w + 1) * T]))
            assert torch.equal(y, torch.from_numpy(toks[w * T + 1:(w + 1) * T + 1]))
            assert torch.equal(r, torch.from_numpy(res[w * T:(w + 1) * T]))
            assert df == docs[w * T] and dl == docs[(w + 1) * T - 1]
            if w + 1 < len(ws):  # next window: same document unless it starts with a reset
                nr, ndf = ws[w + 1][2][0], ws[w + 1][3]
                assert bool(nr) or ndf == dl
        # the reset flags are exactly the places where the document id changes
        change = np.concatenate([[True], docs[1:] != docs[:-1]])
        assert np.array_equal(change, res)
        # every document is read whole, from its start, ending in eos
        for j in np.flatnonzero(res)[1:]:
            assert toks[j - 1] == EOS
        # within one epoch every owned token is read exactly once
        first_epoch = docs[:min(total, len(docs))]
        assert len(set(first_epoch.tolist())) <= len(ids)
        if len(docs) >= total:
            assert sorted(set(docs[:total].tolist())) == sorted(((si << 40) + ids).tolist())


# ---------------------------------------------------------------- 6. optimizer step leaves the state alone
def test_6_state_unchanged_by_optimizer_step():
    m = _model().train()
    opt = torch.optim.AdamW(m.parameters(), lr=1e-2)
    x = torch.randint(3, m.cfg.vocab_size, (2, 65))
    st = m.new_state()
    m(x[:, :-1], labels=x[:, 1:], state=st)["total"].backward()
    st = m.detach_state(st)
    before = [None if d is None else {k: v.clone() for k, v in d.items()} for d in st]
    opt.step()
    opt.zero_grad()
    for d0, d in zip(before, st):
        if d is not None:
            for k in d:
                assert torch.equal(d0[k], d[k])


# ---------------------------------------------------------------- 7. exact resume
@pytest.mark.parametrize("carry", [True, False])
def test_7_resume_is_exact(tmp_path, carry):
    data = _write_data(tmp_path / "d")
    kw = dict(variant="A0", size="tiny", data=str(data), mix={"text": 0.5, "code": 0.5}, seq_len=32,
              batch_size=2, grad_accum=2, lr=1e-3, warmup_steps=2, log_every=1, eval_every=1000,
              eval_batches=1, device="cpu", loader="lanes", carry_state=carry)
    a = train(TrainConfig(out=str(tmp_path / "a"), steps=8, ckpt_every=8, **kw))
    train(TrainConfig(out=str(tmp_path / "b"), steps=8, ckpt_every=4, stop_after=4, **kw))
    ck = torch.load(tmp_path / "b" / "ckpt.pt", weights_only=False)
    assert ck["step"] == 4 and "lanes" in ck
    assert (ck["lanes"]["state"][0] is not None) == carry
    b = train(TrainConfig(out=str(tmp_path / "b"), steps=8, ckpt_every=4, **kw))
    for (n, p), (_, q) in zip(a.state_dict().items(), b.state_dict().items()):
        torch.testing.assert_close(p, q, msg=n)
    la = [json.loads(l) for l in open(tmp_path / "a" / "log.jsonl") if '"loss"' in l]
    lb = [json.loads(l) for l in open(tmp_path / "b" / "log.jsonl") if '"loss"' in l]
    assert [r["loss"] for r in la] == pytest.approx([r["loss"] for r in lb], abs=1e-6)
    assert all(r["lane_mismatch"] == 0 for r in lb)


def test_carrying_changes_training_and_control_does_not_carry(tmp_path):
    data = _write_data(tmp_path / "d")
    kw = dict(variant="A0", size="tiny", data=str(data), mix={"text": 0.5, "code": 0.5}, seq_len=32,
              batch_size=2, grad_accum=1, lr=1e-3, warmup_steps=2, log_every=1, eval_every=1000,
              eval_batches=1, device="cpu", loader="lanes", steps=6, ckpt_every=6)
    a = train(TrainConfig(out=str(tmp_path / "carry"), carry_state=True, **kw))
    b = train(TrainConfig(out=str(tmp_path / "ctrl"), carry_state=False, **kw))
    diff = sum((p - q).abs().sum().item() for p, q in zip(a.parameters(), b.parameters()))
    assert diff > 0, "carrying the state must change training"


# ---------------------------------------------------------------- 8. old checkpoints refused
def test_8_old_checkpoints_are_refused(tmp_path):
    data = _write_data(tmp_path / "d")
    kw = dict(variant="A0", size="tiny", data=str(data), mix={"text": 0.5, "code": 0.5}, seq_len=32,
              batch_size=2, lr=1e-3, warmup_steps=2, log_every=1, eval_every=1000, eval_batches=1,
              device="cpu", steps=4, ckpt_every=2, stop_after=2)
    train(TrainConfig(out=str(tmp_path / "old"), loader="random", **kw))
    with pytest.raises(RuntimeError, match="cannot resume"):
        train(TrainConfig(out=str(tmp_path / "old"), loader="lanes", **kw))
    train(TrainConfig(out=str(tmp_path / "new"), loader="lanes", **kw))
    with pytest.raises(RuntimeError, match="cannot resume"):
        train(TrainConfig(out=str(tmp_path / "new"), loader="random", **kw))
    with pytest.raises(RuntimeError, match="lane settings differ"):
        train(TrainConfig(out=str(tmp_path / "new"), loader="lanes", **{**kw, "grad_accum": 2}))
