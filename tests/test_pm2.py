"""PM-2: the bounded persistent KV bank in the C2 layers.

The eight test groups from the design (capacity, eviction, persistence across sessions,
save and load, retrieval, boundaries, decoding agrees, no gradient leak), plus a reference
check of the single-softmax attention, the training loop with banks (exact resume), and the
staleness measurement.
"""
import math
import subprocess
import sys

import pytest
import torch
import torch.nn.functional as F

from hybridlm import memory
from hybridlm.config import make_config
from hybridlm.model import HybridLM
from hybridlm.train import TrainConfig, train

from test_pm1 import _write_data

M = 16  # bank slots in these tests


def _model(seed=0, bank=M, **kw):
    torch.manual_seed(seed)
    kw = {"write_gate_init_bias": 0.5, "write_local_window": 8, **kw}  # p = 0.62: every token written
    return HybridLM(make_config("C2", "tiny", bank_size=bank, **kw)).eval()


def _s_layers(m):
    return [i for i, b in enumerate(m.blocks) if b.kind == "S"]


def _bank_copy(state):
    return [None if s is None else {k: v.clone() for k, v in s.items()} for s in state]


def _ids(m, *shape, seed=0):
    g = torch.Generator().manual_seed(seed)
    return torch.randint(3, m.cfg.vocab_size, shape, generator=g)


def _hand_bank(B=1, m=4, nkv=1, hd=4, usage=None, seq=None):
    bank = memory.ensure_bank({}, B, m, nkv, hd, "cpu", torch.float32)
    bank["bank_valid"][:] = True
    bank["bank_usage"][:] = torch.tensor(usage, dtype=torch.float32)
    bank["bank_seq"][:] = torch.tensor(seq)
    bank["bank_age"][:] = 1
    bank["bank_counter"][:] = max(seq)
    bank["bank_k"][:] = torch.arange(m, dtype=torch.float32).view(1, 1, m, 1)  # slot id in the key
    return bank


def _cand(B, T, nkv=1, hd=4, value=100.0, valid=None, mass=None):
    return dict(k=torch.full((B, nkv, T, hd), value), v=torch.full((B, nkv, T, hd), value),
                p=torch.ones(B, T), mass=torch.zeros(B, T) if mass is None else mass,
                valid=torch.ones(B, T, dtype=torch.bool) if valid is None else valid,
                doc=torch.zeros(B, T, dtype=torch.long), repo=torch.zeros(B, T, dtype=torch.long))


def _commit(bank, cand, mass_bank=None, scope="doc"):
    B, m = bank["bank_valid"].shape
    z = torch.zeros(B, dtype=torch.long)
    memory.commit(bank, torch.zeros(B, m) if mass_bank is None else mass_bank, cand, z, z, scope, 0.99)


def _bytes(bank):
    return sum(v.numel() * v.element_size() for v in bank.values())


# ---------------------------------------------------------------- reference attention
def test_single_softmax_matches_explicit_reference():
    """The widened-head SDPA equals an explicit softmax over [window keys with RoPE and log p
    bias, bank slots by content + b_h + a_h(age)], and the returned masses are its column sums."""
    m = _model()
    i = _s_layers(m)[0]
    att = m.blocks[i].mixer
    with torch.no_grad():
        att.bank_bias.copy_(torch.tensor([0.3, -0.2]))
        att.bank_age_bias.normal_()
    st = m.new_state()
    m(_ids(m, 2, 24), state=st)  # fills the banks
    bank = _bank_copy(st)[i]
    x = m.blocks[i].norm1(torch.randn(2, 12, m.cfg.d_model))
    B, T, _ = x.shape
    H, hd = att.nh, att.hd
    pos = torch.arange(T)
    q_raw = att.q_proj(x).view(B, T, H, hd).transpose(1, 2)
    k_raw = att.k_proj(x).view(B, T, H, hd).transpose(1, 2)
    v = att.v_proj(x).view(B, T, H, hd).transpose(1, 2)
    q, k = att.rope(q_raw, pos), att.rope(k_raw, pos)
    p = torch.sigmoid(att.write_gate(x)).squeeze(-1)
    causal = pos[None] <= pos[:, None]
    vis = causal[None] & ((p > 0.5)[:, None, :] | (pos[None] > pos[:, None] - att.write_local_window)[None])
    mask_w = torch.where(vis, p.log()[:, None, :], torch.tensor(-math.inf))
    vis_b = bank["bank_valid"][:, None, :].expand(-1, T, -1)
    bucket = memory.age_bucket(bank["bank_age"])
    lb = att.bank_bias[None, :, None] + att.bank_age_bias[torch.arange(H)[None, :, None], bucket[:, None, :]]

    o, mw, mb = att._bank_attend(q, q_raw, k, v, mask_w, bank, vis_b, lb)

    s = 1 / math.sqrt(hd)
    lw = q @ k.transpose(-1, -2) * s + mask_w[:, None]
    lbk = q_raw @ bank["bank_k"].transpose(-1, -2) * s + lb[:, :, None, :]
    lbk = lbk.masked_fill(~vis_b[:, None], -math.inf)
    pr = torch.softmax(torch.cat([lw, lbk], -1), -1)
    ref = pr @ torch.cat([v, bank["bank_v"]], 2)
    torch.testing.assert_close(o, ref, atol=1e-5, rtol=1e-4)
    torch.testing.assert_close(mw, pr[..., :T].sum((1, 2)), atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(mb, pr[..., T:].sum((1, 2)), atol=1e-4, rtol=1e-4)


def test_empty_bank_equals_c2_without_bank():
    m = _model()
    plain = HybridLM(make_config("C2", "tiny", bank_size=0, write_gate_init_bias=0.5, write_local_window=8)).eval()
    plain.load_state_dict(m.state_dict(), strict=False)
    x = _ids(m, 2, 30)
    torch.testing.assert_close(m(x, state=m.new_state())["logits"], plain(x)["logits"], atol=1e-5, rtol=1e-4)


# ---------------------------------------------------------------- 1. capacity
def test_1_capacity_is_fixed():
    m = _model()
    i = _s_layers(m)[0]
    st = m.new_state()
    sizes, fills = [], []
    for w in range(10):  # 10 windows of 16 written tokens = 10 x m writes
        m(_ids(m, 1, 16, seed=w), state=st)
        sizes.append(_bytes(st[i]))
        fills.append(int(st[i]["bank_valid"].sum()))
        assert st[i]["bank_k"].shape[2] == M
    assert int(st[i]["bank_counter"]) == 160
    assert fills == [M] * 10
    assert len(set(sizes)) == 1  # same bytes after the first m as after 10 m
    # the softmax always spans T window keys + m bank slots, whatever was written before
    att = m.blocks[i].mixer
    seen = []
    orig = att._bank_attend
    att._bank_attend = lambda q, qr, k, v, mw, bank, vb, lb: seen.append(k.shape[2] + bank["bank_k"].shape[2]) or orig(q, qr, k, v, mw, bank, vb, lb)
    m(_ids(m, 1, 16, seed=99), state=st)
    m(_ids(m, 1, 16, seed=98), state=st)
    assert seen == [16 + M, 16 + M]


# ---------------------------------------------------------------- 2. eviction
def test_2a_lowest_usage_replaced_ties_to_oldest():
    bank = _hand_bank(usage=[5.0, 1.0, 1.0, 3.0], seq=[1, 7, 4, 2])  # slots 1 and 2 tie; slot 2 is older
    _commit(bank, _cand(1, 1))
    keys = sorted(bank["bank_k"][0, 0, :, 0].tolist())
    assert keys == [0.0, 1.0, 3.0, 100.0]  # slot 2 (usage 1, seq 4) was replaced
    bank = _hand_bank(usage=[5.0, 1.0, 1.0, 3.0], seq=[1, 7, 4, 2])
    _commit(bank, _cand(1, 2))
    assert sorted(bank["bank_k"][0, 0, :, 0].tolist()) == [0.0, 3.0, 100.0, 100.0]  # both usage-1 slots
    assert bank["bank_valid"].all()
    assert sorted(bank["bank_age"][0].tolist()) == [1, 1, 2, 2]  # new entries age 1, kept ones one older


def test_2b_usage_update_matches_hand_computation():
    bank = _hand_bank(usage=[2.0, 0.5, 1.0, 4.0], seq=[1, 2, 3, 4])
    mass = torch.tensor([[0.25, 1.5, 0.0, 0.75]])
    _commit(bank, _cand(1, 1, valid=torch.zeros(1, 1, dtype=torch.bool)), mass_bank=mass)
    expect = {0: 0.99 * 2 + 0.25, 1: 0.99 * 0.5 + 1.5, 2: 0.99 * 1.0, 3: 0.99 * 4 + 0.75}
    for slot in range(4):
        j = int((bank["bank_k"][0, 0, :, 0] == slot).nonzero())
        assert bank["bank_usage"][0, j].item() == pytest.approx(expect[slot], rel=1e-6)
        assert bank["bank_age"][0, j].item() == 2
    # and the mass the layer reports is the attention it computed (see the reference test),
    # so in the model usage = 0.99 x old + mass received:
    m = _model()
    i = _s_layers(m)[0]
    st = m.new_state()
    m(_ids(m, 1, 16), state=st)
    old = st[i]["bank_usage"].clone()
    seq_old = st[i]["bank_seq"].clone()
    cache = m.new_cache(_bank_copy(st))
    m(_ids(m, 1, 5, seed=3), cache=cache)
    mass_b = cache[i]["bank_mass"]
    m(_ids(m, 1, 5, seed=3), state=st)  # same window as a training forward: commits
    for j in range(M):
        hit = (st[i]["bank_seq"][0] == seq_old[0, j]).nonzero()
        if len(hit):
            assert st[i]["bank_usage"][0, hit[0, 0]].item() == pytest.approx(0.99 * old[0, j].item() + mass_b[0, j].item(), rel=1e-5)


def test_2c_slot_attended_every_window_survives_10m_writes():
    m, per = 8, 2
    bank = _hand_bank(m=m, usage=[0.0] * m, seq=list(range(1, m + 1)))
    tracked = 3  # seq of the slot that is attended every window
    for w in range(5 * m):  # 5 m windows x 2 writes = 10 m writes
        mass = torch.zeros(1, m)
        j = (bank["bank_seq"][0] == tracked).nonzero()
        assert len(j) == 1, f"tracked slot evicted at window {w}"
        mass[0, j[0, 0]] = 1.0
        _commit(bank, _cand(1, per, value=float(w), mass=torch.full((1, per), 0.1)), mass_bank=mass)
    assert int(bank["bank_counter"]) == m + 10 * m
    assert (bank["bank_seq"][0] == tracked).sum() == 1


# ---------------------------------------------------------------- 3. persistence across sessions
def test_3_session_carries_bank_and_new_session_is_empty():
    m = _model()
    a, b = _ids(m, 1, 20, seed=1), _ids(m, 1, 12, seed=2)
    st = m.new_state()
    m(a, state=st)
    ref = m(b, state=st)["logits"]  # two consecutive windows of the training path
    cache = m.new_cache(m.new_state())
    m(a, cache=cache)  # session 1 (prefill)
    s1 = m.end_session(cache)
    cache = m.new_cache(s1)
    out = torch.cat([m(b[:, t:t + 1], cache=cache)["logits"] for t in range(b.shape[1])], 1)  # session 2
    torch.testing.assert_close(out, ref, atol=1e-4, rtol=1e-4)
    # generate() carries the same state and uses it
    g1 = m.generate(b, 6, state=_bank_copy(s1))
    g0 = m.generate(b, 6, state=m.new_state())
    assert (m(b, state=_bank_copy(s1))["logits"] - m(b, state=m.new_state())["logits"]).abs().max() > 1e-3
    assert g1.shape == g0.shape
    fresh = m.new_state()
    assert all(fresh[i] == {} for i in _s_layers(m))  # a new session starts with no entries


# ---------------------------------------------------------------- 4. save and load
_LOAD_SCRIPT = r"""
import sys, torch
from hybridlm.config import make_config
from hybridlm.model import HybridLM
torch.manual_seed(0)
m = HybridLM(make_config("C2", "tiny", bank_size=16, write_gate_init_bias=0.5, write_local_window=8)).eval()
m.load_state_dict(torch.load(sys.argv[1], weights_only=True))
st = m.load_banks(sys.argv[2])
torch.save({"logits": m(torch.load(sys.argv[3], weights_only=True), state=st)["logits"],
            "state": [None if s is None else dict(s) for s in st]}, sys.argv[4])
"""


def test_4_save_load_round_trip_in_a_fresh_process(tmp_path):
    m = _model()
    st = m.new_state()
    for w in range(3):
        m(_ids(m, 1, 16, seed=w), state=st)
    probe = _ids(m, 1, 10, seed=7)
    banks_only = m.new_state()
    for i in _s_layers(m):
        banks_only[i] = {k: v.clone() for k, v in st[i].items()}
    ref = m(probe, state=_bank_copy(banks_only))["logits"]
    m.save_banks(st, tmp_path / "bank.pt")
    torch.save(m.state_dict(), tmp_path / "w.pt")
    torch.save(probe, tmp_path / "probe.pt")
    subprocess.run([sys.executable, "-c", _LOAD_SCRIPT, str(tmp_path / "w.pt"), str(tmp_path / "bank.pt"),
                    str(tmp_path / "probe.pt"), str(tmp_path / "out.pt")], check=True)
    got = torch.load(tmp_path / "out.pt", weights_only=False)
    torch.testing.assert_close(got["logits"], ref, atol=1e-5, rtol=1e-4)
    loaded = m.load_banks(tmp_path / "bank.pt")
    for i in _s_layers(m):
        for k in memory.bank_keys(st[i]):
            assert torch.equal(loaded[i][k], st[i][k]), k  # bit for bit


def test_4_load_refuses_other_config_or_weights(tmp_path):
    m = _model()
    st = m.new_state()
    m(_ids(m, 1, 16), state=st)
    m.save_banks(st, tmp_path / "bank.pt")
    other = _model(seed=1)
    with pytest.raises(ValueError, match="different config or weights"):
        other.load_banks(tmp_path / "bank.pt")
    with torch.no_grad():
        m.blocks[0].mlp.up.weight[0, 0] += 1e-3  # one weight changed
    with pytest.raises(ValueError, match="different config or weights"):
        m.load_banks(tmp_path / "bank.pt")
    bigger = _model(bank=32)
    with pytest.raises(ValueError, match="different config or weights"):
        bigger.load_banks(tmp_path / "bank.pt")


# ---------------------------------------------------------------- 5. retrieval
def test_5_stored_key_is_retrieved():
    m = _model()
    i = _s_layers(m)[0]
    att = m.blocks[i].mixer
    x = torch.randn(1, 1, m.cfg.d_model)
    h = m.blocks[i].norm1(x)
    q_raw = att.q_proj(h).view(1, att.nh, att.hd)  # T = 1
    st = m.new_state()
    bank = memory.ensure_bank(st[i], 1, M, att.nkv, att.hd, "cpu", torch.float32)
    target = torch.randn(att.nkv, att.hd) * 5
    s = 1 / math.sqrt(att.hd)
    with torch.no_grad():
        bank["bank_k"][0, :, 0] = q_raw[0] * (12.0 / (q_raw[0].pow(2).sum(-1, keepdim=True) * s))  # logit 12
        bank["bank_v"][0, :, 0] = target
    bank["bank_valid"][0, 0] = True
    bank["bank_age"][0, 0] = 1
    cache = [dict() for _ in m.blocks]
    cache[i] = {"bank": bank}
    o_with = att(h, cache=cache[i])
    mass = cache[i]["bank_mass"][0, 0].item() / att.nh  # per head, single query
    assert mass > 0.5
    o_without = att(h, cache={})
    assert att.nkv == att.nh
    goal = att.o_proj(target.reshape(1, 1, -1).to(h.dtype))
    assert (o_with - goal).norm() < (o_without - goal).norm()  # output moves toward the stored value


# ---------------------------------------------------------------- 6. boundaries
def _two_windows(m, a, b, resets_b, scope, repo=None):
    st = m.new_state()
    kw = {} if repo is None else {"repo_ids": torch.full_like(a, repo[0])}
    m(a, state=st, **kw)
    kw = {} if repo is None else {"repo_ids": torch.full_like(b, repo[1])}
    return m(b, state=st, resets=resets_b, **kw)["logits"]


def test_6a_doc_scope_isolates_documents():
    m = _model(bank_scope="doc")
    a1, a2, b = _ids(m, 1, 20, seed=1), _ids(m, 1, 20, seed=2), _ids(m, 1, 16, seed=3)
    r = torch.zeros(1, 16, dtype=torch.bool)
    r[0, 0] = True  # document B starts at window 2
    torch.testing.assert_close(_two_windows(m, a1, b, r, "doc"), _two_windows(m, a2, b, r, "doc"), atol=0, rtol=0)
    # the same windows with scope session: A reaches B through the bank (the test is sensitive)
    ms = _model(bank_scope="session")
    assert (_two_windows(ms, a1, b, r, "session") - _two_windows(ms, a2, b, r, "session")).abs().max() > 1e-4
    # mid-window: entries of the old document are masked from the boundary token on
    st = m.new_state()
    m(a1, state=st)
    i = _s_layers(m)[0]
    r2 = torch.zeros(1, 16, dtype=torch.bool)
    r2[0, 6] = True
    doc, repo = memory.token_tags(st[i], 1, 16, "cpu", r2)
    vis = memory.visibility(st[i], doc, repo, "doc")
    assert vis[0, :6].any(-1).all() and not vis[0, 6:].any()


def test_6b_repo_scope_keeps_entries_within_a_repository():
    m = _model(bank_scope="repo")
    a1, a2, b = _ids(m, 1, 20, seed=1), _ids(m, 1, 20, seed=2), _ids(m, 1, 16, seed=3)
    r = torch.zeros(1, 16, dtype=torch.bool)
    r[0, 0] = True  # file 2 starts at window 2
    same = (_two_windows(m, a1, b, r, "repo", (7, 7)) - _two_windows(m, a2, b, r, "repo", (7, 7))).abs().max()
    assert same > 1e-4  # file 1's entries are visible in file 2 of the same repository
    torch.testing.assert_close(_two_windows(m, a1, b, r, "repo", (7, 8)), _two_windows(m, a2, b, r, "repo", (7, 8)),
                               atol=0, rtol=0)  # and invisible once the repository changes


def test_6c_lanes_never_see_each_others_banks():
    m = _model(bank_scope="session")
    w1 = _ids(m, 2, 20, seed=1)
    w1b = w1.clone()
    w1b[0] = _ids(m, 1, 20, seed=9)[0]  # only lane 0's first window differs
    w2 = _ids(m, 2, 16, seed=3)
    outs = []
    for first in (w1, w1b):
        st = m.new_state()
        m(first, state=st)
        outs.append(m(w2, state=st)["logits"])
    torch.testing.assert_close(outs[0][1], outs[1][1], atol=0, rtol=0)
    assert (outs[0][0] - outs[1][0]).abs().max() > 1e-4


# ---------------------------------------------------------------- 7. decoding agrees
@pytest.mark.parametrize("gate_bias", [0.5, 0.0, -0.3])
def test_7_decode_matches_full_forward_over_the_same_bank(gate_bias):
    m = _model(write_gate_init_bias=gate_bias)
    with torch.no_grad():
        for i in _s_layers(m):
            m.blocks[i].mixer.write_gate.weight.normal_(0, 0.5)  # mixed write decisions
            m.blocks[i].mixer.bank_age_bias.normal_()
    st = m.new_state()
    for w in range(3):
        m(_ids(m, 1, 16, seed=w), state=st)
    x = _ids(m, 1, 24, seed=5)
    full_state = _bank_copy(st)
    ref = m(x, state=full_state)["logits"]
    cache = m.new_cache(_bank_copy(st))
    out = torch.cat([m(x[:, :5], cache=cache)["logits"]] +
                    [m(x[:, t:t + 1], cache=cache)["logits"] for t in range(5, 24)], 1)
    torch.testing.assert_close(out, ref, atol=1e-4, rtol=1e-4)
    dec_state = m.end_session(cache)  # and the bank commit at the end of decoding matches the window's
    for i in _s_layers(m):
        for k in memory.bank_keys(full_state[i]):
            torch.testing.assert_close(dec_state[i][k], full_state[i][k], atol=1e-4, rtol=1e-4, msg=k)


# ---------------------------------------------------------------- 8. no gradient leak
def test_8_bank_has_no_graph_and_backward_stops_at_the_window():
    m = _model().train()
    seen = []
    hook = m.embed.register_forward_hook(lambda mod, inp, out: seen.append(out))
    st = m.new_state()
    x1, x2 = _ids(m, 2, 17, seed=1), _ids(m, 2, 17, seed=2)
    m(x1[:, :-1], labels=x1[:, 1:], state=st)
    st = m.detach_state(st)  # as the training loop does
    for i in _s_layers(m):
        for k in memory.bank_keys(st[i]):
            assert st[i][k].grad_fn is None and not st[i][k].requires_grad, k
    reached = []
    seen[0].register_hook(lambda g: reached.append(True))
    out = m(x2[:, :-1], labels=x2[:, 1:], state=st)
    out["total"].backward()
    hook.remove()
    assert not reached, "backward reached the previous window"
    for i in _s_layers(m):
        for k in memory.bank_keys(st[i]):
            assert st[i][k].grad_fn is None and not st[i][k].requires_grad, k
        att = m.blocks[i].mixer
        assert att.bank_bias.grad is not None and att.bank_age_bias.grad is not None  # the bank is read


# ---------------------------------------------------------------- training loop with banks
def test_training_with_banks_resumes_exactly(tmp_path):
    data = _write_data(tmp_path / "d")
    kw = dict(variant="C2", size="tiny", data=str(data), mix={"text": 0.5, "code": 0.5}, seq_len=32,
              batch_size=2, grad_accum=2, lr=1e-3, warmup_steps=2, log_every=1, eval_every=1000,
              eval_batches=1, device="cpu", loader="lanes", carry_state=True, soft_gate_frac=0.0,
              model_overrides={"bank_size": 8, "write_gate_init_bias": 0.5})
    a = train(TrainConfig(out=str(tmp_path / "a"), steps=6, ckpt_every=6, **kw))
    train(TrainConfig(out=str(tmp_path / "b"), steps=6, ckpt_every=3, stop_after=3, **kw))
    ck = torch.load(tmp_path / "b" / "ckpt.pt", weights_only=False)
    s_idx = [i for i, ch in enumerate(a.cfg.layout) if ch == "S"]
    assert int(ck["lanes"]["state"][0][s_idx[0]]["bank_valid"].sum()) > 0  # the banks are checkpointed
    b = train(TrainConfig(out=str(tmp_path / "b"), steps=6, ckpt_every=3, **kw))
    for (n, p), (_, q) in zip(a.state_dict().items(), b.state_dict().items()):
        torch.testing.assert_close(p, q, msg=n)


def test_staleness_measurement():
    m = _model(bank_store_inputs=True).train()
    opt = torch.optim.SGD(m.parameters(), lr=0.5)
    st = m.new_state()
    for w in range(4):
        x = _ids(m, 1, 9, seed=w)
        m(x[:, :-1], labels=x[:, 1:], state=st)
        if w == 0:
            fresh = memory.staleness(m, st)
        m(x[:, :-1], labels=x[:, 1:])["total"].backward()
        opt.step()
        opt.zero_grad()
        st = m.detach_state(st)
    first = next(iter(fresh.values()))
    assert all(r["k_cos"] > 0.9999 for r in first.values())  # just written, same weights
    later = memory.staleness(m, st)
    worst = min(r["k_cos"] for L in later.values() for r in L.values())
    assert worst < 0.9999  # after updates, stored keys differ from what the weights now compute


# ---------------------------------------------------------------- evaluation paths for E4 / E5
def test_windowed_recall_scoring():
    from hybridlm.evals.text_recall import score_item

    torch.manual_seed(0)
    a0 = HybridLM(make_config("A0", "tiny")).eval()
    g = torch.Generator().manual_seed(1)
    item = {"prompt": torch.randint(3, 500, (70,), generator=g).tolist(), "answer": [5, 6, 7]}
    # A0 is recurrent only, so carrying the state across windows equals one long pass
    assert score_item(a0, item, "cpu", window=16) == score_item(a0, item, "cpu")
    m = _model(bank_scope="session")
    for kw in ({}, {"banks": False}, {"carry": False}):
        acc, exact = score_item(m, item, "cpu", window=16, **kw)
        assert 0 <= acc <= 1 and isinstance(exact, bool)


def test_lane_validation_loss(tmp_path):
    from hybridlm.train import evaluate_lanes

    data = _write_data(tmp_path / "d", n_docs=(60, 40))
    m = _model()
    r = evaluate_lanes(m, data, {"text": 0.5, "code": 0.5}, 32, 2, 6, "cpu")
    assert r["tokens_all"] == 6 * 2 * 32 and r["tokens_later"] > 0
    assert r["tokens_0_1T"] + r["tokens_later"] == r["tokens_all"]
    assert r["tokens_1T_2T"] + r["tokens_2T_4T"] + r["tokens_4T_8T"] + r["tokens_8T_up"] == r["tokens_later"]
    no_bank = evaluate_lanes(m, data, {"text": 0.5, "code": 0.5}, 32, 2, 6, "cpu", banks=False)
    reset = evaluate_lanes(m, data, {"text": 0.5, "code": 0.5}, 32, 2, 6, "cpu", carry=False)
    assert r["loss_later"] != no_bank["loss_later"]  # the bank is read
    assert r["loss_later"] != reset["loss_later"]
