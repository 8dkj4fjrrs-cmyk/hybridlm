import math
import pytest
import torch
import torch.nn.functional as F

from hybridlm.config import SIZES, VARIANTS, count_params, make_config
from hybridlm.model import HybridLM
from hybridlm.ops.delta_rule import chunk_gated_delta_rule_torch, recurrent_gated_delta_rule

SMALL = dict(write_local_window=8, window=16, sparse_block=8, sparse_topk=2, sparse_window=8)


def _inputs(B=2, T=150, H=3, K=16, V=32, seed=0):
    g = torch.Generator().manual_seed(seed)
    q = F.normalize(torch.randn(B, T, H, K, generator=g), dim=-1)
    k = F.normalize(torch.randn(B, T, H, K, generator=g), dim=-1)
    v = torch.randn(B, T, H, V, generator=g)
    gl = -torch.rand(B, T, H, generator=g) * 0.5
    beta = torch.rand(B, T, H, generator=g)
    s0 = torch.randn(B, H, K, V, generator=g)
    return q, k, v, gl, beta, s0


@pytest.mark.parametrize("chunk", [16, 32, 64])
def test_chunk_matches_recurrent(chunk):
    q, k, v, g, beta, s0 = _inputs()
    o1, s1 = recurrent_gated_delta_rule(q, k, v, g, beta, initial_state=s0, output_final_state=True)
    o2, s2 = chunk_gated_delta_rule_torch(q, k, v, g, beta, initial_state=s0, output_final_state=True, chunk_size=chunk)
    torch.testing.assert_close(o1, o2, atol=1e-5, rtol=1e-4)
    torch.testing.assert_close(s1, s2, atol=1e-5, rtol=1e-4)


def test_recurrent_matches_fla_reference():
    naive = pytest.importorskip("fla.ops.gated_delta_rule.naive")
    q, k, v, g, beta, s0 = _inputs()
    o1, s1 = recurrent_gated_delta_rule(q, k, v, g, beta, initial_state=s0, output_final_state=True)
    o2, s2 = naive.naive_recurrent_gated_delta_rule(q, k, v, beta, g, initial_state=s0, output_final_state=True)
    torch.testing.assert_close(o1, o2.float(), atol=1e-5, rtol=1e-4)
    torch.testing.assert_close(s1, s2.float(), atol=1e-5, rtol=1e-4)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_fla_kernel_matches_reference():
    pytest.importorskip("fla")
    from hybridlm.ops.delta_rule import gated_delta_rule

    q, k, v, g, beta, s0 = (x.cuda() for x in _inputs(T=300, K=64, V=128))
    o1, s1 = recurrent_gated_delta_rule(q, k, v, g, beta, initial_state=s0, output_final_state=True)
    o2, s2 = gated_delta_rule(q, k, v, g, beta, initial_state=s0, output_final_state=True, backend="fla")
    torch.testing.assert_close(o1, o2.float(), atol=2e-3, rtol=2e-3)
    torch.testing.assert_close(s1, s2.float(), atol=2e-3, rtol=2e-3)


@pytest.mark.parametrize("size", list(SIZES))
def test_params_matched_within_2pct(size):
    ref = count_params(make_config("A0", size))
    for v in VARIANTS:
        n = count_params(make_config(v, size))
        assert abs(n - ref) / ref < 0.02, (size, v, n, ref)


def _model(v, **kw):
    torch.manual_seed(0)
    cfg = make_config(v, "tiny", **{**SMALL, **kw})
    m = HybridLM(cfg).eval()
    for b in m.blocks:  # give C2 gates / C3 routers non-trivial decisions
        if b.kind == "S":
            b.mixer.write_gate.weight.data.normal_(0, 0.5)
        if b.kind == "Q":
            b.mixer.router.weight.data.normal_(0, 0.5)
    return m


@pytest.mark.parametrize("v", VARIANTS)
def test_cached_decoding_matches_full_forward(v):
    m = _model(v)
    x = torch.randint(0, m.cfg.vocab_size, (1, 70))
    with torch.no_grad():
        full = m(x)["logits"]
        cache = m.new_cache()
        parts = [m(x[:, :33], cache=cache)["logits"]]
        parts += [m(x[:, i:i + 1], cache=cache)["logits"] for i in range(33, 60)]
        parts.append(m(x[:, 60:], cache=cache)["logits"])  # multi-token chunk with a cache
    torch.testing.assert_close(full, torch.cat(parts, 1), atol=1e-4, rtol=1e-4)


@pytest.mark.parametrize("v", VARIANTS)
def test_causal(v):
    m = _model(v)
    x = torch.randint(0, m.cfg.vocab_size, (2, 64))
    y = x.clone()
    y[:, 40:] = torch.randint(0, m.cfg.vocab_size, (2, 24))
    with torch.no_grad():
        a, b = m(x)["logits"][:, :40], m(y)["logits"][:, :40]
    torch.testing.assert_close(a, b, atol=1e-5, rtol=1e-5)


def test_selective_cache_is_smaller():
    m = _model("C2")
    x = torch.randint(0, m.cfg.vocab_size, (1, 200))
    cache = m.new_cache()
    with torch.no_grad():
        m(x, cache=cache)
    rep = HybridLM.cache_report(cache, m.cfg)
    sel = [n for n, b in zip(rep["kv_entries_per_layer"], m.blocks) if b.kind == "S"]
    assert all(n < 200 for n in sel)
    for c, b in zip(cache, m.blocks):
        if b.kind == "S":
            assert c["n_written"] + m.cfg.write_local_window >= c["k"].shape[2]


def test_window_cache_is_bounded():
    m = _model("B3")
    x = torch.randint(0, m.cfg.vocab_size, (1, 100))
    cache = m.new_cache()
    with torch.no_grad():
        m(x, cache=cache)
    for c, b in zip(cache, m.blocks):
        if b.kind == "W":
            assert c["k"].shape[2] == m.cfg.window


def test_write_budget_loss_opens_a_closed_gate():
    """The budget loss must act on the hard write rate: with every gate value below
    0.5 nothing is written, so descent has to push the gates up, even though their
    mean already sits at the budget (the Stage 1 pilot's failure mode)."""
    m = _model("C2").train()
    for b in m.blocks:
        if b.kind == "S":
            torch.nn.init.zeros_(b.mixer.write_gate.weight)
            torch.nn.init.constant_(b.mixer.write_gate.bias, math.log(m.cfg.write_budget / (1 - m.cfg.write_budget)))
    x = torch.randint(0, m.cfg.vocab_size, (2, 64))
    m(x[:, :-1], labels=x[:, 1:])
    aux = m.aux_loss()
    assert aux.item() == pytest.approx(1.0, rel=1e-3)  # hard rate 0 vs budget: relative error 1
    aux.backward()
    for b in m.blocks:
        if b.kind == "S":
            assert b.mixer.write_gate.bias.grad.item() < 0  # descent raises the gate


@pytest.mark.parametrize("v", ["C2", "C3"])
def test_gates_get_gradients_and_aux_loss(v):
    m = _model(v).train()
    x = torch.randint(0, m.cfg.vocab_size, (2, 64))
    out = m(x[:, :-1], labels=x[:, 1:])
    assert out["aux_loss"] is not None
    out["total"].backward()
    for b in m.blocks:
        if b.kind in "SQ":
            gate = b.mixer.write_gate if b.kind == "S" else b.mixer.router
            assert gate.weight.grad is not None and gate.weight.grad.abs().sum() > 0


@pytest.mark.parametrize("v", VARIANTS)
def test_train_step_reduces_loss(v):
    torch.manual_seed(0)
    m = HybridLM(make_config(v, "tiny", **SMALL)).train()
    opt = torch.optim.AdamW(m.parameters(), lr=3e-3)
    x = torch.randint(0, 64, (4, 65))  # small sub-vocabulary so the model can fit it fast
    losses = []
    for _ in range(8):
        out = m(x[:, :-1], labels=x[:, 1:])
        opt.zero_grad()
        out["total"].backward()
        opt.step()
        losses.append(out["loss"].item())
    assert losses[-1] < losses[0] - 0.5, losses


def test_generate_uses_cache_consistently():
    for v in ["A0", "B1", "C2"]:
        m = _model(v)
        x = torch.randint(0, m.cfg.vocab_size, (1, 30))
        a = m.generate(x, 10, use_cache=True)
        b = m.generate(x, 10, use_cache=False)
        assert torch.equal(a, b), v


@pytest.mark.parametrize("size", ["125m", "350m"])
def test_memory_accounting(size):
    b1 = make_config("B1", size)
    b2 = make_config("B2", size)
    c2 = make_config("C2", size, write_budget=0.5, write_local_window=0)
    # the proposal's equal-memory comparison: B2 (1 in 8, full) == C2 (1 in 4, half written)
    assert b2.kv_cache_bytes(16384) == c2.kv_cache_bytes(16384)
    assert b1.kv_cache_bytes(16384) == 2 * b2.kv_cache_bytes(16384)
    assert make_config("A0", size).kv_cache_bytes(16384) == 0
