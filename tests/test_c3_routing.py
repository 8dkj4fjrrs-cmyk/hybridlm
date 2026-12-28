"""C3 (routed attention): causal per-token routing, packed computation, gradients and budget.

The routing rule is m_t = [sigmoid(w.x_t + b) > threshold]. Only routed tokens get a query;
they are gathered into a packed tensor, attend to every earlier key and are scattered back.
These tests check that the rule is causal, that training-mode and decoding-mode computation
agree, that the packed path equals a dense compute-everything-then-mask reference, that
gradients reach the router for routed and unrouted tokens, that the budget loss converges,
and that unrouted tokens really skip the query and attention computation.
"""
import pytest
import torch
from torch.utils.flop_counter import FlopCounterMode

from hybridlm.config import make_config
from hybridlm.layers.attention import Attention
from hybridlm.model import HybridLM

SMALL = dict(write_local_window=8, window=16, sparse_block=8, sparse_topk=2, sparse_window=8)


def _layer(backend="blocked", probe=0.0, seed=0, bias=0.0, std=0.3, **kw):
    torch.manual_seed(seed)
    kw = {"route_pack_multiple": 8, "route_block": 16, **SMALL, **kw}
    cfg = make_config("C3", "tiny", route_backend=backend, route_probe_frac=probe, **kw)
    a = Attention(cfg, "routed")
    for mod in (a.q_proj, a.k_proj, a.v_proj, a.o_proj):
        torch.nn.init.normal_(mod.weight, std=0.05)
    torch.nn.init.normal_(a.router.weight, std=std)
    torch.nn.init.constant_(a.router.bias, bias)
    return a, cfg


def _model(**kw):
    torch.manual_seed(0)
    m = HybridLM(make_config("C3", "tiny", **{**SMALL, **kw})).eval()
    for b in m.blocks:
        if b.kind == "Q":
            b.mixer.router.weight.data.normal_(0, 0.5)
            b.mixer.router.bias.data.zero_()
    return m


def _decisions(layer, x):
    return torch.sigmoid(layer.router(x).float()).squeeze(-1) > layer.route_threshold


# ---------------------------------------------------------------- causal routing
def test_routing_is_causal():
    a, cfg = _layer()
    a.eval()
    x = torch.randn(2, 64, cfg.d_model)
    y = a(x)
    m = _decisions(a, x)
    assert 0 < m.float().mean() < 1, "need a mix of routed and unrouted tokens"
    x2 = x.clone()
    x2[:, 40:] = torch.randn_like(x2[:, 40:])  # change only the future
    y2 = a(x2)
    m2 = _decisions(a, x2)
    assert torch.equal(m[:, :40], m2[:, :40])
    torch.testing.assert_close(y[:, :40], y2[:, :40], atol=1e-6, rtol=1e-5)


def test_model_outputs_are_causal():
    m = _model()
    x = torch.randint(0, m.cfg.vocab_size, (1, 48))
    x2 = x.clone()
    x2[:, 30:] = torch.randint(0, m.cfg.vocab_size, (1, 18))
    with torch.no_grad():
        a, b = m(x)["logits"], m(x2)["logits"]
    torch.testing.assert_close(a[:, :30], b[:, :30], atol=1e-5, rtol=1e-5)


# ---------------------------------------------------------------- train and decode agree
@pytest.mark.parametrize("backend", ["blocked", "dense", "flex"])
def test_decoding_matches_full_forward(backend):
    m = _model(route_backend=backend, route_pack_multiple=8, route_block=16)
    x = torch.randint(0, m.cfg.vocab_size, (1, 40))
    with torch.no_grad():
        full = m(x)["logits"]
        cache = m.new_cache()
        steps = [m(x[:, :17], cache=cache)["logits"]]  # prefill a chunk, then one token at a time
        for t in range(17, 40):
            steps.append(m(x[:, t:t + 1], cache=cache)["logits"])
    torch.testing.assert_close(torch.cat(steps, 1), full, atol=1e-4, rtol=1e-4)


def test_decoding_uses_the_same_decisions():
    a, cfg = _layer()
    a.eval()
    x = torch.randn(1, 32, cfg.d_model)
    full_rate = None
    with torch.no_grad():
        a(x)
        full_rate = a.stats["route_rate"]
        cache, rates = {}, []
        for t in range(32):
            a(x[:, t:t + 1], cache=cache)
            rates.append(a.stats["route_rate"])
    assert abs(sum(rates) / 32 - full_rate) < 1e-9
    assert torch.equal(torch.tensor(rates) > 0.5, _decisions(a, x)[0])


def test_generate_uses_cache_consistently():
    m = _model()
    x = torch.randint(0, m.cfg.vocab_size, (1, 30))
    assert torch.equal(m.generate(x, 10, use_cache=True), m.generate(x, 10, use_cache=False))


# ---------------------------------------------------------------- gather / scatter and the dense reference
@pytest.mark.parametrize("backend", ["blocked", "flex"])
@pytest.mark.parametrize("train", [False, True])
def test_packed_path_matches_dense_reference(backend, train):
    torch.manual_seed(1)
    x = torch.randn(3, 50, make_config("C3", "tiny").d_model)
    a, _ = _layer(backend)
    ref, _ = _layer("dense")
    ref.load_state_dict(a.state_dict())
    a.train(train), ref.train(train)
    y, y_ref = a(x), ref(x)
    torch.testing.assert_close(y, y_ref, atol=1e-5, rtol=1e-4)
    m = _decisions(a, x)
    assert (y[~m] == 0).all(), "unrouted tokens must add exactly zero"
    assert (y[m].abs().sum(-1) > 0).all()
    if train:
        assert abs(a.aux_loss.item() - ref.aux_loss.item()) < 1e-7


def test_packed_handles_different_counts_per_row_and_empty_rows():
    a, cfg = _layer()
    ref, _ = _layer("dense")
    ref.load_state_dict(a.state_dict())
    x = torch.randn(3, 40, cfg.d_model)
    torch.nn.init.zeros_(a.router.weight), torch.nn.init.zeros_(ref.router.weight)
    with torch.no_grad():  # route nothing at all
        a.router.bias.fill_(-5.0), ref.router.bias.fill_(-5.0)
        assert (a(x) == 0).all() and (ref(x) == 0).all()
    torch.nn.init.normal_(a.router.weight, std=0.3)
    ref.load_state_dict(a.state_dict())
    with torch.no_grad():
        a.router.bias.zero_(), ref.router.bias.zero_()
        x[1] = x[1] * 0 + x[1, :1]  # row 1: one repeated token -> all routed or none
        torch.testing.assert_close(a(x), ref(x), atol=1e-5, rtol=1e-4)


# ---------------------------------------------------------------- gradients
def test_routed_tokens_train_every_projection_and_the_router():
    a, cfg = _layer(probe=0.0)
    a.train()
    x = torch.randn(2, 48, cfg.d_model)
    (a(x) * torch.randn(2, 48, cfg.d_model)).sum().backward()
    for p in (a.q_proj.weight, a.k_proj.weight, a.v_proj.weight, a.o_proj.weight, a.router.weight):
        assert p.grad is not None and p.grad.abs().sum() > 0


def test_probe_is_zero_forward_and_gives_unrouted_tokens_the_routed_gradient():
    """With probe_frac = 1 every unrouted token is a probe. The forward output must equal
    the no-probe output, and the gradient of the loss w.r.t. each unrouted token's router
    probability must equal <dL/dy_t, W_o o_t>, the gradient it would get if routed."""
    torch.manual_seed(3)
    a, cfg = _layer(probe=1.0)
    a.train()
    x = torch.randn(2, 40, cfg.d_model)
    g = torch.randn(2, 40, cfg.d_model)
    m = _decisions(a, x)
    assert m.any() and (~m).any()

    r_holder = {}
    orig = a.router.forward
    def spy(inp):  # capture r so we can read its gradient
        z = orig(inp)
        z.retain_grad()
        r_holder["z"] = z
        return z
    a.router.forward = spy
    y_probe = a(x)
    (y_probe * g).sum().backward()
    gz_probe = r_holder["z"].grad.squeeze(-1)  # d loss / d logit

    b, _ = _layer(probe=0.0)
    b.load_state_dict(a.state_dict())
    b.train()
    torch.testing.assert_close(b(x), y_probe, atol=1e-6, rtol=1e-5)  # probes add nothing forward

    # expected: logit gradient if every token were routed, i.e. soft mode (all run, scale r)
    c, _ = _layer(probe=0.0)
    c.load_state_dict(a.state_dict())
    c.train()
    c.route_hard = False
    orig_c = c.router.forward
    def spy_c(inp):
        z = orig_c(inp)
        z.retain_grad()
        r_holder["zc"] = z
        return z
    c.router.forward = spy_c
    c.aux_loss = None
    (c(x) * g).sum().backward()
    gz_all = r_holder["zc"].grad.squeeze(-1)
    # remove the budget-loss part, which differs between hard and soft modes only through m
    # (here the task loss alone was backpropagated, aux_loss is not in the sum)
    torch.testing.assert_close(gz_probe[~m], gz_all[~m], atol=1e-6, rtol=1e-4)
    torch.testing.assert_close(gz_probe[m], gz_all[m], atol=1e-6, rtol=1e-4)


def test_without_probe_unrouted_tokens_get_no_task_gradient():
    a, cfg = _layer(probe=0.0)
    a.train()
    x = torch.randn(2, 40, cfg.d_model)
    holder = {}
    orig = a.router.forward
    def spy(inp):
        z = orig(inp)
        z.retain_grad()
        holder["z"] = z
        return z
    with torch.no_grad():
        m = _decisions(a, x)
    a.router.forward = spy
    (a(x) * torch.randn(2, 40, cfg.d_model)).sum().backward()
    gz = holder["z"].grad.squeeze(-1)
    assert (gz[~m] == 0).all() and (gz[m] != 0).any()


# ---------------------------------------------------------------- budget convergence
@pytest.mark.parametrize("start_bias,budget", [(2.0, 0.5), (-3.0, 0.5), (2.0, 0.25)])
def test_budget_loss_converges_from_open_and_closed(start_bias, budget):
    a, cfg = _layer(bias=start_bias, std=0.02, route_budget=budget)
    a.train()
    opt = torch.optim.Adam(a.router.parameters(), lr=0.05)
    torch.manual_seed(0)
    xs = torch.randn(64, 32, cfg.d_model)
    for i in range(800):
        x = xs[torch.randint(0, 64, (8,))]
        a(x)
        opt.zero_grad()
        a.aux_loss.backward()
        opt.step()
    with torch.no_grad():
        rate = _decisions(a, xs).float().mean().item()
    assert abs(rate - budget) < 0.05, (start_bias, budget, rate)


# ---------------------------------------------------------------- computation really skipped
def test_unrouted_tokens_compute_no_query():
    a, cfg = _layer()
    a.eval()
    rows = []
    a.q_proj.register_forward_hook(lambda mod, inp, out: rows.append(inp[0].shape[1]))
    x = torch.randn(1, 64, cfg.d_model)
    n_routed = int(_decisions(a, x).sum())
    a(x)
    assert rows[-1] == n_routed < 64  # q_proj runs on the packed routed tokens only
    cache = {}
    with torch.no_grad():
        a(x[:, :1], cache=cache)
        before = len(rows)
        for t in range(1, 64):
            a(x[:, t:t + 1], cache=cache)
    m = _decisions(a, x)[0, 1:]
    assert len(rows) - before == int(m.sum()), "a decoded token that is not routed must not run q_proj"
    assert cache["k"].shape[2] == 64, "keys and values are still cached for every token"


def _flops(layer, x):
    """Executed FLOPs, split into linear projections (aten.mm/addmm) and the rest (attention)."""
    with FlopCounterMode(display=False) as fc:
        with torch.no_grad():
            layer(x)
    counts = fc.get_flop_counts()["Global"]
    lin = sum(v for k, v in counts.items() if str(k).split(".")[1] in ("mm", "addmm"))
    return lin, fc.get_total_flops() - lin


@pytest.mark.parametrize("bias", [-1.0, 0.0, 1.0])
def test_executed_flops_scale_with_route_rate(bias):
    torch.manual_seed(0)
    x = torch.randn(1, 512, make_config("C3", "tiny").d_model)
    a, cfg = _layer("blocked", bias=bias, std=0.05, route_block=16)
    dense, _ = _layer("dense", bias=bias, std=0.05)
    dense.load_state_dict(a.state_dict())
    a.eval(), dense.eval()
    rate = _decisions(a, x).float().mean().item()
    (lin_p, att_p), (lin_d, att_d) = _flops(a, x), _flops(dense, x)
    # attention: packed query blocks only see keys up to their last position
    assert a.stats["attn_pairs"] <= (rate + 0.15) * a.stats["attn_pairs_causal"], (rate, a.stats)
    assert att_p <= (rate + 0.15) * att_d, (rate, att_p / att_d)
    # projections: k, v (and the router) run for every token; q and o only for packed rows
    d, hq, hkv = cfg.d_model, cfg.attn_heads * cfg.attn_head_dim, cfg.attn_kv_heads * cfg.attn_head_dim
    T, n = 512, a.stats["packed_len"]
    expected = 2 * T * d * (2 * hkv + 1) + 2 * n * d * 2 * hq
    assert lin_p == expected, (lin_p, expected)
    assert n == int(round(rate * T))  # the blocked backend packs exactly the routed tokens


def test_route_guard_stops_a_run_whose_rate_runs_away(tmp_path):
    import pytest
    from hybridlm.train import TrainConfig, train

    # route_init_bias 6 keeps every token routed (rate 1 > 2 x 0.25) for the first steps
    kw = dict(variant="C3", size="tiny", data="synthetic:mqar", seq_len=128, batch_size=2, lr=1e-4,
              warmup_steps=1, log_every=1, eval_every=1000, device="cpu", steps=10, ckpt_every=100,
              soft_gate_frac=0.0, route_guard_steps=3, model_overrides={"route_budget": 0.25, "route_init_bias": 6.0})
    with pytest.raises(RuntimeError, match="route rate outside"):
        train(TrainConfig(out=str(tmp_path / "r"), **kw))
    assert (tmp_path / "r" / "ckpt.pt").exists()
