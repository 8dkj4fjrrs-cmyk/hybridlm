"""CUDA-only checks for S0: the paths CPU tests cannot exercise. Each test skips without
CUDA; the S0 job requires that none of them is skipped.

  - document masks with FlexAttention (full attention and C3's packed queries), against
    the SDPA / blocked references, eager and under torch.compile
  - C3's flex backend against the dense reference, with and without document masks
  - PM-2 in bf16 autocast against fp32
  - a compiled training step with doc_mask for T, B1, C2, C3 and C2 with a bank
"""
import pytest
import torch

from hybridlm.config import make_config
from hybridlm.model import HybridLM

cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
SMALL = dict(write_local_window=8, route_pack_multiple=8, route_block=16)


def _model(variant, **kw):
    torch.manual_seed(0)
    m = HybridLM(make_config(variant, "tiny", **{**SMALL, **kw})).cuda().eval()
    for b in m.blocks:
        if b.kind == "S":
            b.mixer.write_gate.weight.data.normal_(0, 0.5)
            b.mixer.write_gate.bias.data.zero_()
        if b.kind == "Q":
            b.mixer.router.weight.data.normal_(0, 0.5)
            b.mixer.router.bias.data.zero_()
    return m


def _two_docs(m, la=200, lb=312, batch=2):
    x = torch.randint(3, m.cfg.vocab_size, (batch, la + lb), device="cuda")
    resets = torch.zeros_like(x, dtype=torch.bool)
    resets[:, la] = True
    resets[1, 97] = True  # rows with different boundaries
    return x, resets


@cuda
@pytest.mark.parametrize("compiled", [False, True])
def test_flex_document_mask_matches_sdpa_reference(compiled):
    m = _model("T", doc_mask=True, attn_mask_backend="sdpa")
    x, r = _two_docs(m)
    with torch.no_grad():
        ref = m(x, resets=r)["logits"]
        for b in m.blocks:
            b.mixer.mask_backend = "flex"
        f = torch.compile(m) if compiled else m
        got = f(x, resets=r)["logits"]
    torch.testing.assert_close(got, ref, atol=2e-4, rtol=1e-3)


@cuda
@pytest.mark.parametrize("doc_mask", [False, True])
def test_c3_flex_matches_dense_reference(doc_mask):
    m = _model("C3", doc_mask=doc_mask, route_backend="dense")
    x, r = _two_docs(m)
    with torch.no_grad():
        ref = m(x, resets=r)["logits"]
        for b in m.blocks:
            if b.kind == "Q":
                b.mixer.route_backend = "flex"
        got = m(x, resets=r)["logits"]
    torch.testing.assert_close(got, ref, atol=2e-4, rtol=1e-3)


@cuda
def test_c3_flex_computes_fewer_pairs_than_full_attention():
    m = _model("C3", route_backend="flex", route_pack_multiple=128)
    x = torch.randint(3, m.cfg.vocab_size, (1, 4096), device="cuda")
    with torch.no_grad():
        m(x)
    st = [b.mixer.stats for b in m.blocks if b.kind == "Q"]
    for s in st:
        assert s["attn_pairs"] <= (s["route_rate"] + 0.1) * s["attn_pairs_causal"] * 1.15, s


@cuda
def test_pm2_bf16_matches_fp32():
    m = _model("C2", bank_size=64, doc_mask=True)
    x, r = _two_docs(m, batch=1)
    st32, st16 = m.new_state(), m.new_state()
    with torch.no_grad():
        for w in range(3):
            a = m(x, state=st32, resets=r)["logits"]
            with torch.autocast("cuda", dtype=torch.bfloat16):
                b = m(x, state=st16, resets=r)["logits"]
    assert (a.float() - b.float()).abs().mean() < 0.05 * a.float().abs().mean()
    i = next(i for i, blk in enumerate(m.blocks) if blk.kind == "S")
    assert torch.equal(st32[i]["bank_valid"], st16[i]["bank_valid"]) or \
        (st32[i]["bank_valid"] != st16[i]["bank_valid"]).float().mean() < 0.05


@cuda
@pytest.mark.parametrize("variant,kw", [("T", {}), ("B1", {}), ("C2", {"write_budget": 0.5}), ("C3", {}),
                                        ("C2", {"write_budget": 0.5, "bank_size": 64})])
def test_compiled_training_step_with_doc_mask(variant, kw):
    torch.manual_seed(0)
    m = HybridLM(make_config(variant, "tiny", doc_mask=True, **{**SMALL, **kw})).cuda().train()
    f = torch.compile(m)
    opt = torch.optim.AdamW(m.parameters(), lr=1e-3)
    x, r = _two_docs(m, batch=4)
    st = m.new_state() if m.cfg.bank_size else None
    for _ in range(3):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            o = f(x[:, :-1], labels=x[:, 1:], resets=r[:, :-1], state=st)
        o["total"].backward()
        opt.step()
        opt.zero_grad(set_to_none=True)
        if st is not None:
            st = m.detach_state(st)
    assert torch.isfinite(o["loss"]).item()
