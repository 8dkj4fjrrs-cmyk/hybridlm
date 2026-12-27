"""Document isolation inside a training window (cfg.doc_mask).

With doc_mask, a window that holds the end of document A and the start of document B must
give, for B's tokens, exactly what a forward pass over B alone gives (and A's tokens what A
alone gives), in every layer type trained in stage 2: full attention (T, B1, B2), sliding
window (B3), selective writes (C2), C2 with the PM-2 bank, routed queries (C3, both packed
backends and the dense reference) and Gated DeltaNet (A0). Attention uses RoPE, which
depends only on relative positions, so B at offset 37 and B at offset 0 agree.

C1 (the reference block-sparse attention) is not trained in stage 2: its key mask is
isolated, but the choice of key blocks can still depend on another document's keys, so it
gets only the weaker check that nothing in A's part changes B's outputs when A is the same
length and aligned to a block.
"""
import pytest
import torch

from hybridlm.config import make_config
from hybridlm.model import HybridLM

SMALL = dict(write_local_window=8, window=16, sparse_block=8, sparse_topk=2, sparse_window=8,
             route_pack_multiple=8, route_block=16)
EOS = 2
LA, LB = 37, 59


def _model(variant, seed=0, **kw):
    torch.manual_seed(seed)
    m = HybridLM(make_config(variant, "tiny", doc_mask=True, **{**SMALL, **kw})).eval()
    for b in m.blocks:  # gates that make real decisions: some tokens written / routed, some not
        if b.kind == "S":
            b.mixer.write_gate.weight.data.normal_(0, 0.5)
            b.mixer.write_gate.bias.data.zero_()
        if b.kind == "Q":
            b.mixer.router.weight.data.normal_(0, 0.5)
            b.mixer.router.bias.data.zero_()
    return m


def _docs(vocab, seed=1):
    g = torch.Generator().manual_seed(seed)
    a = torch.randint(3, vocab, (1, LA), generator=g)
    b = torch.randint(3, vocab, (1, LB), generator=g)
    return a, b


CASES = [
    ("T", {}), ("B1", {}), ("B2", {}), ("B3", {}), ("A0", {}), ("C2", {"write_budget": 0.5}),
    ("C2", {"write_budget": 0.5, "bank_size": 16}),
    ("C3", {"route_backend": "blocked"}), ("C3", {"route_backend": "dense"}),
]


def _run(m, x, resets=None, doc_ids=None):
    st = m.new_state() if m.cfg.bank_size else None
    with torch.no_grad():
        return m(x, state=st, resets=resets, doc_ids=doc_ids)["logits"]


@pytest.mark.parametrize("variant,kw", CASES, ids=[f"{v}-{'-'.join(map(str, k.values())) or 'base'}" for v, k in CASES])
@pytest.mark.parametrize("source", ["resets", "doc_ids", "eos"])
def test_two_documents_in_one_window_equal_two_separate_passes(variant, kw, source):
    m = _model(variant, eos_id=EOS, **kw)
    a, b = _docs(m.cfg.vocab_size)
    if source == "eos":
        a = a.clone()
        a[0, -1] = EOS  # document A ends with its eos token, which belongs to A
    x = torch.cat([a, b], 1)
    resets = torch.zeros_like(x, dtype=torch.bool)
    resets[0, LA] = True
    doc_ids = resets.long().cumsum(1) + 5
    if source == "resets":
        both = _run(m, x, resets=resets)
    elif source == "doc_ids":
        both = _run(m, x, resets=resets, doc_ids=doc_ids)
    else:
        both = _run(m, x)  # boundaries from the eos token alone
    only_a, only_b = _run(m, a), _run(m, b)
    torch.testing.assert_close(both[:, :LA], only_a, atol=2e-5, rtol=1e-4)
    torch.testing.assert_close(both[:, LA:], only_b, atol=2e-5, rtol=1e-4)


@pytest.mark.parametrize("variant,kw", CASES[:2] + CASES[5:], ids=["T", "B1", "C2", "C2-bank", "C3-blocked", "C3-dense"])
def test_without_doc_mask_attention_does_read_the_previous_document(variant, kw):
    """The control: the pilot behaviour (doc_mask False) leaks across the boundary, so the
    test above would fail without the mask."""
    torch.manual_seed(0)
    m = _model(variant, **kw)
    m.cfg.doc_mask = False
    a, b = _docs(m.cfg.vocab_size)
    x = torch.cat([a, b], 1)
    resets = torch.zeros_like(x, dtype=torch.bool)
    resets[0, LA] = True
    both, only_b = _run(m, x, resets=resets), _run(m, b)
    assert (both[:, LA:] - only_b).abs().max() > 1e-3


@pytest.mark.parametrize("variant,kw", CASES, ids=[f"{v}-{'-'.join(map(str, k.values())) or 'base'}" for v, k in CASES])
def test_changing_document_a_never_changes_document_b(variant, kw):
    m = _model(variant, **kw)
    a, b = _docs(m.cfg.vocab_size)
    a2, _ = _docs(m.cfg.vocab_size, seed=7)
    resets = torch.zeros(1, LA + LB, dtype=torch.bool)
    resets[0, LA] = True
    y1 = _run(m, torch.cat([a, b], 1), resets=resets)
    y2 = _run(m, torch.cat([a2, b], 1), resets=resets)
    torch.testing.assert_close(y1[:, LA:], y2[:, LA:], atol=2e-5, rtol=1e-4)


def test_gradients_do_not_cross_the_boundary():
    """Training mode: the loss on B's tokens gives no gradient to A's embeddings."""
    for variant, kw in [("T", {}), ("C2", {"write_budget": 0.5}), ("C3", {"route_backend": "blocked"}), ("A0", {})]:
        m = _model(variant, **kw).train()
        a, b = _docs(m.cfg.vocab_size)
        x = torch.cat([a, b], 1)
        resets = torch.zeros_like(x, dtype=torch.bool)
        resets[0, LA] = True
        emb = m.embed(x).detach().requires_grad_(True)
        m.embed.forward = lambda ids, e=emb: e  # feed the leaf tensor in place of the lookup
        logits = m(x, resets=resets)["logits"]
        logits[:, LA:].float().logsumexp(-1).sum().backward()
        ga, gb = emb.grad[:, :LA].abs().max().item(), emb.grad[:, LA:].abs().max().item()
        # exactly 0 for T (boolean mask). About 3e-9 of B's gradient elsewhere, from fp32
        # rounding, not from a path across the boundary: C2's additive mask (-inf plus log p)
        # becomes a large finite negative in the fused CPU kernel, and the chunked delta rule
        # (A0, and the R layers of C2 / C3) forms decays from cumulative log-decay sums whose
        # cross-document terms cancel only up to rounding
        assert gb > 0.0 and ga <= 1e-6 * gb, (variant, ga, gb)


def test_c1_key_mask_is_isolated_when_documents_align_to_blocks():
    m = _model("C1")
    bs = m.cfg.sparse_block
    g = torch.Generator().manual_seed(3)
    a, a2 = (torch.randint(3, m.cfg.vocab_size, (1, 4 * bs), generator=g) for _ in range(2))
    b = torch.randint(3, m.cfg.vocab_size, (1, 5 * bs), generator=g)
    resets = torch.zeros(1, 9 * bs, dtype=torch.bool)
    resets[0, 4 * bs] = True
    y1 = _run(m, torch.cat([a, b], 1), resets=resets)
    y2 = _run(m, torch.cat([a2, b], 1), resets=resets)
    # blocks of A can still be chosen (and then masked), which changes how many of B's own
    # blocks are chosen; only the local-window part is guaranteed. Check the first block of B,
    # which sees only its local window.
    torch.testing.assert_close(y1[:, 4 * bs:4 * bs + m.cfg.sparse_window], y2[:, 4 * bs:4 * bs + m.cfg.sparse_window],
                               atol=2e-5, rtol=1e-4)


def test_window_without_a_boundary_is_unchanged_by_the_mask():
    for variant, kw in [("T", {}), ("C2", {"write_budget": 0.5}), ("C3", {"route_backend": "blocked"})]:
        m = _model(variant, eos_id=EOS, **kw)
        x = torch.randint(3, m.cfg.vocab_size, (2, 80))
        masked = _run(m, x)
        m.cfg.doc_mask = False
        torch.testing.assert_close(masked, _run(m, x), atol=2e-5, rtol=1e-4)


def test_decoding_is_not_masked_and_matches_a_single_document_forward():
    m = _model("C2", eos_id=EOS, write_budget=0.5)
    x = torch.randint(3, m.cfg.vocab_size, (1, 40))
    full = _run(m, x)
    cache = m.new_cache()
    with torch.no_grad():
        outs = [m(x[:, t:t + 1], cache=cache)["logits"] for t in range(40)]
    torch.testing.assert_close(torch.cat(outs, 1), full, atol=2e-5, rtol=1e-4)


def test_flex_backend_matches_sdpa_reference():
    try:
        from torch.nn.attention.flex_attention import flex_attention  # noqa: F401
    except ImportError:
        pytest.skip("no flex attention")
    if not torch.cuda.is_available():
        pytest.skip("FlexAttention is checked on CUDA (S0)")
    dev = "cuda"
    m = _model("T").to(dev)
    a, b = _docs(m.cfg.vocab_size)
    x = torch.cat([a, b], 1).to(dev)
    resets = torch.zeros_like(x, dtype=torch.bool)
    resets[0, LA] = True
    for blk in m.blocks:
        blk.mixer.mask_backend = "sdpa"
    ref = _run(m, x, resets=resets)
    for blk in m.blocks:
        blk.mixer.mask_backend = "flex"
    torch.testing.assert_close(_run(m, x, resets=resets), ref, atol=2e-4, rtol=1e-3)
