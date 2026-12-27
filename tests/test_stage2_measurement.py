"""Measurement code for stage 2 (manifest revision 3): evidence statistics, item sets without
document boundaries, one identifier item per file per cell, protocol W, PM-2 memory
accounting, per-document losses and route rates, and the doc_mask training paths."""
import json
import subprocess
import sys

import numpy as np
import pytest
import torch

from hybridlm import memory
from hybridlm.config import make_config
from hybridlm.evals import stats
from hybridlm.evals.efficiency import decode_speed
from hybridlm.evals.identifier import build_identifier_items
from hybridlm.evals.text_recall import build_suite, check_no_eos, join_documents, score_items, windowed_logits
from hybridlm.model import HybridLM
from hybridlm.tokenizer import load_tokenizer
from hybridlm.train import TrainConfig, evaluate_lanes, train

from test_pm1 import EOS, _write_data

SMALL = dict(write_local_window=8, window=16, sparse_block=8, sparse_topk=2, sparse_window=8,
             route_pack_multiple=8, route_block=16)


# ---------------------------------------------------------------- statistics
def test_cluster_bootstrap_widens_with_correlated_items_and_matches_the_point_estimate():
    rng = np.random.default_rng(0)
    n_files, per = 60, 8
    effect = rng.normal(0.05, 0.3, size=n_files)  # file-level effects: items of a file move together
    d = np.repeat(effect, per) + rng.normal(0, 0.02, size=n_files * per)
    files = np.repeat(np.arange(n_files), per)
    ctrl = np.zeros_like(d)
    clus = stats.paired_cluster_bootstrap(d, ctrl, files, n_boot=4000)
    naive = stats.paired_cluster_bootstrap(d, ctrl, np.arange(d.size), n_boot=4000)
    assert abs(clus["point"] - d.mean()) < 1e-12 and clus["n_clusters"] == n_files and clus["n_units"] == d.size
    assert (clus["hi"] - clus["lo"]) > 2 * (naive["hi"] - naive["lo"])  # per-item resampling is far too narrow


def test_weighted_bootstrap_point_is_token_weighted_mean():
    cand, ctrl, w = [1.0, 2.0, 4.0], [0.5, 2.0, 3.0], [10, 1, 5]
    ci = stats.paired_cluster_bootstrap(cand, ctrl, ["a", "b", "c"], weights=w, n_boot=500)
    assert ci["point"] == pytest.approx((10 * 0.5 + 0 + 5 * 1.0) / 16)


def test_evidence_classes():
    ci = lambda p, lo, hi: {"point": p, "lo": lo, "hi": hi, "n_clusters": 100, "n_units": 400}  # noqa: E731
    imp = stats.improvement(ci(0.05, 0.01, 0.09), 0.03)
    assert imp["threshold_met"] and imp["evidence"] == "supported"
    imp = stats.improvement(ci(0.04, -0.01, 0.09), 0.03)
    assert imp["threshold_met"] and imp["evidence"] == "inconclusive"  # threshold met, interval not
    assert stats.improvement(ci(-0.04, -0.08, -0.01), 0.03)["evidence"] == "contradicted"
    # loss: lower is better; a negative difference is an improvement
    assert stats.improvement(ci(-0.03, -0.05, -0.01), 0.02, higher_is_better=False)["evidence"] == "supported"
    ni = stats.non_inferiority(ci(0.01, -0.005, 0.02), 0.026)  # loss worse by 0.01, interval below margin
    assert ni["threshold_met"] and ni["evidence"] == "supported"
    ni = stats.non_inferiority(ci(0.02, 0.0, 0.04), 0.026)
    assert ni["threshold_met"] and ni["evidence"] == "inconclusive"
    assert stats.non_inferiority(ci(0.05, 0.03, 0.07), 0.026)["evidence"] == "contradicted"
    # recall: higher is better; a drop of more than 0.03 is worse
    assert stats.non_inferiority(ci(-0.01, -0.02, 0.0), 0.03, higher_is_better=True)["evidence"] == "supported"
    t = stats.timing([0.85, 0.88, 0.86, 0.95, 0.87], 0.90)
    assert t["threshold_met"] and t["evidence"] == "inconclusive"
    assert stats.timing([1.2, 1.15, 1.18, 1.2, 1.3], 1.10, kind="min")["evidence"] == "supported"


def test_verdicts():
    def crit(met=True, ev="supported"):
        return {"threshold_met": met, "evidence": ev}

    ok = stats.confirm(crit(), crit(), True)
    inc = stats.confirm(crit(), crit(True, "inconclusive"), True)
    assert ok["confirmed"] and not inc["confirmed"]
    v = lambda **c: stats.verdict(c, [k for k in c if k.startswith("b")], [k for k in c if k.startswith("c")])  # noqa: E731
    assert v(b1=ok, c1=ok) == "carry_forward"
    assert v(b1=inc, c1=ok) == "promising_inconclusive"  # never carried forward
    assert v(b1=stats.confirm(crit(), crit(False, "inconclusive"), True), c1=ok) == "not_confirmed"
    assert v(b1=stats.confirm(crit(False, "contradicted"), crit(), True), c1=ok) == "drop"
    assert v(b1=ok, c1=stats.confirm(crit(), crit(False, "contradicted"), True)) == "redesign"


# ---------------------------------------------------------------- item sets
def test_join_documents_removes_every_boundary():
    ids = np.array([5, 6, EOS, 7, EOS, EOS, 8, 9], dtype=np.uint16)
    j = join_documents(ids, EOS, [1, 1])
    assert EOS not in j and j.tolist() == [5, 6, 1, 1, 7, 1, 1, 1, 1, 8, 9]


def test_recall_items_hold_no_eos_and_identifier_cells_take_one_item_per_file():
    tok = load_tokenizer(None)  # bytes
    rng = np.random.default_rng(0)
    stream = np.concatenate([np.append(rng.integers(32, 127, size=int(rng.integers(50, 400))), EOS)
                             for _ in range(300)]).astype(np.uint16)
    filler = join_documents(stream, EOS, tok.encode("\n\n\n"))
    items = build_suite(tok, filler, filler, n=3, contexts=(1024,))
    assert items and check_no_eos(items, EOS) == 0
    assert check_no_eos([{"prompt": stream[:600].tolist(), "answer": []}], EOS) == 1  # the raw stream would fail
    files = []
    for f in range(40):  # several functions per file: the old builder reused files within a cell
        files.append("".join(f"def function_{f}_{g}_name(alpha, beta=3):\n    return alpha + beta\n\n" for g in range(4)))
    ident = build_identifier_items(tok, files, filler, distances=(64, 256), n_per=30, seed=0)
    assert ident and check_no_eos(ident, EOS) == 0
    cells = {}
    for it in ident:
        cells.setdefault((it["mode"], it["distance"]), []).append(it["file"])
    for c, fs in cells.items():
        assert len(fs) == len(set(fs)), f"cell {c} reuses a source file"
    recs = []
    m = HybridLM(make_config("A0", "tiny", vocab_size=256)).eval()
    score_items(m, ident[:6], per_item=recs)
    assert [r["cluster"] for r in recs] == [f"file{it['file']}" for it in ident[:6]]
    counts = stats.group_counts(recs)
    assert all(v["clusters"] <= v["items"] for v in counts.values())


# ---------------------------------------------------------------- protocol W
@pytest.mark.parametrize("variant,kw", [("T", {}), ("B1", {}), ("C3", {"route_backend": "blocked"})])
def test_protocol_w_attention_sees_nothing_from_earlier_windows(variant, kw):
    torch.manual_seed(0)
    m = HybridLM(make_config(variant, "tiny", **{**SMALL, **kw})).eval()
    x = torch.randint(3, m.cfg.vocab_size, (1, 96))
    with torch.no_grad():
        w = windowed_logits(m, x, 32, carry=True, banks=True)
        if variant == "T":  # no recurrent layer: every window is exactly a fresh pass
            alone = torch.cat([m(x[:, s:s + 32])["logits"][0] for s in (0, 32, 64)], 0)
            torch.testing.assert_close(w, alone, atol=2e-5, rtol=1e-4)
        else:
            # carrying (recurrent state only) differs from not carrying, but attention never
            # received a cache: the scoring path passes state=, never cache=
            nc = windowed_logits(m, x, 32, carry=False)
            fresh = torch.cat([m(x[:, s:s + 32])["logits"][0] for s in (0, 32, 64)], 0)
            torch.testing.assert_close(nc, fresh, atol=2e-5, rtol=1e-4)
            assert (w[32:] - nc[32:]).abs().max() > 1e-4


def test_protocol_w_for_a0_equals_one_long_pass():
    torch.manual_seed(0)
    m = HybridLM(make_config("A0", "tiny")).eval()
    x = torch.randint(3, m.cfg.vocab_size, (1, 96))
    with torch.no_grad():
        torch.testing.assert_close(windowed_logits(m, x, 32), m(x)["logits"][0], atol=1e-4, rtol=1e-4)


# ---------------------------------------------------------------- PM-2 memory accounting
def test_20m_inference_bank_bytes_match_the_manifest():
    cfg = make_config("C2", "20m", write_budget=0.5, bank_size=1024, bank_scope="doc", bank_store_inputs=True)
    state = []
    for ch in cfg.layout:
        if ch != "S":
            state.append(None)
            continue
        st = {}
        memory.ensure_bank(st, 1, cfg.bank_size, cfg.attn_kv_heads, cfg.attn_head_dim, "cpu", torch.bfloat16,
                           d_inputs=cfg.d_model)
        state.append(st)
    bm = memory.bank_memory(state)
    assert cfg.layout.count("S") == 2
    assert bm["inference_bytes"] == 3_229_728  # manifest section 6, both layers
    assert bm["diagnostic_bytes"] == 1_572_864
    assert bm["inference_bytes"] <= 4_000_000 < bm["inference_bytes"] + bm["diagnostic_bytes"]


def _bank_model(store=False, seed=0):
    torch.manual_seed(seed)
    m = HybridLM(make_config("C2", "tiny", bank_size=16, write_gate_init_bias=0.5, write_local_window=8,
                             bank_store_inputs=store)).eval()
    return m


def test_saved_inference_bank_excludes_diagnostics_and_round_trips(tmp_path):
    m = _bank_model(store=True)
    st = m.new_state()
    with torch.no_grad():
        for w in range(3):
            m(torch.randint(3, m.cfg.vocab_size, (1, 16), generator=torch.Generator().manual_seed(w)), state=st)
    m.save_banks(st, tmp_path / "bank.pt")
    memory.save_banks(m, st, tmp_path / "diag.pt", diagnostics=True)
    raw = torch.load(tmp_path / "bank.pt", weights_only=True)
    assert raw["diagnostics"] is False
    assert all("bank_h" not in layer for layer in raw["layers"].values())
    assert any("bank_h" in layer for layer in torch.load(tmp_path / "diag.pt", weights_only=True)["layers"].values())
    loaded = m.load_banks(tmp_path / "bank.pt")
    probe = torch.randint(3, m.cfg.vocab_size, (1, 10), generator=torch.Generator().manual_seed(9))
    banks_only = m.new_state()
    for i, s in enumerate(st):
        if s is not None and "bank_k" in s:
            banks_only[i] = {k: s[k].clone() for k in memory.bank_keys(s, diagnostics=False)}
            for k in memory.bank_keys(s, diagnostics=False):
                assert torch.equal(loaded[i][k], s[k]), k  # bit for bit
            assert "bank_h" not in loaded[i]
    with torch.no_grad():
        a = m(probe, state=banks_only)["logits"]
        b = m(probe, state=loaded)["logits"]
    torch.testing.assert_close(a, b, atol=0, rtol=0)
    mem = memory.bank_memory(loaded)
    file_bytes = sum(t.numel() * t.element_size() for layer in raw["layers"].values() for t in layer.values())
    assert mem["inference_bytes"] == file_bytes and mem["diagnostic_bytes"] == 0


def test_round_trip_in_a_fresh_process_with_doc_mask(tmp_path):
    torch.manual_seed(0)
    m = HybridLM(make_config("C2", "tiny", bank_size=16, write_gate_init_bias=0.5, write_local_window=8,
                             doc_mask=True, eos_id=EOS)).eval()
    st = m.new_state()
    with torch.no_grad():
        for w in range(3):
            m(torch.randint(3, m.cfg.vocab_size, (1, 16), generator=torch.Generator().manual_seed(w)), state=st)
    m.save_banks(st, tmp_path / "bank.pt")
    torch.save({"cfg": m.cfg.to_dict(), "w": m.state_dict()}, tmp_path / "m.pt")
    probe = torch.randint(3, m.cfg.vocab_size, (1, 10), generator=torch.Generator().manual_seed(7))
    torch.save(probe, tmp_path / "probe.pt")
    with torch.no_grad():
        ref = m(probe, state=m.load_banks(tmp_path / "bank.pt"))["logits"]
    script = (
        "import sys, torch\n"
        "from hybridlm.config import ModelConfig\nfrom hybridlm.model import HybridLM\n"
        "ck = torch.load(sys.argv[1], weights_only=False)\n"
        "m = HybridLM(ModelConfig.from_dict(ck['cfg'])).eval(); m.load_state_dict(ck['w'])\n"
        "st = m.load_banks(sys.argv[2])\n"
        "with torch.no_grad(): torch.save(m(torch.load(sys.argv[3]), state=st)['logits'], sys.argv[4])\n")
    subprocess.run([sys.executable, "-c", script, str(tmp_path / "m.pt"), str(tmp_path / "bank.pt"),
                    str(tmp_path / "probe.pt"), str(tmp_path / "out.pt")], check=True)
    torch.testing.assert_close(torch.load(tmp_path / "out.pt"), ref, atol=1e-6, rtol=1e-5)


def test_decode_reports_bank_and_commit_buffer_bytes():
    m = _bank_model()
    res = decode_speed(m, 48, new_tokens=8, repeats=2, warmup_tokens=2, dtype=torch.float32, state=m.new_state())
    assert res["repeats"] == 2 and len(res["runs"]) == 2
    assert res["latency_median_s"] > 0 and res["latency_p95_s"] >= res["latency_median_s"] * 0.5
    cfg = m.cfg
    per_layer = 2 * cfg.attn_kv_heads * cfg.bank_size * cfg.attn_head_dim * 4 + cfg.bank_size * (4 + 4 + 8 * 4 + 1) + 16
    assert res["bank_inference_bytes"] == cfg.layout.count("S") * per_layer
    assert res["bank_diagnostic_bytes"] == 0
    assert res["commit_buffer_bytes"] > 0  # pre-RoPE keys, mass and tags of the 56-token session


# ---------------------------------------------------------------- per-document losses, routing
def test_lane_eval_per_document_sums_add_up(tmp_path):
    d = _write_data(tmp_path / "data")
    torch.manual_seed(0)
    m = HybridLM(make_config("A0", "tiny", doc_mask=True, eos_id=EOS)).eval()
    pd = {}
    res = evaluate_lanes(m, d, {"text": 0.5, "code": 0.5}, 32, 2, 4, "cpu", per_doc=pd)
    for b in ("all", "0_1T"):
        s = sum(v[0] for v in pd[b].values())
        n = sum(v[1] for v in pd[b].values())
        assert n == res[f"tokens_{b}"] and s / n == pytest.approx(res[f"loss_{b}"], rel=1e-6)


def test_val_loss_per_document_matches_eos_positions(tmp_path):
    sys.path.insert(0, "scripts")
    from run_evals import val_loss

    d = _write_data(tmp_path / "data")
    torch.manual_seed(0)
    m = HybridLM(make_config("T", "tiny", doc_mask=True, eos_id=EOS)).eval()
    pd = {}
    res = val_loss(m, d, 32, 2, 3, "cpu", per_doc=pd)
    stream = np.fromfile(d / "val_code.bin", dtype=np.uint16)
    n_targets = 3 * 2 * 32
    tot = sum(v[1] for v in pd["code"].values())
    assert tot == n_targets
    assert sum(v[0] for v in pd["code"].values()) / tot == pytest.approx(res["code"], rel=1e-6)
    # recompute the document of each target independently
    docs = {}
    for w in range(6):
        xy = stream[w * 33:(w + 1) * 33]
        before = int((stream[:w * 33] == EOS).sum())
        for t in range(32):
            dd = before + int((xy[:t + 1] == EOS).sum())
            docs[dd] = docs.get(dd, 0) + 1
    assert {k: v[1] for k, v in pd["code"].items()} == docs


def test_route_rate_by_document(tmp_path):
    from hybridlm.data import TokenBin, doc_index
    from hybridlm.evals.routing import route_rate_by_document

    d = _write_data(tmp_path / "data")
    torch.manual_seed(0)
    m = HybridLM(make_config("C3", "tiny", **SMALL)).eval()
    for b in m.blocks:
        if b.kind == "Q":
            b.mixer.router.weight.data.normal_(0, 0.5)
            b.mixer.router.bias.data.zero_()
    r = route_rate_by_document(m, d, n_docs=5, min_len=50, max_len=80)
    starts, lens = doc_index(TokenBin(d / "val_code.bin", np.uint16), EOS)
    assert r["n_docs"] == min(5, int(((lens - 1) >= 50).sum()))
    assert 0 < r["mean"] < 1 and r["p5"] <= r["mean"] <= r["p95"]
    assert len(r["per_layer"]) == m.cfg.layout.count("Q")


# ---------------------------------------------------------------- training with doc_mask
@pytest.mark.parametrize("loader,variant", [("random", "T"), ("random", "C3"), ("lanes", "C2")])
def test_training_with_doc_mask_runs_and_masks(tmp_path, loader, variant, monkeypatch):
    d = _write_data(tmp_path / "data")
    seen = []
    orig = HybridLM.document_segments

    def spy(self, input_ids, resets=None, doc_ids=None, cache=None):
        r, seg = orig(self, input_ids, resets, doc_ids, cache)
        if self.training:
            seen.append(seg is not None and int(seg.max() - seg.min()) > 0)
        return r, seg

    monkeypatch.setattr(HybridLM, "document_segments", spy)
    tc = TrainConfig(out=str(tmp_path / "run"), variant=variant, size="tiny", data=str(d), seq_len=64, batch_size=4,
                     steps=3, loader=loader, model_overrides={"doc_mask": True, **SMALL}, log_every=1,
                     eval_every=1000, ckpt_every=1000, route_guard_steps=0)
    train(tc)
    assert any(seen), "no training window had a document boundary that the mask saw"
    cfg = json.loads((tmp_path / "run" / "config.json").read_text()) if (tmp_path / "run" / "config.json").exists() else None
    if cfg is not None:
        assert cfg.get("model", cfg).get("doc_mask", True)
