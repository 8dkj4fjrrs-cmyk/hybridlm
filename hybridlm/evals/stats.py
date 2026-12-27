"""Statistical evidence for the stage-2 comparisons (manifest revision 3, section 7).

Practical thresholds (is the effect big enough to matter?) and statistical evidence (does
the paired interval exclude no difference?) are reported separately.

Sampling units: identifier items cluster by source file; kv_code / passkey / copy items are
their own cluster; losses cluster by validation document. Candidate and control are scored
on the same items, so the bootstrap resamples clusters of paired differences.
"""
from __future__ import annotations

from collections import defaultdict

import numpy as np


def paired_cluster_bootstrap(cand, ctrl, clusters, weights=None, n_boot: int = 10_000, seed: int = 0,
                             level: float = 0.95):
    """Paired cluster bootstrap of the weighted mean difference cand - ctrl.

    cand, ctrl: per-unit values (items, or per-document mean losses); clusters: the cluster
    of each unit; weights: per-unit weight (e.g. the token count behind a document's mean
    loss; default 1). Each replicate draws as many clusters as there are, with replacement,
    and takes sum(w * d) / sum(w) over the drawn clusters' units.
    Returns point, lo, hi, n_clusters, n_units."""
    cand, ctrl = np.asarray(cand, float), np.asarray(ctrl, float)
    assert cand.shape == ctrl.shape, "paired comparison needs the same units"
    w = np.ones_like(cand) if weights is None else np.asarray(weights, float)
    d = cand - ctrl
    keys = {}
    cid = np.array([keys.setdefault(c, len(keys)) for c in clusters])
    k = len(keys)
    sd = np.bincount(cid, weights=w * d, minlength=k)  # per-cluster weighted sum of differences
    sw = np.bincount(cid, weights=w, minlength=k)
    point = sd.sum() / sw.sum()
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, k, size=(n_boot, k))
    counts = np.apply_along_axis(np.bincount, 1, draws, minlength=k)  # [n_boot, k]
    reps = (counts @ sd) / (counts @ sw)
    a = (1 - level) / 2
    lo, hi = np.quantile(reps, [a, 1 - a])
    return {"point": float(point), "lo": float(lo), "hi": float(hi), "n_clusters": int(k), "n_units": int(d.size)}


def paired_items(cand_records, ctrl_records, task=None, group=None, metric="exact"):
    """Match two per-item record lists (from score_items(per_item=...)) by item index."""
    a = {r["i"]: r for r in cand_records if (task is None or r["task"] == task) and (group is None or r["group"] == group)}
    b = {r["i"]: r for r in ctrl_records if (task is None or r["task"] == task) and (group is None or r["group"] == group)}
    common = sorted(set(a) & set(b))
    assert common, "no common items"
    assert all(a[i]["cluster"] == b[i]["cluster"] for i in common), "the two runs scored different item sets"
    return ([float(a[i][metric]) for i in common], [float(b[i][metric]) for i in common],
            [a[i]["cluster"] for i in common])


def paired_doc_loss(cand_docs: dict, ctrl_docs: dict):
    """Per-document loss sums {doc: [nll_sum, n_tokens]} of two runs on the same documents ->
    (cand mean, ctrl mean, clusters, weights) for paired_cluster_bootstrap."""
    common = sorted(set(cand_docs) & set(ctrl_docs))
    assert common, "no common documents"
    assert all(cand_docs[d][1] == ctrl_docs[d][1] for d in common), "token counts differ: not the same documents"
    n = [ctrl_docs[d][1] for d in common]
    return ([cand_docs[d][0] / ctrl_docs[d][1] for d in common], [ctrl_docs[d][0] / ctrl_docs[d][1] for d in common],
            common, n)


# ---------------------------------------------------------------- evidence classes
def improvement(ci, threshold, higher_is_better=True):
    """An improvement criterion. ci: from paired_cluster_bootstrap of cand - ctrl."""
    s = 1 if higher_is_better else -1
    point, lo, hi = s * ci["point"], min(s * ci["lo"], s * ci["hi"]), max(s * ci["lo"], s * ci["hi"])
    evidence = "supported" if lo > 0 else ("contradicted" if hi < 0 else "inconclusive")
    return {"kind": "improvement", "threshold": threshold, "point": ci["point"], "lo": ci["lo"], "hi": ci["hi"],
            "threshold_met": bool(point >= threshold), "evidence": evidence,
            "n_clusters": ci["n_clusters"], "n_units": ci["n_units"]}


def non_inferiority(ci, margin, higher_is_better=False):
    """A non-inferiority criterion: cand may be worse than ctrl by at most ``margin``.
    The interval is oriented so that positive means the candidate is worse."""
    s = -1 if higher_is_better else 1
    worse, lo, hi = s * ci["point"], min(s * ci["lo"], s * ci["hi"]), max(s * ci["lo"], s * ci["hi"])
    evidence = "supported" if hi <= margin else ("contradicted" if lo > margin else "inconclusive")
    return {"kind": "non_inferiority", "margin": margin, "point": ci["point"], "lo": ci["lo"], "hi": ci["hi"],
            "threshold_met": bool(worse <= margin), "evidence": evidence,
            "n_clusters": ci["n_clusters"], "n_units": ci["n_units"]}


def cost_limit(value, limit, kind="max"):
    """A deterministic cost (bytes, write rate, FLOPs): no interval."""
    ok = value <= limit if kind == "max" else value >= limit
    return {"kind": "cost", "value": value, "limit": limit, "threshold_met": bool(ok),
            "evidence": "supported" if ok else "contradicted"}


def cost_band(value, lo, hi):
    ok = lo <= value <= hi
    return {"kind": "cost", "value": value, "band": [lo, hi], "threshold_met": bool(ok),
            "evidence": "supported" if ok else "contradicted"}


def timing(ratios, limit, kind="max"):
    """Speed or latency ratios (candidate / control) from repeated timings (5 in stage 2).
    kind "max": the ratio must be <= limit (latency); "min": >= limit (throughput)."""
    r = np.asarray(ratios, float)
    good = r <= limit if kind == "max" else r >= limit
    med = float(np.median(r))
    med_ok = med <= limit if kind == "max" else med >= limit
    evidence = "supported" if good.all() else ("inconclusive" if med_ok else "contradicted")
    return {"kind": "timing", "median": med, "min": float(r.min()), "max": float(r.max()), "limit": limit,
            "repeats": int(r.size), "threshold_met": bool(med_ok), "evidence": evidence}


def confirm(seed0: dict, seed1: dict, mean_threshold_met: bool):
    """A criterion is confirmed when, on both seeds, its threshold is met and its evidence is
    'supported', and the two-seed mean difference also meets the threshold."""
    ok = all(c["threshold_met"] and c["evidence"] == "supported" for c in (seed0, seed1)) and mean_threshold_met
    return {"confirmed": bool(ok), "seed0": seed0, "seed1": seed1, "mean_threshold_met": bool(mean_threshold_met)}


def verdict(criteria: dict, benefit_keys, cost_keys):
    """criteria: name -> confirm(...) result (every criterion of one experiment).
    benefit_keys: quality and recall criteria; cost_keys: memory, speed, rate criteria.

    carry_forward           every criterion confirmed on both seeds
    drop                    a benefit criterion contradicted, or its threshold missed on both seeds
    redesign                benefits not dropped, but a cost threshold missed on a seed
    not_confirmed           a benefit threshold met on one seed and missed on the other
    promising_inconclusive  every threshold met, nothing contradicted, some interval inconclusive:
                            never carried forward without a new decision (nor is not_confirmed)"""
    seeds = lambda c: (c["seed0"], c["seed1"])  # noqa: E731
    assert set(benefit_keys) | set(cost_keys) == set(criteria), "every criterion must be benefit or cost"
    if all(c["confirmed"] for c in criteria.values()):
        return "carry_forward"
    for k in benefit_keys:
        c = criteria[k]
        if any(s["evidence"] == "contradicted" for s in seeds(c)) or all(not s["threshold_met"] for s in seeds(c)):
            return "drop"
    if any(not s["threshold_met"] or s["evidence"] == "contradicted" for k in cost_keys for s in seeds(criteria[k])):
        return "redesign"
    if any(not s["threshold_met"] for k in benefit_keys for s in seeds(criteria[k])):
        return "not_confirmed"
    return "promising_inconclusive"


def group_counts(records):
    """Items and distinct clusters per group, for the report."""
    g = defaultdict(lambda: [0, set()])
    for r in records:
        g[r["group"]][0] += 1
        g[r["group"]][1].add(r["cluster"])
    return {k: {"items": v[0], "clusters": len(v[1])} for k, v in sorted(g.items())}
