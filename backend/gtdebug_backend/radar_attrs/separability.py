"""How well does one attribute separate two context groups? AUROC and KS per attribute and range bin (numpy).

The unit is the box (the median of the attribute over the box's points, one value per box and frame); when a group has no
boxes (the background) the unit is the point. AUROC = P(value in A > value in B) with ties counting half, the same quantity
as studies.stats.auroc (a test pins them). The interval resamples whole sequences (a sequence is the independent unit,
frames of one drive are strongly correlated); with fewer than 5 sequences it is not given. Integer-valued attributes
(quality flags) are ordinal: AUROC still applies, and their distributions use one bin per value.
"""
from __future__ import annotations

import time
from typing import Any

MIN_SEQUENCES_CI = 5
CI_BUDGET_S = 30.0         # the bootstrap stops after this long (rows beyond it have no interval, noted in the result)
MAX_INTEGER_LEVELS = 32


def auroc(np: Any, a: Any, b: Any) -> float | None:
    """P(a > b) + 0.5 P(a == b) for finite values; None when a side is empty."""
    if a.size == 0 or b.size == 0:
        return None
    sb = np.sort(b)
    lo, hi = np.searchsorted(sb, a, "left"), np.searchsorted(sb, a, "right")
    return float((lo + hi).sum() / 2.0 / (a.size * b.size))


def ks(np: Any, a: Any, b: Any) -> float | None:
    """Two-sample Kolmogorov-Smirnov distance (largest CDF difference), None when a side is empty."""
    if a.size == 0 or b.size == 0:
        return None
    sa, sb = np.sort(a), np.sort(b)
    allv = np.concatenate([sa, sb])
    return float(np.abs(np.searchsorted(sa, allv, "right") / sa.size - np.searchsorted(sb, allv, "right") / sb.size).max())


def is_integer_valued(np: Any, v: Any) -> bool:
    v = v[np.isfinite(v)]
    return bool(v.size and np.all(v == np.round(v)) and np.unique(v).size <= MAX_INTEGER_LEVELS)


def bin_labels(edges: list[float]) -> list[tuple[str, float, float]]:
    e = sorted({float(x) for x in edges})
    out = []
    for i, lo in enumerate(e):
        hi = e[i + 1] if i + 1 < len(e) else float("inf")
        out.append((f"{lo:g}-{hi:g}" if hi != float("inf") else f"{lo:g}+", lo, hi))
    return out


def _cell(np: Any, av: Any, bv: Any, aseq: Any, bseq: Any, rng: Any, boot: int, min_n: int, deadline: float) -> dict:
    fa, fb = np.isfinite(av), np.isfinite(bv)
    av, bv, aseq, bseq = av[fa], bv[fb], aseq[fa], bseq[fb]
    out: dict = {"n_a": int(av.size), "n_b": int(bv.size), "auroc": None, "sep": None, "ks": None, "ci": None}
    if av.size < min_n or bv.size < min_n:
        return out
    au = auroc(np, av, bv)
    assert au is not None
    out.update(auroc=round(au, 4), sep=round(max(au, 1.0 - au), 4), ks=round(ks(np, av, bv) or 0.0, 4))
    seqs = np.unique(np.concatenate([aseq, bseq]))
    if boot > 0 and seqs.size >= MIN_SEQUENCES_CI and time.monotonic() < deadline:
        pa = [av[aseq == s] for s in seqs]
        pb = [bv[bseq == s] for s in seqs]
        draws = []
        for _ in range(boot):
            pick = rng.integers(0, seqs.size, seqs.size)
            x, y = np.concatenate([pa[i] for i in pick]), np.concatenate([pb[i] for i in pick])
            if x.size and y.size:
                draws.append(auroc(np, x, y))
        if len(draws) >= max(10, boot // 2):
            lo, hi = np.percentile(np.asarray(draws), [2.5, 97.5])
            out["ci"] = [round(float(lo), 4), round(float(hi), 4)]
    return out


def separate(np: Any, a: dict, b: dict, attrs: list[str], edges: list[float], min_n: int, boot: int, seed: int = 0,
             range_attr: str = "range_m") -> dict:
    """AUROC / KS / interval of every attribute, overall and per range bin, between two group tables.

    A table is ``{"cols": {name: float array}, "seq": int array}`` (``range_attr`` is the binning column). Returns
    ``{"rows": [...], "ranking": [...], "ci": {...}}``; ranking = attributes by their overall separation (>= 0.5)."""
    rng = np.random.default_rng(seed)
    bins = bin_labels(edges)
    deadline = time.monotonic() + CI_BUDGET_S
    n_seq = int(np.unique(np.concatenate([a["seq"], b["seq"]])).size) if a["seq"].size + b["seq"].size else 0
    rows: list[dict] = []
    skipped = 0
    for attr in attrs:
        if attr not in a["cols"] or attr not in b["cols"]:
            continue
        av, bv = a["cols"][attr], b["cols"][attr]
        ar, br = a["cols"].get(range_attr), b["cols"].get(range_attr)
        integer = is_integer_valued(np, np.concatenate([av, bv]))
        cells = [("all", None, None)] + [(lab, lo, hi) for lab, lo, hi in bins if ar is not None and br is not None]
        for lab, lo, hi in cells:
            if lo is None:
                ma, mb = np.ones(av.size, bool), np.ones(bv.size, bool)
            else:
                ma, mb = (ar >= lo) & (ar < hi), (br >= lo) & (br < hi)
            c = _cell(np, av[ma], bv[mb], a["seq"][ma], b["seq"][mb], rng, boot, min_n, deadline)
            if boot > 0 and c["ci"] is None and c["sep"] is not None and n_seq >= MIN_SEQUENCES_CI:
                skipped += 1
            rows.append({"attr": attr, "bin": lab, "lo": lo, "hi": None if hi in (None, float("inf")) else hi,
                         "integer": integer, **c, "direction": None if c["auroc"] is None else
                         ("A higher" if c["auroc"] >= 0.5 else "B higher")})
    ranking = []
    for attr in dict.fromkeys(r["attr"] for r in rows):
        mine = [r for r in rows if r["attr"] == attr]
        overall = next(r for r in mine if r["bin"] == "all")
        if overall["sep"] is None:
            continue
        per_bin = [r for r in mine if r["bin"] != "all" and r["sep"] is not None]
        best = max(per_bin, key=lambda r: r["sep"]) if per_bin else None
        ci = overall["ci"]
        stable = None if ci is None else (ci[0] > 0.5 if overall["auroc"] >= 0.5 else ci[1] < 0.5)
        ranking.append({"attr": attr, "sep": overall["sep"], "auroc": overall["auroc"], "ks": overall["ks"], "ci": ci,
                        "direction": overall["direction"], "stable": stable, "integer": overall["integer"],
                        "n_a": overall["n_a"], "n_b": overall["n_b"],
                        "best_bin": best["bin"] if best else None, "best_bin_sep": best["sep"] if best else None})
    ranking.sort(key=lambda r: -(r["sep"] or 0.0))
    ci_info = {"sequences": n_seq, "available": n_seq >= MIN_SEQUENCES_CI and boot > 0,
               "reason": None if n_seq >= MIN_SEQUENCES_CI and boot > 0 else
               (f"n/a: {n_seq} sequence(s), the interval needs >= {MIN_SEQUENCES_CI}" if boot > 0 else "bootstrap off"),
               "skipped_cells": skipped}
    return {"rows": rows, "ranking": ranking, "ci": ci_info}


def distribution(np: Any, groups: dict[str, Any], bins: int = 20) -> dict | None:
    """Histogram and CDF of one attribute per group on shared edges (quantiles of the pooled values; one bin per value for
    integer-valued attributes). ``groups``: id -> float array. None when there is nothing finite."""
    fin = {g: v[np.isfinite(v)] for g, v in groups.items()}
    pooled = np.concatenate(list(fin.values())) if fin else np.zeros(0)
    if pooled.size == 0:
        return None
    integer = is_integer_valued(np, pooled)
    if integer:
        vals = np.unique(pooled)
        edges = np.concatenate([[vals[0] - 0.5], (vals[:-1] + vals[1:]) / 2.0, [vals[-1] + 0.5]])
    else:
        edges = np.unique(np.quantile(pooled, np.linspace(0.0, 1.0, bins + 1)))
        if edges.size < 2:
            edges = np.array([edges[0] - 0.5, edges[0] + 0.5])
    out: dict = {"edges": [round(float(e), 4) for e in edges], "integer": integer,
                 "values": [float(x) for x in np.unique(pooled)] if integer else None, "groups": {}}
    for g, v in fin.items():
        if v.size == 0:
            continue
        sv = np.sort(v)
        out["groups"][g] = {"n": int(v.size), "hist": np.histogram(v, bins=edges)[0].astype(int).tolist(),
                            "cdf": [round(float(c), 4) for c in np.searchsorted(sv, edges, "right") / sv.size]}
    return out
