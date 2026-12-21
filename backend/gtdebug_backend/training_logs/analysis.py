"""Loss-balancing analyses on a parsed TrainingLog (stdlib only).

Notation (docs/research/loss_balancing_study.md section 3): for sub-loss i with unweighted value L_i, log-sigma s_i,
type constant c_i and weight W_i = w_task * w_bar_i, the UW term is ``W (L / (c e^{2s}) + s)``
(``uncertainty_weighted_task_loss.py:196-200``).

- effective weight          eff_i = W_i e^{-2 s_i} / c_i          (multiplier on dL_i/dtheta)
- contribution share        share_i = eff_i L_i / sum_j eff_j L_j  (= share of weighted_loss_no_reg)
- equilibrium ratio         q_i = L_i e^{-2 s_i} / c_i  -> 1/2     (dTerm/ds = W (1 - 2 q) = 0)
- equilibrium log-sigma     s*_i = 1/2 ln(2 L_i / c_i)             (independent of W_i)
- implied fixed weight      W_i / (2 L_i)                          (eff at equilibrium)
- share at equilibrium      W_i / sum_j W_j                        (every no_reg term -> W_i / 2)

Every output is labelled ``observation`` (computed from logged values), ``derived`` (computed from logged values
with constants from config/profile) or ``hypothesis`` (an interpretation).
"""
from __future__ import annotations

import math
import re

from ..api.errors import BadRequest
from ..plugins import registry
from .parser import TrainingLog

DOC = "docs/research/loss_balancing_study.md"
EQ_TOL = math.log(1.25)          # |ln(2q)| <= ln 1.25  <=>  q in [0.40, 0.625]
FAR_LO, FAR_HI = 0.25, 1.0       # q outside -> "not at equilibrium"
_LAYER_RE = re.compile(r"^d(\d+)_(.+)$")


# ---------------------------------------------------------------------------------------------- numerics
def finite(v) -> bool:
    return v is not None and isinstance(v, (int, float)) and math.isfinite(v)


def median(xs: list[float]) -> float | None:
    ys = sorted(x for x in xs if finite(x))
    n = len(ys)
    if not n:
        return None
    return ys[n // 2] if n % 2 else 0.5 * (ys[n // 2 - 1] + ys[n // 2])


def mean(xs: list[float]) -> float | None:
    ys = [x for x in xs if finite(x)]
    return sum(ys) / len(ys) if ys else None


def rolling_median(xs: list[float | None], k: int) -> list[float | None]:
    """Centred rolling median over finite values (window k, odd)."""
    k = max(1, k | 1)
    h = k // 2
    out: list[float | None] = []
    for i in range(len(xs)):
        w = [x for x in xs[max(0, i - h): i + h + 1] if finite(x)]
        out.append(median(w) if w else None)
    return out


def ema(xs: list[float | None], alpha: float) -> list[float | None]:
    out: list[float | None] = []
    m = None
    for x in xs:
        if finite(x):
            m = x if m is None else alpha * x + (1 - alpha) * m
        out.append(m)
    return out


def pearson(a: list[float], b: list[float]) -> float | None:
    pairs = [(x, y) for x, y in zip(a, b) if finite(x) and finite(y)]
    n = len(pairs)
    if n < 3:
        return None
    mx = sum(p[0] for p in pairs) / n
    my = sum(p[1] for p in pairs) / n
    sxx = sum((p[0] - mx) ** 2 for p in pairs)
    syy = sum((p[1] - my) ** 2 for p in pairs)
    if sxx <= 0 or syy <= 0:
        return None
    sxy = sum((p[0] - mx) * (p[1] - my) for p in pairs)
    return sxy / math.sqrt(sxx * syy)


def linfit(xs: list[float], ys: list[float]) -> tuple[float, float] | None:
    """Least squares y = a + b x."""
    n = len(xs)
    if n < 2:
        return None
    mx, my = sum(xs) / n, sum(ys) / n
    sxx = sum((x - mx) ** 2 for x in xs)
    if sxx <= 0:
        return None
    b = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sxx
    return my - b * mx, b


def tail(xs: list, frac: float) -> list:
    n = len(xs)
    if not n:
        return []
    return xs[max(0, n - max(1, int(round(n * frac)))):]


def _safe_log(x):
    return math.log(x) if finite(x) and x > 0 else None


def downsample_idx(n: int, max_points: int) -> list[int]:
    if n <= max_points or max_points < 2:
        return list(range(n))
    step = (n - 1) / (max_points - 1)
    idx = sorted({int(round(i * step)) for i in range(max_points)})
    if idx[-1] != n - 1:
        idx.append(n - 1)
    return idx


def _r(x, nd=6):
    if not finite(x):
        return None
    if x == 0:
        return 0.0
    return float(f"{x:.{nd}g}")


# ---------------------------------------------------------------------------------------------- dynamics
def detect_spikes(steps: list[int], vals: list[float], z: float = 6.0, min_ratio: float = 1.5, k: int = 9) -> list[dict]:
    """Points whose log value exceeds the centred rolling median by more than z robust sigmas and min_ratio."""
    lv = [_safe_log(v) for v in vals]
    base = rolling_median(lv, k)
    res = [(a - b) if finite(a) and finite(b) else None for a, b in zip(lv, base)]
    r_f = [abs(x) for x in res if finite(x)]
    if len(r_f) < 8:
        return []
    mad = median(r_f) or 0.0
    sig = max(1.4826 * mad, 1e-6)
    out = []
    h = k // 2  # the first points of a fast-decaying loss sit above their (one-sided) median: skip them
    for i, r in enumerate(res):
        if i < h:
            continue
        if finite(r) and r > math.log(min_ratio) and r / sig > z:
            out.append({"step": steps[i], "value": _r(vals[i]), "ratio": _r(math.exp(r), 4), "z": _r(r / sig, 3)})
    return out


def detect_plateau(steps: list[int], vals: list[float], tail_frac: float = 0.25, min_rel: float = 0.005) -> dict | None:
    n = len(vals)
    if n < 20:
        return None
    sm = rolling_median(vals, max(5, n // 20))
    i0 = n - max(2, int(n * tail_frac))
    a, b = sm[i0], sm[-1]
    if not (finite(a) and finite(b)) or a == 0:
        return None
    imp = (a - b) / abs(a)
    first = (sm[0] - sm[n // 2]) / abs(sm[0]) if finite(sm[0]) and sm[0] and finite(sm[n // 2]) else None
    return {"plateau": abs(imp) < min_rel, "tail_rel_improvement": _r(imp, 4),
            "first_half_rel_improvement": _r(first, 4), "from_step": steps[i0]}


def detect_divergence(steps: list[int], vals: list[float], ratio: float = 2.0) -> dict | None:
    n = len(vals)
    if n < 10:
        return None
    sm = rolling_median(vals, max(5, n // 25))
    fin = [(i, v) for i, v in enumerate(sm) if finite(v)]
    if not fin:
        return None
    i_min, v_min = min(fin, key=lambda t: t[1])
    t_med = median(tail(vals, 0.1))
    if v_min <= 0 or t_med is None:
        return None
    r = t_med / v_min
    return {"diverged": r >= ratio and i_min < 0.9 * n, "tail_over_min": _r(r, 4), "min_step": steps[i_min],
            "min_value": _r(v_min)}


def normalized_slope(steps: list[int], vals: list[float]) -> float | None:
    """Slope of log value per unit of normalised time over the given window (log-ratio per window)."""
    pts = [(s, _safe_log(v)) for s, v in zip(steps, vals) if _safe_log(v) is not None]
    if len(pts) < 4:
        return None
    s0, s1 = pts[0][0], pts[-1][0]
    if s1 == s0:
        return None
    f = linfit([(s - s0) / (s1 - s0) for s, _ in pts], [y for _, y in pts])
    return f[1] if f else None


# ---------------------------------------------------------------------------------------------- per-sub-loss table
def _aligned(log: TrainingLog, col: str | None) -> list[float | None]:
    if not col:
        return [None] * len(log.steps)
    return [v if finite(v) else (float("nan") if v is not None else None) for v in log.cols.get(col, [None] * len(log.steps))]


def derive_constants(log: TrainingLog) -> dict[str, dict]:
    """Per sub-loss W and c measured from logged columns.

    W = (weighted - no_reg) / s   (needs |s| > 0.05)          (uncertainty_weighted_task_loss.py:197-200)
    W / c = no_reg e^{2 s} / L    -> c = W / (W / c)
    """
    out = {}
    for sid, d in log.classification.get("sublosses", {}).items():
        cols = d["cols"]
        if not ({"weighted", "no_reg", "s"} <= set(cols)):
            continue
        w, nr, s = _aligned(log, cols["weighted"]), _aligned(log, cols["no_reg"]), _aligned(log, cols["s"])
        L = _aligned(log, cols.get("L"))
        Ws, Wc = [], []
        for i in range(len(log.steps)):
            if finite(w[i]) and finite(nr[i]) and finite(s[i]) and abs(s[i]) > 0.05:
                Ws.append((w[i] - nr[i]) / s[i])
            if finite(nr[i]) and finite(s[i]) and finite(L[i]) and L[i] > 1e-9 and nr[i] > 0:
                Wc.append(nr[i] * math.exp(2 * s[i]) / L[i])
        W = median(Ws)
        w_over_c = median(Wc)
        c = None
        if W and w_over_c:
            raw = W / w_over_c
            c = min((1.0, 2.0), key=lambda x: abs(x - raw)) if 0.7 < raw < 2.6 else _r(raw, 4)
        if W is not None or c is not None:
            out[sid] = {"W": _r(W), "c": c, "n": len(Ws)}
    return out


def _layer_kind(name: str) -> tuple[int | None, str]:
    m = _LAYER_RE.match(name)
    if m:
        return int(m.group(1)), m.group(2)
    if name.startswith("camera_head_"):
        return None, "camera_head"
    if name.startswith("radar_head_"):
        return None, "radar_head"
    return None, name


def build_table(log: TrainingLog, consts: dict, smooth_k: int = 5) -> dict[str, dict]:
    """Per sub-loss aligned arrays: L, s (logged or derived), eff, contrib, q, q_smooth, s_eq; with provenance."""
    table = {}
    for sid, d in sorted(log.classification.get("sublosses", {}).items()):
        k = consts["per"].get(sid)
        if not k:
            continue
        cols = d["cols"]
        L = _aligned(log, cols.get("L"))
        s_src = "logged" if "s" in cols else None
        s = _aligned(log, cols.get("s"))
        W, c = k["W"], k["c"]
        if not s_src:
            w, nr = _aligned(log, cols.get("weighted")), _aligned(log, cols.get("no_reg"))
            if "weighted" in cols and "no_reg" in cols and W:
                s = [((a - b) / W) if finite(a) and finite(b) else None for a, b in zip(w, nr)]
                s_src = "derived: (weighted - no_reg) / W"
            elif "no_reg" in cols and "L" in cols and W:
                s = [0.5 * math.log(W * l / (c * b)) if finite(l) and finite(b) and l > 0 and b > 0 else None
                     for l, b in zip(L, nr)]
                s_src = "derived: 1/2 ln(W L / (c no_reg))"
            elif "weighted" in cols and "L" in cols and W:
                s = [None] * len(L)
                s_src = "not derivable (weighted only: transcendental in s)"
            else:
                s = [None] * len(L)
                s_src = "unavailable"
        if "L" not in cols and "no_reg" in cols and "s" in cols and W:
            nr = _aligned(log, cols["no_reg"])
            L = [b * c * math.exp(2 * x) / W if finite(b) and finite(x) else None for b, x in zip(nr, s)]
        Ls = rolling_median(L, smooth_k)
        eff = [W * math.exp(-2 * x) / c if finite(x) else None for x in s]
        contrib = [e * l if finite(e) and finite(l) else None for e, l in zip(eff, L)]
        q = [l * math.exp(-2 * x) / c if finite(l) and finite(x) else None for l, x in zip(L, s)]
        qs = [l * math.exp(-2 * x) / c if finite(l) and finite(x) else None for l, x in zip(Ls, s)]
        s_eq = [0.5 * math.log(2 * l / c) if finite(l) and l > 0 else None for l in Ls]
        layer, kind = _layer_kind(d["name"])
        table[sid] = {"task": d["task"], "name": d["name"], "layer": layer, "kind": kind, "W": W, "c": c,
                      "type": k["type"], "W_source": k["W_source"], "c_source": k["c_source"], "s_source": s_src,
                      "L": L, "L_smooth": Ls, "s": s, "eff": eff, "contrib": contrib, "q": q, "q_smooth": qs,
                      "s_eq": s_eq, "cols": cols}
    return table


def _tail_med(xs, frac=0.1):
    return median(tail([x for x in xs if finite(x)], frac))


def _steps_to_eq(steps, qs, hold=5):
    ok = [finite(x) and x > 0 and abs(math.log(2 * x)) <= EQ_TOL for x in qs]
    n = len(ok)
    for i in range(n):
        if ok[i] and all(ok[i:min(n, i + hold)]):
            return steps[i]
    return None


# ---------------------------------------------------------------------------------------------- schedule
def schedule_analysis(log: TrainingLog, trainer: dict) -> dict:
    lr_cols = log.classification.get("lr") or []
    out: dict = {"available": bool(lr_cols), "lr_column": lr_cols[0] if lr_cols else None}
    steps_all = log.steps
    dsteps = [b - a for a, b in zip(steps_all, steps_all[1:]) if b > a]
    out["log_interval"] = median(dsteps) if dsteps else None
    # epoch length: meta > epoch column
    E = trainer.get("epoch_length")
    E_src = "meta" if E else None
    if not E and "epoch" in log.cols:
        firsts: dict[int, int] = {}
        for s, e in zip(log.steps, log.cols["epoch"]):
            if finite(e):
                firsts.setdefault(int(e), s)
        ks = sorted(firsts)
        diffs = [firsts[b] - firsts[a] for a, b in zip(ks, ks[1:]) if b == a + 1]
        if diffs:
            E, E_src = median(diffs), "epoch column (first logged step per epoch; +- log interval)"
    out["epoch_length"] = E
    out["epoch_length_source"] = E_src
    out["epoch_boundaries"] = []
    if "epoch" in log.cols:
        prev = None
        for s, e in zip(log.steps, log.cols["epoch"]):
            if finite(e) and e != prev:
                if prev is not None:
                    out["epoch_boundaries"].append(s)
                prev = e
    if not lr_cols:
        return out
    st, lv = log.series(lr_cols[0])
    if len(lv) < 2:
        out["available"] = False
        return out
    peak = max(lv)
    i_peak = next(i for i, v in enumerate(lv) if v >= 0.995 * peak)
    out.update({"peak_lr": _r(peak), "peak_step": st[i_peak], "first_lr": _r(lv[0]), "first_step": st[0],
                "final_lr": _r(lv[-1]), "final_step": st[-1], "final_over_peak": _r(lv[-1] / peak, 4)})
    rising = [(s, v) for s, v in zip(st[:i_peak], lv[:i_peak]) if v < 0.99 * peak]
    warm: dict = {"detected": False}
    if lv[0] < 0.7 * peak and st[i_peak] > st[0]:
        warm["detected"] = True
        warm["upper_bound"] = st[i_peak]
        warm["lower_bound"] = rising[-1][0] if rising else st[0]
        f = linfit([float(s) for s, _ in rising], [v for _, v in rising]) if len(rising) >= 2 else None
        if f and f[1] > 0:
            t_w = (peak - f[0]) / f[1]
            warm["estimate"] = _r(min(max(t_w, warm["lower_bound"]), warm["upper_bound"]), 6)
            warm["start_factor"] = _r(f[0] / peak, 3)
            warm["method"] = "linear fit of the rising LR points"
        else:
            warm["estimate"] = 0.5 * (warm["lower_bound"] + warm["upper_bound"])
            warm["start_factor"] = _r(lv[0] / peak, 3)
            warm["method"] = "midpoint of the bracket (too few logged points during warmup)"
        if trainer.get("warmup_iters"):
            warm["configured"] = trainer["warmup_iters"]
    out["warmup"] = warm
    if warm.get("detected") and E:
        w = warm.get("configured") or warm["estimate"]
        out["warmup_frac_of_epoch"] = _r(w / E, 4)
        out["warmup_frac_bounds"] = [_r(warm["lower_bound"] / E, 4), _r(warm["upper_bound"] / E, 4)]
    exp_frac = trainer.get("expected_warmup_frac")
    out["expected_warmup_frac"] = exp_frac
    rel_E = trainer.get("release_epoch_length")
    if rel_E:
        out["f04_predicted_warmup"] = int((exp_frac or 0.15) * rel_E)
    if E and exp_frac:
        out["expected_warmup_steps"] = int(exp_frac * E)
    # restarts: LR rising again after the peak by > 5 % of peak
    restarts = []
    run_min = peak
    for s, v in zip(st[i_peak:], lv[i_peak:]):
        run_min = min(run_min, v)
        if v - run_min > 0.05 * peak:
            restarts.append(s)
            run_min = v
    out["restarts"] = restarts[:20]
    min_ratio = trainer.get("min_lr_ratio")
    max_ep = trainer.get("max_epochs")
    if E and max_ep:
        out["planned_steps"] = int(E * max_ep)
        out["completed_frac"] = _r(st[-1] / (E * max_ep), 4)
    if min_ratio:
        out["reached_eta_min"] = lv[-1] <= 5 * min_ratio * peak
    return out


# ---------------------------------------------------------------------------------------------- main entry
def analyze(log: TrainingLog, profile: str = "auto", max_points: int = 600, smooth_k: int = 5) -> dict:
    subs = {sid: (d["task"], d["name"]) for sid, d in log.classification.get("sublosses", {}).items()}
    derived = derive_constants(log)
    provider = registry().data_module("training_profiles")
    if provider is None:
        raise BadRequest("no loss profile provider: the plugin that supplies the loss constants (integ.ref) is missing or off")
    consts = provider.resolve_constants(subs, profile, log.meta, derived)
    trainer = consts["trainer"]
    table = build_table(log, consts, smooth_k)
    steps = log.steps
    n = len(steps)
    notes = list(log.notes)
    alerts: list[dict] = []

    # shares per step (within all emitted sub-losses, and per task)
    tot = [0.0] * n
    have = [False] * n
    for t in table.values():
        for i, x in enumerate(t["contrib"]):
            if finite(x):
                tot[i] += x
                have[i] = True
    for t in table.values():
        t["share"] = [x / tot[i] if finite(x) and have[i] and tot[i] > 0 else None for i, x in enumerate(t["contrib"])]
    W_sum = sum(t["W"] for t in table.values()) or 1.0

    rows = []
    for sid, t in table.items():
        L_t, s_t = _tail_med(t["L"]), _tail_med(t["s"])
        q_t = _tail_med(t["q_smooth"])
        eff_t, share_t = _tail_med(t["eff"]), _tail_med(t["share"])
        zeros = sum(1 for x in t["L"] if finite(x) and x <= 1e-6)
        nL = sum(1 for x in t["L"] if finite(x))
        s_vals = [x for x in t["s"] if finite(x)]
        rows.append({
            "id": sid, "task": t["task"], "name": t["name"], "layer": t["layer"], "kind": t["kind"],
            "type": t["type"], "c": t["c"], "W": _r(t["W"]), "W_source": t["W_source"], "c_source": t["c_source"],
            "s_source": t["s_source"], "columns": t["cols"],
            "first": {"L": _r(median(t["L"][:3])), "s": _r(s_vals[0]) if s_vals else None},
            "tail": {"L": _r(L_t), "s": _r(s_t), "q": _r(q_t, 4), "eff": _r(eff_t), "share": _r(share_t, 4),
                     "s_eq": _r(0.5 * math.log(2 * L_t / t["c"]) if finite(L_t) and L_t > 0 else None, 4),
                     "implied_fixed_weight": _r(t["W"] / (2 * L_t) if finite(L_t) and L_t > 0 else None),
                     "share_at_equilibrium": _r(t["W"] / W_sum, 4)},
            "at_equilibrium": (finite(q_t) and q_t > 0 and abs(math.log(2 * q_t)) <= EQ_TOL) if q_t is not None else None,
            "steps_to_equilibrium": _steps_to_eq(steps, t["q_smooth"]),
            "zero_fraction": _r(zeros / nL, 3) if nL else None,
            "nonfinite": sum(1 for x in t["L"] if x is not None and not finite(x)),
        })
    rows.sort(key=lambda r: r["id"])

    # groups (families) for readable share charts
    groups: dict[str, list[str]] = {}
    for sid, t in table.items():
        g = t["kind"] if t["task"] and (t["layer"] is not None or t["kind"] in ("camera_head", "radar_head")) else t["task"]
        key = f"{t['task']}:{g}" if len({x['task'] for x in table.values()}) > 1 else g
        groups.setdefault(key, []).append(sid)

    # ---- downsampled derived series
    idx = downsample_idx(n, max_points)
    ds_steps = [steps[i] for i in idx]

    def ds(xs):
        return [_r(xs[i]) for i in idx]

    derived_series = {k: {sid: ds(t[k]) for sid, t in table.items()} for k in ("L", "s", "s_eq", "eff", "share", "q_smooth")}
    group_share = {}
    for g, sids in groups.items():
        vals = []
        for i in idx:
            xs = [table[s]["share"][i] for s in sids if finite(table[s]["share"][i])]
            vals.append(_r(sum(xs), 5) if xs else None)
        group_share[g] = vals

    # ---- totals & dynamics
    cl = log.classification
    dyn: dict = {}
    total_col = cl.get("totals", {}).get("total") or cl.get("totals", {}).get("total_unweighted")
    if total_col:
        st, v = log.series(total_col)
        pos = [(a, b) for a, b in zip(st, v) if b > 0]
        if pos:
            st2, v2 = [p[0] for p in pos], [p[1] for p in pos]
            dyn["total"] = {"column": total_col, "spikes": detect_spikes(st2, v2)[:50],
                            "plateau": detect_plateau(st2, v2), "divergence": detect_divergence(st2, v2)}
        neg = len(v) - len(pos)
        if neg and total_col == cl["totals"].get("total"):
            notes.append(f"{neg} rows with total_loss <= 0 (possible: the UW regulariser sum W s is negative); "
                         "spike/plateau checks on the total use positive rows only")
    per_dyn = {}
    for sid, t in table.items():
        st = [steps[i] for i, x in enumerate(t["L"]) if finite(x) and x > 0]
        v = [x for x in t["L"] if finite(x) and x > 0]
        if len(v) < 10:
            continue
        half = len(v) // 2
        per_dyn[sid] = {"spikes": detect_spikes(st, v)[:20], "plateau": detect_plateau(st, v),
                        "divergence": detect_divergence(st, v),
                        "slope_second_half": _r(normalized_slope(st[half:], v[half:]), 4)}
    dyn["sublosses"] = per_dyn

    # ---- correlation of per-interval log changes
    zero_frac = {r["id"]: r["zero_fraction"] or 0 for r in rows}
    ids = [sid for sid in sorted(table) if sum(1 for x in table[sid]["L"] if finite(x)) >= 12
           and zero_frac.get(sid, 0) < 0.2][:40]
    dlog = {}
    for sid in ids:
        L = table[sid]["L"]
        dlog[sid] = [(_safe_log(L[i]) - _safe_log(L[i - 1])) if (_safe_log(L[i]) is not None and _safe_log(L[i - 1]) is not None) else None
                     for i in range(1, n)]
    mat = [[(1.0 if a == b else _r(pearson(dlog[a], dlog[b]), 3)) for b in ids] for a in ids]
    corr = {"ids": ids, "matrix": mat, "method": "Pearson correlation of consecutive changes of log L (observation)"}

    # ---- schedule
    sched = schedule_analysis(log, trainer)

    # ---- clipping
    clip = trainer.get("gradient_clip_val")
    gcols = cl.get("grad_norm") or []
    clipping: dict = {"available": bool(gcols), "clip_val": clip, "column": gcols[0] if gcols else None}
    if gcols and clip:
        st, g = log.series(gcols[0])
        if g:
            over = [x > clip for x in g]
            scale = [min(1.0, clip / x) if x > 0 else 1.0 for x in g]
            clipping.update({"n": len(g), "frac_clipped": _r(sum(over) / len(g), 4), "median_norm": _r(median(g)),
                             "p90_norm": _r(sorted(g)[int(0.9 * (len(g) - 1))]), "mean_clip_scale": _r(mean(scale), 4),
                             "median_over_clip": _r(median(g) / clip, 4),
                             "series": {"steps": [st[i] for i in downsample_idx(len(st), max_points)],
                                        "values": [_r(g[i]) for i in downsample_idx(len(st), max_points)]}})
    # ---- NaN / skips
    nan_info: dict = {"columns": cl.get("nan") or [], "text_log_warnings": log.nan_warnings}
    nonfinite_total = sum(r["nonfinite"] for r in rows)
    if total_col:
        nonfinite_total += sum(1 for x in log.cols.get(total_col, []) if x is not None and not finite(x))
    nan_info["nonfinite_values"] = nonfinite_total
    for c in nan_info["columns"]:
        st, v = log.series(c)
        if v:
            nan_info.setdefault("counters", {})[c] = {"max": _r(max(v)), "last": _r(v[-1]),
                                                      "steps_with_increase": sum(1 for a, b in zip(v, v[1:]) if b > a)}

    # ---- constants check
    const_check = []
    for sid, k in consts["per"].items():
        if "W_derived" in k and k["W_derived"]:
            rel = abs(k["W_derived"] - k["W"]) / abs(k["W"]) if k["W"] else None
            const_check.append({"id": sid, "W_config": _r(k["W"]), "W_derived": _r(k["W_derived"]),
                                "rel_diff": _r(rel, 4), "c_config": k["c"], "c_derived": k.get("c_derived")})

    # ---- task-level balance
    task_balance = {}
    for task in sorted({t["task"] for t in table.values()}):
        sids = [s for s, t in table.items() if t["task"] == task]
        share_tail = [_tail_med(table[s]["share"]) for s in sids]
        task_balance[task] = {
            "task_weight": consts["tasks"][task]["task_weight"],
            "W_sum": _r(sum(table[s]["W"] for s in sids)),
            "share_tail": _r(sum(x for x in share_tail if finite(x)), 4),
            "share_at_equilibrium": _r(sum(table[s]["W"] for s in sids) / W_sum, 4),
            "emitted": len(sids), "registered": consts["tasks"][task]["registered"],
            "registered_weight_sum": consts["tasks"][task]["registered_weight_sum"],
            "emitted_w_bar_mass": _r(consts["tasks"][task]["emitted_w_bar_mass"], 4)}

    eq_rows = [r for r in rows if r["tail"]["q"] is not None]
    equilibrium = {"target_q": 0.5, "band": [_r(0.5 / 1.25, 3), _r(0.5 * 1.25, 4)],
                   "at_equilibrium": sum(1 for r in eq_rows if r["at_equilibrium"]), "n": len(eq_rows),
                   "explanation": "q = L e^{-2s}/c; dTerm/ds = W (1 - 2q) = 0 at q = 1/2 (s* = 1/2 ln(2L/c), "
                                  "independent of W). q uses the rolling median of L (window %d logged points)." % smooth_k}

    group_tail = {}
    for g, sids in groups.items():
        sh = [_tail_med(table[s]["share"]) for s in sids]
        group_tail[g] = {"share_tail": _r(sum(x for x in sh if finite(x)), 4),
                         "share_at_equilibrium": _r(sum(table[s]["W"] for s in sids) / W_sum, 4), "n": len(sids)}
    _alerts(alerts, rows, table, group_tail, task_balance, sched, clipping, nan_info, dyn, corr, const_check, consts, trainer, log)
    sev_rank = {"high": 0, "warn": 1, "info": 2}
    alerts.sort(key=lambda a: (sev_rank.get(a["severity"], 3), a["id"]))

    return {
        "log": log.name, "summary": log.summary(), "meta": log.meta,
        "profile": {"name": consts["profile"], "label": consts["label"], "refs": consts["refs"], "tasks": consts["tasks"],
                    "trainer": trainer},
        "sublosses": rows, "groups": groups, "group_tail": group_tail,
        "series": {"steps": ds_steps, **derived_series, "group_share": group_share},
        "equilibrium": equilibrium, "task_balance": task_balance, "correlation": corr, "dynamics": dyn,
        "schedule": sched, "clipping": clipping, "nan": nan_info, "constants_check": const_check,
        "alerts": alerts, "notes": notes, "doc": DOC,
    }


# ---------------------------------------------------------------------------------------------- alerts
def table_ids(table: dict, group: str) -> list[str]:
    """Sub-loss ids of a family key ('kind' or 'task:kind' or task name)."""
    out = []
    for sid, t in table.items():
        g = t["kind"] if (t["layer"] is not None or t["kind"] in ("camera_head", "radar_head")) else t["task"]
        if group in (g, f"{t['task']}:{g}"):
            out.append(sid)
    return out


def _alert(out, id_, severity, title, observation, explanation, hint, label="observation", refs=(), doc=None, subjects=()):
    out.append({"id": id_, "severity": severity, "title": title, "observation": observation, "explanation": explanation,
                "hint": hint, "label": label, "refs": list(refs), "doc": doc or id_, "subjects": list(subjects)[:40]})


def _fmt(x, nd=3):
    if x is None:
        return "-"
    return f"{x:.{nd}g}"


def _alerts(out, rows, table, groups, task_balance, sched, clipping, nan_info, dyn, corr, const_check, consts, trainer, log):
    uw_rows = [r for r in rows if r["tail"]["share"] is not None]
    # TL-DOMINANT (family level): a family of sub-losses (e.g. all dn_loss_bbox layers) takes most of the budget
    fam = [(g, v) for g, v in groups.items() if v["share_tail"] is not None and v["share_at_equilibrium"]]
    dom_fam = [(g, v) for g, v in fam if len(fam) >= 3 and v["share_tail"] > 0.4 and v["share_tail"] > 2 * v["share_at_equilibrium"]]
    for g, v in dom_fam:
        _alert(out, "TL-DOMINANT", "warn", f"Family {g} dominates the weighted loss",
               f"{g} ({v['n']} sub-losses) has {v['share_tail']:.0%} of sum(eff*L) at the end; at the UW equilibrium "
               f"its share would be {v['share_at_equilibrium']:.0%} (= its sum of W / total W).",
               "Under working UW every no_reg term tends to W_i/2, so shares converge to W_i/sum W. A large excess means "
               "the log-sigmas of this family do not track its loss (frozen or slow sigma, a loss-scale jump, or no UW).",
               "Check the log-sigma trajectories of the family and the step where its share rose; fixed weights from the "
               "equilibrium table are a fallback.", label="derived", refs=["DC-T-10"], subjects=table_ids(table, g))
    # TL-DOMINANT (single sub-loss)
    if len(uw_rows) >= 4 and not dom_fam:
        top = max(uw_rows, key=lambda r: r["tail"]["share"])
        exp = top["tail"]["share_at_equilibrium"] or 0
        if top["tail"]["share"] > 0.5 and top["tail"]["share"] > 3 * exp:
            _alert(out, "TL-DOMINANT", "warn", f"{top['name']} dominates the weighted loss",
                   f"{top['id']} has {top['tail']['share']:.0%} of sum(eff*L) at the end (equilibrium share would be "
                   f"{exp:.1%}); q = {_fmt(top['tail']['q'])} (target 0.5).",
                   "Under working UW every no_reg term tends to W_i/2, so shares converge to W_i/sum W. A large excess "
                   "means the log-sigma of this term is not tracking its loss (frozen/slow sigma, loss jump, or no UW).",
                   "Check the log-sigma trajectory (logged? moving?), the step where the share rose, and whether the "
                   "loss scale changed (data, noise, normaliser). Fixed weights from the equilibrium table are a fallback.",
                   refs=["DC-T-10"], subjects=[top["id"]])
    # TL-NOT-AT-EQ
    far = [r for r in rows if r["tail"]["q"] is not None and not (FAR_LO <= r["tail"]["q"] <= FAR_HI)]
    if far:
        lr_peak = trainer.get("learning_rate") or 1e-3
        worst = max(far, key=lambda r: abs(math.log(2 * max(r["tail"]["q"], 1e-12))))
        gap = abs(math.log(2 * max(worst["tail"]["q"], 1e-12))) / 2
        _alert(out, "TL-NOT-AT-EQ", "warn", f"{len(far)} sub-loss(es) far from the UW equilibrium",
               f"Tail q outside [{FAR_LO}, {FAR_HI}] for {', '.join(r['name'] for r in far[:6])}"
               f"{'...' if len(far) > 6 else ''}; worst {worst['id']} q = {_fmt(worst['tail']['q'])} "
               f"(log-sigma gap {gap:.2f}).",
               "At equilibrium q = 1/2. Adam moves a log-sigma by at most about lr per step, so a gap of "
               f"{gap:.2f} needs at least ~{int(gap / lr_peak)} steps at lr {lr_peak:g}; persistent gaps point to "
               "frozen/excluded log-sigmas, strong weight decay on them (F-27) or a loss whose scale keeps changing.",
               "Log s_i per sub-loss and confirm the loss parameters are in the optimizer (MM/modules/training.py:334). "
               "If q < 1/2 persistently, L fell faster than s adapts; if q > 1/2, s is held down.",
               label="derived", refs=["DC-T-10", "F-27"], subjects=[r["id"] for r in far])
    # TL-SIGMA-RUNAWAY
    runaway = [r for r in rows if (r["zero_fraction"] or 0) >= 0.3]
    if runaway:
        _alert(out, "TL-SIGMA-RUNAWAY", "warn", "Sub-loss often exactly zero: its log-sigma is pushed down without bound",
               ", ".join(f"{r['name']} zero in {r['zero_fraction']:.0%} of logged steps (tail s = {_fmt(r['tail']['s'])})"
                         for r in runaway[:5]),
               "With L = 0 the gradient on s is W (1 - 0) > 0, so s decreases every such step and the effective weight "
               "e^{-2s} grows; when the loss is non-zero again it is strongly up-weighted (only weight decay opposes this).",
               "Emit the sub-loss only when it has targets, clamp s (e.g. s >= -2), or share one sigma across layers.",
               label="derived", refs=["DC-T-10", "F-27"], subjects=[r["id"] for r in runaway])
    # TL-EFFW-SPREAD
    by_task: dict[str, list] = {}
    for r in rows:
        if r["tail"]["eff"]:
            by_task.setdefault(r["task"], []).append(r)
    for task, rs in by_task.items():
        if len(rs) < 3:
            continue
        hi, lo = max(rs, key=lambda r: r["tail"]["eff"]), min(rs, key=lambda r: r["tail"]["eff"])
        ratio = hi["tail"]["eff"] / lo["tail"]["eff"] if lo["tail"]["eff"] else None
        if ratio and ratio > 20:
            _alert(out, "TL-EFFW-SPREAD", "info", f"Effective weights span {ratio:.0f}x in task {task}",
                   f"Largest eff {hi['name']} = {_fmt(hi['tail']['eff'])}, smallest {lo['name']} = {_fmt(lo['tail']['eff'])}.",
                   "At equilibrium eff = W/(2L): UW optimises a sum of log-losses, so sub-losses with small values get "
                   "large gradient multipliers regardless of their importance.",
                   "Compare with the intended design weights; consider one sigma per loss type or fixed weights.",
                   label="derived", refs=["DC-T-10"], subjects=[hi["id"], lo["id"]])
    # TL-DEEP-SUPERVISION
    kinds: dict[tuple, list] = {}
    for r in rows:
        if r["layer"] is not None and r["tail"]["eff"]:
            kinds.setdefault((r["task"], r["kind"]), []).append(r)
    inc = []
    for (task, kind), rs in kinds.items():
        rs = sorted(rs, key=lambda r: r["layer"])
        if len(rs) >= 3 and all(b["tail"]["eff"] > a["tail"]["eff"] for a, b in zip(rs, rs[1:])):
            inc.append(f"{kind}: d0 {_fmt(rs[0]['tail']['eff'])} -> d{rs[-1]['layer']} {_fmt(rs[-1]['tail']['eff'])}")
    if inc:
        _alert(out, "TL-DEEP-SUPERVISION", "info", "Deeper decoder layers get larger effective weights",
               "; ".join(inc[:4]),
               "One log-sigma per layer: lower losses in deeper layers give larger W/(2L); deep supervision is no longer "
               "equal per layer as the per-layer design intends.",
               "Expected under per-layer UW. Option: one sigma per loss type shared across layers (DC-T-10 option 2).",
               label="derived", refs=["DC-T-10"])
    # TL-DN-RATIO (F-02)
    dn = []
    for r in rows:
        if r["kind"] == "dn_loss_cls":
            main = next((x for x in rows if x["task"] == r["task"] and x["layer"] == r["layer"] and x["kind"] == "loss_cls"), None)
            if main and main["tail"]["eff"] and r["tail"]["eff"]:
                dn.append((r["layer"], r["tail"]["eff"] / main["tail"]["eff"]))
    if dn:
        _alert(out, "TL-DN-RATIO", "info", "DN vs main classification effective weight",
               ", ".join(f"d{l}: eff(dn_cls)/eff(cls) = {x:.2f}" for l, x in sorted(dn)),
               "The missing dn_class_average_factor 0.22 (F-02) is a constant factor on dn_loss_cls; at equilibrium it "
               "cancels (s shifts by 1/2 ln 4.55 = 0.76), so the ratio reflects only the loss magnitudes.",
               "F-02 fix matters mainly during the transient; verify by the steps-to-equilibrium column.",
               label="derived", refs=["F-02", "DC-T-10"])
    # TL-UW-MASS (F-36)
    for task, tb in task_balance.items():
        rs = tb.get("registered_weight_sum")
        if tb.get("registered") and tb["emitted"] < tb["registered"]:
            _alert(out, "TL-UW-MASS", "info", f"Only {tb['emitted']} of {tb['registered']} registered sub-losses emitted ({task})",
                   f"Emitted normalised post-UW mass {tb['emitted_w_bar_mass']:.3f} of 1 (registered weight sum {_fmt(rs)}).",
                   "Normalisation divides by all registered sub-losses (uncertainty_weighted_task_loss.py:291-304), so "
                   "non-emitted ones (loss_proj, radar head in GT) shrink the task mass; with AdamW this is a global scale "
                   "that acts mainly through gradient clipping and eps.",
                   "Register only emitted sub-losses or normalise over emitted ones (F-36).",
                   label="derived", refs=["F-36"])
    # TL-TASK-BALANCE (F-83)
    if len(task_balance) > 1:
        txt = "; ".join(f"{t}: weight {v['task_weight']:g}, share {_fmt(v['share_tail'])} (equilibrium {_fmt(v['share_at_equilibrium'])})"
                        for t, v in task_balance.items())
        _alert(out, "TL-TASK-BALANCE", "info", "Cross-task balance", txt,
               "Task weights multiply both UW terms, so they do not cancel at equilibrium: the gradient multiplier of a "
               "task is sum_i w_task w_bar_i / (2 L_i). Under constant clipping only these relative shares matter (F-83).",
               "Compare the shares with the intended task priority; gradient-share probes are the next step.",
               label="derived", refs=["F-83"])
    # TL-CONST-MISMATCH
    mism = [c for c in const_check if c["rel_diff"] is not None and c["rel_diff"] > 0.1]
    if mism:
        _alert(out, "TL-CONST-MISMATCH", "warn", "Logged UW constants differ from the assumed config",
               ", ".join(f"{c['id']}: W config {_fmt(c['W_config'])} vs logs {_fmt(c['W_derived'])}" for c in mism[:5]),
               "W = (weighted_loss - weighted_loss_no_reg)/s from the logs does not match w_task * w_bar of the profile; "
               "the profile (task weight, registry, normalisation) is wrong for this run.",
               "Select the right profile or add training_meta.json with task_weights / post_uw_weights.",
               refs=["F-36"], subjects=[c["id"] for c in mism])
    # schedule (F-04)
    exp_frac = sched.get("expected_warmup_frac")
    wf = sched.get("warmup_frac_of_epoch")
    if wf is not None and exp_frac and wf < 0.6 * exp_frac:
        spk = [s["step"] for s in (dyn.get("total") or {}).get("spikes", [])]
        w_end = (sched["warmup"].get("configured") or sched["warmup"]["estimate"])
        E = sched.get("epoch_length") or 0
        near = [s for s in spk if w_end <= s <= w_end + 0.5 * E]
        _alert(out, "TL-WARMUP-SHORT", "warn", "LR warmup much shorter than intended",
               f"Warmup ~{int(w_end)} steps = {wf:.1%} of an epoch ({int(E)} steps; bracket "
               f"{sched['warmup_frac_bounds'][0]:.1%}-{sched['warmup_frac_bounds'][1]:.1%}), intended {exp_frac:.0%}"
               + (f"; F-04 prediction int(0.15 x release epoch) = {sched['f04_predicted_warmup']}" if sched.get("f04_predicted_warmup") else "")
               + (f"; {len(near)} total-loss spike(s) within half an epoch after warmup" if near else "") + ".",
               "The GT warmup is computed from the release config's epoch length before GT overrides it (F-04): "
               "about 6% of a GT epoch instead of 15%. The log-sigmas need ~760 steps to adapt, about the whole warmup.",
               "Set total_iters/milestone from the GT epoch length (GT/model.py:374-378); compare spike counts and early loss.",
               label="observation" if not near else "correlation", refs=["F-04"])
    if sched.get("available") and sched.get("completed_frac") and sched["completed_frac"] > 0.98 and sched.get("reached_eta_min") is False:
        _alert(out, "TL-LR-END", "info", "LR did not reach eta_min at the end",
               f"Final lr / peak = {sched['final_over_peak']:.3g}.",
               "Cosine T_0 spans all estimated steps although it starts after the warmup milestone (F-04).",
               "Negligible unless the run stopped early; check T_0 vs remaining steps.", refs=["F-04"])
    if sched.get("restarts"):
        _alert(out, "TL-LR-RESTART", "info", "LR rises again after the peak",
               f"Restarts at steps {', '.join(str(s) for s in sched['restarts'][:5])}.",
               "CosineAnnealingWarmRestarts with T_mult 4 should not restart within the run; a rise means a resumed run "
               "or a different scheduler.", "Check resume points (several version_N folders?).", refs=["F-04"])
    # clipping (F-83, DC-T-17)
    if clipping.get("available") and clipping.get("frac_clipped") is not None:
        fc = clipping["frac_clipped"]
        if fc >= 0.9:
            _alert(out, "TL-CLIP-ALWAYS", "warn", f"Gradient clipping active in {fc:.0%} of logged steps",
                   f"Median grad norm {_fmt(clipping['median_norm'])} = {_fmt(clipping['median_over_clip'])}x the clip value "
                   f"{clipping['clip_val']:g}; mean scale factor {_fmt(clipping['mean_clip_scale'])}.",
                   "With clipping almost always on, absolute task weights (e.g. 42) set only the direction, not the step "
                   "size; Adam is invariant to a constant scale, so the clip mostly reweights steps against each other.",
                   "Re-derive task weights from gradient shares; consider a clip value relative to the median norm.",
                   refs=["F-83", "DC-T-17"])
        elif fc >= 0.3:
            _alert(out, "TL-CLIP-OFTEN", "info", f"Gradient clipping active in {fc:.0%} of logged steps",
                   f"Median grad norm {_fmt(clipping['median_norm'])}, clip {clipping['clip_val']:g}.",
                   "Clipping is part of the loss-scale story: the global UW mass and task weights act through it.",
                   "Track it per phase (warmup vs late).", refs=["DC-T-17"])
    elif not clipping.get("available"):
        _alert(out, "TL-CLIP-UNOBSERVED", "info", "Gradient norm not logged: clipping activity unknown",
               "No grad-norm column (the MM training module does not log it by default).",
               "With gradient_clip_val = 1.0 over all parameters incl. log-sigmas, whether clipping is active decides "
               "whether task weights and the UW mass matter at all (F-36, F-83).",
               "Log the pre-clip norm in on_before_optimizer_step (DC-T-17 option 1).", refs=["DC-T-17", "F-83"])
    # NaN
    nwarn = nan_info.get("text_log_warnings") or 0
    ctr = nan_info.get("counters") or {}
    if nan_info["nonfinite_values"] or nwarn or any((v["max"] or 0) > 0 for v in ctr.values()):
        _alert(out, "TL-NAN", "warn", "Non-finite losses or skipped NaN-gradient steps",
               f"{nan_info['nonfinite_values']} non-finite logged values; {nwarn} 'invalid gradients' warnings in text logs; "
               + ", ".join(f"{k} max {v['max']}" for k, v in ctr.items()),
               "Parameters with non-finite gradients get grad = None and are skipped; more than 10 such steps per epoch "
               "abort (MM/modules/training.py:255-268). nan_to_num on losses can hide the source.",
               "Locate the first step; check DN padding rows (F-18) and loss scale at that step.", refs=["DC-T-17"])
    # dynamics
    tot = dyn.get("total") or {}
    if tot.get("divergence", {}) and tot["divergence"].get("diverged"):
        d = tot["divergence"]
        _alert(out, "TL-DIVERGE", "high", "Total loss diverged",
               f"Tail median is {d['tail_over_min']:.2f}x the smoothed minimum at step {d['min_step']}.",
               "A rising total under UW can also come from the regulariser W s when log-sigmas rise.",
               "Compare the unweighted total and per-sub-loss L; check LR and clipping at the turning point.")
    if tot.get("spikes"):
        sp = tot["spikes"]
        _alert(out, "TL-SPIKES", "warn" if len(sp) >= 3 else "info", f"{len(sp)} spike(s) in the total loss",
               "Worst at step " + str(max(sp, key=lambda s: s["z"])["step"]) + f" (x{max(s['ratio'] for s in sp):.2f} the local median).",
               "Single-batch outliers are normal at log_every_n_steps sampling; clusters after warmup point to LR/clipping.",
               "Check grad norm and LR around the spike steps.")
    rising = [sid for sid, d in dyn.get("sublosses", {}).items() if (d.get("slope_second_half") or 0) > 0.3]
    if rising:
        _alert(out, "TL-RISING", "warn", f"{len(rising)} sub-loss(es) rise in the second half",
               ", ".join(rising[:6]), "A sub-loss that rises while others fall can be traded off by UW (its s rises, "
               "its weight falls) or conflict on shared features.", "Check its q and correlation with the others.",
               label="observation", subjects=rising)
    if tot.get("plateau") and tot["plateau"].get("plateau"):
        _alert(out, "TL-PLATEAU", "info", "Total loss is flat in the last quarter",
               f"Relative improvement {tot['plateau']['tail_rel_improvement']:+.2%} from step {tot['plateau']['from_step']}.",
               "Expected near the end of a cosine schedule; earlier it points to LR decaying too early.", "Compare with the LR curve.")
    # correlation conflicts
    ids, mat = corr["ids"], corr["matrix"]
    neg = []
    for i in range(len(ids)):
        for j in range(i + 1, len(ids)):
            v = mat[i][j]
            if v is not None and v < -0.3:
                neg.append((v, ids[i], ids[j]))
    if neg:
        neg.sort()
        _alert(out, "TL-CONFLICT", "info", f"{len(neg)} anti-correlated sub-loss pair(s)",
               ", ".join(f"{a} vs {b}: {v:.2f}" for v, a, b in neg[:4]),
               "Step-to-step changes move in opposite directions: a candidate gradient conflict on shared parameters "
               "(correlation, not proof).", "Measure gradient cosines on the shared trunk; PCGrad/CAGrad if confirmed.",
               label="correlation", subjects=[x for _, a, b in neg[:4] for x in (a, b)])
    if not rows:
        _alert(out, "TL-NO-SUBLOSSES", "info", "No per-sub-loss columns found",
               "Neither the UW layout (<task>/<subloss>/unweighted_loss ...) nor loss/<name> columns were found.",
               "Only totals, LR and grad norm can be analysed.", "Check the CSV header; see the parser rules in the study doc.")
