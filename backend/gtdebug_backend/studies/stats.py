"""Small stdlib statistics helpers for the studies engine (no numpy)."""
from __future__ import annotations

import math
from typing import Iterable, Sequence

Z95 = 1.959963984540054


def ratio(a: float, b: float, nd: int = 4):
    return round(a / b, nd) if b else None


def rnd(x, nd: int = 4):
    if x is None:
        return None
    try:
        f = float(x)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(f):
        return None
    return round(f, nd)


def wilson(k: int, n: int, z: float = Z95) -> tuple[float, float]:
    """Wilson score interval for k successes in n trials ((0, 1) when n = 0)."""
    if n <= 0:
        return 0.0, 1.0
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, c - h), min(1.0, c + h)


def mean(xs: Sequence[float]):
    return sum(xs) / len(xs) if xs else None


def std(xs: Sequence[float]):
    if len(xs) < 2:
        return 0.0 if xs else None
    m = sum(xs) / len(xs)
    return math.sqrt(sum((x - m) ** 2 for x in xs) / (len(xs) - 1))


def mean_ci(xs: Sequence[float], z: float = Z95):
    """(mean, lo, hi) with a normal-approximation interval."""
    if not xs:
        return None, None, None
    m = sum(xs) / len(xs)
    if len(xs) < 2:
        return m, m, m
    se = (std(xs) or 0.0) / math.sqrt(len(xs))
    return m, m - z * se, m + z * se


def quantile(xs: Sequence[float], q: float):
    if not xs:
        return None
    s = sorted(xs)
    if len(s) == 1:
        return s[0]
    pos = q * (len(s) - 1)
    lo = int(math.floor(pos))
    hi = min(len(s) - 1, lo + 1)
    return s[lo] + (s[hi] - s[lo]) * (pos - lo)


def median(xs: Sequence[float]):
    return quantile(xs, 0.5)


def histogram(xs: Iterable[float], edges: Sequence[float]) -> list[int]:
    """Counts in [e_k, e_k+1); values beyond the last edge go to the last bin, below the first are dropped."""
    out = [0] * (len(edges) - 1)
    for x in xs:
        if x is None or x < edges[0]:
            continue
        k = len(edges) - 2
        for i in range(len(edges) - 1):
            if x < edges[i + 1]:
                k = i
                break
        out[k] += 1
    return out


def auroc(pos: Sequence[float], neg: Sequence[float]):
    """Probability that a random positive scores above a random negative (ties count 1/2)."""
    if not pos or not neg:
        return None
    allv = sorted([(v, 1) for v in pos] + [(v, 0) for v in neg])
    rank_sum = 0.0
    i = 0
    n = len(allv)
    while i < n:
        j = i
        while j + 1 < n and allv[j + 1][0] == allv[i][0]:
            j += 1
        avg_rank = (i + j) / 2 + 1
        for k in range(i, j + 1):
            if allv[k][1]:
                rank_sum += avg_rank
        i = j + 1
    npos, nneg = len(pos), len(neg)
    return (rank_sum - npos * (npos + 1) / 2) / (npos * nneg)


def ece(pairs: Sequence[tuple[float, int]], bins: int = 10):
    """Expected calibration error over (score, is_tp) pairs; also returns the bin table."""
    if not pairs:
        return None, []
    n_b = [0] * bins
    s_b = [0.0] * bins
    t_b = [0] * bins
    for s, y in pairs:
        b = min(bins - 1, max(0, int(s * bins)))
        n_b[b] += 1
        s_b[b] += s
        t_b[b] += 1 if y else 0
    total = len(pairs)
    e = 0.0
    table = []
    for b in range(bins):
        if n_b[b]:
            conf = s_b[b] / n_b[b]
            acc = t_b[b] / n_b[b]
            e += n_b[b] / total * abs(acc - conf)
            table.append({"bin": [round(b / bins, 2), round((b + 1) / bins, 2)], "n": n_b[b],
                          "mean_score": round(conf, 4), "precision": round(acc, 4)})
    return e, table


def gini(counts: Sequence[float]):
    """Gini coefficient of non-negative counts (0 = uniform, -> 1 = concentrated)."""
    xs = sorted(c for c in counts if c is not None and c >= 0)
    n = len(xs)
    s = sum(xs)
    if n == 0 or s == 0:
        return None
    cum = 0.0
    for i, x in enumerate(xs, 1):
        cum += i * x
    return (2 * cum) / (n * s) - (n + 1) / n


def entropy(ws: Sequence[float]):
    """Shannon entropy (nats) of non-negative weights, normalised internally."""
    s = sum(w for w in ws if w and w > 0)
    if s <= 0:
        return None
    return -sum((w / s) * math.log(w / s) for w in ws if w and w > 0)


def pearson(xs: Sequence[float], ys: Sequence[float]):
    n = min(len(xs), len(ys))
    if n < 3:
        return None
    mx, my = sum(xs[:n]) / n, sum(ys[:n]) / n
    sxx = sum((x - mx) ** 2 for x in xs[:n])
    syy = sum((y - my) ** 2 for y in ys[:n])
    if sxx <= 0 or syy <= 0:
        return None
    return sum((x - mx) * (y - my) for x, y in zip(xs[:n], ys[:n])) / math.sqrt(sxx * syy)


def wrap_deg(a: float) -> float:
    a = (a + 180.0) % 360.0 - 180.0
    return a


def describe(xs: Sequence[float], nd: int = 3) -> dict:
    xs = [x for x in xs if x is not None and math.isfinite(x)]
    if not xs:
        return {"n": 0}
    return {"n": len(xs), "mean": rnd(mean(xs), nd), "p10": rnd(quantile(xs, 0.1), nd),
            "median": rnd(median(xs), nd), "p90": rnd(quantile(xs, 0.9), nd),
            "min": rnd(min(xs), nd), "max": rnd(max(xs), nd)}
