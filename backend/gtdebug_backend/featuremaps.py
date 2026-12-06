"""Encoder feature-map norm statistics (schema ``fm.<id>``: u8 [H, W], channel-L2-norm, min-max scaled 0..255 PER FRAME).

The stored value is relative within one frame, so absolute levels are not comparable across frames; the statistics here
are about the shape of the map (how much is zero / saturated, how peaked it is, whether BEV cells inside ground-truth
boxes are brighter than the background), not about the real activation magnitude.

Pure stdlib; routes live in ``ext/featuremaps.py``. The definitions (mean, p50 / p95, zero and saturated fraction,
hist16) are mirrored by ``frontend/js/tabs/ext/featuremaps_logic.js`` ``summarize()``.
"""
from __future__ import annotations

import math
from collections import Counter
from typing import Any

from .geometry import point_in_box_bev
from .store import BadRequest, NotFound

SCALING = "u8 per-frame min-max (relative within a frame)"
NO_MAPS_REASON = "no fm.* tensors (capture level full needed)"
SAT_MIN = 250                 # values >= this count as saturated
MAX_PRESENCE_FRAMES = 1500    # the catalog counts frames_with_map over at most this many (evenly spaced) frames
MAX_SEQ_FRAMES = 1000         # upper bound of max_frames of the sequence route
PREFIX = "fm."


def _round(v: float | None, nd: int = 4) -> float | None:
    return None if v is None else round(float(v), nd)


def evenly(items: list, n: int) -> list:
    """At most ``n`` items of ``items``, evenly spaced, first and last kept."""
    if n <= 0 or len(items) <= n:
        return list(items)
    if n == 1:
        return [items[0]]
    return [items[round(k * (len(items) - 1) / (n - 1))] for k in range(n)]


def hist256(values) -> list[int]:
    """Exact histogram of a u8 sequence (``array('B')`` / bytes / list of ints in 0..255)."""
    c = Counter(bytes(values))
    return [c.get(v, 0) for v in range(256)]


def percentile(hist: list[int], q: float) -> int:
    """Smallest value v whose cumulative count reaches ceil(q * n) (at least 1). 0 for an empty histogram."""
    n = sum(hist)
    if n == 0:
        return 0
    need = max(1, math.ceil(q * n))
    acc = 0
    for v, c in enumerate(hist):
        acc += c
        if acc >= need:
            return v
    return 255


def summarize(hist: list[int]) -> dict[str, Any]:
    """mean, p50, p95, max, zero_frac, sat_frac (value >= 250) and hist16 of a 256-bin histogram."""
    n = sum(hist)
    if n == 0:
        return {"n": 0, "mean": None, "p50": None, "p95": None, "max": None, "zero_frac": None, "sat_frac": None,
                "hist16": [0] * 16}
    total = sum(v * c for v, c in enumerate(hist))
    top = max(v for v, c in enumerate(hist) if c)
    return {
        "n": n, "mean": _round(total / n), "p50": percentile(hist, 0.5), "p95": percentile(hist, 0.95), "max": top,
        "zero_frac": _round(hist[0] / n), "sat_frac": _round(sum(hist[SAT_MIN:]) / n),
        "hist16": [sum(hist[k * 16:(k + 1) * 16]) for k in range(16)],
    }


# ---------------------------------------------------------------- catalog

def _manifest_maps(run) -> list[dict]:
    return [m for m in (run.model.get("feature_maps") or []) if isinstance(m, dict) and m.get("id")]


def _cell_m(meta: dict | None) -> float | None:
    """Cell size in metres from a manifest entry (fm_cell_m) or a catalog entry (cell_m); None when absent."""
    for k in ("fm_cell_m", "cell_m"):
        v = (meta or {}).get(k)
        if isinstance(v, (int, float)) and not isinstance(v, bool) and v > 0:
            return float(v)
    return None


def _presence(run) -> dict:
    """{"found": {tensor name: [shape, dtype, frames_with_map]}, "looked", "total"} over run.seq_frames. Kept in
    run.derived_cache: byte-bounded, dropped with the run and cleared by refresh_frames (live runs)."""
    def scan() -> dict:
        frames = [(s, i) for s, fr in run.seq_frames.items() for i in fr]
        looked = evenly(frames, MAX_PRESENCE_FRAMES)
        found: dict[str, list] = {}
        for seq, i in looked:
            try:
                tensors = run.idx(seq, i)["tensors"]
            except NotFound:
                continue
            for name, e in tensors.items():
                if name.startswith(PREFIX):
                    rec = found.setdefault(name, [list(e["shape"]), e["dtype"], 0])
                    rec[2] += 1
        return {"found": found, "looked": len(looked), "total": len(frames)}
    return run.derived_cache.get(("featuremaps", "presence"), scan)


def catalog(run) -> dict[str, Any]:
    """Which feature maps the run declares and which it actually stored (shape from the tensor index)."""
    pres = _presence(run)
    found = pres["found"]
    declared = _manifest_maps(run)
    ids = {str(d["id"]) for d in declared}
    maps = []
    for m in declared + [{"id": n[len(PREFIX):]} for n in sorted(found) if n[len(PREFIX):] not in ids]:
        mid = str(m["id"])
        shape, dtype, n = found.get(PREFIX + mid, (None, None, 0))
        maps.append({
            "id": mid, "tensor": PREFIX + mid, "sensor": m.get("sensor"), "kind": m.get("kind"),
            "stride": m.get("stride"), "shape": shape, "dtype": dtype, "cell_m": _cell_m(m),
            "layout": m.get("fm_layout"), "frames_with_map": n, "frames_total": pres["looked"],
        })
    out: dict[str, Any] = {"run": run.key, "available": bool(found), "scaling": SCALING, "maps": maps,
                           "frames_total": pres["total"], "sampled": pres["looked"] < pres["total"]}
    if not found:
        out["reason"] = NO_MAPS_REASON
    return out


# ---------------------------------------------------------------- per-frame statistics

def _geometry(run, meta: dict | None, shape: list[int]) -> tuple[float, float, float, float] | None:
    """BEV map geometry (x_min, y_min, cell_x, cell_y): row i <-> x = x_min + (i + 0.5) * cell_x, col j likewise.
    With a cell size (fm_cell_m / cell_m) the map is anchored at the BEV range minimum; without it the map spans the
    whole BEV range."""
    rng = run.model.get("bev_range") or {}
    try:
        x0, x1 = float(rng["x"][0]), float(rng["x"][1])
        y0, y1 = float(rng["y"][0]), float(rng["y"][1])
    except (KeyError, IndexError, TypeError, ValueError):
        return None
    H, W = shape
    cell = _cell_m(meta)
    if cell is not None:
        return x0, y0, cell, cell
    if H <= 0 or W <= 0:
        return None
    return x0, y0, (x1 - x0) / H, (y1 - y0) / W


def gt_cell_mask(frame: dict, shape: list[int], geom: tuple[float, float, float, float]) -> bytearray:
    """Mask (H*W, 1 = inside any non-ignored GT box in BEV) from the cells whose centre lies in the box."""
    H, W = shape
    x0, y0, cx, cy = geom
    mask = bytearray(H * W)
    for g in frame.get("gt") or []:
        if g.get("ignore"):
            continue
        c, s = g["center"], g["size"]
        r = 0.5 * math.hypot(s[0], s[1])
        i0 = max(0, math.floor((c[0] - r - x0) / cx - 0.5))
        i1 = min(H - 1, math.ceil((c[0] + r - x0) / cx - 0.5))
        j0 = max(0, math.floor((c[1] - r - y0) / cy - 0.5))
        j1 = min(W - 1, math.ceil((c[1] + r - y0) / cy - 0.5))
        for i in range(i0, i1 + 1):
            px = x0 + (i + 0.5) * cx
            for j in range(j0, j1 + 1):
                if point_in_box_bev(px, y0 + (j + 0.5) * cy, c, s, g["yaw"]):
                    mask[i * W + j] = 1
    return mask


def _contrast(data, mask: bytearray, total: int, n: int) -> dict[str, Any]:
    n_in = sum(mask)
    if n_in == 0:
        return {"n_gt_cells": 0, "in_gt_mean": None, "bg_mean": _round(total / n) if n else None, "contrast": None}
    sum_in = sum(v for v, m in zip(data, mask, strict=True) if m)
    in_mean = sum_in / n_in
    bg_mean = (total - sum_in) / (n - n_in) if n > n_in else None
    return {"n_gt_cells": n_in, "in_gt_mean": _round(in_mean), "bg_mean": _round(bg_mean),
            "contrast": _round(in_mean / bg_mean) if bg_mean else None}


def map_stats(run, seq: str, index: int, meta: dict, frame: dict | None = None) -> dict[str, Any] | None:
    """Statistics of one map in one frame; None when the frame lacks the tensor. A stored tensor that is not a
    u8 [H, W] map is a data problem of that frame: the entry carries ``error`` instead of statistics."""
    name = PREFIX + str(meta["id"])
    t = run.tensor(seq, index, name)
    if t is None:
        return None
    if t.dtype != "u8" or len(t.shape) != 2:
        return {"id": meta["id"], "kind": meta.get("kind"), "shape": list(t.shape),
                "error": f"{name} is {t.dtype} {list(t.shape)}, expected a u8 [H, W] map"}
    data = t.data
    s = summarize(hist256(data))
    out: dict[str, Any] = {"id": meta["id"], "kind": meta.get("kind"), "shape": list(t.shape),
                           **{k: v for k, v in s.items() if k != "n"}}
    out.update({"in_gt_mean": None, "bg_mean": None, "contrast": None, "n_gt_cells": None})
    if meta.get("kind") == "bev":
        geom = _geometry(run, meta, t.shape)
        if geom is not None:
            mask = gt_cell_mask(frame if frame is not None else run.frame(seq, index), t.shape, geom)
            out.update(_contrast(data, mask, sum(data), len(data)))
    return out


def _stored_ids(run, seq: str, indices: list[int]) -> list[str]:
    """Ids of fm.* tensors stored in the given frames (first-seen order)."""
    seen: dict[str, None] = {}
    for i in indices:
        try:
            tensors = run.idx(seq, i)["tensors"]
        except NotFound:
            continue
        for n in tensors:
            if n.startswith(PREFIX):
                seen.setdefault(n[len(PREFIX):], None)
    return list(seen)


def select_maps(run, spec: str | None, seq: str, indices: list[int], lenient: bool = False) -> list[dict]:
    """Map entries (manifest fields incl. fm_cell_m; id only for undeclared tensors) for the comma-separated ids in
    ``spec``, deduplicated; all maps stored in ``indices`` of ``seq`` when ``spec`` is empty. An id that is neither
    declared in model.feature_maps nor stored in those frames -> 400. Looks at the requested frames only (no
    run-wide scan, so it is cheap on live runs). ``lenient`` accepts unknown ids too (the sequence route: such a
    map is simply absent from the sampled frames, giving empty rows instead of an error)."""
    declared = {str(m["id"]): m for m in _manifest_maps(run)}
    stored = _stored_ids(run, seq, indices)

    def meta(mid: str) -> dict:
        return declared.get(mid) or {"id": mid}

    if not spec:
        order = [m for m in declared if m in stored] + [m for m in stored if m not in declared]
        return [meta(m) for m in order]
    out: list[dict] = []
    for part in str(spec).split(","):
        mid = part.strip()
        if not mid or any(o["id"] == mid for o in out):
            continue
        if mid not in declared and mid not in stored and not lenient:
            raise BadRequest(f"unknown feature map {mid!r}; available: {', '.join(sorted(set(declared) | set(stored))) or 'none'}")
        out.append(meta(mid))
    if not out:
        raise BadRequest("maps is empty")
    return out


def frame_stats(run, seq: str, index: int, metas: list[dict]) -> dict[str, Any]:
    frame = run.frame(seq, index)
    maps = []
    for m in metas:
        st = map_stats(run, seq, index, m, frame)
        if st is not None:
            maps.append(st)
    out: dict[str, Any] = {"run": run.key, "seq_id": seq, "index": index, "scaling": SCALING, "maps": maps}
    if not maps:
        out["reason"] = "this frame stored none of the requested feature maps"
    return out


def sequence_stats(run, seq: str, metas: list[dict], max_frames: int) -> dict[str, Any]:
    """mean / p95 / zero_frac / contrast of the maps for (at most ``max_frames``, evenly spaced) frames of a sequence.
    Cached in run.derived_cache (cleared when the run grows or is evicted)."""
    if seq not in run.seq_frames:
        raise NotFound(f"run {run.key!r}: unknown sequence {seq!r}")
    if not 1 <= max_frames <= MAX_SEQ_FRAMES:
        raise BadRequest(f"max_frames must be in [1, {MAX_SEQ_FRAMES}], got {max_frames}")
    frames = run.seq_frames[seq]
    ids = list(dict.fromkeys(m["id"] for m in metas))
    if not ids:
        return {"run": run.key, "seq_id": seq, "maps": [], "scaling": SCALING, "frames_total": len(frames),
                "sampled": False, "rows": [], "reason": NO_MAPS_REASON, "cached": False}
    metas = [next(m for m in metas if m["id"] == i) for i in ids]
    built: list[int] = []

    def compute() -> dict[str, Any]:
        from .guard import pace
        built.append(1)
        picked = evenly(frames, max_frames)
        rows = []
        for i in picked:
            pace(frames=f"{seq}#{i}")
            per: dict[str, Any] = {}
            frame = run.frame(seq, i)
            for m in metas:
                st = map_stats(run, seq, i, m, frame)
                if st is None:
                    continue
                if "error" in st:
                    per[m["id"]] = {"error": st["error"]}
                else:
                    per[m["id"]] = {k: st[k] for k in ("mean", "p95", "zero_frac", "contrast")}
            rows.append({"index": i, "per_map": per})
        return {"run": run.key, "seq_id": seq, "maps": ids, "scaling": SCALING, "frames_total": len(frames),
                "sampled": len(picked) < len(frames), "rows": rows}

    out = run.derived_cache.get(("featuremaps", "seq", seq, tuple(ids), max_frames), compute)
    return {**out, "cached": not built}


def bev_cell_center(run, meta: dict | None, shape: list[int], i: int, j: int) -> tuple[float, float] | None:
    """World centre (x, y) of cell (i, j) of a BEV map, or None without a BEV range."""
    g = _geometry(run, meta, shape)
    return None if g is None else (g[0] + (i + 0.5) * g[2], g[1] + (j + 0.5) * g[3])
