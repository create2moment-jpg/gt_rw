"""Stdlib analyzers of capture bundles for the validation stages (no torch; unit-tested on synthetic bundles).

- :func:`open_with_store`    open a bundle through the workbench backend's store API (not a browser)
- :func:`recorder_off`       R0: no recorder / patches / live files in a capture made without the flags
- :func:`ego_summary`        R1 / ego consistency: sources, capture ego checks, yaw rate vs the relative pose
- :func:`patch_correlation`  P3: Spearman of ``p.fm.center_val`` vs ``q.layer.sensor_norm`` per slot sample
- :func:`bytes_per_frame`    P5: bundle bytes per frame vs ``manifest.model.patches.max_bytes_per_frame``
- :func:`contact_sheet`      P1/P2: PNG grid of the last-layer camera crops of the patched slots (crosshair = the
  projected sampling point at the crop centre) + a JSON legend, for the human to look at
- :func:`compare_live_baseline`  L1: live model-server baseline vs the bundle's detections
"""
from __future__ import annotations

import contextlib
import json
import math
import os
import re
import struct
import sys
import zlib
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from .env import WS


def _paths() -> None:
    for p in (WS / "backend", WS / "adapters" / "capture"):
        if str(p) not in sys.path:
            sys.path.insert(0, str(p))


def manifest(run_dir: str | os.PathLike) -> dict:
    return json.loads((Path(run_dir) / "manifest.json").read_text(encoding="utf-8"))


def frame_refs(man: dict) -> list[tuple[str, int]]:
    return [(s["id"], int(f["index"])) for s in man.get("sequences", []) for f in s.get("frames", [])]


def read_frame(run_dir: str | os.PathLike, seq: str, index: int) -> dict:
    return json.loads((Path(run_dir) / "frames" / seq / f"{index:06d}.json").read_text(encoding="utf-8"))


def read_tensors(run_dir: str | os.PathLike, frame: dict, names: Sequence[str] | None = None) -> tuple[dict, dict]:
    _paths()
    from gtdebug_capture.explain.report import read_tensors as rt  # pyrefly: ignore[missing-import]

    if not frame.get("tensors"):
        return {"tensors": {}}, {}
    return rt(Path(run_dir), frame["tensors"], list(names) if names is not None else None)


# ------------------------------------------------------------------------------------------------ store API (S2/S8)
def _short_src(src: str) -> str:
    """``run/frames/<64-hex seq>/000012.json`` -> ``frames/00fc5a5c…a64acb67/000012.json`` (readable in a report)."""
    parts = [p[:8] + "…" + p[-8:] if len(p) > 24 else p for p in src.split("/")]
    return "/".join(parts[1:] if len(parts) > 3 else parts)


def _rule(problem: str) -> str:
    """Group key of a schema problem: indices generalised (``gt[12].cls: ...`` -> ``gt[i].cls``)."""
    return re.sub(r"\[\d+\]", "[i]", problem.split(":", 1)[0])


def schema_scan(run_dir: str | os.PathLike, *, max_frames: int | None = None) -> dict:
    """Check every frame of ``run_dir`` with the backend's schema rules (what the workbench enforces on open).

    -> {frames, bad_frames, rules: [{rule, count, frames, example}], manifest_problems}. Problems are grouped by
    rule so a systematic problem shows as one line, not one per frame."""
    _paths()
    from gtdebug_backend.store import SchemaError, Store, StoreError  # pyrefly: ignore[missing-import]

    run_dir = Path(run_dir)
    out: dict[str, Any] = {"run": run_dir.name, "frames": 0, "bad_frames": 0, "rules": [], "manifest_problems": []}
    try:
        run = Store(str(run_dir.parent)).get(run_dir.name)
    except SchemaError as e:
        out["manifest_problems"] = list(e.problems)
        return out
    except StoreError as e:
        out["manifest_problems"] = [str(e)]
        return out
    rules: dict[str, dict] = {}
    refs = [(s, i) for s, fr in run.seq_frames.items() for i in fr]
    for seq, i in refs[:max_frames] if max_frames else refs:
        out["frames"] += 1
        try:
            run._load_frame(seq, i)  # uncached: every frame is checked
        except SchemaError as e:
            out["bad_frames"] += 1
            seen: set[str] = set()
            for p in e.problems:
                r = _rule(p)
                g = rules.setdefault(r, {"rule": r, "count": 0, "frames": 0,
                                         "example": f"{_short_src(e.source)}: {p}"})
                g["count"] += 1
                if r not in seen:
                    g["frames"] += 1
                    seen.add(r)
        except StoreError as e:
            out["bad_frames"] += 1
            g = rules.setdefault(type(e).__name__, {"rule": type(e).__name__, "count": 0, "frames": 0,
                                                    "example": str(e)[:300]})
            g["count"] += 1
            g["frames"] += 1
    out["rules"] = sorted(rules.values(), key=lambda g: -g["frames"])
    return out


def scan_text(scan: dict) -> str:
    """One line per problem group (report detail and the bundle_check CLI)."""
    if scan.get("manifest_problems"):
        return "manifest: " + "; ".join(scan["manifest_problems"][:5])
    head = f"{scan['bad_frames']} of {scan['frames']} frames violate the schema"
    return head + "".join(f"\n  {g['rule']}: {g['frames']} frames ({g['count']}x), e.g. {g['example']}"
                          for g in scan["rules"][:12])


def open_with_store(run_dir: str | os.PathLike, *, max_frames: int = 3) -> dict:
    """Open ``run_dir`` with ``gtdebug_backend.store.Store`` (as the workbench does) and read a few frames + their
    tensor index. -> {ok, run, frames, sequences, read: [...], problems}."""
    _paths()
    from gtdebug_backend.store import Store, StoreError  # pyrefly: ignore[missing-import]

    run_dir = Path(run_dir)
    out: dict[str, Any] = {"ok": False, "run": run_dir.name, "problems": [], "read": []}
    try:
        store = Store(str(run_dir.parent))
        run = store.get(run_dir.name)
        out["frames"] = run.num_frames()
        out["sequences"] = len(run.seq_frames)
        out["schema_version"] = run.manifest.get("schema_version")
        out["num_slots"] = run.num_slots
        refs = [(s, i) for s, fr in run.seq_frames.items() for i in fr]
        pick = refs[:1] + refs[-1:] + refs[len(refs) // 2: len(refs) // 2 + 1]
        for seq, i in pick[:max_frames]:
            fr = run.frame(seq, i)
            row = {"seq": seq, "index": i, "detections": len(fr.get("detections") or []),
                   "gt": len(fr.get("gt") or [])}
            if run.has_tensors(seq, i):
                row["tensors"] = len((run.idx(seq, i) or {}).get("tensors") or {})
            out["read"].append(row)
        out["ok"] = out["frames"] > 0
        if not out["ok"]:
            out["problems"].append("bundle has no frames")
    except StoreError as e:
        probs = getattr(e, "problems", None)
        if probs:  # the rule first: the frame path (long sequence hashes) used to push it out of the report
            src = str(getattr(e, "source", ""))
            out["problems"].append(f"{type(e).__name__}: " + "; ".join(probs[:5])
                                   + (f" (+{len(probs) - 5} more)" if len(probs) > 5 else "") + f" [in {_short_src(src)}]")
        else:
            out["problems"].append(f"{type(e).__name__}: {getattr(e, 'message', e)} {getattr(e, 'details', '') or ''}")
    except Exception as e:
        out["problems"].append(f"{type(e).__name__}: {e}")
    return out


# ------------------------------------------------------------------------------------------------ recorder / ego (S4)
LIVE_FILES = ("progress.json", "frames.jsonl", "events.jsonl")


def recorder_off(run_dir: str | os.PathLike, max_frames: int = 50) -> dict:
    """R0: a capture without --recorder/--patches/--live-progress carries none of their files / fields."""
    run_dir = Path(run_dir)
    man = manifest(run_dir)
    problems = [f"{f} present" for f in LIVE_FILES if (run_dir / f).exists()]
    if (man.get("source") or {}).get("recorder") is not None:
        problems.append("manifest.source.recorder present")
    if (man.get("model") or {}).get("patches") is not None:
        problems.append("manifest.model.patches present")
    n = 0
    for seq, i in frame_refs(man)[:max_frames]:
        fr = read_frame(run_dir, seq, i)
        n += 1
        if "recorder" in fr:
            problems.append(f"{seq}/{i}: frame.recorder present")
        idx, _t = read_tensors(run_dir, fr, [])
        pt = [k for k in (idx.get("tensors") or {}) if k.startswith("p.")]
        if pt:
            problems.append(f"{seq}/{i}: patch tensors {pt[:3]}")
    return {"ok": not problems, "frames_checked": n, "problems": problems[:20]}


def ego_summary(run_dir: str | os.PathLike, max_frames: int | None = None) -> dict:
    """Ego fields of every frame: sources, the capture's ego consistency checks, yaw rate agreement."""
    _paths()
    from gtdebug_capture.egomotion import yaw_rate_from_rel  # pyrefly: ignore[missing-import]
    from gtdebug_capture.schema14 import EGO_TOLERANCES  # pyrefly: ignore[missing-import]

    run_dir = Path(run_dir)
    man = manifest(run_dir)
    src_em: dict[str, int] = {}
    src_rel: dict[str, int] = {}
    worst: dict[str, float] = {}
    yaw_diffs: list[float] = []
    notes: set[str] = set()
    first_identity: list[bool] = []
    non_identity = 0
    n = 0
    prev_seq = None
    for seq, i in frame_refs(man)[: max_frames or None]:
        fr = read_frame(run_dir, seq, i)
        n += 1
        em, rel = fr.get("ego_motion"), fr.get("rel_ego")
        src_em[str((em or {}).get("source"))] = src_em.get(str((em or {}).get("source")), 0) + 1
        src_rel[str((rel or {}).get("source"))] = src_rel.get(str((rel or {}).get("source")), 0) + 1
        chk = (fr.get("capture_checks") or {}).get("ego") or {}
        for k in EGO_TOLERANCES:
            v = chk.get(k)
            if isinstance(v, (int, float)) and not isinstance(v, bool):
                worst[k] = max(worst.get(k, 0.0), float(v))
        for note in chk.get("notes") or []:
            notes.add(str(note))
        yr = yaw_rate_from_rel(rel) if rel else None
        if em and yr is not None and isinstance(em.get("yaw_rate"), (int, float)):
            yaw_diffs.append(abs(math.degrees(float(em["yaw_rate"]) - yr)))
        pose = fr.get("ego_pose")
        ident = _is_identity(pose)
        if seq != prev_seq:
            first_identity.append(ident)
            prev_seq = seq
        elif pose is not None and not ident:
            non_identity += 1
    tol = dict(EGO_TOLERANCES)
    bad = [f"{k} = {v:.3g} > {tol[k]:g}" for k, v in worst.items() if not v <= tol[k]]
    yaw_diffs.sort()
    return {"frames": n, "ego_motion_source": src_em, "rel_ego_source": src_rel, "worst": worst,
            "tolerances": tol, "problems": bad, "notes": sorted(notes)[:10],
            "yaw_rate_diff_deg_s": {"n": len(yaw_diffs), "median": _q(yaw_diffs, 0.5), "p95": _q(yaw_diffs, 0.95),
                                    "max": yaw_diffs[-1] if yaw_diffs else None},
            "first_frame_identity": all(first_identity) if first_identity else None,
            "non_identity_later_frames": non_identity}


def _is_identity(m: Any, tol: float = 1e-9) -> bool:
    if not (isinstance(m, list) and len(m) == 4):
        return False
    return all(abs(float(m[r][c]) - (1.0 if r == c else 0.0)) <= tol for r in range(4) for c in range(4))


def _q(v: list[float], q: float) -> float | None:
    if not v:
        return None
    return round(v[min(len(v) - 1, int(q * (len(v) - 1) + 0.5))], 4)


# ------------------------------------------------------------------------------------------------ patches (S4)
def spearman(a: Sequence[float], b: Sequence[float]) -> float | None:
    n = len(a)
    if n < 3 or n != len(b):
        return None

    def ranks(x: Sequence[float]) -> list[float]:
        order = sorted(range(n), key=lambda i: x[i])
        r = [0.0] * n
        i = 0
        while i < n:
            j = i
            while j + 1 < n and x[order[j + 1]] == x[order[i]]:
                j += 1
            for k in range(i, j + 1):
                r[order[k]] = (i + j) / 2.0
            i = j + 1
        return r

    ra, rb = ranks(a), ranks(b)
    ma, mb = sum(ra) / n, sum(rb) / n
    num = sum((x - ma) * (y - mb) for x, y in zip(ra, rb, strict=True))
    den = math.sqrt(sum((x - ma) ** 2 for x in ra) * sum((y - mb) ** 2 for y in rb))
    return None if den == 0 else num / den


def patch_correlation(run_dir: str | os.PathLike, max_frames: int = 10) -> dict:
    """P3: per feature map, Spearman of the patch centre value vs the query's sampled sensor norm (valid samples)."""
    run_dir = Path(run_dir)
    man = manifest(run_dir)
    pairs: dict[int, tuple[list[float], list[float]]] = {}
    frames = 0
    for seq, i in frame_refs(man)[:max_frames]:
        fr = read_frame(run_dir, seq, i)
        _idx, t = read_tensors(run_dir, fr, ["p.slots", "p.fm.center_val", "p.fm.valid", "q.layer.sensor_norm"])
        if not all(k in t for k in ("p.slots", "p.fm.center_val", "p.fm.valid", "q.layer.sensor_norm")):
            continue
        frames += 1
        for s, slot in enumerate(t["p.slots"]):
            for layer, (cv_row, ok_row) in enumerate(zip(t["p.fm.center_val"][s], t["p.fm.valid"][s], strict=False)):
                norm_row = t["q.layer.sensor_norm"][layer][int(slot)]
                for m, (cv, ok) in enumerate(zip(cv_row, ok_row, strict=False)):
                    if ok and m < len(norm_row) and _finite(cv) and _finite(norm_row[m]):
                        pa, pb = pairs.setdefault(m, ([], []))
                        pa.append(float(cv))
                        pb.append(float(norm_row[m]))
    names = [f.get("id", str(k)) for k, f in enumerate((man.get("model") or {}).get("feature_maps") or [])]
    per = {}
    for m, (a, b) in sorted(pairs.items()):
        per[names[m] if m < len(names) else str(m)] = {"n": len(a), "spearman": _r(spearman(a, b))}
    vals = [v["spearman"] for v in per.values() if v["spearman"] is not None]
    return {"frames": frames, "per_map": per, "min_spearman": min(vals) if vals else None}


def _finite(x: Any) -> bool:
    return isinstance(x, (int, float)) and math.isfinite(float(x))


def _r(x: float | None, nd: int = 4) -> float | None:
    return None if x is None else round(x, nd)


def bytes_per_frame(run_dir: str | os.PathLike) -> dict:
    """Bundle bytes on disk per frame (frame JSON + tensor files) and the patch bound from the manifest."""
    run_dir = Path(run_dir)
    man = manifest(run_dir)
    n = max(1, len(frame_refs(man)))
    total = 0
    for root, _dirs, files in os.walk(run_dir):
        if os.sep + "_env" in root or root.endswith("_env"):
            continue
        for f in files:
            if f == "manifest.json":
                continue
            with contextlib.suppress(OSError):
                total += os.path.getsize(os.path.join(root, f))
    bound = ((man.get("model") or {}).get("patches") or {}).get("max_bytes_per_frame")
    return {"frames": n, "bytes_total": total, "bytes_per_frame": total // n, "patch_bound_per_frame": bound}


# ------------------------------------------------------------------------------------------------ contact sheet
def png_bytes(rows: list[list[tuple[int, int, int]]]) -> bytes:
    h, w = len(rows), len(rows[0]) if rows else 0
    raw = b"".join(b"\0" + bytes(v for px in r for v in px) for r in rows)

    def chunk(tag: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)

    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(raw, 6)) + chunk(b"IEND", b""))


def contact_sheet(run_dir: str | os.PathLike, out_png: str | os.PathLike, *, max_tiles: int = 48, cols: int = 8,
                  max_frames: int = 3, scale: int = 0) -> dict:
    """Grid of last-layer camera crops (``p.cam.rgb`` where ``p.cam.valid``) with a red crosshair at the crop centre
    (= the projected sampling point) and a border coloured by the slot's detection score (green >= 0.5, yellow
    >= 0.3, grey otherwise). Writes ``out_png`` and ``<out_png>.json`` (one legend row per tile)."""
    run_dir = Path(run_dir)
    man = manifest(run_dir)
    tiles: list[tuple[list, dict]] = []
    for seq, i in frame_refs(man)[:max_frames]:
        fr = read_frame(run_dir, seq, i)
        _idx, t = read_tensors(run_dir, fr, ["p.slots", "p.cam.rgb", "p.cam.valid"])
        if "p.cam.rgb" not in t:
            continue
        score = {int(d["query"]): d for d in fr.get("detections") or [] if "query" in d}
        cams = [c.get("id", str(k)) for k, c in enumerate((man.get("model") or {}).get("cameras") or [])]
        for s, slot in enumerate(t["p.slots"]):
            valid_last = t["p.cam.valid"][s][-1]
            for c, ok in enumerate(valid_last):
                if not ok or len(tiles) >= max_tiles:
                    continue
                det = score.get(int(slot))
                tiles.append((t["p.cam.rgb"][s][-1][c], {"seq": seq, "frame": i, "slot": int(slot),
                                                         "camera": cams[c] if c < len(cams) else c,
                                                         "score": det.get("score") if det else None,
                                                         "cls": det.get("cls") if det else None}))
    if not tiles:
        return {"ok": False, "tiles": 0, "reason": "no valid camera crops (p.cam.rgb / p.cam.valid) in the bundle"}
    r = len(tiles[0][0])
    sc = scale or max(1, 96 // max(1, r))
    tile = r * sc
    pad = 4
    ncol = min(cols, len(tiles))
    nrow = (len(tiles) + ncol - 1) // ncol
    W, H = ncol * (tile + 2 * pad), nrow * (tile + 2 * pad)
    img = [[(24, 24, 24) for _ in range(W)] for _ in range(H)]
    legend = []
    for k, (crop, meta) in enumerate(tiles):
        ox, oy = (k % ncol) * (tile + 2 * pad), (k // ncol) * (tile + 2 * pad)
        sco = meta["score"]
        border = (40, 200, 60) if sco is not None and sco >= 0.5 else (230, 200, 40) if sco is not None and \
            sco >= 0.3 else (120, 120, 120)
        for y in range(tile + 2 * pad):
            for x in range(tile + 2 * pad):
                if x < 2 or y < 2 or x >= tile + 2 * pad - 2 or y >= tile + 2 * pad - 2:
                    img[oy + y][ox + x] = border
        for y in range(tile):
            row = crop[y // sc]
            for x in range(tile):
                px = row[x // sc]
                img[oy + pad + y][ox + pad + x] = (int(px[0]), int(px[1]), int(px[2]))
        cx, cy, arm = ox + pad + tile // 2, oy + pad + tile // 2, max(3, tile // 10)
        for d in range(-arm, arm + 1):
            img[cy][cx + d] = (255, 0, 0)
            img[cy + d][cx] = (255, 0, 0)
        legend.append({"tile": k, "row": k // ncol, "col": k % ncol, **meta})
    Path(out_png).parent.mkdir(parents=True, exist_ok=True)
    Path(out_png).write_bytes(png_bytes(img))
    Path(str(out_png) + ".json").write_text(json.dumps({"run": run_dir.name, "crop_px": r, "scale": sc,
                                                        "tiles": legend}, indent=1), encoding="utf-8")
    return {"ok": True, "tiles": len(tiles), "png": str(out_png), "legend": str(out_png) + ".json",
            "width": W, "height": H}


# ------------------------------------------------------------------------------------------------ live (S5)
def bundle_detections(run_dir: str | os.PathLike, seq: str, index: int) -> list[dict]:
    fr = read_frame(run_dir, seq, index)
    return [{"slot": int(d["query"]), "score": float(d["score"]), "center": [float(x) for x in d["center"]]}
            for d in fr.get("detections") or [] if "query" in d]


def compare_live_baseline(live: list[dict], bundle: list[dict], *, score_tol: float, center_tol_m: float = 0.01,
                          threshold: float | None = None) -> dict:
    """L1: same slots above the threshold (slots within ``score_tol`` of it may differ), |dscore| and centre
    distance per common slot."""
    thr = threshold if threshold is not None else 0.0
    lv = {int(d["slot"]): d for d in live if float(d["score"]) >= thr}
    bd = {int(d["slot"]): d for d in bundle if float(d["score"]) >= thr}
    only_live = [s for s in lv if s not in bd and abs(float(lv[s]["score"]) - thr) > score_tol]
    only_bundle = [s for s in bd if s not in lv and abs(float(bd[s]["score"]) - thr) > score_tol]
    common = sorted(set(lv) & set(bd))
    dscore = max((abs(float(lv[s]["score"]) - float(bd[s]["score"])) for s in common), default=0.0)
    dcen = max((math.dist([float(x) for x in lv[s]["center"]], [float(x) for x in bd[s]["center"]])
                for s in common), default=0.0)
    ok = not only_live and not only_bundle and dscore <= score_tol and dcen <= center_tol_m
    return {"ok": ok, "common": len(common), "only_live": only_live[:20], "only_bundle": only_bundle[:20],
            "max_abs_dscore": round(dscore, 6), "max_center_m": round(dcen, 5), "score_tol": score_tol,
            "center_tol_m": center_tol_m, "threshold": thr}


def ablation_rows(run_dir: str | os.PathLike, seq: str, index: int) -> dict:
    """{slot: {ablation name: score}} from ``x.slots`` / ``x.ablate_score`` and the manifest's ablation names."""
    man = manifest(run_dir)
    names = (((man.get("model") or {}).get("explain") or {}).get("attrib") or {}).get("ablate_names") or []
    fr = read_frame(run_dir, seq, index)
    _idx, t = read_tensors(run_dir, fr, ["x.slots", "x.ablate_score"])
    if "x.slots" not in t or "x.ablate_score" not in t:
        return {}
    out: dict[int, dict[str, float]] = {}
    for slot, row in zip(t["x.slots"], t["x.ablate_score"], strict=False):
        out[int(slot)] = {(names[k] if k < len(names) else str(k)): float(v) for k, v in enumerate(row)}
    return out


def run_feature_maps(run_dir: str | os.PathLike) -> list[dict]:
    """``manifest.model.feature_maps`` of the run (``[{id, sensor, kind, ...}]``; empty when it lists none)."""
    fms = (manifest(run_dir).get("model") or {}).get("feature_maps") or []
    return [f for f in fms if isinstance(f, dict) and isinstance(f.get("id"), str)]


def noop_scale_target(run_dir: str | os.PathLike) -> str | None:
    """A feature-map id of the run for a no-op ``scale_input`` (scale 1): the first camera map, else the first map.
    The lidar group does not exist on a 1v5r model (the protocol refuses it); None when the run lists no map."""
    fms = run_feature_maps(run_dir)
    cams = [f["id"] for f in fms if str(f.get("kind", "")).lower() == "camera"]
    return cams[0] if cams else (fms[0]["id"] if fms else None)


def sweep_targets(run_dir: str | os.PathLike) -> list[str]:
    """The sensor groups (``camera_all`` / ``lidar`` / ``radar``) the run has, for the default sweep variants."""
    fms = run_feature_maps(run_dir)
    out: list[str] = []
    for f in fms:
        sensor, kind, fid = (str(f.get(k, "")).lower() for k in ("sensor", "kind", "id"))
        g = ("camera_all" if kind == "camera" else "radar" if "radar" in sensor or "radar" in fid
             else "lidar" if "lidar" in sensor or kind == "bev" else "")
        if g and g not in out:
            out.append(g)
    return out
