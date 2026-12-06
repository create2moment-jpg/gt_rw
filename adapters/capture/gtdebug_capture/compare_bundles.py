"""Compare the detections of two bundles of the same data, frame by frame (stdlib only).

    python -B -m gtdebug_capture.compare_bundles artifacts/runs/<A> artifacts/runs/<B> [--score-tol 0.01]
        [--center-tol 0.05] [--json out.json]

Made for the batched capture (run_capture --batch, 2026-12-06): a capture with one frame per forward and one with B
sequences per forward must give the same detections, up to floating-point noise of batched GPU kernels. Sequences
are matched by name, frames by their index in the sequence, detections by their query slot. Exit 0 when every
common frame agrees within the tolerances, 1 when not, 2 when the bundles cannot be read.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any


def _load(path: Path) -> Any:
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def sequences(run: Path) -> dict[str, dict[int, Path]]:
    """{sequence name: {frame index: frame json}} of a bundle."""
    man = _load(run / "manifest.json")
    out: dict[str, dict[int, Path]] = {}
    for s in man.get("sequences") or []:
        sid = str(s.get("id"))
        name = str(s.get("name") or sid)
        out[name] = {int(f["index"]): run / "frames" / sid / f"{int(f['index']):06d}.json"
                     for f in s.get("frames") or [] if isinstance(f, dict) and "index" in f}
    return out


def compare_frame(a: dict, b: dict) -> dict:
    """Differences of the detections of one frame (matched by query slot)."""
    da = {d.get("query", i): d for i, d in enumerate(a.get("detections") or [])}
    db = {d.get("query", i): d for i, d in enumerate(b.get("detections") or [])}
    common = sorted(set(da) & set(db), key=str)
    score = center = 0.0
    cls = 0
    for q in common:
        x, y = da[q], db[q]
        score = max(score, abs(float(x.get("score", 0)) - float(y.get("score", 0))))
        ca, cb = x.get("center") or [], y.get("center") or []
        if ca and cb:
            center = max(center, max(abs(float(u) - float(v)) for u, v in zip(ca, cb, strict=False)))
        cls += int(x.get("cls") != y.get("cls"))
    return {"only_a": len(set(da) - set(db)), "only_b": len(set(db) - set(da)), "common": len(common),
            "score": score, "center": center, "cls": cls}


def compare(run_a: Path, run_b: Path, score_tol: float = 0.01, center_tol: float = 0.05) -> dict:
    sa, sb = sequences(run_a), sequences(run_b)
    res: dict[str, Any] = {"a": str(run_a), "b": str(run_b), "score_tol": score_tol, "center_tol": center_tol,
                           "sequences_only_a": sorted(set(sa) - set(sb)), "sequences_only_b": sorted(set(sb) - set(sa)),
                           "frames": 0, "frames_only_one": 0, "frames_differ": 0, "max_score_diff": 0.0,
                           "max_center_diff_m": 0.0, "detections_only_one": 0, "class_changes": 0, "worst": []}
    worst: list[tuple[float, str, int, dict]] = []
    for name in sorted(set(sa) & set(sb)):
        fa, fb = sa[name], sb[name]
        res["frames_only_one"] += len(set(fa) ^ set(fb))
        for idx in sorted(set(fa) & set(fb)):
            d = compare_frame(_load(fa[idx]), _load(fb[idx]))
            res["frames"] += 1
            res["max_score_diff"] = max(res["max_score_diff"], d["score"])
            res["max_center_diff_m"] = max(res["max_center_diff_m"], d["center"])
            res["detections_only_one"] += d["only_a"] + d["only_b"]
            res["class_changes"] += d["cls"]
            bad = d["only_a"] or d["only_b"] or d["cls"] or d["score"] > score_tol or d["center"] > center_tol
            if bad:
                res["frames_differ"] += 1
                worst.append((d["score"] + d["center"] + d["only_a"] + d["only_b"], name, idx, d))
    worst.sort(key=lambda w: -w[0])
    res["worst"] = [{"sequence": n, "frame": i, **d} for _, n, i, d in worst[:10]]
    res["same"] = (res["frames"] > 0 and res["frames_differ"] == 0 and res["frames_only_one"] == 0
                   and not res["sequences_only_a"] and not res["sequences_only_b"])
    return res


def summary(res: dict) -> str:
    lines = [f"{res['frames']} common frames; {res['frames_differ']} differ "
             f"(score > {res['score_tol']}, center > {res['center_tol']} m, other detections or classes)",
             f"max score difference {res['max_score_diff']:.4g}; max center difference {res['max_center_diff_m']:.4g} m; "
             f"detections in only one bundle {res['detections_only_one']}; class changes {res['class_changes']}"]
    if res["frames_only_one"]:
        lines.append(f"frames in only one bundle: {res['frames_only_one']}")
    if res["sequences_only_a"] or res["sequences_only_b"]:
        lines.append(f"sequences only in A: {res['sequences_only_a']}; only in B: {res['sequences_only_b']}")
    for w in res["worst"][:5]:
        lines.append(f"  {w['sequence']} frame {w['frame']}: score {w['score']:.4g}, center {w['center']:.4g} m, "
                     f"only A {w['only_a']}, only B {w['only_b']}, classes {w['cls']}")
    lines.append("SAME (within the tolerances)" if res["same"] else "DIFFERENT")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="gtdebug_capture.compare_bundles", description=__doc__.split("\n")[0])
    ap.add_argument("a", type=Path)
    ap.add_argument("b", type=Path)
    ap.add_argument("--score-tol", type=float, default=0.01)
    ap.add_argument("--center-tol", type=float, default=0.05, help="metres")
    ap.add_argument("--json", type=Path, default=None, help="also write the full result here")
    a = ap.parse_args(argv)
    try:
        res = compare(a.a, a.b, a.score_tol, a.center_tol)
    except (OSError, ValueError, KeyError) as e:
        print(f"cannot compare: {e}", file=sys.stderr)
        return 2
    print(summary(res))
    if a.json:
        a.json.write_text(json.dumps(res, indent=1), encoding="utf-8")
    return 0 if res["same"] else 1


if __name__ == "__main__":
    sys.exit(main())
