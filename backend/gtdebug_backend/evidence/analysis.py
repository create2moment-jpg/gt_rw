"""Query-first analysis: cohort metrics, model comparison on identical populations, FP forensics (brief §8, §9, §15).

Storage-agnostic: everything goes through a `QueryEngine` (read-only SQL over the evidence tables); the
numbers are computed from the canonical artifacts (evaluation_record, fp_forensics), never from raw data,
so headline metrics and diagnostics share one source of truth.

Cohort metrics (per model, one match config):
- population P = object_state rows with ignore = 0 satisfying the cohort predicate, restricted to frames
  covered by *every* compared model (identical populations; `population.sha256` proves it);
- recall = TP / (TP + FN) over P, with a Wilson 95 % interval;
- FPs are restricted by `fp_mode`: 'auto' applies the cohort predicate to predictions (view pred_as_object)
  and falls back to 'near_cohort' when the predicate uses GT-only columns; 'predicate' uses `fp_where`;
  'near_cohort' keeps FPs within `fp_radius_m` of a cohort object in the same frame; 'all' keeps every FP of
  the covered frames. FPs inside ignore regions are excluded by default (like the tracking metric, DD-07 §5.2);
- precision = TP / (TP + FP_restricted) with a Wilson interval;
- TP errors (loc/vel/yaw/size): mean, median, p90; tracking continuity over P's GT tracks.
"""
from __future__ import annotations

import hashlib
import math
from typing import Any, Sequence
from urllib.parse import quote

from ..fov import radar_disagreement
from .domain import EvidenceError, QueryEngine

Z95 = 1.959963984540054
FP_MODES = ("auto", "predicate", "near_cohort", "all")
MAX_PREDICATE_CHARS = 4000


# ---------------------------------------------------------------- statistics


def wilson(k: int, n: int, z: float = Z95) -> list[float] | None:
    """Wilson score interval [lo, hi] for k successes out of n (None for n = 0)."""
    if n <= 0:
        return None
    p = k / n
    den = 1.0 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return [round(max(0.0, c - h), 6), round(min(1.0, c + h), 6)]


def ratio(k: int, n: int) -> float | None:
    return round(k / n, 6) if n > 0 else None


def quantile(xs: Sequence[float], q: float) -> float | None:
    if not xs:
        return None
    s = sorted(xs)
    pos = (len(s) - 1) * q
    lo, hi = math.floor(pos), math.ceil(pos)
    return s[lo] + (s[hi] - s[lo]) * (pos - lo)


def err_stats(xs: list[float]) -> dict:
    xs = [x for x in xs if x is not None]
    if not xs:
        return {"n": 0, "mean": None, "median": None, "p90": None}
    return {"n": len(xs), "mean": round(sum(xs) / len(xs), 6), "median": round(quantile(xs, 0.5), 6),
            "p90": round(quantile(xs, 0.9), 6)}


def mcnemar_exact_p(b: int, c: int) -> float | None:
    """Two-sided exact McNemar p-value on the discordant pairs (binomial, p = 0.5); normal approx. for n > 1000."""
    n = b + c
    if n == 0:
        return None
    k = min(b, c)
    if n > 1000:
        zz = (abs(b - c) - 1) / math.sqrt(n)
        return round(min(1.0, math.erfc(zz / math.sqrt(2))), 6)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return round(min(1.0, 2 * tail), 6)


# ---------------------------------------------------------------- predicates


def check_predicate(expr: str | None, what: str = "where") -> str:
    """Validate a user boolean SQL expression that is embedded as `(...)` into a SELECT.

    Rejects statement separators, comments and parentheses that would close the wrapping group; the query
    engine is read-only regardless (this keeps the cohort semantics intact)."""
    if expr is None or not str(expr).strip():
        return "1"
    s = str(expr).strip()
    if len(s) > MAX_PREDICATE_CHARS:
        raise EvidenceError(f"{what}: longer than {MAX_PREDICATE_CHARS} characters")
    depth, i, quote_ch = 0, 0, None
    while i < len(s):
        ch = s[i]
        if quote_ch:
            if ch == quote_ch:
                if i + 1 < len(s) and s[i + 1] == quote_ch:
                    i += 1
                else:
                    quote_ch = None
        elif ch in ("'", '"', "`"):
            quote_ch = ch
        elif ch == "[":
            quote_ch = "]"
        elif ch == ";":
            raise EvidenceError(f"{what}: ';' is not allowed in a predicate")
        elif s.startswith("--", i) or s.startswith("/*", i):
            raise EvidenceError(f"{what}: comments are not allowed in a predicate")
        elif ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
            if depth < 0:
                raise EvidenceError(f"{what}: unbalanced ')'")
        i += 1
    if quote_ch:
        raise EvidenceError(f"{what}: unterminated quote")
    if depth != 0:
        raise EvidenceError(f"{what}: unbalanced '('")
    return s


def investigation_link(run: str, seq: str, frame: int, det: int | None = None, gt: int | None = None,
                       score_thr: float | None = None, dist_thr: float | None = None, run_b: str | None = None) -> str:
    p = [f"run={quote(str(run), safe='')}", f"seq={quote(str(seq), safe='')}", f"frame={int(frame)}"]
    if det is not None:
        p.append(f"det={int(det)}")
    if gt is not None:
        p.append(f"gt={int(gt)}")
    if run_b:
        p.append(f"runB={quote(str(run_b), safe='')}")
    if score_thr is not None:
        p.append(f"score={score_thr:g}")
    if dist_thr is not None:
        p.append(f"dist={dist_thr:g}")
    return "#/investigation?" + "&".join(p)


# ---------------------------------------------------------------- analysis


class EvidenceAnalysis:
    def __init__(self, q: QueryEngine, timeout_s: float = 30.0, max_rows: int = 5_000_000):
        self.q = q
        self.timeout_s = timeout_s
        self.max_rows = min(max_rows, getattr(q, "max_limit", max_rows))

    def _rows(self, sql: str, params: Sequence[Any] = ()) -> list[dict]:
        res = self.q.execute(sql, params, limit=self.max_rows, timeout_s=self.timeout_s)
        if res.truncated:
            raise EvidenceError(f"analysis query returned more than {self.max_rows} rows")
        return res.dicts()

    # ---- lookups
    def models(self) -> list[dict]:
        return self._rows("SELECT * FROM model ORDER BY model_id")

    def match_configs(self) -> list[dict]:
        return self._rows("SELECT * FROM match_config ORDER BY match_config_id")

    def match_config(self, cfg_id: str | None) -> dict:
        cfgs = self.match_configs()
        if not cfgs:
            raise EvidenceError("no match configuration materialised")
        if not cfg_id:
            default = [c for c in cfgs if c["match_config_id"] == "greedy_center_bev-d2-s0.3-ca"]
            return default[0] if default else cfgs[0]
        for c in cfgs:
            if c["match_config_id"] == cfg_id:
                return c
        raise EvidenceError(f"match config {cfg_id!r} is not materialised (available: "
                            f"{[c['match_config_id'] for c in cfgs]}); materialise it with --match")

    def _check_models(self, models: Sequence[str]) -> list[str]:
        have = {m["model_id"] for m in self.models()}
        out = []
        for m in models:
            if m not in have:
                raise EvidenceError(f"unknown model {m!r} (available: {sorted(have)})")
            if m not in out:
                out.append(m)
        if not out:
            raise EvidenceError("no model given")
        return out

    def _covered(self, models: list[str]) -> set[tuple[str, int]]:
        cov = None
        for m in models:
            s = {(r["seq_id"], r["frame_index"]) for r in
                 self._rows("SELECT seq_id, frame_index FROM model_frame WHERE model_id = ?", (m,))}
            cov = s if cov is None else cov & s
        return cov or set()

    def population(self, where: str | None, models: list[str]) -> tuple[list[dict], set]:
        w = check_predicate(where)
        covered = self._covered(models)
        rows = self._rows("SELECT obj_key, seq_id, frame_index, gt_id, track_id, class, x_m, y_m, distance_m "
                          f"FROM object_state WHERE ignore = 0 AND ({w}) ORDER BY obj_key")
        return [r for r in rows if (r["seq_id"], r["frame_index"]) in covered], covered

    # ---- cohort metrics
    def cohort_eval(self, where: str | None, models: Sequence[str], match_config_id: str | None = None,
                    fp_mode: str = "auto", fp_where: str | None = None, fp_radius_m: float | None = None,
                    exclude_ignore_region_fps: bool = True) -> dict:
        if fp_mode not in FP_MODES:
            raise EvidenceError(f"fp_mode must be one of {FP_MODES}")
        if fp_mode == "predicate" and not (fp_where and str(fp_where).strip()):
            raise EvidenceError("fp_mode 'predicate' needs fp_where")
        models = self._check_models(models)
        cfg = self.match_config(match_config_id)
        cid = cfg["match_config_id"]
        pop, covered = self.population(where, models)
        pop_keys = {r["obj_key"] for r in pop}
        pop_frames = {(r["seq_id"], r["frame_index"]) for r in pop}
        sha = hashlib.sha256(",".join(str(k) for k in sorted(pop_keys)).encode()).hexdigest()
        radius = float(fp_radius_m) if fp_radius_m is not None else 2.0 * float(cfg["dist_thr_m"])
        w = check_predicate(where)
        out_models = []
        gt_status: dict[str, dict[int, str]] = {}
        fp_note = None
        resolved_mode = fp_mode
        for m in models:
            recs = self._rows(
                "SELECT obj_key, status, loc_err_m, vel_err_m_s, yaw_err_deg, size_err, id_switch, score, det_id, "
                "pred_track_id, seq_id, frame_index FROM evaluation_record WHERE model_id = ? AND match_config_id = ? "
                f"AND status IN ('TP', 'FN') AND obj_key IN (SELECT obj_key FROM object_state WHERE ignore = 0 AND ({w}))",
                (m, cid))
            recs = [r for r in recs if r["obj_key"] in pop_keys]
            st = {r["obj_key"]: r["status"] for r in recs}
            gt_status[m] = st
            tp = sum(1 for r in recs if r["status"] == "TP")
            fn = sum(1 for r in recs if r["status"] == "FN")
            fps, resolved_mode, fp_note = self._fps(m, cid, w, fp_mode, fp_where, radius, pop, covered, pop_frames,
                                                    exclude_ignore_region_fps)
            fp = len(fps)
            cats: dict[str, int] = {}
            for r in fps:
                cats[r["category"] or "uncategorised"] = cats.get(r["category"] or "uncategorised", 0) + 1
            tps = [r for r in recs if r["status"] == "TP"]
            by_class: dict[str, list[int]] = {}
            cls_of = {r["obj_key"]: r["class"] for r in pop}
            for r in recs:
                c = by_class.setdefault(cls_of[r["obj_key"]], [0, 0])
                c[0 if r["status"] == "TP" else 1] += 1
            out_models.append({
                "model_id": m, "n_gt": len(pop_keys), "evaluated": len(recs), "tp": tp, "fn": fn, "fp": fp,
                "recall": ratio(tp, tp + fn), "recall_ci95": wilson(tp, tp + fn),
                "precision": ratio(tp, tp + fp), "precision_ci95": wilson(tp, tp + fp),
                "fp_per_frame": ratio(fp, len(pop_frames)),
                "loc_err_m": err_stats([r["loc_err_m"] for r in tps]),
                "vel_err_m_s": err_stats([r["vel_err_m_s"] for r in tps]),
                "yaw_err_deg": err_stats([r["yaw_err_deg"] for r in tps]),
                "size_err": err_stats([r["size_err"] for r in tps]),
                "tracking": self._tracking(pop, {r["obj_key"]: r for r in recs}),
                "fp_categories": dict(sorted(cats.items())),
                "by_class": [{"class": k, "tp": v[0], "fn": v[1], "recall": ratio(v[0], v[0] + v[1]),
                              "recall_ci95": wilson(v[0], v[0] + v[1])} for k, v in sorted(by_class.items())],
            })
        comparisons = []
        base = models[0]
        for m in models[1:]:
            a, b = gt_status[base], gt_status[m]
            both = [k for k in pop_keys if k in a and k in b]
            n11 = sum(1 for k in both if a[k] == "TP" and b[k] == "TP")
            n10 = sum(1 for k in both if a[k] == "TP" and b[k] == "FN")
            n01 = sum(1 for k in both if a[k] == "FN" and b[k] == "TP")
            n00 = sum(1 for k in both if a[k] == "FN" and b[k] == "FN")
            ma = next(x for x in out_models if x["model_id"] == base)
            mb = next(x for x in out_models if x["model_id"] == m)
            comparisons.append({
                "baseline": base, "candidate": m, "paired_gt": len(both), "both_tp": n11, "baseline_only_tp": n10,
                "candidate_only_tp": n01, "both_fn": n00, "mcnemar_p": mcnemar_exact_p(n10, n01),
                "recall_delta": _delta(mb["recall"], ma["recall"]), "precision_delta": _delta(mb["precision"], ma["precision"]),
                "fp_delta": mb["fp"] - ma["fp"],
                "loc_err_mean_delta_m": _delta(mb["loc_err_m"]["mean"], ma["loc_err_m"]["mean"]),
                "identical_population": True})
        return {
            "match_config": cfg, "where": w, "fp_mode": fp_mode, "fp_mode_resolved": resolved_mode, "fp_note": fp_note,
            "fp_where": fp_where, "fp_radius_m": radius if resolved_mode == "near_cohort" else None,
            "exclude_ignore_region_fps": exclude_ignore_region_fps,
            "population": {"size": len(pop_keys), "sha256": sha, "frames": len(pop_frames),
                           "covered_frames": len(covered),
                           "classes": _count(r["class"] for r in pop), "tracks": len({(r["seq_id"], r["track_id"]) for r in pop
                                                                                       if r["track_id"] is not None and r["track_id"] >= 0})},
            "models": out_models, "comparisons": comparisons,
            "definitions": {"recall": "TP / (TP + FN) over the cohort's non-ignored GT boxes",
                            "precision": "cohort TP / (cohort TP + FPs restricted by fp_mode)",
                            "ci": "Wilson score interval, 95 %",
                            "mcnemar_p": "exact two-sided McNemar test on the discordant GT boxes (baseline = first model)"},
        }

    def _fps(self, m, cid, w, fp_mode, fp_where, radius, pop, covered, pop_frames, excl_ignore):
        note = None
        base_sql = ("SELECT e.eval_key, e.pred_key, e.det_id, e.seq_id, e.frame_index, e.score, e.in_ignore_region, "
                    "f.category, p.x_m, p.y_m FROM evaluation_record e JOIN prediction p ON p.pred_key = e.pred_key "
                    "LEFT JOIN fp_forensics f ON f.eval_key = e.eval_key "
                    "WHERE e.model_id = ? AND e.match_config_id = ? AND e.status = 'FP'")
        mode = fp_mode
        rows = None
        if mode in ("auto", "predicate"):
            pred = check_predicate(fp_where if mode == "predicate" else (fp_where or w), "fp_where")
            try:
                rows = self._rows(base_sql + " AND e.pred_key IN (SELECT pred_key FROM pred_as_object "
                                  f"WHERE model_id = ? AND ({pred}))", (m, cid, m))
                note = ("cohort predicate applied to predictions (pred_as_object)" if mode == "auto" and not fp_where
                        else "fp_where applied to predictions (pred_as_object)")
            except EvidenceError as e:
                if mode == "predicate" or "no such column" not in e.message:
                    raise
                note = (f"cohort predicate is not applicable to predictions ({e.message.replace('SQL error: ', '')}); "
                        f"FPs restricted to {radius:g} m around cohort objects")
                mode = "near_cohort"
            else:
                mode = "predicate" if fp_where else "auto"
        if mode in ("near_cohort", "all"):
            rows = self._rows(base_sql, (m, cid))
            if mode == "near_cohort":
                by_frame: dict[tuple, list] = {}
                for o in pop:
                    by_frame.setdefault((o["seq_id"], o["frame_index"]), []).append((o["x_m"], o["y_m"]))
                r2 = radius * radius
                rows = [r for r in rows if any((x - r["x_m"]) ** 2 + (y - r["y_m"]) ** 2 <= r2
                                               for x, y in by_frame.get((r["seq_id"], r["frame_index"]), ()))]
                note = note or f"FPs within {radius:g} m of a cohort object in the same frame"
            else:
                note = "all FPs of the covered frames"
        rows = [r for r in rows if (r["seq_id"], r["frame_index"]) in covered]
        if excl_ignore:
            rows = [r for r in rows if not r["in_ignore_region"]]
        return rows, mode, note

    @staticmethod
    def _tracking(pop: list[dict], rec_by_obj: dict[int, dict]) -> dict:
        tracks: dict[tuple, list] = {}
        for o in pop:
            if o["track_id"] is None or o["track_id"] < 0 or o["obj_key"] not in rec_by_obj:
                continue
            tracks.setdefault((o["seq_id"], o["track_id"]), []).append((o["frame_index"], rec_by_obj[o["obj_key"]]))
        mt = pt = ml = frag = idsw = tps = 0
        covs = []
        for items in tracks.values():
            items.sort(key=lambda x: x[0])
            st = [r["status"] for _, r in items]
            k = st.count("TP")
            tps += k
            cov = k / len(st)
            covs.append(cov)
            runs = sum(1 for i, s in enumerate(st) if s == "TP" and (i == 0 or st[i - 1] != "TP"))
            frag += max(0, runs - 1)
            idsw += sum(1 for _, r in items if r["status"] == "TP" and r["id_switch"])
            if cov >= 0.8:
                mt += 1
            elif cov < 0.2:
                ml += 1
            else:
                pt += 1
        n = len(tracks)
        return {"num_tracks": n, "mostly_tracked": mt, "partially_tracked": pt, "mostly_lost": ml,
                "mean_coverage": round(sum(covs) / n, 6) if n else None, "fragmentations": frag, "id_switches": idsw,
                "id_switches_per_100_tp": round(100.0 * idsw / tps, 4) if tps else None,
                "definitions": "per GT track over the cohort's frames: coverage = TP share; MT >= 0.8, ML < 0.2; "
                               "fragmentation = TP runs - 1; ID switch as in tracks.py"}

    # ---- FP forensics
    def forensics(self, model_id: str, match_config_id: str | None = None, fp_where: str | None = None,
                  baseline_model_id: str | None = None, top_n: int = 8, min_support: int = 3) -> dict:
        model_id = self._check_models([model_id])[0]
        if baseline_model_id:
            self._check_models([baseline_model_id])
        cfg = self.match_config(match_config_id)
        cid, dthr, sthr = cfg["match_config_id"], float(cfg["dist_thr_m"]), float(cfg["score_thr"])
        fw = check_predicate(fp_where, "fp_where")
        top_n = max(1, min(int(top_n), 100))
        sel = ("SELECT * FROM fp_forensics WHERE model_id = ? AND match_config_id = ? "
               f"AND ({fw})")
        fps = self._rows(sel + " ORDER BY eval_key", (model_id, cid))
        total = len(fps)
        cats = _count(r["category"] for r in fps)
        hyps = {c[4:]: sum(r[c] or 0 for r in fps) for c in (fps[0].keys() if fps else []) if c.startswith("hyp_")}
        link = lambda r, run=model_id: investigation_link(run, r["seq_id"], r["frame_index"], det=r.get("det_id"),  # noqa: E731
                                                          score_thr=sthr, dist_thr=dthr)

        def case(kind, r, why):
            return {"kind": kind, "why": why, "model_id": r.get("model_id", model_id), "seq_id": r["seq_id"],
                    "frame_index": r["frame_index"], "det_id": r.get("det_id"), "score": r.get("score"),
                    "class": r.get("class"), "category": r.get("category"), "hypotheses": r.get("hypotheses"),
                    "distance_m": r.get("distance_m"), "fp_run_frames": r.get("fp_run_frames"),
                    "track_lifetime_frames": r.get("track_lifetime_frames"),
                    "lidar_points_in_pred_box": r.get("lidar_points_in_pred_box"),
                    "radar_points_in_pred_box": r.get("radar_points_in_pred_box"),
                    "ego_yaw_rate_deg_s": r.get("ego_yaw_rate_deg_s"), "ego_speed_m_s": r.get("ego_speed_m_s"),
                    "link": link(r)}

        def top(rows, key, n=top_n):
            return sorted(rows, key=key)[:n]

        cases = []
        cases += [case("highest_confidence", r, f"score {r['score']:.3f}") for r in top(fps, lambda r: (-r["score"], r["eval_key"]))]
        cases += [case("longest_lived", r, f"FP run {r['fp_run_frames']} frames, track {r['track_lifetime_frames']} frames")
                  for r in top(_one_per_chain(fps), lambda r: (-(r["fp_run_frames"] or 0), -(r["track_lifetime_frames"] or 0), -r["score"]))]
        with_lidar = [r for r in fps if r["lidar_points_in_pred_box"] is not None]
        if with_lidar:
            cases += [case("high_sensor_evidence", r, f"{r['lidar_points_in_pred_box']} lidar points in the box")
                      for r in top(with_lidar, lambda r: (-(r["lidar_points_in_pred_box"] or 0), -(r["radar_points_in_pred_box"] or 0), -r["score"]))]
        elif any(r.get("radar_points_in_pred_box") is not None for r in fps):   # camera + radar run (1v5r): no lidar
            with_radar = [r for r in fps if r.get("radar_points_in_pred_box") is not None]
            cases += [case("high_sensor_evidence", r, f"{r['radar_points_in_pred_box']} radar points in the box (no lidar)")
                      for r in top(with_radar, lambda r: (-(r["radar_points_in_pred_box"] or 0), -r["score"]))]
        else:
            cases += [case("high_sensor_evidence", r, f"visible in {r['cams_visible']} camera(s) (no lidar tensors)")
                      for r in top([r for r in fps if r["cams_visible"]], lambda r: (-(r["cams_visible"] or 0), -r["score"]))]
        cases += [case("high_ego_motion", r, f"ego yaw rate {r['ego_yaw_rate_deg_s']} deg/s, speed {r['ego_speed_m_s']} m/s")
                  for r in top([r for r in fps if r["ego_yaw_rate_deg_s"] is not None],
                               lambda r: (-abs(r["ego_yaw_rate_deg_s"]), -abs(r["ego_accel_m_s2"] or 0), -r["score"]))]
        cases += [case("ghost_track", r, f"track {r['pred_track_id']} never TP over {r['track_lifetime_frames']} frames")
                  for r in top(_one_per_chain([r for r in fps if r["category"] == "ghost_track"]),
                               lambda r: (-(r["track_lifetime_frames"] or 0), -r["score"]))]
        cases += [case("boundary", r, f"nearest GT at {r['nearest_gt_dist_m']} m (threshold {dthr:g} m)")
                  for r in top([r for r in fps if r["nearest_gt_dist_m"] is not None and dthr <= r["nearest_gt_dist_m"] <= 1.5 * dthr],
                               lambda r: (-r["score"], r["eval_key"]))]
        succ = self._rows("SELECT e.seq_id, e.frame_index, e.det_id, e.score, e.class, e.distance_m, e.loc_err_m, e.model_id "
                          "FROM evaluation_record e WHERE e.model_id = ? AND e.match_config_id = ? AND e.status = 'TP' "
                          "ORDER BY e.distance_m DESC, e.score DESC LIMIT ?", (model_id, cid, top_n))
        cases += [case("success", r, f"TP at {r['distance_m']} m, loc err {r['loc_err_m']} m") for r in succ]
        regression = None
        if baseline_model_id and baseline_model_id != model_id:
            regression = self._regression(model_id, baseline_model_id, cid, dthr, sthr, fw, top_n)
            for r in regression["new_fps"]:
                c = case("model_regression", r, "FP of this model with no baseline FP of the same class within "
                                                 f"{dthr:g} m in the same frame")
                c["link"] = investigation_link(model_id, r["seq_id"], r["frame_index"], det=r["det_id"], score_thr=sthr,
                                               dist_thr=dthr, run_b=baseline_model_id)
                cases.append(c)
        return {"model_id": model_id, "baseline_model_id": baseline_model_id, "match_config": cfg, "fp_where": fw,
                "total_fp": total, "categories": cats, "hypotheses": hyps,
                "concentrations": self.concentrations(model_id, cid, min_support),
                "cases": cases, "regression": regression,
                "definitions": {"categories": "duplicate > ghost_track > persistent > instantaneous (enrichment.py)",
                                "lift": "FP rate in the bin / overall FP rate, over decided predictions (TP + FP)"}}

    def _regression(self, model, base, cid, dthr, sthr, fw, top_n) -> dict:
        q = ("SELECT f.*, p.x_m, p.y_m, p.class_id FROM fp_forensics f JOIN prediction p ON p.pred_key = f.pred_key "
             "WHERE f.model_id = ? AND f.match_config_id = ?")
        mine = self._rows(q + f" AND ({fw})", (model, cid))
        theirs = self._rows(q, (base, cid))
        by_frame: dict[tuple, list] = {}
        for r in theirs:
            by_frame.setdefault((r["seq_id"], r["frame_index"]), []).append(r)
        new = [r for r in mine if not any(o["class_id"] == r["class_id"] and math.hypot(o["x_m"] - r["x_m"], o["y_m"] - r["y_m"]) < dthr
                                          for o in by_frame.get((r["seq_id"], r["frame_index"]), ()))]
        cov = self._covered([model, base])
        new = [r for r in new if (r["seq_id"], r["frame_index"]) in cov]
        lost = self._rows(
            "SELECT a.seq_id, a.frame_index, a.gt_id, a.class, a.distance_m, a.det_id AS baseline_det_id, a.score AS baseline_score "
            "FROM evaluation_record a JOIN evaluation_record b ON b.obj_key = a.obj_key AND b.match_config_id = a.match_config_id "
            "WHERE a.model_id = ? AND b.model_id = ? AND a.match_config_id = ? AND a.status = 'TP' AND b.status = 'FN' "
            "ORDER BY a.score DESC LIMIT ?", (base, model, cid, top_n))
        for r in lost:
            r["link"] = investigation_link(model, r["seq_id"], r["frame_index"], gt=r["gt_id"], score_thr=sthr,
                                           dist_thr=dthr, run_b=base)
            r["baseline_link"] = investigation_link(base, r["seq_id"], r["frame_index"], det=r["baseline_det_id"],
                                                    score_thr=sthr, dist_thr=dthr)
        return {"new_fp_count": len(new), "new_fps": sorted(new, key=lambda r: (-r["score"], r["eval_key"]))[:top_n],
                "regressed_gt": lost,
                "regressed_gt_count": self._rows(
                    "SELECT COUNT(*) AS n FROM evaluation_record a JOIN evaluation_record b ON b.obj_key = a.obj_key "
                    "AND b.match_config_id = a.match_config_id WHERE a.model_id = ? AND b.model_id = ? "
                    "AND a.match_config_id = ? AND a.status = 'TP' AND b.status = 'FN'", (base, model, cid))[0]["n"]}

    def concentrations(self, model_id: str, cid: str, min_support: int = 3) -> dict:
        rows = self._rows(
            "SELECT e.status, p.seq_id, p.track_id, p.class, p.score, p.distance_m, p.side, p.cams_visible, "
            "p.lidar_points_in_pred_box, p.radar_points_in_pred_box, p.slot_kind, f.ego_speed_m_s, f.ego_yaw_rate_deg_s, "
            "f.ego_accel_m_s2, f.frame_interval_s, ff.category FROM evaluation_record e "
            "JOIN prediction p ON p.pred_key = e.pred_key "
            "JOIN frame_state f ON f.seq_id = p.seq_id AND f.frame_index = p.frame_index "
            "LEFT JOIN fp_forensics ff ON ff.eval_key = e.eval_key "
            "WHERE e.model_id = ? AND e.match_config_id = ? AND e.status IN ('TP', 'FP')", (model_id, cid))
        life: dict[tuple, int] = {}
        for r in rows:
            if r["track_id"] is not None and r["track_id"] >= 0:
                life[(r["seq_id"], r["track_id"])] = life.get((r["seq_id"], r["track_id"]), 0) + 1
        for r in rows:
            r["track_lifetime_frames"] = life.get((r["seq_id"], r["track_id"]))  # None for untracked predictions
            r["abs_ego_yaw_rate_deg_s"] = None if r["ego_yaw_rate_deg_s"] is None else abs(r["ego_yaw_rate_deg_s"])
            r["abs_ego_accel_m_s2"] = None if r["ego_accel_m_s2"] is None else abs(r["ego_accel_m_s2"])
            lid, cv = r["lidar_points_in_pred_box"], r["cams_visible"]
            if lid is None:   # camera + radar run (1v5r): the radar points, judged only where a camera sees the box
                r["sensor_disagreement"] = radar_disagreement(cv, r.get("radar_points_in_pred_box"))
            else:
                r["sensor_disagreement"] = None if cv is None else int((cv > 0) != (lid > 0))
        n_all = len(rows)
        fp_all = sum(1 for r in rows if r["status"] == "FP")
        base_rate = fp_all / n_all if n_all else 0.0
        features = []
        for name, kind, edges in CONCENTRATION_FEATURES:
            vals = [r[name] for r in rows if r.get(name) is not None]
            if not vals:
                features.append({"feature": name, "available": False, "bins": []})
                continue
            e = (edges or _quantile_edges(vals)) if kind == "num" else None
            if kind == "num":
                keyf = lambda v, e=e: _bin_label(v, e)  # noqa: E731
            else:
                keyf = lambda v: str(v)  # noqa: E731
            bins: dict[str, list[int]] = {}
            order: dict[str, float] = {}
            for r in rows:
                v = r.get(name)
                if v is None:
                    continue
                lab = keyf(v)
                b = bins.setdefault(lab, [0, 0])
                b[0] += 1
                b[1] += r["status"] == "FP"
                order.setdefault(lab, _bin_lo(v, e) if kind == "num" else 0)
            out = []
            for lab in sorted(bins, key=lambda k: (order[k], k)):
                n, k = bins[lab]
                rate = k / n
                out.append({"bin": lab, "n": n, "fp": k, "fp_rate": round(rate, 6), "fp_rate_ci95": wilson(k, n),
                            "fp_share": round(k / fp_all, 6) if fp_all else None,
                            "lift": round(rate / base_rate, 4) if base_rate > 0 else None})
            features.append({"feature": name, "available": True, "bins": out})
        top = [{"feature": f["feature"], **b} for f in features for b in f["bins"]
               if b["fp"] >= min_support and b["lift"] is not None and b["lift"] > 1.0]
        top.sort(key=lambda b: (-b["lift"], -b["fp"]))
        return {"decided_predictions": n_all, "fp": fp_all, "fp_rate": round(base_rate, 6) if n_all else None,
                "min_support": min_support, "top": top[:15], "features": features}


# numeric features: None edges = quartiles of the observed values (config-agnostic); 'cat' = categorical
CONCENTRATION_FEATURES = [
    ("class", "cat", None),
    ("score", "num", [0.0, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0000001]),
    ("distance_m", "num", [0.0, 10.0, 20.0, 30.0, 50.0, 80.0, 120.0, 1e9]),
    ("side", "cat", None),
    ("cams_visible", "cat", None),
    ("lidar_points_in_pred_box", "num", [0, 1, 5, 20, 100, 1e12]),
    ("radar_points_in_pred_box", "num", [0, 1, 2, 5, 1e12]),
    ("sensor_disagreement", "cat", None),
    ("ego_speed_m_s", "num", None),
    ("abs_ego_yaw_rate_deg_s", "num", None),
    ("abs_ego_accel_m_s2", "num", None),
    ("frame_interval_s", "num", None),
    ("track_lifetime_frames", "num", [1, 2, 3, 5, 10, 20, 1e9]),
    ("slot_kind", "cat", None),
]


def _quantile_edges(vals: list[float]) -> list[float]:
    qs = sorted({round(quantile(vals, q), 6) for q in (0.0, 0.25, 0.5, 0.75)})
    return qs + [max(vals) + 1e-9]


def _bin_lo(v, edges):
    for i in range(len(edges) - 1):
        if edges[i] <= v < edges[i + 1]:
            return edges[i]
    return edges[-1] if v >= edges[-1] else edges[0] - 1


def _bin_label(v, edges) -> str:
    for i in range(len(edges) - 1):
        if edges[i] <= v < edges[i + 1]:
            hi = edges[i + 1]
            return f"[{_fmt(edges[i])}, {'inf' if hi >= 1e8 else _fmt(hi)})"
    return f">= {_fmt(edges[-1])}" if v >= edges[-1] else f"< {_fmt(edges[0])}"


def _fmt(x) -> str:
    return f"{x:.4g}"


def _count(it) -> dict:
    out: dict = {}
    for x in it:
        out[x] = out.get(x, 0) + 1
    return dict(sorted(out.items(), key=lambda kv: str(kv[0])))


def _delta(a, b):
    return None if a is None or b is None else round(a - b, 6)


def _one_per_chain(rows: list[dict]) -> list[dict]:
    best: dict[tuple, dict] = {}
    for r in rows:
        k = (r["seq_id"], r.get("chain_kind"), r.get("chain_id"))
        if k not in best or r["score"] > best[k]["score"]:
            best[k] = r
    return list(best.values())
