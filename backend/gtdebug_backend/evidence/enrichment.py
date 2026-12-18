"""Context enrichment and FP forensics (brief §7, §8).

Base evaluation says *what happened* (evaluation_record); enrichment joins *under what conditions*: the FP
hypothesis rules of the core backend (hypotheses.py, reused unchanged), temporal behaviour of the predicted
track (persistence, lifetime, confidence trajectory) and sensor/ego/density context.

Categories (first that applies):
- duplicate: a same-class TP prediction within dup_dist_m (hypothesis `duplicate`);
- ghost_track: the FP belongs to a predicted track that is never TP and lives >= ghost_min_frames;
- persistent: the FP is part of a run of >= persistent_min_frames consecutive FP frames of the same
  predicted track (or, without track ids, of a same-class spatial FP chain);
- instantaneous: everything else (isolated FPs).
"""
from __future__ import annotations

import math

from ..fov import radar_disagreement
from ..hypotheses import CODES, FrameContext, Params, evaluate
from . import ENRICHMENT_VERSION
from .domain import EnrichmentParams, MatchConfig

RAD = math.pi / 180.0


def core_frame(gts: list[dict], preds: list[dict], mss) -> dict:
    """Object/prediction rows -> the frame dict shape hypotheses.py expects."""
    return {
        "gt": [{"id": g["gt_id"], "cls": g["class_id"], "center": [g["x_m"], g["y_m"], g["z_m"]],
                "size": [g["length_m"], g["width_m"], g["height_m"]], "yaw": (g["yaw_deg"] or 0.0) * RAD,
                "ignore": bool(g["ignore"]), "track_id": g["track_id"]} for g in gts],
        "detections": [{"id": p["det_id"], "query": p["query_slot"], "cls": p["class_id"], "score": p["score"],
                        "center": [p["x_m"], p["y_m"], p["z_m"]], "size": [p["length_m"], p["width_m"], p["height_m"]],
                        "yaw": (p["yaw_deg"] or 0.0) * RAD, "track_id": p["track_id"]} for p in preds],
        "memory_selected_slots": mss,
    }


class FpEnricher:
    version = ENRICHMENT_VERSION

    def __init__(self, cfg: MatchConfig, params: EnrichmentParams | None = None, density_radius_m: float = 10.0):
        self.cfg = cfg
        self.p = params or EnrichmentParams()
        self.density_radius_m = density_radius_m
        self.hp = Params(dist_thr=cfg.dist_thr_m, score_thr=cfg.score_thr, dup_dist=self.p.dup_dist_m,
                         loc_max=self.p.loc_max_m, bg_dist=self.p.bg_dist_m)

    def enrich_sequence(self, frames: list[dict]) -> list[dict]:
        """frames (in order): {seq, index, pos, ts, gts, preds, m, records, fstate, hyp, mss}. Returns fp_forensics rows."""
        fps: list[dict] = []           # pending rows (completed after the temporal pass)
        chains: dict[tuple, list] = {}  # (kind, id) -> [(pos, status, score, ts, row|None)]
        prev = None
        spatial_prev: list[tuple] = []  # [(chain_id, x, y, class_id)] FP chains of the previous frame
        next_spatial = 0
        for f in frames:
            gts, preds, m = f["gts"], f["preds"], f["m"]
            fr = core_frame(gts, preds, f.get("mss"))
            hyp = f.get("hyp") or {}
            ctx = FrameContext(fr, m, self.hp, hyp.get("num_learned", 0), hyp.get("camera_ids"),
                               hyp.get("layer_scores"), hyp.get("cam_valid_last"), prev,
                               memory_start=hyp.get("memory_start"), memory_size=hyp.get("memory_size"),
                               temporal=hyp.get("temporal", False), fov_edges_deg=hyp.get("fov_edges_deg"))
            rec_by_pred = {r["pred_key"]: r for r in f["records"] if r["status"] == "FP"}
            real = [g for g in gts if not g["ignore"]]
            spatial_now = []
            taken_prev = set()
            for di, p in enumerate(preds):
                st = m.det_status[di]
                if st not in ("TP", "FP"):
                    continue
                tid = p["track_id"]
                row = None
                if st == "FP":
                    rec = rec_by_pred[p["pred_key"]]
                    hs = [h["code"] for h in evaluate(ctx, di)]
                    fs = f["fstate"] or {}
                    lid, cv = p["lidar_points_in_pred_box"], p["cams_visible"]
                    row = {"eval_key": rec["eval_key"], "match_config_id": self.cfg.id, "model_id": rec["model_id"],
                           "seq_id": f["seq"], "frame_index": f["index"], "pred_key": p["pred_key"],
                           "det_id": p["det_id"], "pred_track_id": tid, "class": p["class"], "score": p["score"],
                           "hypotheses": ",".join(hs), **{f"hyp_{c}": int(c in hs) for c in CODES},
                           "slot_kind": p["slot_kind"], "distance_m": p["distance_m"], "azimuth_deg": p["azimuth_deg"],
                           "side": p["side"], "cams_visible": cv, "lidar_points_in_pred_box": lid,
                           "radar_points_in_pred_box": p["radar_points_in_pred_box"],
                           "sensor_disagreement": (None if cv is None else int((cv > 0) != (lid > 0))) if lid is not None
                           else radar_disagreement(cv, p["radar_points_in_pred_box"]),   # 1v5r: radar, camera-visible only
                           "nearby_gt_count": sum(1 for g in real if math.hypot(g["x_m"] - p["x_m"], g["y_m"] - p["y_m"])
                                                  <= self.density_radius_m),
                           "nearest_gt_dist_m": rec.get("nearest_gt_dist_m"), "nearest_gt_class": rec.get("nearest_gt_class"),
                           "in_ignore_region": p["in_ignore_region"], "ego_speed_m_s": fs.get("ego_speed_m_s"),
                           "ego_accel_m_s2": fs.get("ego_accel_m_s2"), "ego_yaw_rate_deg_s": fs.get("ego_yaw_rate_deg_s"),
                           "frame_interval_s": fs.get("frame_interval_s")}
                    fps.append(row)
                if tid is not None and tid >= 0:
                    key = ("track", tid)
                elif st == "FP":
                    best = None
                    for j, (cid, x, y, c) in enumerate(spatial_prev):
                        if j in taken_prev or c != p["class_id"]:
                            continue
                        d = math.hypot(x - p["x_m"], y - p["y_m"])
                        if d <= self.p.chain_assoc_dist_m and (best is None or d < best[0]):
                            best = (d, j, cid)
                    if best is None:
                        next_spatial += 1
                        cid = next_spatial
                    else:
                        taken_prev.add(best[1])
                        cid = best[2]
                    spatial_now.append((cid, p["x_m"], p["y_m"], p["class_id"]))
                    key = ("spatial", cid)
                else:
                    continue
                chains.setdefault(key, []).append((f["pos"], st, p["score"], f["ts"], row))
            spatial_prev = spatial_now
            prev = {"index": f["index"], "sel": f.get("mss"),
                    "status_by_slot": {}}
            for di, p in enumerate(preds):
                prev["status_by_slot"].setdefault(p["query_slot"], (p["det_id"], m.det_status[di]))
        self._temporal(chains)
        for r in fps:
            r["category"] = self._category(r)
        return fps

    def _temporal(self, chains: dict) -> None:
        for (kind, cid), items in chains.items():
            items.sort(key=lambda x: x[0])
            scores = [x[2] for x in items]
            tp = sum(1 for x in items if x[1] == "TP")
            fp = len(items) - tp
            life_s = items[-1][3] - items[0][3]
            # FP runs over consecutive sequence positions
            runs: list[list[int]] = []
            for i, (pos, st, *_rest) in enumerate(items):
                if st != "FP":
                    continue
                if runs and runs[-1][-1] == i - 1 and items[i - 1][0] == pos - 1:
                    runs[-1].append(i)
                else:
                    runs.append([i])
            for run in runs:
                for k, i in enumerate(run):
                    row = items[i][4]
                    if row is None:
                        continue
                    prev_score = items[i - 1][2] if i > 0 and items[i - 1][0] == items[i][0] - 1 else None
                    row.update({"chain_kind": kind, "chain_id": cid, "fp_run_frames": len(run), "fp_run_position": k + 1,
                                "track_lifetime_frames": len(items), "track_lifetime_s": round(life_s, 6),
                                "track_tp_frames": tp, "track_fp_frames": fp,
                                "track_max_score": round(max(scores), 6), "track_mean_score": round(sum(scores) / len(scores), 6),
                                "score_delta_prev": None if prev_score is None else round(items[i][2] - prev_score, 6)})

    def _category(self, r: dict) -> str:
        if r["hyp_duplicate"]:
            return "duplicate"
        if r.get("chain_kind") == "track" and r.get("track_tp_frames") == 0 and \
                (r.get("track_lifetime_frames") or 0) >= self.p.ghost_min_frames:
            return "ghost_track"
        if (r.get("fp_run_frames") or 0) >= self.p.persistent_min_frames:
            return "persistent"
        return "instantaneous"

    def params(self) -> dict:
        p = self.p
        return {"dup_dist_m": p.dup_dist_m, "loc_max_m": p.loc_max_m, "bg_dist_m": p.bg_dist_m,
                "ghost_min_frames": p.ghost_min_frames, "persistent_min_frames": p.persistent_min_frames,
                "chain_assoc_dist_m": p.chain_assoc_dist_m, "density_radius_m": self.density_radius_m}
