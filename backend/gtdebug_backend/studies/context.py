"""RunContext: lazily built, cached tables over one run that all studies share.

Tables (lists of dicts, built once per context):
- det_rows(): every decoded detection with match status, hypotheses, geometry and GT residuals
- gt_rows(): every GT box with match status, nearest detections, camera visibility
- frame_rows(): per-frame counts, timing (dt), ego motion, decoded-set saturation
- det_tensor(): per detection slot, layer dynamics and sampling summaries (from tensors, when captured)
- slot_frames(): per frame, slot-group aggregates over all N slots (from tensors)
- tracks(): per sequence, the backend track list (tracks.py) for temporal models
- sensor_stats(): raw sensor tensor statistics (schema 1.2 s0.<sensor>.points), when present

Nothing here assumes a particular config (decision 0002): slot groups, classes, cameras, feature maps and
capabilities come from the run's profile; every table degrades to [] / None when data are missing.
"""
from __future__ import annotations

import math
from urllib.parse import urlencode

from ..analysis import analyze_frame, match_cached
from ..fov import sector_of
from ..geometry import make_projector, point_in_box_bev
from ..guard import pace
from ..hypotheses import Params
from ..matching import FN, FP, TP
from ..store import NotFound, Run, SchemaError
from ..tracks import compute_tracks
from . import kernels
from .stats import wrap_deg

LOW_MISS_TOL = 4


def _f(x):
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return v if math.isfinite(v) else None


class RunContext:
    def __init__(self, run: Run, params: Params | None = None, run_b: Run | None = None, workers: int | None = None):
        self.run = run
        # W31: worker processes for the sequence-wide pure-Python tables (sensor stats, FP sensor support);
        # min(server.process_workers, studies.workers); 1 = serial (light tier)
        if workers is None:
            from ..parallel import workers_for
            workers = workers_for("studies.workers")
        self.workers = max(1, int(workers))
        self.p = params or Params()
        self.run_b = run_b
        self.classes = list(run.classes)
        self.bev = run.model.get("bev_range") or {"x": [-1e9, 1e9], "y": [-1e9, 1e9], "z": [-1e9, 1e9]}
        self.frames = [(s, i) for s, idxs in run.seq_frames.items() for i in idxs]
        self.pos = {}
        for s, idxs in run.seq_frames.items():
            for k, i in enumerate(idxs):
                self.pos[(s, i)] = k
        self._c: dict = {}
        self.warnings: list[str] = []

    # ------------------------------------------------------------------ utils
    def cached(self, key, fn):
        if key not in self._c:
            self._c[key] = fn()
        return self._c[key]

    def cls_name(self, c) -> str:
        try:
            return self.classes[int(c)]
        except (IndexError, TypeError, ValueError):
            return f"class {c}"

    def link(self, tab: str, seq: str | None = None, index: int | None = None, *, det=None, q=None, trk=None,
             gt=None, layer=None, run_b: str | None = None) -> str:
        p = {"run": self.run.key}
        if run_b:
            p["runB"] = run_b
        if seq is not None:
            p["seq"] = seq
            if index is not None:
                p["frame"] = int(index)
        for k, v in (("det", det), ("q", q), ("trk", trk), ("gt", gt), ("layer", layer)):
            if v is not None:
                p[k] = int(v)
        return f"#/{tab}?{urlencode(p)}"

    def det_example(self, r: dict, tab: str = "investigation", label: str | None = None) -> dict:
        lab = label or (f"{r['seq']}#{r['index']} det {r['id']} ({self.cls_name(r['cls'])}, "
                        f"s={r['score']:.2f}, {r['range']:.0f} m, slot {r['slot']} {r['kind']})")
        return {"label": lab, "link": self.link(tab, r["seq"], r["index"], det=r["id"], q=r["slot"])}

    def gt_example(self, g: dict, tab: str = "investigation", label: str | None = None) -> dict:
        lab = label or (f"{g['seq']}#{g['index']} GT {g['id']} ({self.cls_name(g['cls'])}, "
                        f"{g['range']:.0f} m, {g['status']})")
        return {"label": lab, "link": self.link(tab, g["seq"], g["index"], gt=g["id"])}

    def frame_example(self, seq, index, label=None, tab="detections") -> dict:
        return {"label": label or f"{seq}#{index}", "link": self.link(tab, seq, index)}

    # ------------------------------------------------------------------ capability probes
    def first_tensor_frame(self):
        def find():
            for s, i in self.frames[:50]:
                try:
                    if self.run.has_tensors(s, i):
                        return (s, i)
                except Exception:  # noqa: BLE001 - a broken frame must not break discovery
                    continue
            return None
        return self.cached("first_tensor_frame", find)

    def tensor_names(self) -> set:
        def names():
            ft = self.first_tensor_frame()
            if ft is None:
                return set()
            try:
                return set(self.run.idx(*ft)["tensors"].keys())
            except (NotFound, SchemaError):
                return set()
        return self.cached("tensor_names", names)

    def has_gt(self) -> bool:
        def probe():
            from ..explain.common import declares_no_gt

            if declares_no_gt(self.run.manifest):   # a raw-recording run (source.data.gt false, decision 0005)
                return False
            for s, i in self.frames:
                fr = self.run.frame(s, i)
                if any(not g.get("ignore") for g in fr["gt"]):
                    return True
            return False
        return self.cached("has_gt", probe)

    def has_ignore(self) -> bool:
        return self.cached("has_ignore", lambda: any(g.get("ignore") for s, i in self.frames
                                                       for g in self.run.frame(s, i)["gt"]))

    def has_pose(self) -> bool:
        def probe():
            for s, i in self.frames[:5]:
                if _valid_pose(self.run.frame(s, i).get("ego_pose")):
                    return True
            return False
        return self.cached("has_pose", probe)

    def num_points(self) -> int:
        names = self.tensor_names()
        ft = self.first_tensor_frame()
        if ft and "q.layer.sample_point" in names:
            t, P = self.run.point_tensor(ft[0], ft[1], "q.layer.sample_point")
            if P:
                return P
        return int(self.run.caps.get("num_sampling_points") or 1)

    def sensors(self) -> list[dict]:
        """Raw sensor tensors: [{id, kind, tensor, fields: [names], units: {name: unit}}]."""
        def build():
            names = sorted(n for n in self.tensor_names() if n.startswith("s0.") and n.endswith(".points"))
            if not names:
                # sensor tensors may exist only on some frames (or no detection tensors at all)
                for s, i in self.frames[:10]:
                    try:
                        if self.run.has_tensors(s, i):
                            names = sorted(n for n in self.run.idx(s, i)["tensors"]
                                           if n.startswith("s0.") and n.endswith(".points"))
                    except (NotFound, SchemaError):
                        continue
                    if names:
                        break
            meta = self.run.manifest.get("sensors") or self.run.model.get("sensors") or []
            by_id = {m.get("id"): m for m in meta if isinstance(m, dict)}
            out = []
            for n in names:
                sid = n[3:-7]
                m = by_id.get(sid, {})
                fields, units = [], {}
                for f in m.get("fields") or []:
                    if isinstance(f, dict):
                        fields.append(str(f.get("name")))
                        if f.get("unit"):
                            units[str(f.get("name"))] = f.get("unit")
                    else:
                        fields.append(str(f))
                if isinstance(m.get("units"), dict):
                    units.update(m["units"])
                elif isinstance(m.get("units"), list):
                    for fn, u in zip(fields, m["units"]):
                        if u:
                            units[fn] = u
                out.append({"id": sid, "kind": m.get("kind") or _guess_kind(sid), "tensor": n, "fields": fields,
                            "units": units, "frame": m.get("frame", "ego")})
            return out
        return self.cached("sensors", build)

    def check(self, req: str) -> tuple[bool, str]:
        names = self.tensor_names()
        if req == "gt":
            from ..explain.common import declares_no_gt

            run_b = getattr(self, "run_b", None)
            if run_b is not None and declares_no_gt(run_b.manifest):   # compare studies read run B's TP / FP / FN too
                return False, "run B has no ground truth (a raw recording)"
            return self.has_gt(), "no ground truth in this run (gt is empty)"
        if req == "tensors":
            return self.first_tensor_frame() is not None, "no tensors captured"
        if req == "layer_tensors":
            return ({"q.layer.score", "q.layer.center", "q.layer.cls"} <= names,
                    "per-layer tensors (q.layer.score/center/cls) not captured")
        if req == "sampling_tensors":
            return ({"q.layer.cam_valid", "q.layer.sensor_norm"} <= names,
                    "q.layer.cam_valid / q.layer.sensor_norm not captured (needs capture level detailed)")
        if req == "self_attention":
            return ({"q.layer.attn_topk_idx", "q.layer.attn_topk_w"} <= names,
                    "self-attention top-K not captured")
        if req in ("temporal", "tracks"):
            ok = self.run.temporal
            if req == "tracks":
                ok = ok and ("q.track_id" in names or any(
                    d.get("track_id", -1) >= 0 for s, i in self.frames[:5] for d in self.run.frame(s, i)["detections"]))
            return ok, "the model has no temporal memory (no tracks)"
        if req == "xattn":
            return "q.layer.xattn_w" in names, "cross-attention weights q.layer.xattn_w not captured"
        if req == "multi_point":
            return self.num_points() > 1, "one sampling point per query (P = 1)"
        if req == "radar_slots":
            return any(g["kind"] == "radar" and g["count"] > 0 for g in self.run.profile["slot_groups"]), \
                "no radar slot group"
        if req == "radar_proposals":
            return {"r.prop.score", "r.prop.parked"} <= names, "radar proposals r.prop.score / r.prop.parked not captured"
        if req == "ego_pose":
            return self.has_pose(), "frames have no ego pose"
        if req == "multi_frame":
            return any(len(v) >= 2 for v in self.run.seq_frames.values()), "no sequence with 2 or more frames"
        if req == "cameras":
            return bool(self.run.camera_ids), "no cameras in the manifest"
        if req == "fov_sectors":
            return bool(self.run.fov_sectors), "no fov_metric_ranges_deg in the manifest (schema 1.5)"
        if req == "sensors":
            return bool(self.sensors()), "no raw sensor tensors s0.<sensor>.points (schema 1.2)"
        if req == "run_b":
            return self.run_b is not None, "needs a second run (run B)"
        if req == "ignore_boxes":
            return self.has_ignore(), "no ignore boxes in this run"
        return False, f"unknown requirement {req}"

    def fov_sector(self, az_deg: float) -> str | None:
        """Metric FOV sector (manifest ``fov_metric_ranges_deg``) of an azimuth; None when the run declares none."""
        sectors = self.run.fov_sectors
        return sector_of(az_deg, sectors) if sectors else None

    # ------------------------------------------------------------------ frame table
    def frame_rows(self) -> list[dict]:
        return self.cached("frame_rows", self._frame_rows)

    def _frame_rows(self):
        out = []
        p = self.p
        bx, by = self.bev["x"], self.bev["y"]
        max_det = self.run.model.get("max_detections")
        for s, idxs in self.run.seq_frames.items():
            prev = None
            for k, i in enumerate(idxs):
                pace(frames=k)
                fr = self.run.frame(s, i)
                m = match_cached(self.run, s, i, p.dist_thr, p.score_thr)
                a = analyze_frame(self.run, s, i, p)
                gts = fr["gt"]
                dets = fr["detections"]
                ts = fr.get("timestamp_ns")
                pose = fr.get("ego_pose") if _valid_pose(fr.get("ego_pose")) else None
                ex = ey = eyaw = None
                if pose:
                    ex, ey = pose[0][3], pose[1][3]
                    eyaw = math.atan2(pose[1][0], pose[0][0])
                dt = speed = yaw_rate = None
                if prev is not None and ts is not None and prev["ts"] is not None:
                    dt = (ts - prev["ts"]) / 1e9
                    if dt and dt > 0 and ex is not None and prev["ex"] is not None:
                        speed = math.hypot(ex - prev["ex"], ey - prev["ey"]) / dt
                        yaw_rate = wrap_deg(math.degrees(eyaw - prev["eyaw"])) / dt
                scores = sorted((d["score"] for d in dets), reverse=True)
                n_in_bev = sum(1 for g in gts if not g.get("ignore") and bx[0] <= g["center"][0] <= bx[1]
                               and by[0] <= g["center"][1] <= by[1])
                row = {"seq": s, "index": i, "pos": k, "ts": ts, "dt": dt, "ego_speed": speed,
                       "ego_yaw_rate": yaw_rate, "ex": ex, "ey": ey, "eyaw": eyaw,
                       "n_gt": sum(1 for g in gts if not g.get("ignore")), "n_ignore": sum(1 for g in gts if g.get("ignore")),
                       "n_gt_all": len(gts), "n_gt_in_bev": n_in_bev,
                       "n_det": len(dets), "n_above": sum(1 for d in dets if d["score"] >= p.score_thr),
                       "tp": m.counts["tp"], "fp": m.counts["fp"], "fn": m.counts["fn"], "below": m.counts["below"],
                       "dup": len(a["duplicates"]), "min_score": scores[-1] if scores else None,
                       "max_det": max_det, "has_pose": pose is not None,
                       "mss": len(fr.get("memory_selected_slots") or []) if fr.get("memory_selected_slots") else 0}
                out.append(row)
                prev = row
        return out

    def frame_row(self, seq, index) -> dict | None:
        idx = self.cached("frame_row_index", lambda: {(r["seq"], r["index"]): r for r in self.frame_rows()})
        return idx.get((seq, index))

    # ------------------------------------------------------------------ detection table
    def det_rows(self) -> list[dict]:
        return self.cached("det_rows", self._det_rows)

    def above(self) -> list[dict]:
        return self.cached("det_above", lambda: [r for r in self.det_rows() if r["above"]])

    def _det_rows(self):
        out = []
        p = self.p
        run = self.run
        for s, i in self.frames:
            pace(frames=f"{s}#{i}")
            fr = run.frame(s, i)
            a = analyze_frame(run, s, i, p)
            gts = fr["gt"]
            gt_by_id = {g["id"]: g for g in gts}
            frow = self.frame_row(s, i)
            dup_ids: dict = {}
            for da, db, dd in a["duplicates"]:
                dup_ids.setdefault(da, []).append(db)
                dup_ids.setdefault(db, []).append(da)
            projs = self._projectors(s, i)
            slot_types = run.tensor(s, i, "q.slot_type")
            for d, ad in zip(fr["detections"], a["det"]):
                x, y, z = (float(v) for v in d["center"][:3])
                slot = int(d["query"])
                st_code = slot_types.data[slot] if slot_types is not None and 0 <= slot < len(slot_types.data) else None
                vx, vy = (d.get("velocity") or [0.0, 0.0])[:2]
                r = {"seq": s, "index": i, "pos": self.pos[(s, i)], "id": d["id"], "slot": slot,
                     "kind": run.slot_kind(slot, st_code), "cls": int(d["cls"]), "score": float(d["score"]),
                     "x": x, "y": y, "z": z, "range": math.hypot(x, y), "az": math.degrees(math.atan2(y, x)),
                     "fov_sector": self.fov_sector(math.degrees(math.atan2(y, x))),
                     "l": float(d["size"][0]), "w": float(d["size"][1]), "h": float(d["size"][2]),
                     "yaw": float(d["yaw"]), "vx": float(vx), "vy": float(vy), "speed": math.hypot(vx, vy),
                     "track_id": int(d.get("track_id", -1)), "status": ad["status"],
                     "above": d["score"] >= p.score_thr, "gt_id": ad["gt_id"], "matched": ad["matched"],
                     "dist": ad["dist"], "iou": ad["iou_bev"], "hyps": [h["code"] for h in ad["hypotheses"]],
                     "dup": d["id"] in dup_ids, "dup_with": dup_ids.get(d["id"], []),
                     "n_gt_frame": frow["n_gt"] if frow else 0, "n_above_frame": frow["n_above"] if frow else 0,
                     "cams": sum(1 for pr in projs if pr(x, y, z)[2]) if projs else None}
                g = gt_by_id.get(ad["gt_id"]) if ad["gt_id"] is not None else None
                r["gt_cls"] = int(g["cls"]) if g is not None else None
                r["gt_speed"] = math.hypot(*(g.get("velocity") or [0, 0])[:2]) if g is not None else None
                if ad["status"] == TP and g is not None:
                    gx, gy = g["center"][0], g["center"][1]
                    gyaw = float(g["yaw"])
                    dx, dy = x - gx, y - gy
                    c, sn = math.cos(gyaw), math.sin(gyaw)
                    r["dlon"] = c * dx + sn * dy
                    r["dlat"] = -sn * dx + c * dy
                    gl, gw, gh = (max(1e-3, float(v)) for v in g["size"][:3])
                    r["dl"] = (r["l"] - gl) / gl
                    r["dw"] = (r["w"] - gw) / gw
                    r["dh"] = (r["h"] - gh) / gh
                    r["dyaw"] = abs(wrap_deg(math.degrees(r["yaw"] - gyaw)))
                    gv = g.get("velocity") or [0.0, 0.0]
                    r["dvel"] = math.hypot(vx - gv[0], vy - gv[1])
                    r["gt_l"] = gl
                    r["gt_track"] = g.get("track_id", -1)
                out.append(r)
        return out

    def _projectors(self, seq, index):
        fr = self.run.frame(seq, index)
        out = []
        for c in fr.get("cameras") or []:
            try:
                out.append(make_projector(c))
            except (KeyError, TypeError, ValueError):
                continue
        return out

    # ------------------------------------------------------------------ GT table
    def gt_rows(self) -> list[dict]:
        return self.cached("gt_rows", self._gt_rows)

    def _gt_rows(self):
        out = []
        p = self.p
        bx, by, bz = self.bev["x"], self.bev["y"], self.bev.get("z", [-1e9, 1e9])
        for s, i in self.frames:
            pace(frames=f"{s}#{i}")
            fr = self.run.frame(s, i)
            a = analyze_frame(self.run, s, i, p)
            projs = self._projectors(s, i)
            frow = self.frame_row(s, i)
            for g, ag in zip(fr["gt"], a["gt"]):
                x, y, z = (float(v) for v in g["center"][:3])
                l, w, hh = (float(v) for v in g["size"][:3])
                vx, vy = (g.get("velocity") or [0.0, 0.0])[:2]
                out.append({
                    "seq": s, "index": i, "pos": self.pos[(s, i)], "id": g["id"], "track_id": int(g.get("track_id", -1)),
                    "cls": int(g["cls"]), "x": x, "y": y, "z": z, "range": math.hypot(x, y),
                    "az": math.degrees(math.atan2(y, x)), "fov_sector": self.fov_sector(math.degrees(math.atan2(y, x))),
                    "l": l, "w": w, "h": hh, "yaw": float(g["yaw"]),
                    "speed": math.hypot(vx, vy), "vx": float(vx), "vy": float(vy),
                    "speed_known": g.get("velocity_known", True) is not False,  # real manual labels: no velocity
                    "ignore": bool(g.get("ignore")), "manual": bool(g.get("manual")),
                    "status": ag["status"], "det_id": ag["det_id"], "nearest_det_dist": ag["nearest_det_dist"],
                    "nearest_any_det_dist": ag["nearest_any_det_dist"],
                    "nearest_any_det_score": ag["nearest_any_det_score"],
                    "in_bev": bx[0] <= x <= bx[1] and by[0] <= y <= by[1],
                    "z_lo": z - hh / 2, "z_hi": z + hh / 2, "z_bounds": bz,
                    "cams": sum(1 for pr in projs if pr(x, y, z)[2]) if projs else None,
                    "n_gt_frame": frow["n_gt"] if frow else 0,
                })
        return out

    def real_gt(self) -> list[dict]:
        return self.cached("real_gt", lambda: [g for g in self.gt_rows() if not g["ignore"]])

    # ------------------------------------------------------------------ tensors per detection slot
    def det_tensor(self) -> dict:
        """(seq, index, det_id) -> {layer_scores, layer_cls, layer_centers, ref, valid_last, n_valid_last,
        norms_last, norms_first, xattn_last, sample_last, leak_share, ...} for every decoded detection with tensors."""
        return self.cached("det_tensor", self._det_tensor)

    def _det_tensor(self):
        run = self.run
        out = {}
        cams = run.camera_ids
        fm = run.model.get("feature_maps") or []
        fm_cam = [cams.index(f.get("sensor")) if f.get("kind") == "camera" and f.get("sensor") in cams else None
                  for f in fm]
        bev_kind = [f.get("kind") or "other" for f in fm]
        from ..explain.common import map_groups  # lazy: explain imports the studies' dependencies
        sensor_group = map_groups(run)   # camera | lidar | radar | other per feature map
        by_frame: dict = {}
        for r in self.det_rows():
            by_frame.setdefault((r["seq"], r["index"]), []).append(r)
        for (s, i), rows in by_frame.items():
            pace(frames=f"{s}#{i}")
            if not run.has_tensors(s, i):
                continue
            T = {n: run.tensor(s, i, n) for n in ("q.layer.score", "q.layer.cls", "q.layer.center", "q.layer.size",
                                                   "q.layer.yaw", "q.ref_point", "q.track_id", "q.num_misses")}
            cv, Pc = run.point_tensor(s, i, "q.layer.cam_valid")
            sn, Ps = run.point_tensor(s, i, "q.layer.sensor_norm")
            xw, Px = run.point_tensor(s, i, "q.layer.xattn_w")
            sp, Pp = run.point_tensor(s, i, "q.layer.sample_point")
            sc = T["q.layer.score"]
            L = sc.shape[0] if sc is not None else 0
            c = T["q.layer.cls"]
            ce = T["q.layer.center"]
            sz = T["q.layer.size"]
            yw = T["q.layer.yaw"]
            rp = T["q.ref_point"]
            tm = T["q.num_misses"]
            # numpy path: each per-slot value of the frame in one gather per tensor (identical values); a key
            # missing from G means the stdlib helper computes that value
            G = _det_tensor_gathers(T, cv, sn, xw, sp, [r["slot"] for r in rows]) if kernels.enabled() else {}
            for r in rows:
                n = r["slot"]
                rec: dict = {}
                if sc is not None and n < sc.shape[1]:
                    rec["layer_scores"] = G["sc"][n] if "sc" in G else [sc.at(l, n) for l in range(L)]
                if c is not None and n < c.shape[1]:
                    rec["layer_cls"] = ([int(v) for v in G["cls"][n]] if "cls" in G
                                        else [int(c.at(l, n)) for l in range(c.shape[0])])
                if ce is not None and n < ce.shape[1]:
                    rec["layer_centers"] = G["ce"][n] if "ce" in G else [ce.block(l, n) for l in range(ce.shape[0])]
                if sz is not None and n < sz.shape[1]:
                    rec["layer_sizes"] = G["sz"][n] if "sz" in G else [sz.block(l, n) for l in range(sz.shape[0])]
                if yw is not None and n < yw.shape[1]:
                    rec["layer_yaws"] = G["yw"][n] if "yw" in G else [yw.at(l, n) for l in range(yw.shape[0])]
                if rp is not None and n < rp.shape[0]:
                    rec["ref"] = G["rp"][n] if "rp" in G else rp.block(n)
                if tm is not None and n < tm.shape[0]:
                    rec["misses"] = int(tm.data[n])
                if cv is not None and n < cv.shape[1]:
                    Lc = cv.shape[0]
                    rec["valid_last"] = G["cv_last"][n] if "cv_last" in G else _points_any(cv, Lc - 1, n, Pc)
                    rec["n_valid_last"] = sum(rec["valid_last"])
                    rec["valid_first"] = G["cv_first"][n] if "cv_first" in G else _points_any(cv, 0, n, Pc)
                if sn is not None and n < sn.shape[1]:
                    Ls = sn.shape[0]
                    rec["norms_last"] = G["sn_last"][n] if "sn_last" in G else _points_mean(sn, Ls - 1, n, Ps)
                    rec["norms_first"] = G["sn_first"][n] if "sn_first" in G else _points_mean(sn, 0, n, Ps)
                    if "valid_last" in rec and len(rec["norms_last"]) == len(fm):
                        tot = sum(v for v in rec["norms_last"] if v > 0) or 0.0
                        leak = 0.0
                        valid_cam_norm = []
                        invalid_cam_norm = []
                        for m, ci in enumerate(fm_cam):
                            if ci is None or ci >= len(rec["valid_last"]):
                                continue
                            v = rec["norms_last"][m]
                            if rec["valid_last"][ci]:
                                valid_cam_norm.append(v)
                            else:
                                invalid_cam_norm.append(v)
                                leak += max(0.0, v)
                        rec["leak_share"] = leak / tot if tot > 0 else None
                        rec["invalid_cam_norms"] = invalid_cam_norm
                        rec["valid_cam_norms"] = valid_cam_norm
                        kinds = {}
                        for m, k in enumerate(bev_kind):
                            kinds[k] = kinds.get(k, 0.0) + max(0.0, rec["norms_last"][m])
                        rec["kind_share"] = {k: (v / tot if tot > 0 else None) for k, v in kinds.items()}
                        groups: dict[str, float] = {}
                        for m, g in enumerate(sensor_group[:len(rec["norms_last"])]):
                            groups[g] = groups.get(g, 0.0) + max(0.0, rec["norms_last"][m])
                        rec["group_share"] = {g: (v / tot if tot > 0 else None) for g, v in groups.items()}
                if xw is not None and n < xw.shape[1]:
                    rec["xattn_last"] = G["xw"][n] if "xw" in G else _points_mean(xw, xw.shape[0] - 1, n, Px)
                if sp is not None and n < sp.shape[1]:
                    Lp = sp.shape[0]
                    pts = G["sp"][n] if "sp" in G else _points_list(sp, Lp - 1, n, Pp)
                    rec["sample_last"] = pts
                out[(s, i, r["id"])] = rec
        return out

    # ------------------------------------------------------------------ all-slot aggregates per frame
    def slot_frames(self) -> list[dict]:
        return self.cached("slot_frames", self._slot_frames)

    def _slot_frames(self):
        run = self.run
        out = []
        thr = self.p.score_thr
        bx, by = self.bev["x"], self.bev["y"]
        groups = run.profile["slot_groups"]
        for s, i in self.frames:
            pace(frames=f"{s}#{i}")
            if not run.has_tensors(s, i):
                continue
            sc = run.tensor(s, i, "q.layer.score")
            rp = run.tensor(s, i, "q.ref_point")
            tid = run.tensor(s, i, "q.track_id")
            mis = run.tensor(s, i, "q.num_misses")
            row = {"seq": s, "index": i, "pos": self.pos[(s, i)], "groups": {}}
            for g in groups:
                a, b = g["start"], g["start"] + g["count"]
                st = {"kind": g["kind"], "count": g["count"], "above": 0, "score_sum": 0.0, "outside_bev": 0,
                      "active_tracks": 0, "misses_hist": {}, "scores": []}
                if sc is not None:
                    N = sc.shape[1]
                    base = (sc.shape[0] - 1) * N
                    for n in range(a, min(b, N)):
                        v = sc.data[base + n]
                        st["score_sum"] += v
                        st["scores"].append(v)
                        if v >= thr:
                            st["above"] += 1
                if rp is not None:
                    for n in range(a, min(b, rp.shape[0])):
                        x, y = rp.data[3 * n], rp.data[3 * n + 1]
                        if not (bx[0] <= x <= bx[1] and by[0] <= y <= by[1]):
                            st["outside_bev"] += 1
                if tid is not None:
                    for n in range(a, min(b, tid.shape[0])):
                        if tid.data[n] >= 0:
                            st["active_tracks"] += 1
                            if mis is not None:
                                k = int(mis.data[n])
                                st["misses_hist"][k] = st["misses_hist"].get(k, 0) + 1
                row["groups"][g["id"]] = st
            out.append(row)
        return out

    def learned_refs(self) -> list[tuple[float, float]]:
        """BEV reference points of the learned slots (first frame with tensors)."""
        def build():
            ft = self.first_tensor_frame()
            if ft is None:
                return []
            rp = self.run.tensor(ft[0], ft[1], "q.ref_point")
            if rp is None:
                return []
            pts = []
            for g in self.run.profile["slot_groups"]:
                if g["kind"] != "learned":
                    continue
                for n in range(g["start"], min(g["start"] + g["count"], rp.shape[0])):
                    pts.append((rp.data[3 * n], rp.data[3 * n + 1]))
            return pts
        return self.cached("learned_refs", build)

    # ------------------------------------------------------------------ tracks
    def tracks(self) -> dict:
        def build():
            if not self.run.temporal:
                return {}
            return {s: compute_tracks(self.run, s, self.p) for s in self.run.seq_frames}
        return self.cached("tracks", build)

    def all_tracks(self) -> list[dict]:
        return self.cached("all_tracks", lambda: [dict(t, seq=s) for s, ts in self.tracks().items() for t in ts])

    def track_birth_pos(self) -> dict:
        """(seq, track_id) -> position (frame number in the sequence) of the birth frame."""
        def build():
            out = {}
            for s, ts in self.tracks().items():
                for t in ts:
                    out[(s, t["track_id"])] = self.pos[(s, t["birth"])]
            return out
        return self.cached("track_birth_pos", build)

    def gt_tracks(self) -> dict:
        """(seq, gt track_id) -> list of GT rows (non-ignored) in frame order."""
        def build():
            out: dict = {}
            for g in self.real_gt():
                if g["track_id"] >= 0:
                    out.setdefault((g["seq"], g["track_id"]), []).append(g)
            for v in out.values():
                v.sort(key=lambda g: g["pos"])
            return out
        return self.cached("gt_tracks", build)

    # ------------------------------------------------------------------ attention
    def attention(self) -> dict:
        """(seq, index, det_id) -> {"topk": [[slot, w], ...] last layer, "layers": [[...]...]}."""
        return self.cached("attention", self._attention)

    def _attention(self):
        run = self.run
        out = {}
        by_frame: dict = {}
        for r in self.above():
            by_frame.setdefault((r["seq"], r["index"]), []).append(r)
        for (s, i), rows in by_frame.items():
            ai = run.tensor(s, i, "q.layer.attn_topk_idx")
            aw = run.tensor(s, i, "q.layer.attn_topk_w")
            if ai is None or aw is None or len(ai.shape) != 3:
                continue
            L, N, K = ai.shape
            if kernels.enabled() and list(aw.shape[:2]) == [L, N] and len(aw.shape) == 3:
                ok = [r for r in rows if r["slot"] < N]
                g = kernels.topk_rows(ai, aw, [r["slot"] for r in ok])
                for r in ok:
                    layers = g[r["slot"]]
                    out[(s, i, r["id"])] = {"layers": layers, "topk": layers[-1]}
                continue
            for r in rows:
                n = r["slot"]
                if n >= N:
                    continue
                layers = []
                for l in range(L):
                    idx = ai.block(l, n)
                    ws = aw.block(l, n)
                    layers.append([[int(a), float(b)] for a, b in zip(idx, ws)])
                out[(s, i, r["id"])] = {"layers": layers, "topk": layers[-1]}
        return out

    def slot_centers(self, seq, index) -> dict:
        """slot -> last-layer centre (x, y) for one frame (cached per frame)."""
        def build():
            ce = self.run.tensor(seq, index, "q.layer.center")
            if ce is None:
                return None
            L, N = ce.shape[0], ce.shape[1]
            base = (L - 1) * N * 3
            d = ce.data
            return [(d[base + 3 * n], d[base + 3 * n + 1]) for n in range(N)]
        return self.cached(("slot_centers", seq, index), build)

    # ------------------------------------------------------------------ sensors
    def sensor_frames(self, max_frames: int = 40) -> list[tuple[str, int]]:
        fs = [f for f in self.frames]
        if len(fs) <= max_frames:
            return fs
        step = len(fs) / max_frames
        return [fs[int(k * step)] for k in range(max_frames)]

    def sensor_stats(self, max_frames: int = 40) -> dict:
        return self.cached(("sensor_stats", max_frames), lambda: self._sensor_stats(max_frames))

    def _sensor_stats(self, max_frames):
        """Per sensor: field statistics, counts and points-in-GT-box over the sampled frames.

        Computed as one partial per (sensor, frame) (``sensor_frame_partials``, a process-pool work unit) merged in
        frame order (``_merge_sensor_partials``); serial and pool runs use the same two functions, so they agree
        exactly (W31, tests/backend/test_parallel.py)."""
        from .. import parallel
        from ..stages import stage
        out = {}
        sensors = self.sensors()
        if not sensors:
            return out
        frames = self.sensor_frames(max_frames)
        w = self.workers
        with stage("derive", f"sensor stats {len(frames)} frames x {len(sensors)} sensors"):
            if w > 1 and len(frames) > 1:
                units = [(self.run.path, self.run.key, self.p, sensors, ch) for ch in parallel.chunks(frames, w)]
                parts = [x for ch in parallel.map_units(sensor_frame_partials, units, workers=w, label="sensor stats",
                                                       est_mb=768) for x in ch]
            else:
                parts = _sensor_frame_partials(self.run, self.p, sensors, frames)
        for k, sm in enumerate(sensors):
            out[sm["id"]] = _merge_sensor_partials(sm, [pp[k] for pp in parts])
        return out


def sensor_frame_partials(run_path: str, run_key: str, p, sensors: list[dict], frames: list) -> list[list[dict]]:
    """Process-pool unit: partials for a chunk of frames (run opened once per worker)."""
    from ..parallel import worker_run
    return _sensor_frame_partials(worker_run(run_path, run_key), p, sensors, frames)


def _sensor_frame_partials(run, p, sensors: list[dict], frames: list) -> list[list[dict]]:
    """[[partial of sensor k at frame f for k] for f in frames]."""
    out = []
    for n, (s, i) in enumerate(frames):
        pace(frames=n)
        out.append([_sensor_frame_partial(run, p, sm, s, i) for sm in sensors])
    return out


def _sensor_frame_partial(run, p, sm: dict, s: str, i: int) -> dict:
    """Field statistics, near-ego / z-out counts and points-in-GT-box counts of one sensor tensor in one frame.

    numpy kernels (studies/kernels.py) when numpy is enabled, the stdlib loops otherwise; both give identical results
    (tests/backend/test_study_kernels.py)."""
    try:
        t = run.tensor(s, i, sm["tensor"])
    except (NotFound, SchemaError):
        t = None
    if t is None or len(t.shape) != 2:
        return {"seq": s, "index": i, "count": None}
    K, F = t.shape
    names = list(sm["fields"]) + [f"f{k}" for k in range(len(sm["fields"]), F)]
    a = kernels.view(t) if kernels.enabled() else None
    fields = kernels.field_stats(a) if a is not None else _field_stats_py(t.data, K, F)
    part = {"seq": s, "index": i, "count": K, "F": F, "fields": fields, "in_box": [], "near_ego": 0, "z_out": 0}
    ix = names.index("x") if "x" in names else 0
    iy = names.index("y") if "y" in names else 1
    iz = names.index("z") if "z" in names else (2 if F > 2 else None)
    if sm.get("frame", "ego") not in ("ego", "vehicle", None) or F < 2:
        return part
    pts = kernels.FramePoints(a, ix, iy, iz) if a is not None else _GridPoints(t.data, K, F, ix, iy, iz)
    part["near_ego"] = pts.near_ego
    part["z_out"] = pts.z_out
    fr = run.frame(s, i)
    an = analyze_frame(run, s, i, p)
    for g, ag in zip(fr["gt"], an["gt"]):
        if g.get("ignore"):
            continue
        cx, cy = g["center"][0], g["center"][1]
        cnt = pts.count_in_box(g["center"], g["size"], g["yaw"])
        part["in_box"].append({"seq": s, "index": i, "gt_id": g["id"], "cls": g["cls"],
                               "range": math.hypot(cx, cy), "count": cnt, "status": ag["status"]})
    return part


def _field_stats_py(d, K: int, F: int) -> list[dict]:
    """stdlib path of the per-field statistics (kernels.field_stats is the numpy path)."""
    fields = []
    for k in range(F):
        n = nonfinite = 0
        mn = mx = None
        total = 0.0
        distinct: list = []
        seen: set = set()
        for j in range(K):
            v = d[j * F + k]
            n += 1
            if v != v or v in (math.inf, -math.inf):
                nonfinite += 1
                continue
            if mn is None or v < mn:
                mn = v
            if mx is None or v > mx:
                mx = v
            total += v
            if len(distinct) < 64 and v not in seen:
                seen.add(v)
                distinct.append(v)
        fields.append({"n": n, "nonfinite": nonfinite, "min": mn, "max": mx, "sum": total, "distinct": distinct})
    return fields


class _GridPoints:
    """stdlib path of kernels.FramePoints: near-ego and z-out counts, 2 m grid hash for points-in-box counts."""

    def __init__(self, d, K: int, F: int, ix: int, iy: int, iz):
        self.d, self.F, self.ix, self.iy = d, F, ix, iy
        self.near_ego = self.z_out = 0
        self.grid: dict = {}
        for j in range(K):
            x, y = d[j * F + ix], d[j * F + iy]
            if x != x or y != y:
                continue
            if math.hypot(x, y) < 3.0:
                self.near_ego += 1
            if iz is not None:
                z = d[j * F + iz]
                if z == z and not -5.0 <= z <= 5.0:
                    self.z_out += 1
            if x in (math.inf, -math.inf) or y in (math.inf, -math.inf):
                continue        # never inside a box (and floor(inf) has no grid cell)
            self.grid.setdefault((int(math.floor(x / 2.0)), int(math.floor(y / 2.0))), []).append(j)

    def count_in_box(self, center, size, yaw) -> int:
        d, F, ix, iy = self.d, self.F, self.ix, self.iy
        cx, cy = center[0], center[1]
        rad = 0.5 * math.hypot(size[0], size[1]) + 0.5
        grown = [size[0] + 0.4, size[1] + 0.4]
        cnt = 0
        for gx in range(int(math.floor((cx - rad) / 2.0)), int(math.floor((cx + rad) / 2.0)) + 1):
            for gy in range(int(math.floor((cy - rad) / 2.0)), int(math.floor((cy + rad) / 2.0)) + 1):
                for j in self.grid.get((gx, gy), ()):
                    if point_in_box_bev(d[j * F + ix], d[j * F + iy], center, grown, yaw):
                        cnt += 1
        return cnt


def _merge_sensor_partials(sm: dict, parts: list[dict]) -> dict:
    """Frame-ordered merge of one sensor's partials (field layout from the first readable frame)."""
    st: dict = {"meta": sm, "frames": [], "fields": None, "in_box": [], "near_ego": 0, "z_out": 0, "total": 0}
    for pt in parts:
        if pt["count"] is None:
            st["frames"].append({"seq": pt["seq"], "index": pt["index"], "count": None})
            continue
        F = pt["F"]
        if st["fields"] is None:
            names = list(sm["fields"]) + [f"f{k}" for k in range(len(sm["fields"]), F)]
            st["fields"] = [{"name": names[k], "n": 0, "nonfinite": 0, "min": None, "max": None, "sum": 0.0,
                             "distinct": set()} for k in range(F)]
        fields: list[dict] = st["fields"]
        for k in range(min(F, len(fields))):
            fs, pk = fields[k], pt["fields"][k]
            dset: set = fs["distinct"]
            fs["n"] += pk["n"]
            fs["nonfinite"] += pk["nonfinite"]
            if pk["min"] is not None and (fs["min"] is None or pk["min"] < fs["min"]):
                fs["min"] = pk["min"]
            if pk["max"] is not None and (fs["max"] is None or pk["max"] > fs["max"]):
                fs["max"] = pk["max"]
            fs["sum"] += pk["sum"]
            for v in pk["distinct"]:
                if len(dset) >= 64:
                    break
                dset.add(v)
        st["frames"].append({"seq": pt["seq"], "index": pt["index"], "count": pt["count"]})
        st["total"] += pt["count"]
        st["near_ego"] += pt["near_ego"]
        st["z_out"] += pt["z_out"]
        st["in_box"].extend(pt["in_box"])
    if st["fields"]:
        for fs in st["fields"]:
            fs["n_distinct"] = len(fs.pop("distinct"))
    return st


def _valid_pose(p) -> bool:
    return (isinstance(p, list) and len(p) == 4 and all(isinstance(r, list) and len(r) == 4 for r in p)
            and all(isinstance(v, (int, float)) for r in p for v in r))


def _guess_kind(sid: str) -> str:
    s = sid.lower()
    for k in ("lidar", "radar", "camera"):
        if k in s:
            return k
    return "other"


def _det_tensor_gathers(T: dict, cv, sn, xw, sp, slots: list) -> dict:
    """numpy gathers for RunContext._det_tensor: {key: {slot: value}} for the slots in range of each tensor. A key
    is absent when the tensor is missing or has a layout only the stdlib helpers handle."""
    G: dict = {}

    def ok(t, dim):
        return [n for n in slots if n < t.shape[dim]]

    sc, c, ce, sz, yw, rp = (T[k] for k in ("q.layer.score", "q.layer.cls", "q.layer.center", "q.layer.size",
                                             "q.layer.yaw", "q.ref_point"))
    for key, t, fn in (("sc", sc, kernels.at_rows), ("cls", c, kernels.at_rows), ("ce", ce, kernels.block_rows),
                       ("sz", sz, kernels.block_rows), ("yw", yw, kernels.at_rows)):
        if t is not None and len(t.shape) >= 2:
            G[key] = fn(t, ok(t, 1), t.shape[0])
    if rp is not None and len(rp.shape) >= 1:
        G["rp"] = kernels.block1_rows(rp, ok(rp, 0))
    for key, t, pfn, last in (("cv_last", cv, kernels.points_any_rows, True),
                              ("cv_first", cv, kernels.points_any_rows, False),
                              ("sn_last", sn, kernels.points_mean_rows, True),
                              ("sn_first", sn, kernels.points_mean_rows, False),
                              ("xw", xw, kernels.points_mean_rows, True),
                              ("sp", sp, kernels.points_list_rows, True)):
        if t is None or len(t.shape) < 2:
            continue
        v = pfn(t, t.shape[0] - 1 if last else 0, ok(t, 1))
        if v is not None:
            G[key] = v
    return G


def _points_any(t, l, n, P) -> list[int]:
    """Validity per camera at layer l for slot n, any of the P points ([L,N,C] or [L,N,P,C])."""
    if len(t.shape) == 3:
        C = t.shape[2]
        o = (l * t.shape[1] + n) * C
        return [1 if t.data[o + c] else 0 for c in range(C)]
    _, N, PP, C = t.shape
    o = (l * N + n) * PP * C
    return [1 if any(t.data[o + p * C + c] for p in range(PP)) else 0 for c in range(C)]


def _points_mean(t, l, n, P) -> list[float]:
    """Mean over the P points of [L,N,M] / [L,N,P,M] at (l, n)."""
    if len(t.shape) == 3:
        M = t.shape[2]
        o = (l * t.shape[1] + n) * M
        return [float(t.data[o + m]) for m in range(M)]
    _, N, PP, M = t.shape
    o = (l * N + n) * PP * M
    return [sum(float(t.data[o + p * M + m]) for p in range(PP)) / PP for m in range(M)]


def _points_list(t, l, n, P) -> list[list[float]]:
    if len(t.shape) == 3:
        o = (l * t.shape[1] + n) * 3
        return [[t.data[o], t.data[o + 1], t.data[o + 2]]]
    _, N, PP, _ = t.shape
    o = (l * N + n) * PP * 3
    return [[t.data[o + 3 * p], t.data[o + 3 * p + 1], t.data[o + 3 * p + 2]] for p in range(PP)]


# re-exported for studies
__all__ = ["RunContext", "TP", "FP", "FN", "LOW_MISS_TOL", "_f"]
