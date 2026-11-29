"""Feature patches at sampled locations (W23, schema 1.4): decode the p.* tensors of one slot.

docs/architecture/RECORDER_PATCHES_DESIGN.md section 2. Per frame (all optional, any subset may be present):
  p.slots i32 [S]                       slots with patches
  p.cam.rgb u8 [S,L,C,R,R,3], p.cam.valid u8 [S,L,C], p.cam.box f32 [S,L,C,4]   camera crops (box: u0 v0 u1 v1)
  p.fm.norm u8 [S,L,M,r,r], p.fm.scale f32 [S,L,M,2], p.fm.center_val f16 [S,L,M]   feature-norm neighbourhoods
  p.fm.valid u8 [S,L,M]                 the sample is inside the map (else: centre value finite / scale > 0)
  p.bev.lidar u8 [S,L,r,r]              lidar BEV occupancy / point count around the sample point
  p.bev.radar f32 [S,L,K,F], p.bev.radar_n i32 [S,L]                           radar points in the window
  synthetic.p.bev.radar_tag u8 [S,L,K]  synthetic runs: point tags (names in manifest.synthetic.point_tags)
Metadata: manifest.model.patches {R, r, cam_px, bev_m, fields, radar_frame: vehicle | relative, lidar_sensors,
radar_sensors, ...}; an empty lidar_sensors / radar_sensors list means the model has no such sensor (the capture still
writes the tensor, all zeros / no rows), and the window is reported as absent.
Crops are returned as PNG data URLs (writer.encode_png_rgb, stdlib zlib), norm patches as numbers in the
feature-norm unit (min + q / 255 * (max - min)). The sample point and its projection come from the captured
q.layer.sample_point / q.layer.cam_uv (point 0) when present.
"""
from __future__ import annotations

import base64
import math

from ..store import BadRequest, NotFound
from ..writer import encode_png_rgb

PATCH_TENSORS = ("p.slots", "p.cam.rgb", "p.cam.valid", "p.cam.box", "p.fm.norm", "p.fm.scale", "p.fm.center_val",
                 "p.fm.valid", "p.bev.lidar", "p.bev.radar", "p.bev.radar_n")
MISSING = "feature patches need capture with --patches (schema 1.4: p.* tensors, capabilities.feature_patches)"


def meta(run) -> dict:
    m = run.model.get("patches")
    return m if isinstance(m, dict) else {}


def declared(run) -> bool:
    return bool((run.model.get("capabilities") or {}).get("feature_patches"))


def _finite(v):
    return v if isinstance(v, (int, float)) and math.isfinite(v) else None


def png_data_url(png: bytes) -> str:
    return "data:image/png;base64," + base64.b64encode(png).decode("ascii")


def encode_crop(data, R: int) -> bytes:
    """PNG of an R x R x 3 u8 block (bytes, bytearray, array('B') or list)."""
    b = bytes(data)
    if len(b) != R * R * 3:
        raise ValueError(f"crop has {len(b)} bytes, expected {R * R * 3}")
    return encode_png_rgb(R, R, [b[i * R * 3:(i + 1) * R * 3] for i in range(R)])


def frame_slots(run, seq: str, index: int) -> dict:
    t = run.tensor(seq, index, "p.slots")
    if t is None:
        return {"available": False, "slots": [], "reason": MISSING if not declared(run) else
                "no feature patches in this frame (recorder background frame or not selected)"}
    fr = run.frame(seq, index)
    by_slot = {d["query"]: d for d in fr["detections"]}
    rows = []
    for k, n in enumerate(t.data):
        d = by_slot.get(int(n))
        rows.append({"slot": int(n), "row": k, "det_id": d["id"] if d else None, "score": d["score"] if d else None,
                     "cls": d["cls"] if d else None})
    present = [k for k in PATCH_TENSORS if run.tensor(seq, index, k) is not None]
    return {"available": True, "slots": rows, "tensors": present}


def _point0(run, seq, index, name):
    t, P = run.point_tensor(seq, index, name)
    return t, P


def slot_patches(run, seq: str, index: int, slot: int, layers: list[int] | None = None, crops: bool = True) -> dict:
    run.check_frame(seq, index)
    base = {"run": run.key, "seq_id": seq, "index": index, "slot": slot, "meta": meta(run), "declared": declared(run)}
    ts = run.tensor(seq, index, "p.slots")
    if ts is None:
        fs = frame_slots(run, seq, index)
        return {**base, "available": False, "reason": fs["reason"], "layers": []}
    slots = [int(x) for x in ts.data]
    if slot not in slots:
        return {**base, "available": False, "layers": [], "patch_slots": slots,
                "reason": f"slot {slot} has no patches in this frame (patches exist for {len(slots)} slot(s))"}
    s = slots.index(slot)
    T = {k: run.tensor(seq, index, k) for k in PATCH_TENSORS}
    tag_t = run.tensor(seq, index, "synthetic.p.bev.radar_tag")
    L = run.num_layers
    for k in ("p.cam.rgb", "p.fm.norm", "p.bev.lidar", "p.bev.radar"):
        if T[k] is not None and len(T[k].shape) >= 2:
            L = T[k].shape[1]
            break
    want = list(range(L)) if layers is None else [x for x in layers if 0 <= x < L]
    if layers is not None and not want:
        raise BadRequest(f"layers must be in [0, {L})")
    sp_t, _ = _point0(run, seq, index, "q.layer.sample_point")
    uv_t, _ = _point0(run, seq, index, "q.layer.cam_uv")
    md = meta(run)
    fms = run.model.get("feature_maps") or []
    cams = run.camera_ids
    fields = md.get("fields") if isinstance(md.get("fields"), list) else None
    rel = md.get("radar_frame") == "relative"
    bev_m = md.get("bev_m") if isinstance(md.get("bev_m"), (int, float)) else 8.0
    tag_names = (run.manifest.get("synthetic") or {}).get("point_tags") or {}
    N = run.num_slots
    out_layers = []
    for li in want:
        sp = None
        if sp_t is not None and slot < N:
            v = sp_t.block(li, slot)[:3]
            sp = [float(x) for x in v]
        L_out = {"layer": li, "sample_point": sp, "cameras": [], "maps": [], "lidar": None, "radar": None}
        # ---- camera crops
        rgb, cv, cb = T["p.cam.rgb"], T["p.cam.valid"], T["p.cam.box"]
        C = rgb.shape[2] if rgb is not None else (cv.shape[2] if cv is not None else 0)
        R = rgb.shape[3] if rgb is not None else md.get("R")
        for c in range(C):
            valid = bool(cv.at(s, li, c)) if cv is not None else rgb is not None
            box = [float(x) for x in cb.block(s, li, c)] if cb is not None else None
            uv = None
            if uv_t is not None and slot < N and c < (uv_t.shape[-2] if len(uv_t.shape) >= 2 else 0):
                blk = uv_t.block(li, slot)
                uv = [float(blk[c * 2]), float(blk[c * 2 + 1])]
            marker = None
            if valid and box and uv and box[2] > box[0] and box[3] > box[1]:
                marker = [(uv[0] - box[0]) / (box[2] - box[0]), (uv[1] - box[1]) / (box[3] - box[1])]
            png = None
            if valid and rgb is not None and crops:
                o = rgb.offset(s, li, c)
                png = png_data_url(encode_crop(rgb.data[o:o + R * R * 3], R))
            L_out["cameras"].append({"camera": c, "camera_id": cams[c] if c < len(cams) else f"cam{c}", "valid": valid,
                                     "box": box if valid else None, "uv": uv if valid else None, "marker": marker,
                                     "png": png, "R": R})
        # ---- feature-norm patches
        fn, fsc, fcv, fva = T["p.fm.norm"], T["p.fm.scale"], T["p.fm.center_val"], T["p.fm.valid"]
        if fn is not None:
            M, r = fn.shape[2], fn.shape[3]
            for m in range(M):
                q = fn.block(s, li, m)
                lo, hi = (float(x) for x in fsc.block(s, li, m)) if fsc is not None else (0.0, 255.0)
                cvv = _finite(float(fcv.at(s, li, m))) if fcv is not None else None
                valid = bool(fva.at(s, li, m)) if fva is not None else cvv is not None if fcv is not None else hi > lo
                if not (math.isfinite(lo) and math.isfinite(hi)):
                    valid, lo, hi = False, 0.0, 0.0
                fmeta = fms[m] if m < len(fms) and len(fms) == M else {}
                vals = [lo + x / 255.0 * (hi - lo) for x in q] if valid else None
                L_out["maps"].append({"map": m, "map_id": fmeta.get("id", f"map{m}"), "kind": fmeta.get("kind"),
                                      "sensor": fmeta.get("sensor"), "valid": valid, "r": r,
                                      "grid": [vals[i * r:(i + 1) * r] for i in range(r)] if vals else None,
                                      "scale": [lo, hi], "center_val": cvv})
        # ---- lidar BEV window
        lt = T["p.bev.lidar"]
        if lt is not None and md.get("lidar_sensors") != []:   # [] = the model has no lidar (all-zero window)
            r = lt.shape[2]
            g = list(lt.block(s, li))
            L_out["lidar"] = {"r": r, "cell_m": bev_m / r, "bev_m": bev_m, "grid": [g[i * r:(i + 1) * r] for i in range(r)],
                              "max": max(g) if g else 0, "total": sum(g), "occupied": sum(1 for x in g if x > 0)}
        # ---- radar window
        rt, rn = T["p.bev.radar"], T["p.bev.radar_n"]
        if rt is not None and md.get("radar_sensors") != []:
            K, F = rt.shape[2], rt.shape[3]
            n = int(rn.at(s, li)) if rn is not None else K
            n = max(0, min(K, n))
            names = fields if fields and len(fields) == F else [f"f{i}" for i in range(F)]
            blk = rt.block(s, li)
            tags = tag_t.block(s, li) if tag_t is not None else None
            pts = []
            for k in range(n):
                row = blk[k * F:(k + 1) * F]
                p = {nm: _finite(float(v)) for nm, v in zip(names, row, strict=False)}
                x, y = p.get("x"), p.get("y")
                if rel:
                    p["dx"], p["dy"] = x, y
                elif sp is not None and x is not None and y is not None:
                    p["dx"], p["dy"] = x - sp[0], y - sp[1]
                if tags is not None:
                    p["tag"] = int(tags[k])
                    p["tag_name"] = tag_names.get(str(int(tags[k])))
                pts.append(p)
            L_out["radar"] = {"n": n, "K": K, "fields": names, "points": pts, "bev_m": bev_m}
        out_layers.append(L_out)
    fr = run.frame(seq, index)
    d = next((x for x in fr["detections"] if x["query"] == slot), None)
    return {**base, "available": True, "row": s, "layers": out_layers, "num_layers": L,
            "detection": {"id": d["id"], "score": d["score"], "cls": d["cls"]} if d else None,
            "tensors": [k for k, v in T.items() if v is not None] + (["synthetic.p.bev.radar_tag"] if tag_t is not None else []),
            "summary": summarize(out_layers)}


def summarize(layers: list[dict]) -> list[dict]:
    """Per layer: what each sensor saw (counts), the strongest map and its centre value."""
    out = []
    for L in layers:
        maps = [m for m in L["maps"] if m["valid"] and m["center_val"] is not None]
        best = max(maps, key=lambda m: m["center_val"]) if maps else None
        out.append({"layer": L["layer"], "cameras_valid": sum(1 for c in L["cameras"] if c["valid"]),
                    "lidar_points": L["lidar"]["total"] if L["lidar"] else None,
                    "radar_points": L["radar"]["n"] if L["radar"] else None,
                    "strongest_map": best["map_id"] if best else None,
                    "strongest_value": best["center_val"] if best else None})
    return out


def crop_png(run, seq: str, index: int, slot: int, layer: int, cam: int) -> bytes:
    run.check_frame(seq, index)
    ts, rgb = run.tensor(seq, index, "p.slots"), run.tensor(seq, index, "p.cam.rgb")
    if ts is None or rgb is None:
        raise NotFound("no camera crops in this frame")
    slots = [int(x) for x in ts.data]
    if slot not in slots:
        raise NotFound(f"slot {slot} has no patches in this frame")
    s = slots.index(slot)
    if not 0 <= layer < rgb.shape[1] or not 0 <= cam < rgb.shape[2]:
        raise BadRequest(f"layer must be in [0, {rgb.shape[1]}) and camera in [0, {rgb.shape[2]})")
    R = rgb.shape[3]
    o = rgb.offset(s, layer, cam)
    return encode_crop(rgb.data[o:o + R * R * 3], R)


def capabilities(run) -> dict:
    captured, frames_probed, n_slots = False, 0, 0
    for seq, idxs in run.seq_frames.items():
        for i in idxs[: min(len(idxs), 40)]:
            frames_probed += 1
            t = run.tensor(seq, i, "p.slots")
            if t is not None:
                captured = True
                n_slots = len(t.data)
                break
        if captured:
            break
    return {"run": run.key, "declared": declared(run), "captured": captured, "frames_probed": frames_probed,
            "example_slots": n_slots, "meta": meta(run), "missing": None if captured else MISSING}
