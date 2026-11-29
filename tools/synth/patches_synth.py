"""Feature patches at sampled locations (W23, schema 1.4) for the synthetic generator (``--patches``).

docs/architecture/RECORDER_PATCHES_DESIGN.md section 2. For selected slots (planted explain / recorder slots first,
then the output detections above the score threshold, capped by ``max_slots``) and every layer, at the layer's
sampling point (point 0):

    p.cam.rgb / p.cam.valid / p.cam.box   crop of ``cam_px`` px of the rendered synthetic image around the projected
                                          sample point, nearest-neighbour downsampled to R x R (zeros when not valid)
    p.fm.norm / p.fm.scale / p.fm.center_val / p.fm.valid
                                          r x r neighbourhood of every feature map around the sample cell, in norm
                                          units: the stored fm.<id> map (camera, lidar) or a radar-point density
                                          (radar BEV map), with a bump so that the centre equals the sampled norm
                                          q.layer.sensor_norm (planted camera-only FPs therefore light up on an empty
                                          image); min-max scaled to u8 per patch, min/max in p.fm.scale
    p.bev.lidar                           above-ground lidar points (z > 0.25 m) per cell of a ``bev_m`` window
    p.bev.radar / p.bev.radar_n           the nearest K radar points in that window, all 10 fields (vehicle frame)
    synthetic.p.bev.radar_tag             synthetic point tags of those radar points (mirror ghost, multipath, ...)

Pure function of the frame's simulated data (no RNG), appended after all other tensors, so existing tensors keep
their bytes and offsets.
"""
from __future__ import annotations

import math

R_CROP, R_PATCH, CAM_PX, BEV_M, K_RADAR, MAX_SLOTS = 32, 9, 96, 8.0, 24, 12
SCORE_THR = 0.3
NORM_PER_U8 = {"camera": 1 / 20.0, "lidar": 1 / 20.0}
RADAR_CELL_M = 1.0
LIDAR_Z_MIN = 0.25
RADAR_FIELD_NAMES = ["x", "y", "z", "radial_velocity_over_ground", "rcs", "delta_t", "device_role", "device_model",
                     "radial_velocity", "signal_to_noise_ratio"]
NAN = float("nan")


def manifest_block(max_slots=MAX_SLOTS, lidar=True, radar=True):
    """manifest.model.patches; key names as the capture writes them (radar_k, lidar_sensors, radar_sensors), plus K.
    Like the capture, every p.* tensor is written; lidar_sensors / radar_sensors = [] marks a sensor the model lacks."""
    return {"R": R_CROP, "r": R_PATCH, "cam_px": CAM_PX, "bev_m": BEV_M, "K": K_RADAR, "radar_k": K_RADAR,
            "lidar_sensors": ["lidar"] if lidar else [], "radar_sensors": ["radar"] if radar else [],
            "sampling_point_index": 0, "fields": list(RADAR_FIELD_NAMES),
            "radar_frame": "vehicle", "point": 0, "max_slots": max_slots,
            "bev_lidar": f"count of lidar points with z > {LIDAR_Z_MIN} m per cell (clipped to 255)",
            "bev_layout": "row i: x = sx - bev_m/2 + (i+0.5)*bev_m/r; col j: y = sy - bev_m/2 + (j+0.5)*bev_m/r",
            "fm_layout": "map-native neighbourhood of the sample cell: camera maps row = v, col = u; BEV maps row = x, col = y",
            "selection": "planted slots first, then output detections with score >= 0.3 by score, capped by max_slots",
            "synthetic": {"radar_map_cell_m": RADAR_CELL_M,
                          "note": "patches simulated by tools/synth/patches_synth.py from the synthetic images, maps and points"}}


def _bilinear(get, h, w, r, c):
    r0, c0 = math.floor(r), math.floor(c)
    fr, fc = r - r0, c - c0
    out = 0.0
    for dr, wr in ((0, 1 - fr), (1, fr)):
        for dc, wc in ((0, 1 - fc), (1, fc)):
            rr, cc = min(max(r0 + dr, 0), h - 1), min(max(c0 + dc, 0), w - 1)
            out += wr * wc * get(rr, cc)
    return out


def _quantise(raw):
    lo, hi = min(raw), max(raw)
    if hi - lo < 1e-9:
        return [0] * len(raw), [lo, hi]
    return [round((v - lo) / (hi - lo) * 255) for v in raw], [lo, hi]


class Bins:
    def __init__(self, pts, cell):
        self.cell = cell
        self.d: dict = {}
        for p in pts:
            self.d.setdefault((math.floor(p[0] / cell), math.floor(p[1] / cell)), []).append(p)

    def near(self, x, y, half):
        out = []
        c = self.cell
        for i in range(math.floor((x - half) / c), math.floor((x + half) / c) + 1):
            for j in range(math.floor((y - half) / c), math.floor((y + half) / c) + 1):
                out.extend(self.d.get((i, j), ()))
        return out


class PatchSim:
    def __init__(self, map_kinds, lmaps, cspecs, max_slots=MAX_SLOTS):
        self.map_kinds = map_kinds              # [(map_id, group)] in q.layer.sensor_norm order
        self.lidar_cell = {m: cell for m, _s, cell in lmaps}
        self.cspecs = cspecs
        self.max_slots = max_slots

    def _slots(self, V):
        sel = []
        ex, rec = V.get("explain"), V.get("recorder")
        slot_det = V["slot_det"]
        planted = []
        if ex is not None:
            planted += sorted(ex.cur)
        if "planted_slots" in V:
            planted += list(V["planted_slots"])
        elif rec is not None:
            planted += rec.planted_slots()
        for n in planted:
            if n in slot_det and n not in sel and len(sel) < self.max_slots:
                sel.append(n)
        for d in sorted(V["dets"], key=lambda d: (-d["score"], d["id"])):
            if len(sel) >= self.max_slots or d["score"] < SCORE_THR:
                break
            if d["query"] not in sel:
                sel.append(d["query"])
        return sorted(sel)   # p.slots ascending (capture contract)

    def frame_tensors(self, V):
        N, L, NP, C, M = V["N"], V["L"], V["NP"], V["C"], V["M"]
        samples, L_uv, L_valid, L_norm = V["samples"], V["L_uv"], V["L_valid"], V["L_norm"]
        img_rows, IMG_W, IMG_H, BEV = V["img_rows"], V["IMG_W"], V["IMG_H"], V["BEV"]
        fms = {name[3:]: (shape[0], shape[1], vals) for name, _dt, shape, vals in V["fm_tensors"]}
        sens = V.get("sens")
        lidar_pts = radar_pts = radar_tags = None
        if sens:
            for name, _dt, shape, vals in sens[0]:
                F = shape[1] if len(shape) > 1 else 1
                if name == "s0.lidar.points":
                    lidar_pts = [(vals[i * F], vals[i * F + 1], vals[i * F + 2]) for i in range(shape[0]) if vals[i * F + 2] > LIDAR_Z_MIN]
                elif name == "s0.radar.points":
                    radar_pts = [tuple(vals[i * F:(i + 1) * F]) for i in range(shape[0])]
                elif name == "synthetic.s0.radar.points.tag":
                    radar_tags = list(vals)
        lbins = Bins(lidar_pts, 2.0) if lidar_pts is not None else None
        rbins = Bins([(*p, radar_tags[i] if radar_tags else 0) for i, p in enumerate(radar_pts)], 2.0) if radar_pts is not None else None
        S = self._slots(V)
        R, r, half_px, half_m = R_CROP, R_PATCH, CAM_PX / 2.0, BEV_M / 2.0
        rgb, cvalid, cbox, fnorm, fscale, fcen, blid, brad, bradn, btag = [], [], [], [], [], [], [], [], [], []
        fvalid = []
        zero_crop = bytes(R * R * 3)
        zero_patch = [0] * (r * r)
        for n in S:
            for li in range(L):
                sp = samples[li][n]
                base = (li * N + n) * NP
                uvs = []
                for ci in range(C):
                    ok = L_valid[base * C + ci]
                    u, v = L_uv[(base * C + ci) * 2], L_uv[(base * C + ci) * 2 + 1]
                    uvs.append((u, v, ok))
                    rows = img_rows[ci] if img_rows else None
                    if ok and rows is not None:
                        u0, v0 = u - half_px, v - half_px
                        out = bytearray(R * R * 3)
                        k = 0
                        step = CAM_PX / R
                        for i in range(R):
                            vv = math.floor(v0 + (i + 0.5) * step)
                            row = rows[vv] if 0 <= vv < IMG_H else None
                            for j in range(R):
                                uu = math.floor(u0 + (j + 0.5) * step)
                                if row is not None and 0 <= uu < IMG_W:
                                    out[k:k + 3] = row[uu * 3:uu * 3 + 3]
                                k += 3
                        rgb.append(bytes(out))
                        cvalid.append(1)
                        cbox.extend([u0, v0, u + half_px, v + half_px])
                    else:
                        rgb.append(zero_crop)
                        cvalid.append(0)
                        cbox.extend([NAN, NAN, NAN, NAN])   # as the capture: NaN box when invalid
                # feature-map norm patches
                for mi, (map_id, group) in enumerate(self.map_kinds):
                    target = L_norm[base * M + mi]
                    raw = None
                    if group == "camera":
                        u, v, ok = uvs[mi] if mi < C else (0, 0, 0)
                        fm = fms.get(map_id)
                        if ok and fm is not None:
                            h, w, vals = fm
                            stride = self.cspecs[mi]["stride"]
                            rc, cc = v / stride - 0.5, u / stride - 0.5
                            get = lambda a, b, vals=vals, w=w: vals[a * w + b] * NORM_PER_U8["camera"]  # noqa: E731
                            raw = self._grid(get, h, w, rc, cc, target)
                    elif group == "lidar":
                        fm = fms.get(map_id)
                        cell = self.lidar_cell.get(map_id)
                        if fm is not None and cell and BEV["x"][0] <= sp[0] < BEV["x"][1] and BEV["y"][0] <= sp[1] < BEV["y"][1]:
                            h, w, vals = fm
                            rc, cc = (sp[0] - BEV["x"][0]) / cell - 0.5, (sp[1] - BEV["y"][0]) / cell - 0.5
                            get = lambda a, b, vals=vals, w=w: vals[a * w + b] * NORM_PER_U8["lidar"]  # noqa: E731
                            raw = self._grid(get, h, w, rc, cc, target)
                    elif group == "radar" and BEV["x"][0] <= sp[0] < BEV["x"][1] and BEV["y"][0] <= sp[1] < BEV["y"][1]:
                        cell = RADAR_CELL_M
                        hw = (r - 1) / 2 * cell
                        pts = rbins.near(sp[0], sp[1], hw + 2.5) if rbins is not None else []
                        raw = [1.2] * (r * r)
                        for p in pts:   # Gaussian splat (sigma 0.8 m) of every radar point within reach
                            fi, fj = (p[0] - sp[0] + hw) / cell, (p[1] - sp[1] + hw) / cell
                            for i in range(max(0, int(fi) - 3), min(r, int(fi) + 4)):
                                for j in range(max(0, int(fj) - 3), min(r, int(fj) + 4)):
                                    d2 = ((i - fi) ** 2 + (j - fj) ** 2) * cell * cell
                                    raw[i * r + j] += 1.5 * math.exp(-d2 / (2 * 0.8 ** 2))
                        raw = self._bump(raw, (r - 1) / 2, (r - 1) / 2, raw[(r // 2) * r + r // 2], target)
                    if raw is None:
                        fnorm.extend(zero_patch)
                        fscale.extend([0.0, 0.0])
                        fcen.append(NAN)
                        fvalid.append(0)
                    else:
                        q, sc = _quantise(raw)
                        fnorm.extend(q)
                        fscale.extend(sc)
                        fcen.append(target)
                        fvalid.append(1)
                # lidar BEV window (all zeros without lidar, as the capture)
                grid = [0] * (r * r)
                if lbins is not None:
                    cell = BEV_M / r
                    for p in lbins.near(sp[0], sp[1], half_m):
                        i = math.floor((p[0] - (sp[0] - half_m)) / cell)
                        j = math.floor((p[1] - (sp[1] - half_m)) / cell)
                        if 0 <= i < r and 0 <= j < r:
                            grid[i * r + j] = min(255, grid[i * r + j] + 1)
                blid.extend(grid)
                # radar window (no rows without radar)
                pts = []
                if rbins is not None:
                    pts = [p for p in rbins.near(sp[0], sp[1], half_m) if abs(p[0] - sp[0]) <= half_m and abs(p[1] - sp[1]) <= half_m]
                    pts.sort(key=lambda p: (p[0] - sp[0]) ** 2 + (p[1] - sp[1]) ** 2)
                    pts = pts[:K_RADAR]
                for p in pts:
                    brad.extend(p[:10])
                    btag.append(int(p[10]))
                brad.extend([NAN] * (10 * (K_RADAR - len(pts))))   # NaN padding, as the capture
                btag.extend([0] * (K_RADAR - len(pts)))
                bradn.append(len(pts))
        Sn = len(S)
        mn = len(self.map_kinds)
        ts = [("p.slots", "i32", [Sn], S),
              ("p.cam.rgb", "u8", [Sn, L, C, R, R, 3], b"".join(rgb)),
              ("p.cam.valid", "u8", [Sn, L, C], cvalid),
              ("p.cam.box", "f32", [Sn, L, C, 4], cbox),
              ("p.fm.norm", "u8", [Sn, L, mn, r, r], fnorm),
              ("p.fm.scale", "f32", [Sn, L, mn, 2], fscale),
              ("p.fm.center_val", "f16", [Sn, L, mn], fcen),
              ("p.fm.valid", "u8", [Sn, L, mn], fvalid)]
        ts += [("p.bev.lidar", "u8", [Sn, L, r, r], blid),
               ("p.bev.radar", "f32", [Sn, L, K_RADAR, 10], brad), ("p.bev.radar_n", "i32", [Sn, L], bradn),
               ("synthetic.p.bev.radar_tag", "u8", [Sn, L, K_RADAR], btag)]
        return ts

    def _grid(self, get, h, w, rc, cc, target):
        r = R_PATCH
        ic, jc = round(rc), round(cc)
        raw = []
        for i in range(ic - r // 2, ic - r // 2 + r):
            for j in range(jc - r // 2, jc - r // 2 + r):
                raw.append(get(min(max(i, 0), h - 1), min(max(j, 0), w - 1)))
        centre = _bilinear(get, h, w, rc, cc)
        return self._bump(raw, rc - (ic - r // 2), cc - (jc - r // 2), centre, target)

    @staticmethod
    def _bump(raw, ri, rj, centre, target, sigma=1.2):
        """Add a Gaussian bump at the fractional patch position (ri, rj) so the centre value equals ``target``."""
        a = target - centre
        r = R_PATCH
        out = []
        for i in range(r):
            for j in range(r):
                out.append(max(0.0, raw[i * r + j] + a * math.exp(-((i - ri) ** 2 + (j - rj) ** 2) / (2 * sigma ** 2))))
        return out
