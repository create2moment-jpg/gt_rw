"""Compare the distributions of a synthetic bundle with a real one (realism check of the scale profiles).

    .venv\\Scripts\\python.exe -I -B tools\\synth\\compare_to_real.py artifacts\\runs\\synth_real artifacts\\runs\\real_dyo_gt_tiny_test

Prints one table (metric | synthetic | real | delta | rel %): points per frame, lidar range / height / intensity,
per-box lidar and radar point counts by range, radar RCS / SNR / Doppler / quality per generation, image sizes,
boxes per frame, classes, ego motion. Output goes to stdout only (real-data statistics never go into files or git).
Works for any two bundles with schema-1.2 sensor points (e.g. two synthetic runs in the tests).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
from typing import Any

import numpy as np

DT = {"f32": np.float32, "f16": np.float16, "u8": np.uint8, "i32": np.int32}
R_BINS = [(0, 30), (30, 60), (60, 100), (100, 1e9)]
INT_BINS = [0, 5, 10, 20, 30, 50, 80, 120, 200, 256]
PCTS = (5, 25, 50, 75, 95)


def load_frame(run: str, seq: str, i: int) -> tuple[dict, dict[str, np.ndarray]]:
    with open(os.path.join(run, "frames", seq, f"{i:06d}.json"), encoding="utf-8") as f:
        fr = json.load(f)
    with open(os.path.join(run, "tensors", seq, f"{i:06d}.idx.json"), encoding="utf-8") as f:
        idx = json.load(f)
    with open(os.path.join(run, "tensors", seq, f"{i:06d}.bin"), "rb") as f:
        raw = f.read()
    out = {}
    for k, v in idx["tensors"].items():
        if k.startswith("s0."):
            out[k] = np.frombuffer(raw, DT[v["dtype"]], count=int(np.prod(v["shape"])), offset=v["offset"]) \
                .reshape(v["shape"]).astype(np.float64)
    return fr, out


def in_box(P: np.ndarray, g: dict, margin: float = 0.0) -> np.ndarray:
    c, s = math.cos(g["yaw"]), math.sin(g["yaw"])
    dx, dy = P[:, 0] - g["center"][0], P[:, 1] - g["center"][1]
    lx, ly = c * dx + s * dy, -s * dx + c * dy
    return ((np.abs(lx) <= g["size"][0] / 2 + margin) & (np.abs(ly) <= g["size"][1] / 2 + margin)
            & (np.abs(P[:, 2] - g["center"][2]) <= g["size"][2] / 2 + margin))


def collect(run: str, max_frames: int) -> dict[str, Any]:
    with open(os.path.join(run, "manifest.json"), encoding="utf-8") as f:
        m = json.load(f)
    sensors = {s["id"]: s for s in m["model"].get("sensors", [])}
    lid_fields = [f["name"] if isinstance(f, dict) else f for f in sensors.get("lidar", {}).get("fields", [])]
    rad_fields = [f["name"] if isinstance(f, dict) else f for f in sensors.get("radar", {}).get("fields", [])]
    mount = sensors.get("lidar", {}).get("mount", [0.0, 0.0, 0.0])
    classes = m["model"]["classes"]
    A: dict[str, Any] = {"lidar_n": [], "lidar_r": [], "lidar_z": [], "lidar_i": [], "box_l": [], "box_r": [],
                         "boxes": [], "ign": [], "cls": {}, "speed": [], "yaw_rate": [], "img": {}, "radar": {},
                         "frames": 0, "classes": classes}
    rng = np.random.default_rng(0)
    for seq in m["sequences"]:
        n = len(seq["frames"])
        pick = range(n) if n <= max_frames else np.linspace(0, n - 1, max_frames).round().astype(int)
        for i in pick:
            fr, T = load_frame(run, seq["id"], int(i))
            A["frames"] += 1
            gts = [g for g in fr["gt"] if not g["ignore"]]
            A["boxes"].append(len(gts))
            A["ign"].append(sum(1 for g in fr["gt"] if g["ignore"]))
            for g in gts:
                name = classes[g["cls"]] if g["cls"] < len(classes) else str(g["cls"])
                A["cls"][name] = A["cls"].get(name, 0) + 1
            em = fr.get("ego_motion") or {}
            if em:
                A["speed"].append(float(em.get("speed") or math.hypot(*em["velocity"][:2])))
                A["yaw_rate"].append(abs(float(em.get("yaw_rate") or 0.0)))
            for c in fr["cameras"]:
                if c.get("image"):
                    p = os.path.join(run, c["image"])
                    if os.path.isfile(p):
                        e = A["img"].setdefault(c["id"], {"size": tuple(c["image_size"]), "bytes": [],
                                                          "fmt": os.path.splitext(p)[1]})
                        e["bytes"].append(os.path.getsize(p))
            L = T.get("s0.lidar.points")
            if L is not None and len(lid_fields) >= 4:
                A["lidar_n"].append(len(L))
                sub = L if len(L) <= 60000 else L[rng.choice(len(L), 60000, replace=False)]
                A["lidar_r"].append(np.sqrt((sub[:, 0] - mount[0]) ** 2 + (sub[:, 1] - mount[1]) ** 2
                                            + (sub[:, 2] - mount[2]) ** 2))
                A["lidar_z"].append(sub[:, 2])
                A["lidar_i"].append(sub[:, lid_fields.index("intensity")])
                for g in gts:
                    A["box_l"].append((math.hypot(*g["center"][:2]), int(in_box(L, g).sum())))
            R = T.get("s0.radar.points")
            if R is not None and len(R) and rad_fields:
                col = {f: R[:, j] for j, f in enumerate(rad_fields)}
                gen = f"gen{int(np.nanmedian(col['device_model']))}" if "device_model" in col else "radar"
                e = A["radar"].setdefault(gen, {"n": [], "cols": {}, "box": [], "dt": set(), "roles": set()})
                e["n"].append(len(R))
                sel = R if len(R) <= 30000 else R[rng.choice(len(R), 30000, replace=False)]
                for j, f in enumerate(rad_fields):
                    e["cols"].setdefault(f, []).append(sel[:, j])
                if "delta_t" in col:
                    e["dt"].update(np.round(col["delta_t"], 3).tolist())
                if "device_role" in col:
                    e["roles"].update(np.unique(col["device_role"]).tolist())
                for g in gts:
                    e["box"].append((math.hypot(*g["center"][:2]), int(in_box(R, g, 0.5).sum())))
    return A


def pct(a: list | np.ndarray, q: float) -> float:
    a = np.concatenate(a) if isinstance(a, list) and a and isinstance(a[0], np.ndarray) else np.asarray(a, float)
    a = a[np.isfinite(a)]
    return float(np.percentile(a, q)) if len(a) else float("nan")


def metrics(A: dict[str, Any]) -> dict[str, float]:
    out: dict[str, float] = {"frames sampled": A["frames"]}
    out["boxes / frame (mean)"] = float(np.mean(A["boxes"])) if A["boxes"] else float("nan")
    out["ignore boxes / frame"] = float(np.mean(A["ign"])) if A["ign"] else float("nan")
    tot = sum(A["cls"].values()) or 1
    for k in sorted(A["cls"]):
        out[f"class share {k}"] = A["cls"][k] / tot
    if A["speed"]:
        out["ego speed mean m/s"] = float(np.mean(A["speed"]))
        out["|yaw rate| max rad/s"] = float(np.max(A["yaw_rate"]))
    if A["lidar_n"]:
        out["lidar points / frame mean"] = float(np.mean(A["lidar_n"]))
        out["lidar points / frame min"] = float(np.min(A["lidar_n"]))
        out["lidar points / frame max"] = float(np.max(A["lidar_n"]))
        for q in PCTS:
            out[f"lidar range p{q} m"] = pct(A["lidar_r"], q)
        for q in PCTS:
            out[f"lidar z p{q} m"] = pct(A["lidar_z"], q)
        z = np.concatenate(A["lidar_z"])
        out["lidar share z < 0.3 m (ground)"] = float(np.mean(z < 0.3))
        for q in PCTS:
            out[f"lidar intensity p{q}"] = pct(A["lidar_i"], q)
        it = np.concatenate(A["lidar_i"])
        h = np.histogram(it, bins=INT_BINS)[0] / max(len(it), 1)
        for j in range(len(h)):
            out[f"lidar intensity share {INT_BINS[j]}-{INT_BINS[j + 1]}"] = float(h[j])
        for a, b in R_BINS:
            v = [n for r, n in A["box_l"] if a <= r < b]
            out[f"lidar pts/box median {a}-{b if b < 1e9 else 'inf'} m"] = float(np.median(v)) if v else float("nan")
        out["boxes with >= 1 lidar point"] = float(np.mean([n > 0 for _, n in A["box_l"]])) if A["box_l"] else float("nan")
    for gen in sorted(A["radar"]):
        e = A["radar"][gen]
        p = f"radar {gen} "
        out[p + "points / frame mean"] = float(np.mean(e["n"]))
        out[p + "devices"] = len(e["roles"])
        out[p + "distinct delta_t"] = len(e["dt"])
        c = e["cols"]
        rr = [np.hypot(x, y) for x, y in zip(c["x"], c["y"], strict=True)]
        for q in PCTS:
            out[p + f"range p{q} m"] = pct(rr, q)
        for f, short in (("z", "z"), ("rcs", "rcs"), ("signal_to_noise_ratio", "snr"),
                         ("radial_velocity_over_ground", "v_r_og"), ("radial_velocity", "v_r"),
                         ("azimuth_angle_quality", "az quality"), ("elevation_angle_quality", "el quality"),
                         ("radial_distance_and_velocity_quality", "rdv quality")):
            if f in c:
                for q in PCTS:
                    out[p + f"{short} p{q}"] = pct(c[f], q)
        if "radial_velocity_over_ground" in c:
            v = np.concatenate(c["radial_velocity_over_ground"])
            out[p + "share |v_r_og| < 0.3 m/s"] = float(np.mean(np.abs(v) < 0.3))
        for a, b in R_BINS:
            v = [n for r, n in e["box"] if a <= r < b]
            out[p + f"pts/box median {a}-{b if b < 1e9 else 'inf'} m"] = float(np.median(v)) if v else float("nan")
    for cid in sorted(A["img"]):
        e = A["img"][cid]
        out[f"image {cid} pixels (W x H, million)"] = e["size"][0] * e["size"][1] / 1e6
        out[f"image {cid} kB / image (png or jpeg)"] = float(np.mean(e["bytes"])) / 1024
    return out


def fmt(v: float) -> str:
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return "-"
    a = abs(v)
    if a >= 1000:
        return f"{v:,.0f}"
    if a >= 10:
        return f"{v:.1f}"
    return f"{v:.3f}"


def table(syn: dict[str, float], real: dict[str, float]) -> list[str]:
    keys = list(dict.fromkeys([*syn, *real]))
    w = max(len(k) for k in keys) + 2
    lines = [f"{'metric':<{w}}{'synthetic':>14}{'real':>14}{'delta':>14}{'rel %':>9}", "-" * (w + 51)]
    for k in keys:
        s, r = syn.get(k, float("nan")), real.get(k, float("nan"))
        d = s - r if not (math.isnan(s) or math.isnan(r)) else float("nan")
        rel = f"{100 * d / abs(r):+.0f}" if not math.isnan(d) and abs(r) > 1e-9 else "-"
        lines.append(f"{k:<{w}}{fmt(s):>14}{fmt(r):>14}{fmt(d):>14}{rel:>9}")
    return lines


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("synthetic", help="synthetic run directory")
    ap.add_argument("real", help="real run directory (e.g. artifacts/runs/real_dyo_gt_tiny_test)")
    ap.add_argument("--max-frames", type=int, default=10, help="frames sampled per sequence (evenly spaced)")
    a = ap.parse_args(argv)
    for p in (a.synthetic, a.real):
        if not os.path.isfile(os.path.join(p, "manifest.json")):
            print(f"no manifest.json in {p}", file=sys.stderr)
            return 2
    syn = metrics(collect(a.synthetic, a.max_frames))
    real = metrics(collect(a.real, a.max_frames))
    print(f"synthetic: {a.synthetic}\nreal:      {a.real}\n")
    print("\n".join(table(syn, real)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
