"""Radar field check on a local Loomy folder: point cap, velocity origin, and what the unloaded quality fields predict.

Read-only and CPU only. Prints aggregates, never names, positions of sensors, or single points.

    PYTHONPATH=modules/sensor_state/src:modules/sensor_state_loomy/src \
        python docs/model_improvement/scripts/radar_field_check.py <loomy folder> [--split train]

Method (results and limits: ../07_radar_field_check.md)
- Velocity origin: ``v_over_ground - v_raw`` must equal ``v_sensor . u``. The sensor position (x, y) that makes u fit best is
  searched per radar; the residual is compared with u taken from the vehicle origin.
- Angle error: for a standing point, an azimuth error e gives a false over-ground speed of about ``v_ego * sin(azimuth) * e``.
  The robust spread of ``v_over_ground / (v_ego * |sin(azimuth)|)`` over points outside all labelled boxes is therefore an
  estimate of the angle error. It needs driving straight. Unlabelled moving objects can enter; ``--speed-cut`` limits them.
"""

from __future__ import annotations

import argparse
import itertools
from typing import Any

import numpy as np
from sensor_state.core.spec import LinkConfig
from sensor_state_loomy import pcd
from sensor_state_loomy.reader import LoomyReader

CAP = 100_000  # ALLIANCE_MAX_NUM_RADAR_POINTS of the reference
FIVE_R = {"gen5": (10, 183, 184, 185, 186), "gen7": (180, 183, 184, 185, 186)}  # inference: front + 4 corners
BINS = np.arange(0, 257, 32)


def spread(a: np.ndarray, least: int = 30) -> float:
    return float(1.4826 * np.median(np.abs(a - np.median(a)))) if len(a) >= least else float("nan")


def residual(xy: np.ndarray, d: np.ndarray, frame: np.ndarray, p: np.ndarray) -> np.ndarray:
    """Residual of d = v_sensor(frame) . u, u from position p, with a free velocity per frame."""
    rel = xy - p
    u = rel / np.linalg.norm(rel, axis=1)[:, None]
    a = np.zeros((len(d), 2 * (int(frame.max()) + 1)))
    rows = np.arange(len(d))
    a[rows, 2 * frame], a[rows, 2 * frame + 1] = u[:, 0], u[:, 1]
    return d - a @ np.linalg.lstsq(a, d, rcond=None)[0]


def fit_position(xy: np.ndarray, d: np.ndarray, frame: np.ndarray) -> np.ndarray:
    def cost(p: tuple[float, float]) -> float:
        return spread(residual(xy, d, frame, np.array(p)))

    best = min((cost((x, y)), (x, y)) for x in np.arange(-2, 5.01, 0.5) for y in np.arange(-1.5, 1.51, 0.5))
    step = 0.25
    while step > 0.02:
        near = min((cost((best[1][0] + i * step, best[1][1] + j * step)), (best[1][0] + i * step, best[1][1] + j * step))
                   for i in (-1, 0, 1) for j in (-1, 0, 1))
        if near[0] < best[0]:
            best = near
        else:
            step /= 2
    return np.array(best[1])


def in_boxes(x: np.ndarray, y: np.ndarray, boxes: list[Any], margin: float = 1.0) -> np.ndarray:
    hit = np.zeros(len(x), bool)
    for b in boxes:
        dx, dy, c, s = x - b.center[0], y - b.center[1], np.cos(b.yaw_rad), np.sin(b.yaw_rad)
        hit |= (np.abs(c * dx + s * dy) <= b.size[0] / 2 + margin) & (np.abs(-s * dx + c * dy) <= b.size[1] / 2 + margin)
    return hit


def radar_cloud(frame: Any) -> Any:
    sample = frame.samples["radar"]
    if sample is None:
        raise SystemExit("a frame has no radar points: this check needs radar in every frame")
    return sample["point_cloud"]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("data")
    ap.add_argument("--split", default="train")
    ap.add_argument("--speed-cut", type=float, default=2.5, help="ignore outside points faster than this [m/s]")
    a = ap.parse_args()
    reader = LoomyReader(a.data, a.split, LinkConfig())
    for number, key in enumerate(r.recording_key for r in reader.recordings()):
        rec = reader._load(key)
        gen = "gen7" if "radar_combined_gen7" in rec.row["streams_info"] else "gen5"
        clouds = [pcd.read_pcd(str(reader._cat.datum_path(radar_cloud(f)))).columns for f in rec.frames]
        n = np.array([len(c["x"]) for c in clouds])
        cut = {int(v) for c in clouds if len(c["x"]) > CAP for v in np.unique(c["device_role"][CAP:])}
        print(f"\n== recording {number} ({gen}): {len(clouds)} frames, points {n.min()}..{n.max()}, frames over the cap "
              f"{(n > CAP).sum()}, sensors hit by the cap {sorted(cut)}, of them in 5R {sorted(cut & set(FIVE_R[gen]))}")
        z = np.concatenate([c["z"] for c in clouds])
        print(f"   z: {np.percentile(z, [5, 25, 50, 75, 95]).round(1)} m, |z| > 15 m: {(np.abs(z) > 15).mean():.1%}")
        cols: dict[str, list[np.ndarray]] = {k: [] for k in ("v", "arm", "az_q", "el_q", "dv_q", "snr", "r", "role", "frame")}
        for role in FIVE_R[gen]:
            parts = []
            for i, c in enumerate(clouds):
                m = c["device_role"] == role
                m &= c["delta_t"] == c["delta_t"][m].max()  # newest scan only: the ego pose fits best
                parts.append((i, {k: v[m].astype(float) for k, v in c.items()}))
            xy = np.concatenate([np.stack([p["x"], p["y"]], 1) for _, p in parts])
            d = np.concatenate([p["radial_velocity_over_ground"] - p["radial_velocity"] for _, p in parts])
            frame = np.concatenate([np.full(len(p["x"]), i) for i, p in parts])
            dist = np.linalg.norm(xy, axis=1)
            ok = (np.abs(d) < 25) & (dist > 2) & (dist < 60)  # |d| < 25: no ambiguity jumps
            pos = fit_position(xy[ok], d[ok], frame[ok])
            near = dist[ok] < 15
            fit, org = (residual(xy[ok], d[ok], frame[ok], p)[near] for p in (pos, np.zeros(2)))
            print(f"   radar {role}: compensation residual < 15 m: line of sight from the sensor {spread(fit):.3f} m/s, "
                  f"from the vehicle origin {spread(org):.3f} m/s")
            for i, p in parts:
                f = rec.frames[i]
                dx, dy = p["x"] - pos[0], p["y"] - pos[1]
                r = np.hypot(dx, dy)
                keep = (r > 3) & (r < 100) & ~in_boxes(p["x"], p["y"], reader.labels(key, i))
                ego = reader._ego(f.samples["ego"])
                assert ego is not None
                values = {"v": p["radial_velocity_over_ground"], "arm": ego.speed_m_s * np.abs(dy) / r, "r": r,
                          "az_q": p["azimuth_angle_quality"], "el_q": p["elevation_angle_quality"],
                          "dv_q": p["radial_distance_and_velocity_quality"], "snr": p["signal_to_noise_ratio"],
                          "role": np.full(len(r), role), "frame": np.full(len(r), i)}
                for k, v in values.items():
                    cols[k].append(v[keep])
        t = {k: np.concatenate(v) for k, v in cols.items()}
        slow = np.abs(t["v"]) < a.speed_cut
        side = slow & (t["arm"] > 4)

        def angle(m: np.ndarray, side: np.ndarray = side, t: dict[str, np.ndarray] = t) -> float:
            q = m & side
            return float(np.degrees(spread(t["v"][q] / t["arm"][q])))

        print("   azimuth quality | points | angle error deg (min..max over frames) | share |v_og| 0.5..cut among slow points")
        for lo, hi in itertools.pairwise(BINS):
            m = (t["az_q"] >= lo) & (t["az_q"] < hi)
            per = [angle(m & (t["frame"] == i)) for i in np.unique(t["frame"])]
            q = m & side
            print(f"   {lo:3d}..{hi - 1:3d}  {m.sum():6d}  {angle(m):5.2f} ({np.nanmin(per):.2f}..{np.nanmax(per):.2f})  "
                  f"{(np.abs(t['v'][q]) > 0.5).mean():.1%}")
        low, high = t["az_q"] < 85, t["az_q"] >= 170
        print("   control: low / high azimuth quality within")
        for name, col, edges in (("range m", "r", (3, 15, 30, 60, 100)), ("SNR dB", "snr", (6, 10, 15, 20, 60))):
            for lo, hi in itertools.pairwise(edges):
                m = (t[col] >= lo) & (t[col] < hi)
                print(f"      {name} {lo}..{hi}: {angle(m & low):.2f} / {angle(m & high):.2f} deg")
        for role in FIVE_R[gen]:
            print(f"      radar {role}: {angle((t['role'] == role) & low):.2f} / {angle((t['role'] == role) & high):.2f} deg")
        print("   other fields, lowest / highest third")
        for k in ("el_q", "dv_q", "snr"):
            lo3, hi3 = np.quantile(t[k][side], [1 / 3, 2 / 3])
            print(f"      {k}: {angle(t[k] <= lo3):.2f} / {angle(t[k] >= hi3):.2f} deg")


if __name__ == "__main__":
    main()
