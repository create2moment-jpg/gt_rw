"""Road-following synthetic world for the scale profiles (stdlib only, deterministic per seed and sequence).

A random road (straights, gentle curves, 90-degree intersection turns) is integrated as a polyline. The ego drives
in the right lane with a speed profile limited by the lateral acceleration in curves (so tight turns give fast yaw,
about 0.4-0.5 rad/s). Traffic, parked cars, pedestrians and cyclists move along the road; a share of them are
ignore regions (moving IgnoreArea boxes, as in the real auto labels). Static structure (buildings, trees, poles,
signs, curbs, guard rails) is placed beside the road and returned as world-frame OBBs for the sensor simulation.

Scene dict (as make_synthetic_run.make_scene, plus extras):
  poses [(x, y, yaw, speed)], objects [Obj] (GT), ignores [Obj] (ignore regions), ignore (unused legacy key),
  statics [dict], lanes, path (Path), ego_s [s per frame], yaw_rates [rad/s per frame], kind.
"""
from __future__ import annotations

import math
import random
from typing import Any

LANE_W = 3.5
DS = 0.5          # path sample spacing (m)
S_BACK = 320.0    # road before the start (m)
S_AHEAD = 420.0   # road beyond the last ego position (m)
STATE_WINDOW = 450.0   # object states are kept while |s_obj - s_ego| < this (bounded memory for long runs)

# box sizes (l, w, h) per internal class 0 car, 1 truck, 2 pedestrian, 3 cyclist (+ van)
CAR = (4.1, 1.8, 1.55)
VAN = (4.7, 2.05, 2.0)
PED = (0.75, 0.65, 1.72)
CYC = (1.8, 0.65, 1.7)


class Obj:
    """Same interface as make_synthetic_run.Obj (id, cls, size, states, birth, death, manual)."""

    def __init__(self, oid: int, cls: int, size: tuple[float, float, float], manual: bool, kind: str, sub: str):
        self.id, self.cls, self.size, self.manual = oid, cls, size, manual
        self.base = size
        self.kind, self.sub = kind, sub
        self.ignore = False
        self.states: dict[int, tuple[float, float, float, float, float]] = {}
        self.birth, self.death = 0, 0
        self.refl = 20.0
        self.x = self.y = self.vx = self.vy = self.yaw = 0.0


class Path:
    """Centre line sampled every DS metres from s = s0."""

    def __init__(self, s0: float, xs: list[float], ys: list[float], hs: list[float], ks: list[float]):
        self.s0, self.xs, self.ys, self.hs, self.ks = s0, xs, ys, hs, ks
        self.s1 = s0 + (len(xs) - 1) * DS

    def at(self, s: float) -> tuple[float, float, float, float]:
        f = (s - self.s0) / DS
        i = max(0, min(len(self.xs) - 2, math.floor(f)))
        a = f - i
        dh = math.atan2(math.sin(self.hs[i + 1] - self.hs[i]), math.cos(self.hs[i + 1] - self.hs[i]))
        return (self.xs[i] + a * (self.xs[i + 1] - self.xs[i]), self.ys[i] + a * (self.ys[i + 1] - self.ys[i]),
                self.hs[i] + a * dh, self.ks[i])

    def point(self, s: float, d: float) -> tuple[float, float, float]:
        """World (x, y) of arc length s and lateral offset d (left positive) and the heading."""
        x, y, h, _ = self.at(s)
        return x - d * math.sin(h), y + d * math.cos(h), h


def _pick(table: Any, kind: str, default: float = 0.0) -> float:
    if isinstance(table, dict):
        return float(table.get(kind, default))
    return float(table)


def make_path(rng: random.Random, length: float, turns: bool, sharp_p: float) -> Path:
    segs: list[tuple[float, float]] = [(S_BACK, 0.0)]      # (length, curvature)
    total = S_BACK
    first = True
    while total < S_BACK + length:
        ln = rng.uniform(5.0, 120.0) if first else rng.uniform(80.0, 250.0)   # short sequences meet curves too
        first = False
        segs.append((ln, 0.0))
        total += ln
        if not turns:
            continue
        side = rng.choice([-1.0, 1.0])
        if rng.random() < sharp_p:
            r, ang = rng.uniform(12.0, 25.0), math.pi / 2
        else:
            r, ang = rng.uniform(150.0, 600.0), math.radians(rng.uniform(10.0, 40.0))
        segs.append((r * ang, side / r))
        total += r * ang
    xs, ys, hs, ks = [0.0], [0.0], [0.0], []
    x = y = h = 0.0
    for ln, k in segs:
        for _ in range(max(1, round(ln / DS))):
            ks.append(k)
            h += k * DS / 2
            x += math.cos(h) * DS
            y += math.sin(h) * DS
            h += k * DS / 2
            xs.append(x)
            ys.append(y)
            hs.append(h)
    ks.append(0.0)
    return Path(-S_BACK, xs, ys, hs, ks)


def ego_motion(rng: random.Random, path: Path, n_frames: int, dt: float, speed: list[float], max_lat: float,
               d_ego: float) -> tuple[list[float], list[float], list[float]]:
    """Arc length, speed and yaw rate of the ego per frame (curvature-limited speed with braking look-ahead)."""
    n = len(path.ks)
    vmax = speed[1]
    va = [min(vmax, math.sqrt(max_lat / max(abs(k), 1e-6))) for k in path.ks]
    brake = 1.8
    for i in range(n - 2, -1, -1):          # backward pass: brake in time for the next curve
        va[i] = min(va[i], math.sqrt(va[i + 1] ** 2 + 2 * brake * DS))
    s, v = 0.0, rng.uniform(*speed)
    cruise = v
    sub = max(1, math.ceil(dt / 0.05))
    h = dt / sub
    out_s, out_v, out_w = [], [], []
    next_change = rng.uniform(8.0, 20.0)
    clock = 0.0
    for _ in range(n_frames):
        _, _, _, k = path.at(s)
        out_s.append(s)
        out_v.append(v)
        out_w.append(v * k)
        for _ in range(sub):
            clock += h
            if clock >= next_change:
                cruise = rng.uniform(*speed)
                next_change = clock + rng.uniform(8.0, 20.0)
            i = max(0, min(n - 1, int((s - path.s0) / DS)))
            target = min(cruise, va[i])
            v = min(target, v + 1.2 * h) if v < target else max(target, v - brake * h)
            s += v * h
    return out_s, out_v, out_w


def _clear_of_road(path: Path, s: float, cx: float, cy: float, ln: float, w: float, yaw: float,
                   clearance: float) -> bool:
    """True if the footprint's corners, edge midpoints and centre keep ``clearance`` from the centre line near s
    (on the inner side of a tight turn the road comes back towards a building)."""
    c, sn = math.cos(yaw), math.sin(yaw)
    probes = [(cx + c * a * ln / 2 - sn * b * w / 2, cy + sn * a * ln / 2 + c * b * w / 2)
              for a in (-1, 0, 1) for b in (-1, 0, 1)]
    reach = int(math.hypot(ln, w) / 2 + 60.0) // 2
    for k in range(-reach, reach + 1):
        x, y, _, _ = path.at(s + 2.0 * k)
        for px, py in probes:
            if math.hypot(x - px, y - py) < clearance:
                return False
    return True


def _obb(cx, cy, ln, w, yaw, z0, z1, tag, refl, kind, s):
    return {"cx": cx, "cy": cy, "l": ln, "w": w, "yaw": yaw, "z0": z0, "z1": z1, "tag": tag, "refl": refl,
            "kind": kind, "s": s}


def make_statics(rng: random.Random, path: Path, kind: str, lanes: int, cfg: dict) -> list[dict]:
    """Buildings, trees, poles, signs, curbs and guard rails along the road (world frame)."""
    road = lanes * LANE_W
    out: list[dict] = []
    sc = cfg
    bdens = _pick(sc["building_density"], kind)
    tdens = _pick(sc["tree_density"], kind)
    s_lo, s_hi = path.s0 + 5.0, path.s1 - 5.0

    def put(s, d, ln, w, z0, z1, tag, refl, k, check=True, clear=0.5):
        x, y, h = path.point(s, d)
        if check and not _clear_of_road(path, s, x, y, ln, w, h, road + clear):
            return
        out.append(_obb(x, y, ln, w, h, z0, z1, tag, refl, k, s))

    for side in (-1.0, 1.0):
        # buildings
        s = s_lo
        while s < s_hi and bdens > 0:
            if rng.random() < bdens:
                ln = rng.uniform(12.0, 40.0)
                dep = rng.uniform(8.0, 18.0) if kind == "urban" else rng.uniform(8.0, 12.0)
                hgt = rng.uniform(8.0, 25.0) if kind == "urban" else rng.uniform(5.0, 9.0)
                set_back = road + 4.5 + rng.uniform(2.0, 10.0 if kind == "urban" else 16.0)
                put(s + ln / 2, side * (set_back + dep / 2), ln, dep, 0.0, hgt, 11, rng.uniform(8.0, 40.0), "solid")
                if rng.random() < 0.3:   # hedge / bushes in front
                    put(s + ln / 2, side * (set_back - 0.6), ln * 0.8, 1.0, 0.0, rng.uniform(0.6, 1.4), 15,
                        rng.uniform(5.0, 15.0), "veg")
                s += ln + rng.uniform(2.0, 8.0)
            else:
                s += rng.uniform(10.0, 30.0)
        # trees on the verge
        s = s_lo + rng.uniform(0.0, 10.0)
        while s < s_hi and tdens > 0:
            if rng.random() < tdens:
                d = side * (road + (rng.uniform(1.6, 2.6) if kind != "highway" else rng.uniform(4.0, 12.0)))
                r = rng.uniform(1.5, 3.0)
                z0 = rng.uniform(1.8, 3.0)
                put(s, d, 2 * r, 2 * r, z0, z0 + rng.uniform(3.0, 7.0), 15, rng.uniform(6.0, 18.0), "veg",
                    clear=-1.5)   # canopies may overhang the road edge
                put(s, d, 0.35, 0.35, 0.0, z0, 15, 15.0, "solid", clear=0.3)
            s += rng.uniform(8.0, 18.0)
        # poles (street lights) and signs with retro-reflective plates
        s = s_lo + rng.uniform(0.0, 30.0)
        while s < s_hi:
            d = side * (road + 0.8)
            put(s, d, 0.25, 0.25, 0.0, rng.uniform(6.0, 9.0), 12, 30.0, "solid")
            if rng.random() < 0.15:
                z0 = rng.uniform(1.8, 2.4)
                put(s + 1.0, d, 0.08, 0.8, z0, z0 + 0.8, 10, 255.0, "retro")
                put(s + 1.04, d, 0.08, 0.08, 0.0, z0, 12, 30.0, "solid")
            s += rng.uniform(28.0, 42.0)
        if kind == "highway":       # guard rails
            s = s_lo
            while s < s_hi:
                put(s + 10.0, side * (road + 1.0), 20.0, 0.25, 0.45, 0.8, 2, 45.0, "solid", check=False)
                s += 20.0
        else:                       # sidewalks (raised 15 cm)
            s = s_lo
            while s < s_hi:
                put(s + 10.0, side * (road + 2.25), 20.0, 4.0, 0.0, 0.15, 16, 10.0, "curb", check=False)
                s += 20.0
    if kind == "highway":           # median barrier
        s = s_lo
        while s < s_hi:
            put(s + 10.0, 0.0, 20.0, 0.5, 0.0, 0.9, 2, 30.0, "solid", check=False)
            s += 20.0
    return out


def _poisson(rng: random.Random, lam: float) -> int:
    if lam <= 0:
        return 0
    if lam > 60:   # normal approximation for large means
        return max(0, round(rng.gauss(lam, math.sqrt(lam))))
    lim, k, p = math.exp(-lam), 0, 1.0
    while True:
        p *= rng.random()
        if p <= lim:
            return k
        k += 1


def make_scene(cfg: dict, seed: int, seq_idx: int, n_frames: int, dt: float) -> dict:
    """Scene of one sequence for a scale profile ``cfg`` (synth_profiles.resolve)."""
    sc = cfg["scene"]
    rng = random.Random(f"scale-scene:{seed}:{seq_idx}")
    kind = sc["kinds"][seq_idx % len(sc["kinds"])]
    lanes = int(_pick(sc["lanes"], kind, 2))
    d_ego = -LANE_W / 2
    length = sc["speed"][1] * dt * n_frames + S_AHEAD
    path = make_path(rng, length, bool(sc["turns"]), float(sc["sharp_turn_p"]))
    # shift so that the ego starts at the world origin with yaw 0 (as the legacy scenes)
    x0, y0, _ = path.point(0.0, d_ego)
    path.xs = [x - x0 for x in path.xs]
    path.ys = [y - y0 for y in path.ys]
    ego_s, ego_v, ego_w = ego_motion(rng, path, n_frames, dt, sc["speed"], float(sc["max_lat_acc"]), d_ego)
    poses = []
    for s, v in zip(ego_s, ego_v, strict=True):
        x, y, h = path.point(s, d_ego)
        poses.append((x, y, h, v))
    road_len = path.s1 - path.s0
    km = road_len / 1000.0
    orng = random.Random(f"scale-objects:{seed}:{seq_idx}")
    specs: list[dict] = []   # (cls, kind, sub, d0, s0, v, vd, size)
    road = lanes * LANE_W
    mean_v = sum(sc["speed"]) / 2

    def size_of(cls: int, sub: str) -> tuple[float, float, float]:
        if cls == 1:
            return (orng.uniform(6.0, 12.0), orng.uniform(2.4, 2.6), orng.uniform(2.8, 3.6))
        base = {"car": CAR, "van": VAN, "ped": PED, "cyc": CYC}[sub]
        return tuple(b * orng.uniform(0.92, 1.08) for b in base)  # type: ignore[return-value]

    for lane in range(lanes):
        for direction in (1.0, -1.0):
            d = direction * -(LANE_W / 2 + lane * LANE_W)     # same direction on the right (negative d)
            lane_v = direction * mean_v * orng.uniform(0.75, 1.15)
            n = _poisson(orng, _pick(sc["vehicles_per_km_lane"], kind) * km)
            s_list = sorted(orng.uniform(path.s0, path.s1) for _ in range(n))
            last = -1e9
            for s0 in s_list:
                if s0 - last < 14.0:
                    continue
                last = s0
                truck = orng.random() < sc["truck_fraction"]
                sub = "truck" if truck else ("van" if orng.random() < sc["van_fraction"] else "car")
                specs.append({"cls": 1 if truck else 0, "kind": "vehicle", "sub": sub, "d": d, "s0": s0,
                              "v": lane_v * orng.uniform(0.97, 1.03), "vd": 0.0, "t_cross": None})
    for side in (-1.0, 1.0):
        n = _poisson(orng, _pick(sc["parked_per_km_side"], kind) * km)
        last = -1e9
        for s0 in sorted(orng.uniform(path.s0, path.s1) for _ in range(n)):
            if s0 - last < 6.5:
                continue
            last = s0
            sub = "van" if orng.random() < sc["van_fraction"] else "car"
            specs.append({"cls": 0, "kind": "parked", "sub": sub, "d": side * (road + 1.1), "s0": s0, "v": 0.0,
                          "vd": 0.0, "t_cross": None, "flip": orng.random() < 0.3})
        for _ in range(_poisson(orng, _pick(sc["pedestrians_per_km"], kind) * km / 2)):
            cross = orng.random() < 0.2
            specs.append({"cls": 2, "kind": "ped", "sub": "ped", "d": side * (road + orng.uniform(2.6, 4.2)),
                          "s0": orng.uniform(path.s0, path.s1),
                          "v": 0.0 if cross else orng.choice([-1, 1]) * orng.uniform(0.9, 1.6),
                          "vd": -side * orng.uniform(1.0, 1.5) if cross else 0.0,
                          "t_cross": orng.uniform(0.0, n_frames * dt) if cross else None})
        for _ in range(_poisson(orng, _pick(sc["cyclists_per_km"], kind) * km / 2)):
            specs.append({"cls": 3, "kind": "cyc", "sub": "cyc", "d": side * (road - 0.7),
                          "s0": orng.uniform(path.s0, path.s1), "v": -side * orng.uniform(4.0, 6.5), "vd": 0.0,
                          "t_cross": None})
    objs: list[Obj] = []
    ignores: list[Obj] = []
    for k, sp in enumerate(specs):
        o = Obj(k, sp["cls"], size_of(sp["cls"], sp["sub"]), orng.random() < sc["manual_fraction"], sp["kind"],
                sp["sub"])
        o.refl = orng.uniform(5.0, 40.0)
        o.ignore = orng.random() < sc["ignore_fraction"]
        flip = math.pi if (sp["v"] < 0 or sp.get("flip")) else 0.0
        frames_seen = []
        for t in range(n_frames):
            tt = t * dt
            s = sp["s0"] + sp["v"] * tt
            if not (path.s0 < s < path.s1) or abs(s - ego_s[t]) > STATE_WINDOW:
                continue
            d = sp["d"]
            vd = 0.0
            if sp["t_cross"] is not None:
                dur = 2 * abs(sp["d"]) / max(abs(sp["vd"]), 0.1)
                if sp["t_cross"] <= tt <= sp["t_cross"] + dur:
                    d = sp["d"] + sp["vd"] * (tt - sp["t_cross"])
                    vd = sp["vd"]
                elif tt > sp["t_cross"] + dur:
                    d = -sp["d"]
            if sp["kind"] in ("vehicle", "cyc") and abs(d - d_ego) < 1.0 and abs(s - ego_s[t]) < 9.0:
                break   # would run into the ego: the object ends here
            x, y, h = path.point(s, d)
            tx, ty = math.cos(h), math.sin(h)
            vx, vy = sp["v"] * tx - vd * ty, sp["v"] * ty + vd * tx
            yaw = math.atan2(vy, vx) if (sp["kind"] == "ped" and vd != 0.0) else h + flip
            yaw = math.atan2(math.sin(yaw), math.cos(yaw))
            o.states[t] = (x, y, vx, vy, yaw)
            frames_seen.append(t)
        if not frames_seen:
            continue
        o.birth, o.death = frames_seen[0], frames_seen[-1] + 1
        (ignores if o.ignore else objs).append(o)
    statics = make_statics(random.Random(f"scale-statics:{seed}:{seq_idx}"), path, kind, lanes, sc)
    # lane markings (lateral offset, dashed?) for the lidar intensity
    marks = [(k * LANE_W, 0 < abs(k) < lanes) for k in range(-lanes, lanes + 1)]
    return {"poses": poses, "objects": objs, "ignores": ignores,
            "ignore": {"x": 1e7, "y": 1e7, "size": (1.0, 1.0, 1.0), "yaw": 0.0},
            "statics": statics, "lanes": lanes, "road_half": road, "marks": marks, "path": path,
            "ego_s": ego_s, "yaw_rates": ego_w, "kind": kind}
