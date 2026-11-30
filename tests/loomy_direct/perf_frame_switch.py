"""Frame-switch stability / latency probe against a running backend (backend side; the browser side is
browser_frame_switch.js). Not part of the unit suite: it needs a running backend and a real bundle.

    py -3.13 -I -B backend\\run_backend.py --port 8801          (separate shell)
    py -3.13 -I -B tests\\loomy_direct\\perf_frame_switch.py --port 8801 --run real_dyo_gt_tiny_test [--rounds 2]

For every frame switch it issues the requests the Sensor Player + main views make (frame JSON with analysis,
player points per sensor, boxes, radar hist + scatter, the 5 camera images, next-frame prefetch) and records
per-route latency; scenarios: forward through every frame, backward, random jumps, and a "held key" burst
(requests for N consecutive frames fired concurrently, as rapid switching does). Backend RSS (Windows: tasklist,
by the PID listening on the port) is sampled after every switch. Prints a JSON report.

--mode player (default) issues the requests of the current Sensor Player (lidar: x, y, z, intensity only; radar: raw
fields; read-ahead of the next frame with the same columns); --mode legacy the old ones (every raw + derived column
of both sensors, as before the frame-buffer rework), for before / after comparisons.
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import random
import re
import statistics
import subprocess
import time
import urllib.error
import urllib.request
from urllib.parse import quote


def pid_on_port(port: int) -> int | None:
    try:
        out = subprocess.run(["netstat", "-ano"], capture_output=True, text=True, timeout=20).stdout
    except (OSError, subprocess.SubprocessError):
        return None
    for line in out.splitlines():
        if f"127.0.0.1:{port} " in line and "LISTEN" in line:
            return int(line.split()[-1])
    return None


def rss_mb(pid: int | None) -> float | None:
    if pid is None:
        return None
    try:
        out = subprocess.run(["tasklist", "/FI", f"PID eq {pid}", "/FO", "CSV", "/NH"], capture_output=True,
                             text=True, timeout=20).stdout
    except (OSError, subprocess.SubprocessError):
        return None
    m = re.search(r'"([\d.,\s]+) K"', out)
    return round(int(re.sub(r"\D", "", m.group(1))) / 1024, 1) if m else None


class Client:
    def __init__(self, base: str) -> None:
        self.base = base
        self.times: dict[str, list[float]] = {}
        self.errors: list[str] = []
        self.bytes = 0

    def get(self, route: str, path: str, timeout: float = 60.0) -> bytes | None:
        t0 = time.perf_counter()
        try:
            with urllib.request.urlopen(self.base + path, timeout=timeout) as r:
                body = r.read()
        except (urllib.error.URLError, TimeoutError, ConnectionError) as e:
            self.errors.append(f"{route}: {path}: {e}")
            return None
        self.times.setdefault(route, []).append((time.perf_counter() - t0) * 1000)
        self.bytes += len(body)
        return body


LIDAR_VIEW = "&fields=x,y,z,intensity"
RADAR_VIEW = ("&fields=x,y,z,radial_velocity_over_ground,rcs,delta_t,device_role,device_model,radial_velocity,"
              "signal_to_noise_ratio,azimuth_angle_quality,elevation_angle_quality,radial_distance_and_velocity_quality,"
              "radial_velocity_range_min,radial_velocity_range_max")
MODE = {"name": "player"}


def frame_requests(run: str, seq: str, i: int, nxt: int | None, frame_json: dict | None) -> list[tuple[str, str]]:
    r, s = quote(run), quote(seq)
    px = f"/api/x/player/runs/{r}/frames/{s}/{i}"
    lv, rv = (LIDAR_VIEW, RADAR_VIEW) if MODE["name"] == "player" else ("", "")
    reqs = [("frame", f"/api/runs/{r}/frames/{s}/{i}?dist_thr=2&score_thr=0.3"),
            ("points.lidar", f"{px}/points?format=bin&sensor=lidar{lv}"),
            ("points.radar", f"{px}/points?format=bin&sensor=radar{rv}"),
            ("boxes", f"{px}/boxes?kind=gt&min_score=0.3"),
            ("hist", f"{px}/stats/hist?bins=40&field=radial_velocity_over_ground&group=box_class&scope=frame&sensor=radar"),
            ("scatter", f"{px}/stats/scatter?bins=70&curve=static&group=box_class&max_points=4000&scope=frame"
                        "&sensor=radar&x=azimuth_deg&y=radial_velocity")]
    for cam in (frame_json or {}).get("cameras", []):
        if cam.get("image"):
            reqs.append(("image", f"/artifacts/{r}/{cam['image']}"))
    if nxt is not None:
        reqs += [("prefetch.points", f"/api/x/player/runs/{r}/frames/{s}/{nxt}/points?format=bin&sensor=lidar{lv}"),
                 ("prefetch.frame", f"/api/runs/{r}/frames/{s}/{nxt}?dist_thr=2&score_thr=0.3")]
    return reqs


def pct(v: list[float], q: float) -> float:
    v = sorted(v)
    return round(v[min(len(v) - 1, int(q * (len(v) - 1) + 0.5))], 1)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8801)
    ap.add_argument("--run", default="real_dyo_gt_tiny_test")
    ap.add_argument("--rounds", type=int, default=1)
    ap.add_argument("--burst", type=int, default=8, help="frames requested concurrently in the held-key scenario")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--mode", choices=("player", "legacy"), default="player")
    a = ap.parse_args()
    MODE["name"] = a.mode
    if a.port == 8765:
        raise SystemExit("refusing to probe the shared 8765 backend; start your own on another port")
    base = f"http://127.0.0.1:{a.port}"
    c = Client(base)
    pid = pid_on_port(a.port)
    man = json.loads(c.get("manifest", f"/api/runs/{quote(a.run)}/manifest") or b"{}")
    rss = [rss_mb(pid)]
    switch_ms: dict[str, list[float]] = {}
    rng = random.Random(a.seed)

    def switch(scn: str, seq: str, frames: list[int], i: int) -> None:
        pos = frames.index(i)
        nxt = frames[pos + 1] if pos + 1 < len(frames) else None
        t0 = time.perf_counter()
        fj = c.get("frame", f"/api/runs/{quote(a.run)}/frames/{quote(seq)}/{i}?dist_thr=2&score_thr=0.3")
        fr = json.loads(fj) if fj else None
        reqs = frame_requests(a.run, seq, i, nxt, fr)[1:]
        with cf.ThreadPoolExecutor(6) as ex:  # browsers use ~6 connections per host
            list(ex.map(lambda rq: c.get(*rq), reqs))
        switch_ms.setdefault(scn, []).append((time.perf_counter() - t0) * 1000)
        rss.append(rss_mb(pid))

    for _ in range(a.rounds):
        for seq in man.get("sequences", []):
            frames = [f["index"] for f in seq["frames"]]
            for i in frames:
                switch("forward", seq["id"], frames, i)
            for i in reversed(frames):
                switch("backward", seq["id"], frames, i)
            for _k in range(len(frames)):
                switch("random", seq["id"], frames, rng.choice(frames))
            # held key: fire `burst` consecutive frames at once (no waiting), then the last one must still load
            t0 = time.perf_counter()
            with cf.ThreadPoolExecutor(12) as ex:
                futs = []
                for i in frames[: a.burst]:
                    for rq in frame_requests(a.run, seq["id"], i, None, None):
                        futs.append(ex.submit(c.get, *rq))
                cf.wait(futs)
            switch_ms.setdefault("burst_total", []).append((time.perf_counter() - t0) * 1000)
            rss.append(rss_mb(pid))
    report = {
        "run": a.run, "mode": a.mode, "backend_pid": pid, "requests": sum(len(v) for v in c.times.values()), "errors": c.errors[:20],
        "error_count": len(c.errors), "mb_transferred": round(c.bytes / 2**20, 1),
        "route_ms": {k: {"n": len(v), "p50": pct(v, 0.5), "p95": pct(v, 0.95), "max": round(max(v), 1)}
                     for k, v in sorted(c.times.items())},
        "switch_ms": {k: {"n": len(v), "p50": pct(v, 0.5), "p95": pct(v, 0.95), "max": round(max(v), 1)}
                      for k, v in switch_ms.items()},
        "rss_mb": {"start": rss[0], "max": max((x for x in rss if x is not None), default=None), "end": rss[-1],
                   "samples": len(rss), "median": statistics.median([x for x in rss if x is not None]) if any(rss) else None},
    }
    print(json.dumps(report, indent=1))
    return 1 if c.errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
