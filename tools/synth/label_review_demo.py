"""The workbench with made-up label suspicions to judge (features/label_review.md). Nothing in it is real.

    .venv/Scripts/python.exe -X utf8 -B tools/synth/label_review_demo.py [--port 8847] [--folder DIR] [--recordings 44]

Short drives with cars ahead, one label fault of several kinds in each, as original data (lidar, a camera, labels) and as scene facts. In every
second drive the points and the picture agree with the suspicious label, so both answers occur. The server has its own settings, answers, runs and
logs in ``--folder`` (default: the temp folder) and listens on 127.0.0.1 only. ``--read-s`` adds the reading time of a slow disk to every frame.
Two made-up models see all cars, also the ones without a label (one of them in a row of parked cars), and in some drives a car that is not there.
``--models 1``: what the page says when the results of a second model are missing.
"""

from __future__ import annotations

import argparse
import hashlib
import math
import os
import shutil
import sys
import tempfile
import time
import zlib
from dataclasses import dataclass, replace
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np

WS = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(WS / "backend"), str(WS / "modules" / "sensor_state" / "src"), str(WS / "tools" / "synth")]

from gtdebug_backend.api.errors import NotFound  # noqa: E402
from gtdebug_backend.api.protocols import SceneCamera, ScenePoints, SceneRecording  # noqa: E402

NS = 1_000_000_000
STEP_S, FRAMES, SPEED = 0.4667, 10, 10.0
FAULT_FRAME = 5
CLASSES = ["PassengerCar", "LargeVehicle", "Pedestrian"]
FAULTS = ("jump", "class_change", "size_change", "turn_around", "hole", "double", "empty", "broken")
WIDTH, HEIGHT, FOCAL = 1280, 720, 620.0
CAM_AT = np.array([1.6, 0.0, 1.4])
CAM_TO_CAR = np.array([[0.0, 0.0, 1.0], [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0]])
RANGE = {"x": [-96.0, 192.0], "y": [-48.0, 48.0], "z": [-5.0, 5.0]}


@dataclass(frozen=True)
class Box:
    """A box on the ground, in the axes of our own car (m, rad)."""

    track: int
    x: float
    y: float
    length: float = 4.5
    width: float = 1.9
    height: float = 1.6
    yaw: float = 0.0
    cls: int = 0


def key_of(r: int) -> str:
    return hashlib.sha256(f"made-up-drive-{r}".encode()).hexdigest()


def time_of(r: int, f: int) -> int:
    return NS * (r + 1) * 100 + round(f * STEP_S * NS)


@lru_cache(maxsize=256)
def scene(r: int, f: int) -> tuple[tuple[Box, ...], tuple[Box, ...], tuple[Box, ...]]:
    """(what stands there, what the labels say, what the models see) in one frame."""
    rng = np.random.default_rng(r)
    t = f * STEP_S
    there = []
    for i in range(9):
        lane, start, v = (i % 3 - 1) * 3.6, 9.0 + 9.5 * i + rng.uniform(-2, 2), rng.uniform(-1.5, 1.5)
        there.append(Box(i + 1, start + v * t, lane + rng.uniform(-0.2, 0.2)))
    for i in range(6):  # parked at both sides
        there.append(Box(20 + i, 14.0 * i - 20 + rng.uniform(0, 4) - SPEED * t, 9.5 if i % 2 else -9.5))
    labels = list(there)
    for n, fault in enumerate(FAULTS):
        if (r + n) % 4 == 3:
            continue  # not every drive has every fault
        true = (r + n) % 2 == 0  # the label is wrong; else the world is as the label says
        at = 1 + (n + r) % 8
        box = labels[at]
        if fault == "hole":
            if f in (4, 5):
                labels[at] = replace(box, track=-1)
            continue
        if fault == "broken":
            if f > FAULT_FRAME:  # the same car under another track number
                labels[at] = replace(box, track=box.track + 500, y=box.y + 0.6)
            continue
        if f != FAULT_FRAME or box.track < 0:
            continue
        wrong = {
            "jump": replace(box, y=box.y + 2.2 + 0.05 * r),
            "class_change": replace(box, cls=1),
            "size_change": replace(box, length=box.length + 2.5),
            "turn_around": replace(box, yaw=math.pi),
            "double": box,
            "empty": box,
        }[fault]
        labels[at] = wrong
        if fault == "double":
            labels.append(replace(box, track=900 + n, x=box.x + 0.3))
        elif fault == "empty":
            there = [b for b in there if b.track != box.track]
        elif not true:
            there = [wrong if b.track == box.track else b for b in there]
    unlabelled, ghosts = without_label(r, t)
    if r % 4 == 0:  # side by side, 2.5 m from centre to centre; the one in the middle has no label
        row = [Box(40 + i, 62.0 + 2.5 * i - SPEED * t, -14.5, yaw=math.pi / 2) for i in range(5)]
        unlabelled += row[2:3]
        labels += row[:2] + row[3:]
        there += row[:2] + row[3:]
    there += unlabelled
    return tuple(there), tuple(b for b in labels if b.track >= 0), tuple(there + ghosts)


def without_label(r: int, t: float) -> tuple[list[Box], list[Box]]:
    """(a car nobody labelled, a car that only the models see): at most one of them per drive."""
    one = Box(60, 20.0 + r % 7 + (r % 3 - 1) * t, 6.6)
    return ([one], []) if r % 3 else ([], [one] if r % 2 else [])


def corners(b: Box) -> np.ndarray:
    c, s = math.cos(b.yaw), math.sin(b.yaw)
    flat = np.array([[dx * b.length / 2, dy * b.width / 2] for dx in (-1, 1) for dy in (-1, 1)])
    xy = flat @ np.array([[c, s], [-s, c]]) + [b.x, b.y]
    return np.array([[*p, z] for p in xy for z in (0.0, b.height)])


def lidar(r: int, f: int, n: int) -> np.ndarray:
    """``n`` points (x, y, z, intensity): road, and the sides and roofs of the cars."""
    rng = np.random.default_rng((r, f))
    there = scene(r, f)[0]
    on_cars = []
    for b in there:
        k = int(min(3000, 90_000 / max(6.0, math.hypot(b.x, b.y)) ** 1.4))
        u, side = rng.uniform(-0.5, 0.5, (k, 2)), rng.integers(0, 3, k)
        p = np.column_stack(
            [
                np.where(side == 0, -0.5, u[:, 0]),
                np.where(side == 1, -math.copysign(0.5, b.y), u[:, 1]),
                np.where(side == 2, 1.0, rng.uniform(0.1, 1.0, k)),
            ]
        )
        on_cars.append(
            np.column_stack([b.x + p[:, 0] * b.length, b.y + p[:, 1] * b.width, p[:, 2] * b.height, np.full(k, 90.0)])
        )
    dist, angle = 4.0 + 90.0 * rng.power(0.6, n), rng.uniform(-math.pi, math.pi, n)
    road = np.column_stack([dist * np.cos(angle), dist * np.sin(angle), rng.normal(0, 0.02, n), np.full(n, 15.0)])
    under = np.zeros(n, bool)
    for b in there:
        under |= (np.abs(road[:, 0] - b.x) < b.length / 2) & (np.abs(road[:, 1] - b.y) < b.width / 2)
    return np.concatenate([road[~under], *on_cars]).astype(np.float32)


def picture(r: int, f: int) -> bytes:
    """A plain drawing of the scene as PNG (browsers look at the content, not at the name)."""
    img = np.empty((HEIGHT, WIDTH, 3), np.uint8)
    half = HEIGHT // 2
    img[:half] = [150, 170, 190]
    img[half:] = np.linspace([120, 120, 118], [70, 70, 72], HEIGHT - half)[:, None]
    for b in sorted(scene(r, f)[0], key=lambda b: -math.hypot(b.x, b.y)):
        p = (corners(b) - CAM_AT) @ CAM_TO_CAR
        if (p[:, 2] < 0.5).any():
            continue
        u, v = (
            WIDTH / 2 + FOCAL * np.arctan2(p[:, 0], p[:, 2]),
            HEIGHT / 2 + FOCAL * p[:, 1] / np.hypot(p[:, 0], p[:, 2]),
        )
        u0, u1 = np.clip([u.min(), u.max()], 0, WIDTH).astype(int)
        v0, v1 = np.clip([v.min(), v.max()], 0, HEIGHT).astype(int)
        shade = np.array([[60, 90, 140], [150, 60, 55], [200, 200, 205], [55, 60, 65]][b.track % 4])
        img[v0:v1, u0:u1] = shade
        img[v0 + (v1 - v0) // 8 : v0 + (v1 - v0) * 2 // 5, u0 + (u1 - u0) // 8 : u1 - (u1 - u0) // 8] = [30, 35, 42]
    raw = np.concatenate([np.zeros((HEIGHT, 1), np.uint8), img.reshape(HEIGHT, -1)], 1).tobytes()

    def chunk(name: bytes, data: bytes) -> bytes:
        return len(data).to_bytes(4, "big") + name + data + zlib.crc32(name + data).to_bytes(4, "big")

    head = WIDTH.to_bytes(4, "big") + HEIGHT.to_bytes(4, "big") + bytes([8, 2, 0, 0, 0])
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", head) + chunk(b"IDAT", zlib.compress(raw, 1)) + chunk(b"IEND", b"")


class MadeUpData:
    """``api.protocols.RecordingSource`` over the drives above."""

    def __init__(self, recordings: int, points: int, read_s: float) -> None:
        self._n, self._points, self._read_s = recordings, points, read_s
        self._at = {key_of(r): r for r in range(recordings)}

    def _find(self, recording_key: str, t: int) -> tuple[int, int]:
        r = self._at.get(recording_key)
        f = None if r is None else next((f for f in range(FRAMES) if time_of(r, f) == t), None)
        if r is None or f is None:
            raise NotFound("no such frame in the made-up data")
        return r, f

    def problems(self) -> list[str]:
        return []

    def version(self) -> str:
        return f"made-up-{self._n}-{self._points}"

    def recordings(self) -> list[SceneRecording]:
        return [
            SceneRecording(k, tuple(time_of(r, f) for f in range(FRAMES)), "manual labels") for k, r in self._at.items()
        ]

    def model(self) -> dict[str, Any]:
        fields = [{"name": n, "unit": "m", "description": ""} for n in ("x", "y", "z")] + [
            {"name": "intensity", "unit": "0..255", "description": ""}
        ]
        return {
            "classes": CLASSES,
            "bev_range": RANGE,
            "cameras": [{"id": "fc1", "model": "cylindrical", "image_size": [WIDTH, HEIGHT]}],
            "sensors": [
                {"id": "lidar", "kind": "lidar", "frame": "vehicle", "fields": fields},
                {"id": "fc1", "kind": "camera", "camera_id": "fc1", "fields": []},
            ],
        }

    def frame(self, recording_key: str, frame_time_ns: int) -> dict[str, Any]:
        r, f = self._find(recording_key, frame_time_ns)
        cam = {
            "id": "fc1",
            "image": None,
            "image_size": [WIDTH, HEIGHT],
            "model": "cylindrical",
            "intrinsics": {"fu": FOCAL, "fv": FOCAL, "u0": WIDTH / 2, "v0": HEIGHT / 2},
            "R": CAM_TO_CAR.tolist(),
            "t": CAM_AT.tolist(),
        }
        gt = [
            {
                "id": i,
                "cls": b.cls,
                "center": [b.x, b.y, b.height / 2],
                "size": [b.length, b.width, b.height],
                "yaw": b.yaw,
                "track_id": b.track,
                "source_track_id": str(b.track),
                "ignore": False,
            }
            for i, b in enumerate(scene(r, f)[1])
        ]
        return {
            "gt": gt,
            "cameras": [cam],
            "ego_pose": [[1, 0, 0, SPEED * f * STEP_S], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]],
        }

    def point_sensors(self) -> tuple[str, ...]:
        return ("lidar",)

    def points(self, recording_key: str, frame_time_ns: int, sensor: str) -> ScenePoints | None:
        r, f = self._find(recording_key, frame_time_ns)
        if sensor != "lidar":
            return None
        time.sleep(self._read_s)
        p = lidar(r, f, self._points)
        columns: dict[str, Any] = {n: p[:, i] for i, n in enumerate(("x", "y", "z", "intensity"))}
        return ScenePoints("lidar", "lidar", columns, total=len(p))

    def cameras(self, recording_key: str, frame_time_ns: int) -> list[str]:
        return ["fc1"]

    def calibration(self, recording_key: str, frame_time_ns: int) -> list[SceneCamera]:
        return []

    def image(self, recording_key: str, frame_time_ns: int, camera: str) -> bytes:
        return picture(*self._find(recording_key, frame_time_ns))


def build_store(store: Path, recordings: int, seen: bool = False) -> None:
    """``seen``: with what the models see in place of the labels; the predictions are made from it."""
    from sensor_state import app, readers
    from sensor_state.core.model import CameraCalibration
    from sensor_state.core.spec import ReaderSpec
    from sensor_state.readers import synthetic as S

    cam = CameraCalibration(
        (WIDTH, HEIGHT), (FOCAL, FOCAL), (WIDTH / 2, HEIGHT / 2), CAM_TO_CAR, CAM_AT, model="cylinder"
    )

    def drive(r: int) -> Any:
        frames = [
            S.SceneFrame(
                time_of(r, f),
                [
                    S.box(b.track, (b.x, b.y, b.height / 2), (b.length, b.width, b.height), b.yaw, cls=CLASSES[b.cls])
                    for b in scene(r, f)[2 if seen else 1]
                ],
                S.ego_at(x=SPEED * f * STEP_S, speed=SPEED),
                None,
                None if seen else S.lidar_points(lidar(r, f, 8000)[:, :3].tolist()),
            )
            for f in range(FRAMES)
        ]
        return S.SceneRecording(
            key=key_of(r), frames=frames, cameras={"fc1": cam}, fields={"time_of_day": ["Day"], "is_tunnel": [False]}
        )

    name = "made_up_models" if seen else "made_up_drives"
    readers.register(
        ReaderSpec(
            name,
            "1",
            "Made-up drives with label faults.",
            lambda data, params, link: S.SyntheticReader([drive(r) for r in range(recordings)], name=name),
        )
    )
    done = app.build(out=str(store), reader=name, data="made_up", overrides=["build.workers=1"])
    if done.exit_code not in (0, 1):
        raise SystemExit(f"The scene facts could not be built: {done.problems}")


def add_models(store: Path, seen: Path, models: int) -> None:
    """Results of ``models`` made-up models, matched to the labels."""
    from sensor_state import app

    for i in range(models):
        name = f"made_up_model_{'ABCDE'[i]}"
        noise = [
            f"seed={i + 1}",
            "pos_sigma_m=0.15",
            "miss_rate=0.02",
            "false_per_frame=1",
            f"score_hit={0.8 - 0.1 * i}",
        ]
        run = app.add_run(
            store=str(store), reader="synthetic", data=str(seen), reader_options=noise, run_name=name, config_name=name
        )
        done = run.exit_code or app.match(store=str(store), run=run.result["run_id"]).exit_code
        if done not in (0, 1):
            raise SystemExit(f"The results of {name} could not be made: {run.problems}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port", type=int, default=8847)
    ap.add_argument("--folder", type=Path, default=Path(tempfile.gettempdir()) / "gtwb_label_review_demo")
    ap.add_argument("--recordings", type=int, default=44)
    ap.add_argument(
        "--points", type=int, default=120_000, help="lidar points per frame (a real frame has about 380000)"
    )
    ap.add_argument("--read-s", type=float, default=0.0, help="seconds added to the first reading of every frame")
    ap.add_argument(
        "--models", type=int, default=2, choices=range(6), help="made-up models whose results are in the store"
    )
    a = ap.parse_args()
    here = a.folder.resolve()
    for name in ("runs", "sessions", "appdata", "localappdata", "command_runs", "data"):
        (here / name).mkdir(parents=True, exist_ok=True)
    store = here / f"scene_facts_2_{a.recordings}_{a.models}"
    if not (store / "ready").is_file():
        print(
            f"Making the scene facts of {a.recordings} drives and {a.models} models, about two minutes ...", flush=True
        )
        shutil.rmtree(store, ignore_errors=True)
        seen = store.with_name(f"{store.name}_seen")
        shutil.rmtree(seen, ignore_errors=True)
        build_store(store, a.recordings)
        if a.models:
            build_store(seen, a.recordings, seen=True)
            add_models(store, seen, a.models)
        (store / "ready").touch()
    os.environ.update(
        {
            "GTWB_SETTINGS_FILE": str(here / "settings.toml"),
            "APPDATA": str(here / "appdata"),
            "LOCALAPPDATA": str(here / "localappdata"),
            "XDG_CONFIG_HOME": str(here / "appdata"),
            "XDG_CACHE_HOME": str(here / "localappdata"),
            "COMMAND_RUNS_ROOT": str(here / "command_runs"),
            "GTWB_SENSOR_STATE_ENABLED": "1",
            "GTWB_SENSOR_STATE_STORE_FOLDER": str(store),
            "GTWB_SENSOR_STATE_DATASET_FOLDER": str(here / "data"),
            "GTWB_SENSOR_STATE_SPLIT": "test",
        }
    )
    from gtdebug_backend.sensor_state_view import scene as source
    from gtdebug_backend.server import main as serve

    data = MadeUpData(a.recordings, a.points, a.read_s)

    class Provider:
        make_source = staticmethod(lambda folder, split: data)

    source.provider = lambda: Provider  # the made-up drives instead of the dataset of an integration
    print(
        f"Open http://127.0.0.1:{a.port}/#/gt_quality  (process {os.getpid()}, answers in {here / 'label_review'}; stop with Ctrl+C)",
        flush=True,
    )
    return serve(
        [
            "--host",
            "127.0.0.1",
            "--port",
            str(a.port),
            "--no-port-auto",
            "--runs-dir",
            str(here / "runs"),
            "--sessions-dir",
            str(here / "sessions"),
        ]
    )


if __name__ == "__main__":
    raise SystemExit(main())
