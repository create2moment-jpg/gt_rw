"""Prediction reader `synthetic`: predictions made from labels plus KNOWN noise, for tests and demos. Everything it makes is
synthetic and says so (``source_kind = synthetic``, never mixed with a real run).

Per label: a box with position noise (grows with distance), size and heading noise, a chance of a miss, a chance of a heading
flipped by 180 degrees or turned by 90, a score that can be shifted for the whole run. Besides: false boxes (a few frames
long, with their own track number), frames the model did not evaluate, and frames evaluated without any box.
The random numbers come from the seed and the recording key only, so the same input gives the same run.
"""

from __future__ import annotations

import hashlib
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np

from sensor_state.core.errors import UsageError
from sensor_state.runs.model import PredictionBoxes, PredictionFrames, RunLimits, SourceInfo, empty_boxes
from sensor_state.runs.port import PredictionReaderSpec

VERSION = "1"


@dataclass(frozen=True)
class Noise:
    """Every value changes the run, so every value is part of its fingerprint."""

    seed: int = 1
    pos_sigma_m: float = 0.3  # centre noise; times (1 + distance / 50)
    yaw_sigma_deg: float = 3.0
    size_sigma_m: float = 0.1
    speed_sigma_m_s: float = 0.3
    miss_rate: float = 0.05  # a label gets no box
    flip_rate: float = 0.0  # heading + 180 degrees
    sideways_rate: float = 0.0  # heading +- 90 degrees
    false_per_frame: float = 0.5  # mean number of false boxes that START in a frame
    false_frames: int = 3  # a false box lasts this many frames
    score_hit: float = 0.8
    score_false: float = 0.25
    score_sigma: float = 0.1
    score_shift: float = 0.0  # subtracted from every score
    score_min: float = 0.05  # boxes below it are not stored
    max_boxes: int = 224
    range_m: float = 80.0  # false boxes are placed inside this distance
    empty_frame_rate: float = 0.0  # evaluated frames without any box
    unevaluated_rate: float = 0.0  # labelled frames the model did not evaluate
    camera_offset_ms: float = -10.0  # prediction time minus label time


@dataclass(frozen=True)
class Params:
    """``--option KEY=VALUE`` of the reader ``synthetic`` (the values of :class:`Noise`)."""

    seed: int = 1
    pos_sigma_m: float = 0.3
    yaw_sigma_deg: float = 3.0
    size_sigma_m: float = 0.1
    speed_sigma_m_s: float = 0.3
    miss_rate: float = 0.05
    flip_rate: float = 0.0
    sideways_rate: float = 0.0
    false_per_frame: float = 0.5
    false_frames: int = 3
    score_hit: float = 0.8
    score_false: float = 0.25
    score_sigma: float = 0.1
    score_shift: float = 0.0
    score_min: float = 0.05
    max_boxes: int = 224
    range_m: float = 80.0
    empty_frame_rate: float = 0.0
    unevaluated_rate: float = 0.0
    camera_offset_ms: float = -10.0
    label_stream: str = ""  # for the command: nothing, the labels come from the store given as --data


@dataclass(frozen=True)
class LabelFrame:
    """The labels of one frame (objects only), as the synthetic source needs them."""

    time_ns: int
    x: np.ndarray
    y: np.ndarray
    z: np.ndarray
    length: np.ndarray
    width: np.ndarray
    height: np.ndarray
    yaw_deg: np.ndarray
    cls: np.ndarray  # object array of str
    vx: np.ndarray  # NaN = unknown
    vy: np.ndarray
    track: np.ndarray  # int64, -1 = none


def _unit_rng(seed: int, key: str) -> np.random.Generator:
    return np.random.default_rng(int.from_bytes(hashlib.sha256(f"{seed}|{key}".encode()).digest()[:8], "big"))


def _make(frames: Sequence[LabelFrame], noise: Noise, rng: np.random.Generator) -> tuple[PredictionFrames, PredictionBoxes]:
    times: list[int] = []
    cols: dict[str, list[np.ndarray]] = {k: [] for k in ("fi", "score", "x", "y", "z", "l", "w", "h", "yaw", "vx", "vy", "track", "cls")}
    false_tracks: list[list] = []  # [x, y, vx, vy, frames left, track number, class]
    next_false = 900_000
    classes = sorted({c for f in frames for c in f.cls.tolist()}) or ["PassengerCar"]
    for f in frames:
        if rng.random() < noise.unevaluated_rate:
            continue
        index = len(times)
        times.append(int(f.time_ns + round(noise.camera_offset_ms * 1e6)))
        if rng.random() < noise.empty_frame_rate:
            continue
        n = len(f.x)
        dist = np.hypot(f.x, f.y)
        sigma = noise.pos_sigma_m * (1.0 + dist / 50.0)
        keep = rng.random(n) >= noise.miss_rate
        yaw = f.yaw_deg + rng.normal(0.0, noise.yaw_sigma_deg, n)
        draw = rng.random(n)
        yaw = np.where(draw < noise.flip_rate, yaw + 180.0, yaw)
        yaw = np.where((draw >= noise.flip_rate) & (draw < noise.flip_rate + noise.sideways_rate),
                       yaw + np.where(rng.random(n) < 0.5, 90.0, -90.0), yaw)
        score = np.clip(rng.normal(noise.score_hit - noise.score_shift, noise.score_sigma, n), 0.01, 0.999)
        px, py = f.x + rng.normal(0, sigma), f.y + rng.normal(0, sigma)
        rows = {"x": px, "y": py, "z": f.z, "l": f.length + rng.normal(0, noise.size_sigma_m, n),
                "w": f.width + rng.normal(0, noise.size_sigma_m, n), "h": f.height, "yaw": (yaw + 180.0) % 360.0 - 180.0,
                "vx": f.vx + rng.normal(0, noise.speed_sigma_m_s, n), "vy": f.vy + rng.normal(0, noise.speed_sigma_m_s, n),
                "track": np.where(f.track >= 0, f.track, 10_000 + np.arange(n)), "cls": f.cls, "score": score}
        picked = {k: v[keep] for k, v in rows.items()}
        # false boxes: a few frames long, each with its own track number
        for _ in range(int(rng.poisson(noise.false_per_frame))):
            r, a = rng.uniform(5.0, noise.range_m), rng.uniform(-0.6, 0.6)
            false_tracks.append([r * np.cos(a), r * np.sin(a), rng.normal(0, 1.0), rng.normal(0, 0.3), noise.false_frames,
                                 next_false, classes[int(rng.integers(0, len(classes)))]])
            next_false += 1
        fx = np.array([t[0] for t in false_tracks], dtype=np.float64)
        fy = np.array([t[1] for t in false_tracks], dtype=np.float64)
        fscore = np.clip(rng.normal(noise.score_false - noise.score_shift, noise.score_sigma, len(false_tracks)), 0.01, 0.999)
        for t in false_tracks:
            t[0] += t[2] * 0.5
            t[1] += t[3] * 0.5
            t[4] -= 1
        ftrack = np.array([t[5] for t in false_tracks], dtype=np.int64)
        fcls = np.array([t[6] for t in false_tracks], dtype=object)
        false_tracks = [t for t in false_tracks if t[4] > 0]
        m = len(fx)
        merged = {
            "x": np.concatenate([picked["x"], fx]), "y": np.concatenate([picked["y"], fy]),
            "z": np.concatenate([picked["z"], np.full(m, 0.75)]), "l": np.concatenate([picked["l"], np.full(m, 4.0)]),
            "w": np.concatenate([picked["w"], np.full(m, 1.9)]), "h": np.concatenate([picked["h"], np.full(m, 1.5)]),
            "yaw": np.concatenate([picked["yaw"], rng.uniform(-180, 180, m)]), "vx": np.concatenate([picked["vx"], np.zeros(m)]),
            "vy": np.concatenate([picked["vy"], np.zeros(m)]), "track": np.concatenate([picked["track"], ftrack]),
            "cls": np.concatenate([picked["cls"], fcls]), "score": np.concatenate([picked["score"], fscore]),
        }
        stored = np.flatnonzero(merged["score"] >= noise.score_min)
        stored = stored[np.argsort(-merged["score"][stored], kind="stable")][: noise.max_boxes]
        cols["fi"].append(np.full(len(stored), index, dtype=np.int64))
        for src, dst in (("score", "score"), ("x", "x"), ("y", "y"), ("z", "z"), ("l", "l"), ("w", "w"), ("h", "h"), ("yaw", "yaw"),
                         ("vx", "vx"), ("vy", "vy"), ("track", "track"), ("cls", "cls")):
            cols[dst].append(merged[src][stored])
    time_ns = np.asarray(times, dtype=np.int64)
    frames_out = PredictionFrames(time_ns, np.arange(len(times), dtype=np.int64))
    if not cols["fi"]:
        return frames_out, empty_boxes()
    cat = {k: np.concatenate(v) for k, v in cols.items()}
    cls = cat["cls"].astype(object)
    return frames_out, PredictionBoxes(
        cat["fi"], cat["score"], cat["x"], cat["y"], cat["z"], cat["l"], cat["w"], cat["h"], cat["yaw"], cat["vx"], cat["vy"],
        cat["track"].astype(np.int64), np.ones(len(cat["fi"]), dtype=bool), cls, cls)


class SyntheticPredictions:
    def __init__(self, labels: Mapping[str, Sequence[LabelFrame]], noise: Noise | None = None, name: str = "synthetic") -> None:
        self._labels = {k: list(v) for k, v in labels.items()}
        self._noise = noise or Noise()
        self._name = name
        self._made: dict[str, tuple[PredictionFrames, PredictionBoxes]] = {}

    def describe(self) -> SourceInfo:
        n = self._noise
        classes = tuple(sorted({c for fs in self._labels.values() for f in fs for c in f.cls.tolist()}))
        limits = RunLimits(score_min=n.score_min, max_boxes=n.max_boxes, classes=classes or None)
        return SourceInfo(self._name, VERSION, "synthetic", limits, {"noise": {k: getattr(n, k) for k in Noise.__dataclass_fields__}},
                          {"synthetic": True}, ("SYNTHETIC predictions: labels plus known noise, not a model",))

    def recordings(self) -> list[str]:
        return sorted(self._labels)

    def _get(self, key: str) -> tuple[PredictionFrames, PredictionBoxes]:
        if key not in self._made:
            self._made.clear()  # one recording at a time: memory stays bounded however many recordings there are
            self._made[key] = _make(self._labels[key], self._noise, _unit_rng(self._noise.seed, key))
        return self._made[key]

    def frames(self, recording_key: str) -> PredictionFrames:
        return self._get(recording_key)[0]

    def boxes(self, recording_key: str) -> PredictionBoxes:
        return self._get(recording_key)[1]

    def fingerprint(self, recording_key: str) -> str:
        h = hashlib.sha256(repr((VERSION, self._noise, recording_key)).encode())
        for f in self._labels[recording_key]:
            h.update(np.ascontiguousarray(np.stack([f.x, f.y, f.z, f.yaw_deg, f.vx, f.vy, f.track.astype(float)])).tobytes())
            h.update(f"{f.time_ns}|{'|'.join(f.cls.tolist())}".encode())
        return h.hexdigest()[:32]


def labels_from_store(store: str, version: str | None = None) -> dict[str, list[LabelFrame]]:
    """Label frames (objects only) of a dataset version in a store, to make synthetic predictions from."""
    from sensor_state.store import open_existing, read_group, read_unit

    loc = open_existing(store)
    unit = read_unit(loc, "dataset", version)
    if unit is None:
        raise UsageError("there is no finished dataset version in this store: build one first")
    manifest = unit[1]
    objects = read_group(loc, manifest, "object").to_pydict()
    frames = read_group(loc, manifest, "frame").to_pydict()
    vel = {}
    if "object_motion" in manifest["files"]:
        m = read_group(loc, manifest, "object_motion").to_pydict()
        vel = {k: (a, b) for k, a, b in zip(m["object_key"], m["vx_m_s"], m["vy_m_s"], strict=True)}
    frame_time = dict(zip(frames["frame_key"], frames["frame_time_ns"], strict=True))
    frame_order = {k: i for i, k in enumerate(frames["frame_key"])}
    by_frame: dict[str, list[int]] = {}
    for i, (fk, kind) in enumerate(zip(objects["frame_key"], objects["kind"], strict=True)):
        if kind == "object":
            by_frame.setdefault(fk, []).append(i)
    out: dict[str, list[LabelFrame]] = {}
    for fk, rows in sorted(by_frame.items(), key=lambda kv: (objects["recording_key"][kv[1][0]], frame_order[kv[0]])):
        def col(name: str, rows: list[int] = rows) -> np.ndarray:
            return np.array([objects[name][i] for i in rows], dtype=np.float64)

        v = [vel.get(objects["object_key"][i], (None, None)) for i in rows]
        track = [int(objects["track_id"][i]) if objects["key_source"][i] == "track" else -1 for i in rows]
        out.setdefault(objects["recording_key"][rows[0]], []).append(LabelFrame(
            int(frame_time[fk]), col("x_m"), col("y_m"), col("z_m"), col("length_m"), col("width_m"), col("height_m"), col("yaw_deg"),
            np.array([objects["class"][i] or "PassengerCar" for i in rows], dtype=object),
            np.array([np.nan if a is None else a for a, _ in v]), np.array([np.nan if b is None else b for _, b in v]),
            np.array(track, dtype=np.int64)))
    return out


def _factory(data: str, params: Params) -> SyntheticPredictions:
    """``data``: the store whose newest dataset version gives the labels."""
    noise = Noise(**{k: getattr(params, k) for k in Noise.__dataclass_fields__})
    return SyntheticPredictions(labels_from_store(data), noise)


READER = PredictionReaderSpec(
    name="synthetic",
    version=VERSION,
    description="SYNTHETIC predictions: the labels of --data (a store) plus known noise, misses, false boxes and flips.",
    factory=_factory,
    params=Params,
)
