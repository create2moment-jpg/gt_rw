"""Computes the fact groups of one recording (DR-01, DR-05, DR-18).

For each (group, recording) the engine asks the store whether the object with the right fingerprint exists; only the
missing ones are computed, in order of their needs. Points are decoded once per (frame, sensor) and only for groups that
declare the sensor. Facts stay pure: they get a ``Context`` and return columns.
"""

from __future__ import annotations

import dataclasses
import time
from collections import OrderedDict, defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from sensor_state.core import names
from sensor_state.core.context import Context
from sensor_state.core.errors import DuplicateKeyError, Problem
from sensor_state.core.levels import get_level
from sensor_state.core.model import DatasetInfo, PointSet, RecordingData, RecordingInfo, SceneSeconds
from sensor_state.core.redact import safe_error
from sensor_state.core.spec import Columns, FactSpec
from sensor_state.ports import DatasetReader, ObjectStore

POINT_CACHE_BYTES = 256 * 1024 * 1024


@dataclass
class RecordingResult:
    recording_key: str
    files: dict[str, Mapping[str, Any]] = field(default_factory=dict)  # group -> finished object (cached or new)
    computed: list[str] = field(default_factory=list)
    failed: list[str] = field(default_factory=list)  # groups without an object for this recording
    problems: list[Problem] = field(default_factory=list)
    skipped: bool = False  # the recording could not be loaded
    frames: int = 0
    seconds: dict[str, float] = field(default_factory=lambda: defaultdict(float))


def check_recordings(infos: Sequence[RecordingInfo]) -> None:
    seen: set[str] = set()
    for info in infos:
        if info.recording_key in seen:
            raise DuplicateKeyError(f"two recordings have the same recording_key {info.recording_key[:12]}...")
        seen.add(info.recording_key)


def load_recording(reader: DatasetReader, info: RecordingInfo, dataset: DatasetInfo,
                   seconds: dict[str, float] | None = None) -> RecordingData:
    key = info.recording_key
    frames = reader.frames(key)
    cache: OrderedDict[tuple[int, str], PointSet | None] = OrderedDict()
    size = 0

    def points(frame_index: int, sensor: str) -> PointSet | None:
        nonlocal size
        if (frame_index, sensor) in cache:
            return cache[(frame_index, sensor)]
        t0 = time.perf_counter()
        try:
            ps = reader.points(key, frame_index, sensor)
        finally:
            if seconds is not None:
                seconds[f"points_{sensor}"] += time.perf_counter() - t0
        cache[(frame_index, sensor)] = ps
        size += 0 if ps is None else sum(a.nbytes for a in ps.columns.values())
        while size > POINT_CACHE_BYTES and cache:
            _, old = cache.popitem(last=False)
            size -= 0 if old is None else sum(a.nbytes for a in old.columns.values())
        return ps

    scene: SceneSeconds | None = None
    scene_reader = getattr(reader, "scene_seconds", None)  # optional: facts per second (ports.py)
    if callable(scene_reader):
        try:
            scene = scene_reader(key)
        except Exception as exc:  # a bad scene stream must not cost the recording its other facts
            scene = SceneSeconds(problem=safe_error(exc))
    offsets = getattr(reader, "camera_offsets", None)  # optional: image times per camera (ports.py)
    return RecordingData(
        info=info,
        metadata=reader.metadata(key),
        calibration=reader.calibration(key),
        frames=frames,
        labels=[reader.labels(key, f.index) for f in frames],
        _points=points,
        dataset=dataset,
        scene=scene,
        camera_offsets=lambda: offsets(key) if callable(offsets) else None,
    )


def _to_list(values: Any) -> list[Any]:
    if hasattr(values, "to_pylist"):  # Arrow array
        return values.to_pylist()
    if hasattr(values, "tolist"):  # numpy array
        return values.tolist()
    return list(values)


def normalise(spec: FactSpec, raw: Mapping[str, Any], keys: list[Any] | None) -> Columns:
    """Lists in the order of the spec; for a level with rows (``keys``) lined up by key: a row that is missing gets
    empty values and status ``not_computed``."""
    names = [c.name for c in spec.columns]
    if set(raw) != set(names):
        raise ValueError(f"fact '{spec.name}' returned wrong columns: {sorted(set(raw) ^ set(names))}")
    cols = {n: _to_list(raw[n]) for n in names}
    if len({len(v) for v in cols.values()}) > 1:
        raise ValueError(f"fact '{spec.name}' returned columns of different length")
    within = get_level(spec.level).within
    got = cols[spec.key_column] if not within else list(zip(cols[spec.key_column], *(cols[c] for c in within), strict=True))
    if len(set(got)) != len(got):
        raise ValueError(f"fact '{spec.name}' returned a key more than once")
    if keys is None or spec.spine:
        return cols
    extra = set(got) - set(keys)
    if extra:
        raise ValueError(f"fact '{spec.name}' returned {len(extra)} key(s) that are not rows of level '{spec.level}'")
    at = {k: i for i, k in enumerate(got)}
    status = [n for n in names if n.endswith("_status")]
    out: Columns = {n: [] for n in names}
    for k in keys:
        i = at.get(k)
        for n in names:
            if i is not None:
                out[n].append(cols[n][i])
            elif n == spec.key_column:
                out[n].append(k)
            else:
                out[n].append("not_computed" if n in status[:1] else None)
    return out


def _guarded(data: RecordingData, spec: FactSpec) -> RecordingData:
    """The recording as one fact sees it: points only of the sensors the group declares."""
    base = data._points

    def points(frame_index: int, sensor: str) -> PointSet | None:
        if sensor not in spec.sensors:
            raise PermissionError(f"fact group '{spec.name}' reads '{sensor}' points but declares sensors {spec.sensors}")
        return base(frame_index, sensor)

    return dataclasses.replace(data, _points=points)


def spine_names(specs: Sequence[FactSpec]) -> dict[str, str]:
    return {s.level: s.name for s in specs if s.spine}


def process_recording(
    reader: DatasetReader,
    dataset: DatasetInfo,
    info: RecordingInfo,
    ordered: Sequence[FactSpec],
    params: Mapping[str, Any],
    base: Mapping[str, Any],
    store: ObjectStore,
    old_bases: Sequence[Mapping[str, Any]] = (),
) -> RecordingResult:
    """``base``: the settings in the names; ``old_bases``: the ones in older names of the same data (``core/names.py``)."""
    key = info.recording_key
    where = f"recording {key[:12]}"
    res = RecordingResult(key)
    try:
        fps, found, _ = names.find(store, ordered, params, base, reader, key, old_bases=old_bases)
    except Exception as exc:
        res.problems.append(Problem("LOAD_FAILED", where, safe_error(exc)))
        res.skipped, res.failed = True, [s.name for s in ordered]
        return res
    res.files = dict(found)
    todo = [s for s in ordered if s.name not in found]
    if not todo:
        return res
    t0 = time.perf_counter()
    try:
        data = load_recording(reader, info, dataset, res.seconds)
    except Exception as exc:
        res.problems.append(Problem("LOAD_FAILED", where, safe_error(exc)))
        res.skipped, res.failed = True, [s.name for s in todo]
        return res
    res.seconds["load_recording"] += time.perf_counter() - t0
    res.frames = len(data.frames)
    issues = getattr(reader, "data_issues", None)  # optional: things the reader had to leave out or change
    for code, text in issues(key) if issues else []:
        res.problems.append(Problem(code, where, text))
    spines = spine_names(ordered)
    mem: dict[str, Columns] = {}
    failed: set[str] = set()

    def load(name: str) -> Columns:
        return mem[name] if name in mem else store.load(res.files[name]["fp"])

    for spec in todo:
        needed = [*spec.needs, *([spines[spec.level]] if spec.level in spines and not spec.spine else [])]
        missing = next((n for n in needed if n in failed), None)
        if missing is not None:
            failed.add(spec.name)
            res.problems.append(Problem("SKIPPED", f"{where}, {spec.name}", f"input '{missing}' is missing"))
            continue
        keys = None
        if spec.level in spines and not spec.spine:
            keys = load(spines[spec.level])[ordered_key(ordered, spines[spec.level])]
        ctx = Context(_guarded(data, spec), params[spec.name], keys, load, f"{where}, {spec.name}")
        t1 = time.perf_counter()
        try:
            cols = normalise(spec, spec.compute(ctx), keys)
            prepared = store.prepare(spec, cols)  # a wrong type is a problem of this group, not a stop
        except DuplicateKeyError:
            raise
        except Exception as exc:
            failed.add(spec.name)
            res.problems.append(Problem("GROUP_FAILED", f"{where}, {spec.name}", safe_error(exc)))
            continue
        finally:
            res.seconds[f"fact:{spec.name}"] += time.perf_counter() - t1
        res.problems.extend(ctx.problems)
        res.files[spec.name] = store.write(spec, fps[spec.name], key, prepared)
        res.computed.append(spec.name)
        mem[spec.name] = cols
    res.failed = sorted(failed)
    return res


def ordered_key(ordered: Sequence[FactSpec], name: str) -> str:
    return next(s.key_column for s in ordered if s.name == name)
