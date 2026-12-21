"""Runs the dirty fact groups over all recordings and hands the rows to a build session."""

from __future__ import annotations

import time
from collections import defaultdict
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from sensor_state.core.errors import DuplicateKeyError, Problem
from sensor_state.core.model import PointSet, RecordingData, RecordingInfo
from sensor_state.core.redact import safe_error
from sensor_state.core.spec import Columns, FactSpec
from sensor_state.ports import BuildSession, DatasetReader


@dataclass
class RunReport:
    n_recordings: int = 0
    problems: list[Problem] = field(default_factory=list)
    skipped_recordings: list[str] = field(default_factory=list)
    failed: dict[str, list[str]] = field(default_factory=lambda: defaultdict(list))  # group -> recording keys
    seconds: dict[str, float] = field(default_factory=lambda: defaultdict(float))  # step -> seconds
    frames: int = 0


def check_recordings(infos: Sequence[RecordingInfo]) -> None:
    seen: set[str] = set()
    for info in infos:
        if info.recording_key in seen:
            raise DuplicateKeyError(f"two recordings have the same recording_key {info.recording_key[:12]}...")
        seen.add(info.recording_key)


def load_recording(reader: DatasetReader, info: RecordingInfo, report: RunReport | None = None) -> RecordingData:
    key = info.recording_key
    frames = reader.frames(key)

    def points(frame_index: int, sensor: str) -> PointSet | None:
        t0 = time.perf_counter()
        try:
            return reader.points(key, frame_index, sensor)
        finally:
            if report is not None:
                report.seconds[f"points_{sensor}"] += time.perf_counter() - t0

    return RecordingData(
        info=info,
        metadata=reader.metadata(key),
        calibration=reader.calibration(key),
        frames=frames,
        labels=[reader.labels(key, f.index) for f in frames],
        _points=points,
    )


def _check_columns(spec: FactSpec, cols: Mapping[str, list[Any]]) -> None:
    names = [c.name for c in spec.columns]
    if set(cols) != set(names):
        diff = sorted(set(cols) ^ set(names))
        raise ValueError(f"fact '{spec.name}' returned wrong columns: {diff}")
    lengths = {len(v) for v in cols.values()}
    if len(lengths) > 1:
        raise ValueError(f"fact '{spec.name}' returned columns of different length")


def run(
    reader: DatasetReader,
    ordered: Sequence[FactSpec],
    params: Mapping[str, Any],
    dirty: set[str],
    session: BuildSession,
    progress: Callable[[dict[str, Any]], None] | None = None,
) -> RunReport:
    report = RunReport()
    infos = reader.recordings()
    check_recordings(infos)
    todo = [s for s in ordered if s.name in dirty]
    report.n_recordings = len(infos)
    for i, info in enumerate(infos):
        t_rec = time.perf_counter()
        where = f"recording {info.recording_key[:12]}"
        try:
            t0 = time.perf_counter()
            data = load_recording(reader, info, report)
            report.seconds["load_recording"] += time.perf_counter() - t0
        except Exception as exc:
            report.problems.append(Problem("LOAD_FAILED", where, safe_error(exc)))
            report.skipped_recordings.append(info.recording_key)
            for spec in todo:
                report.failed[spec.name].append(info.recording_key)
            continue
        report.frames += len(data.frames)
        issues = getattr(reader, "data_issues", None)  # optional: things the reader had to leave out or change
        for code, text in (issues(info.recording_key) if issues else []):
            report.problems.append(Problem(code, where, text))
        results: dict[str, Columns] = {}
        for spec in todo:
            inputs: dict[str, Columns] = {}
            missing = None
            for need in spec.needs:
                if need in results:
                    inputs[need] = results[need]
                elif need not in dirty and (prev := session.read_previous(need, info.recording_key)) is not None:
                    inputs[need] = prev
                else:
                    missing = need
                    break
            if missing is not None:
                report.failed[spec.name].append(info.recording_key)
                report.problems.append(Problem("SKIPPED", f"{where}, {spec.name}", f"input '{missing}' is missing"))
                continue
            t0 = time.perf_counter()
            try:
                cols = spec.compute(data, inputs, params[spec.name])
                _check_columns(spec, cols)
                prepared = session.prepare(spec, cols)  # a wrong type is a problem of this group, not a stop
            except DuplicateKeyError:
                raise
            except Exception as exc:
                report.failed[spec.name].append(info.recording_key)
                report.problems.append(Problem("GROUP_FAILED", f"{where}, {spec.name}", safe_error(exc)))
                continue
            finally:
                report.seconds[f"fact:{spec.name}"] += time.perf_counter() - t0
            results[spec.name] = cols
            session.append(spec, info.recording_key, prepared)
        if progress:
            progress(
                {
                    "event": "recording",
                    "index": i + 1,
                    "of": len(infos),
                    "recording": info.recording_key,
                    "frames": len(data.frames),
                    "seconds": round(time.perf_counter() - t_rec, 3),
                }
            )
    return report
