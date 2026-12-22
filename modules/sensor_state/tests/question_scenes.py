"""Scenes and prediction folders for the tests of matching and questions (shared by the review tests). The ego drives straight at
10 m/s; car 1 stands 15 m ahead and car 2 30 m ahead in our lane, car 3 is in the next lane, car 4 is 45 m ahead; frames are 0.5 s
apart, so 12 evaluated frames are 6 s = 1/600 hour."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

from helpers import reader_of
from run_sources import NS, pbox, write_saver_folder

import sensor_state
from sensor_state import app
from sensor_state.readers.synthetic import SceneFrame, SceneRecording, box, ego_at, lidar_points, radar_points

STEP = NS // 2
HOUR_12_FRAMES = 12 * 0.5 / 3600.0


def key(i: int) -> str:
    return f"{i + 1:064x}"


def scene(i: int, frames: int = 12, cars: Sequence[int] = (1, 2, 3), *, step: int = STEP, labelled_every: int = 1) -> SceneRecording:
    centres = {1: (15.0, 0.0, 0.75), 2: (30.0, 0.0, 0.75), 3: (20.0, 3.5, 0.75), 4: (45.0, 0.0, 0.75)}
    out = []
    for f in range(frames):
        out.append(SceneFrame(NS + f * step, [box(c, centres[c]) for c in cars], ego_at(f * step / NS * 10.0, 0.0, 0.0, 10.0),
                              radar_points([]), lidar_points([]), labelled=f % labelled_every == 0))
    return SceneRecording(key=key(i), frames=out)


def make_store(tmp_path: Path, scenes: Sequence[SceneRecording]) -> str:
    store = str(tmp_path / "store")
    assert sensor_state.build(out=store, reader=reader_of(*scenes)).exit_code == 0
    return store


def lead_boxes(score: float = 0.9, cars: Sequence[int] = (1, 2, 3)) -> list[dict[str, Any]]:
    at = {1: (15.0, 0.0), 2: (30.0, 0.0), 3: (20.0, 3.5), 4: (45.0, 0.0)}
    return [pbox(*at[c], score, track=c) for c in cars]


def write_preds(path: Path, per_rec: Mapping[int, Sequence[Sequence[dict[str, Any]] | None]], *, step: int = STEP) -> Path:
    """``per_rec``: recording index -> boxes per frame (None = frame not evaluated)."""
    return write_saver_folder(path, {key(i): [(NS + f * step, None if b is None else list(b)) for f, b in enumerate(frames)]
                                     for i, frames in per_rec.items()})


def run_and_match(store: str, folder: Path, name: str, *, path_score_min: float | None = 0.05, rules: Sequence[str] = ("strict",),
                  rules_file: str | None = None) -> str:
    added = app.add_run(store=store, reader="project_parquet", data=str(folder), run_name=name)
    assert added.exit_code == 0, added.problems
    res = app.match(store=store, run=added.result["run_id"], rules=list(rules), rules_file=rules_file, path_score_min=path_score_min)
    assert res.exit_code == 0, res.problems
    return res.result["match_set_id"]


def frames_of(recs: int, n: int, make: Callable[[int, int], list[dict[str, Any]]]) -> dict[int, list[list[dict[str, Any]]]]:
    return {i: [make(i, f) for f in range(n)] for i in range(recs)}
