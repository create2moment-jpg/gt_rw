"""The evaluation range against the project's own code (read-only, run as plain Python, nothing of it is copied here): the bounds check of its
box label loader, and its range filter followed by its matching. Runs only where SENSOR_STATE_PROJECT_MATCHER_SOURCE names the project's file with
``_match_boxes``. It lives here because the module ``sensor_state`` itself knows no project."""

from __future__ import annotations

import ast
import os
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import numpy as np
import pytest
from sensor_state.core.eval_range import EvalRange, Grid
from sensor_state.matching.greedy_center_bev import GreedyCenterBev
from sensor_state.matching.port import Boxes, MatchRule

MATCHER_SOURCE = "SENSOR_STATE_PROJECT_MATCHER_SOURCE"
GRID = (-96.0, 192.0, -48.0, 48.0)


def test_the_grid_lets_in_the_labels_the_loader_of_the_project_lets_in():
    """Its own bounds check on its own cell numbers, run on numpy (it needs no torch for that)."""
    source = os.environ.get(MATCHER_SOURCE)
    roots = [p for p in Path(source).parents if (p / "xtorch_common").is_dir()] if source else []
    loader, grid_file = ((roots[0] / "xtorch_common/src/xtorch_common/datasets/common/bev_box3d_loader.py", roots[0] / "xtorch/src/xtorch/geometry/volumes/volumetric_grid.py")
                         if roots else (None, None))
    if loader is None or grid_file is None or not loader.is_file() or not grid_file.is_file():
        pytest.skip(f"set {MATCHER_SOURCE} to a file of the project that also has its box label loader (read-only)")

    class Tensor(np.ndarray):
        def to(self, kind: Any) -> Any:
            return self.astype(kind)

    cells = _method(grid_file, "compute_grid_indices", {"torch": SimpleNamespace(Tensor=np.ndarray, int32=np.int32)})
    add_box = next(n for n in ast.walk(ast.parse(loader.read_text(encoding="utf-8"))) if isinstance(n, ast.FunctionDef) and n.name == "add_box")
    bounds = [n for n in add_box.body if isinstance(n, ast.Assign) and isinstance(n.targets[0], ast.Name) and n.targets[0].id in ("bound_x", "bound_y")]
    assert len(bounds) == 2, "the loader checks its bounds in another way now: read it again"
    check = compile(ast.fix_missing_locations(ast.Module(body=list(bounds), type_ignores=[])), "<bounds>", "exec")
    rng = np.random.default_rng(3)
    xy = np.concatenate([np.stack([rng.uniform(-120, 220, 4000), rng.uniform(-60, 60, 4000)], axis=1),
                         [(x, y) for x in (-96.1, -96.0, -95.9, 0.0, 191.9, 192.0, 192.1) for y in (-48.1, -48.0, -47.9, 0.0, 47.9, 48.0, 48.1)]])
    ours = Grid(*GRID).inside(xy[:, 0], xy[:, 1])
    for cell in (0.125, 0.5, 1.0):
        low = np.array([-96.0, -48.0], dtype=np.float32).view(Tensor)
        me = SimpleNamespace(_volume=SimpleNamespace(cartesian2coords=lambda p: p, lower_coord=low), _cell_size=np.array([cell, cell], dtype=np.float32))
        numbers = cells(me, xy.astype(np.float32).view(Tensor))
        scope: dict[str, Any] = {"bev_coordinates": np.asarray(numbers).T, "self": SimpleNamespace(num_cells=(int(288 / cell), int(96 / cell))), "BEV_GRID_AXIS_X": 0, "BEV_GRID_AXIS_Y": 1}
        exec(check, scope)
        assert (scope["bound_x"] & scope["bound_y"]).tolist() == ours.tolist()
    assert 0 < ours.sum() < len(ours)


def _method(path: Path, name: str, scope: dict[str, Any]) -> Any:
    """One function of the read-only project as plain Python (nothing of it is copied here)."""
    node = next((n for n in ast.walk(ast.parse(path.read_text(encoding="utf-8"))) if isinstance(n, ast.FunctionDef) and n.name == name), None)
    if node is None:
        pytest.skip(f"{path.name} has no {name}")
    node.decorator_list, node.returns = [], None
    for a in [*node.args.args, *node.args.kwonlyargs]:
        a.annotation = None
    exec(compile(ast.fix_missing_locations(ast.Module(body=[node], type_ignores=[])), f"<{name}>", "exec"), scope)
    return scope[name]


def test_filter_and_matching_give_the_pairs_of_the_project():
    source = os.environ.get(MATCHER_SOURCE)
    utils = Path(source).with_name("detection_metric_utils.py") if source else None
    if source is None or utils is None or not utils.is_file():
        pytest.skip(f"set {MATCHER_SOURCE} to the project's file with _match_boxes, beside the one with its range filter (read-only)")
    keep = _method(utils, "_filter_by_argument", {"np": np, "cast": cast, "NDArray": np.ndarray, "Any": Any, "CENTER_XY": slice(0, 2), "EvalBoxes": lambda *parts, **named: named.get("frame_tokens", parts[2] if len(parts) > 2 else None)})
    fn = _method(Path(source), "_match_boxes", {"np": np})
    names, metres = np.array(["PassengerCar", "Pedestrian"], dtype=object), np.array([40, 25], dtype=np.int64)
    judged = EvalRange(40, {"Pedestrian": 25})
    rng, crossing = np.random.default_rng(7), 0

    def project_filter(xy: np.ndarray, cls: np.ndarray, score: np.ndarray | None) -> np.ndarray:
        ids = np.arange(len(xy))
        me = SimpleNamespace(num_frames=1, boxes=[xy], labels=[cls], frame_tokens=[ids], scores=None if score is None else [score], subsets=[ids], boxes_2d=None, in_image=None)
        return keep(me, metres, "distance")[0]

    for _ in range(3000):
        nl, np_ = int(rng.integers(0, 12)), int(rng.integers(0, 25))
        lxy = np.stack([rng.choice([20.0, 36.0], nl) + rng.uniform(0, 8, nl), rng.uniform(-2, 2, nl)], axis=1)
        pxy = np.stack([rng.choice([20.0, 36.0], np_) + rng.uniform(0, 8, np_), rng.uniform(-2, 2, np_)], axis=1)
        if nl:
            lxy[0] = (24.0, 32.0)  # exactly 40 m
        lc, pc, score = rng.integers(0, 2, nl), rng.integers(0, 2, np_), rng.uniform(0.05, 1.0, np_)
        li, pi = project_filter(lxy, lc, None), project_filter(pxy, pc, score)
        assert li.tolist() == np.flatnonzero(judged.inside(lxy[:, 0], lxy[:, 1], names[lc])).tolist()
        assert pi.tolist() == np.flatnonzero(judged.inside(pxy[:, 0], pxy[:, 1], names[pc])).tolist()
        theirs: set[tuple[int, int]] = set()
        for c in (0, 1):
            a, b = li[lc[li] == c], pi[pc[pi] == c]
            if a.size and b.size:
                dist = np.hypot(lxy[a, 0][:, None] - pxy[b, 0][None], lxy[a, 1][:, None] - pxy[b, 1][None])
                _, _, p_ids, g_ids, _ = fn(dist, np.argsort(score[b])[::-1], score[b], b, a, 2.0)
                theirs |= {(int(g), int(p)) for g, p in zip(g_ids, p_ids, strict=True)}

        def ours(a: np.ndarray, b: np.ndarray, cls_l: np.ndarray = lc, cls_p: np.ndarray = pc, l_: np.ndarray = lxy, p_: np.ndarray = pxy, s: np.ndarray = score) -> set[tuple[int, int]]:
            got = GreedyCenterBev().match(Boxes.make(l_[a, 0], l_[a, 1], class_id=cls_l[a], row=a), Boxes.make(p_[b, 0], p_[b, 1], class_id=cls_p[b], score=s[b], row=b), MatchRule(2.0, True))
            return got.as_set()

        assert ours(li, pi) == theirs
        after = {(g, p) for g, p in ours(np.arange(nl), np.arange(np_)) if g in li and p in pi}
        crossing += after != theirs
    assert crossing > 50  # filtering finished pairs is not the same: that is why the run is matched again
