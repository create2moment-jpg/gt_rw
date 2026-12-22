"""Parity of ``greedy_center_bev`` with the project's ``_match_boxes``, without the project's environment.

The function is pure Python under ``@jit``. The test reads its SOURCE from the read-only reference (the path is in the
environment variable below; without it the tests are skipped), removes the decorator, runs it as plain Python and compares
its pairs with ours on thousands of random frames: frames with and without ties, empty frames, several classes.
Nothing of the project is copied into this repository.
"""

from __future__ import annotations

import ast
import os
from pathlib import Path

import numpy as np
import pytest

from sensor_state.matching.greedy_center_bev import GreedyCenterBev
from sensor_state.matching.port import Boxes, MatchRule, tie_order

ENV = "SENSOR_STATE_PROJECT_MATCHER_SOURCE"
THRESHOLD = 2.0
MATCHER = GreedyCenterBev()


def _load_reference():
    path = os.environ.get(ENV)
    if not path or not Path(path).is_file():
        pytest.skip(f"set {ENV} to the reference file that defines _match_boxes (read-only) to run the parity test")
    source = Path(path).read_text(encoding="utf-8")
    node = next((n for n in ast.parse(source).body if isinstance(n, ast.FunctionDef) and n.name == "_match_boxes"), None)
    if node is None:
        pytest.skip(f"{ENV} points to a file without _match_boxes")
    node.decorator_list = []  # no @jit: plain Python
    node.returns = None
    for a in [*node.args.args, *node.args.kwonlyargs]:
        a.annotation = None
    module = ast.fix_missing_locations(ast.Module(body=[node], type_ignores=[]))
    scope: dict = {"np": np}
    exec(compile(module, "<_match_boxes>", "exec"), scope)
    return scope["_match_boxes"]


@pytest.fixture(scope="module")
def reference():
    return _load_reference()


def project_pairs(fn, lab: Boxes, pred: Boxes, *, own_sort: bool) -> set[tuple[int, int]]:
    """The project's way: per class, centre distance by cdist, highest score first. ``own_sort`` uses the project's
    ``np.argsort(scores)[::-1]``; otherwise our tie order is handed over (the adapter does that)."""
    out: set[tuple[int, int]] = set()
    for cls in np.unique(np.concatenate([lab.class_id, pred.class_id])):
        li, pi = np.flatnonzero(lab.class_id == cls), np.flatnonzero(pred.class_id == cls)
        if li.size == 0 or pi.size == 0:
            continue
        l_sub, p_sub = lab.take(li), pred.take(pi)
        dist = np.hypot(l_sub.x_m[:, None] - p_sub.x_m[None, :], l_sub.y_m[:, None] - p_sub.y_m[None, :])
        sortind = np.argsort(p_sub.score)[::-1] if own_sort else tie_order(p_sub)
        _, _, pred_ids, gt_ids, _ = fn(dist, sortind, p_sub.score, p_sub.row, l_sub.row, THRESHOLD)
        out |= set(zip((int(g) for g in gt_ids), (int(p) for p in pred_ids), strict=True))
    return out


def frame(rng: np.random.Generator, *, coarse: bool) -> tuple[Boxes, Boxes]:
    nl, npred = int(rng.integers(0, 14)), int(rng.integers(0, 40))
    if coarse:  # a coarse grid and few distinct scores: equal scores and equal distances are common
        pos = lambda n: rng.integers(0, 12, n).astype(float) * 0.5  # noqa: E731
        scores = rng.integers(1, 6, npred) / 10.0
    else:
        pos = lambda n: rng.uniform(0.0, 40.0, n)  # noqa: E731
        scores = rng.uniform(0.05, 1.0, npred)
    lab = Boxes.make(pos(nl), rng.uniform(-6, 6, nl) if not coarse else pos(nl) - 3.0, class_id=rng.integers(0, 3, nl))
    pred = Boxes.make(pos(npred), rng.uniform(-6, 6, npred) if not coarse else pos(npred) - 3.0,
                      class_id=rng.integers(0, 3, npred), score=scores)
    return lab, pred


def test_same_pairs_as_the_project_on_random_frames_without_ties(reference):
    rng = np.random.default_rng(20261222)
    empty = checked = 0
    for _ in range(5000):
        lab, pred = frame(rng, coarse=False)
        ours = MATCHER.match(lab, pred, MatchRule(THRESHOLD, True)).as_set()
        assert ours == project_pairs(reference, lab, pred, own_sort=True), "the project's own sort order"
        assert ours == project_pairs(reference, lab, pred, own_sort=False), "our order handed over"
        empty += lab.n == 0 or pred.n == 0
        checked += 1
    assert checked == 5000 and empty > 100, "the frames include empty ones"


def test_same_pairs_as_the_project_with_ties_when_our_order_is_handed_over(reference):
    """Equal scores and equal distances. The project sorts with ``np.argsort(scores)[::-1]``, which does not define the
    order of equal scores, so the adapter hands over OUR order; then the function gives exactly our pairs."""
    rng = np.random.default_rng(7)
    tied = differ = 0
    for _ in range(5000):
        lab, pred = frame(rng, coarse=True)
        ours = MATCHER.match(lab, pred, MatchRule(THRESHOLD, True)).as_set()
        assert ours == project_pairs(reference, lab, pred, own_sort=False)
        if len(np.unique(pred.score)) < pred.n:
            tied += 1
            differ += ours != project_pairs(reference, lab, pred, own_sort=True)
    assert tied > 1000
    print(f"\nparity with ties: {tied} frames with equal scores; the project's own argsort order gave other pairs in {differ}")


def test_strict_threshold_and_empty_inputs_in_the_reference_function(reference):
    dist = np.array([[2.0]])
    assert reference(dist, np.array([0]), np.array([0.9]), np.array([5]), np.array([7]), 2.0)[2] == []  # distance == limit: no pair
    assert reference(np.zeros((0, 2)), np.array([0, 1]), np.array([0.9, 0.8]), np.array([1, 2]), np.array([], dtype=int), 2.0)[2] == []
    assert reference(np.zeros((2, 0)), np.array([], dtype=int), np.array([]), np.array([], dtype=int), np.array([1, 2]), 2.0)[2] == []
