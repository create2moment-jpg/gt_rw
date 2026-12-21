"""Run difference finder (where do two runs differ most, no ground truth): the frame score, the job over crafted runs, the cache, the
feature switch (off by default) and the routes."""
from __future__ import annotations

import http.client
import json
import os
import threading
import time
from typing import Any

import helpers
import pytest
from gtdebug_backend import ext
from gtdebug_backend.jobs.core import run_signature
from gtdebug_backend.run_diff import job as JOB
from gtdebug_backend.run_diff.diff import frame_diff
from gtdebug_backend.run_diff.settings import SETTINGS
from gtdebug_backend.server import App, make_server
from gtdebug_backend.settings import registry as R
from gtdebug_backend.store import BadRequest, Store
from helpers import BundleBuilder, det

WS = helpers.WS
CAR, PED = 0, 2


def d(i: int, cls: int, x: float, y: float = 0.0, score: float = 0.9) -> dict:
    return det(i, i, cls, score, x, y)


# ------------------------------------------------------------------------------------------------ one frame


def test_identical_detections_score_zero_and_no_gt_is_needed():
    dets = [d(0, CAR, 10), d(1, PED, 20, 3)]
    r = frame_diff(dets, [dict(x) for x in dets], 2.0, 0.3)
    assert r["score"] == 0 and r["matched"] == 2 and r["moved"] == 0 and r["only_a"] == r["only_b"] == r["class_changed"] == 0
    assert frame_diff([], [], 2.0, 0.3)["score"] == 0


def test_a_missing_and_an_extra_detection_count_one_each():
    r = frame_diff([d(0, CAR, 10), d(1, CAR, 30)], [d(0, CAR, 10), d(1, PED, 60)], 2.0, 0.3)
    assert (r["only_a"], r["only_b"], r["matched"], r["class_changed"], r["score"]) == (1, 1, 1, 0, 2.0)


def test_a_moved_pair_scores_its_distance_over_the_threshold():
    r = frame_diff([d(0, CAR, 10)], [d(0, CAR, 11)], 2.0, 0.3)
    assert r["moved"] == 1 and r["moved_mean"] == 1.0 and r["score"] == 0.5 and r["only_a"] == r["only_b"] == 0
    assert frame_diff([d(0, CAR, 10)], [d(0, CAR, 12)], 2.0, 0.3)["only_a"] == 1      # at the threshold: no pair (the matcher's strict <)


def test_a_class_change_is_one_pair_scoring_one():
    r = frame_diff([d(0, CAR, 10)], [d(0, PED, 10.2)], 2.0, 0.3)
    assert (r["class_changed"], r["only_a"], r["only_b"], r["matched"], r["score"]) == (1, 0, 0, 0, 1.0)


def test_the_score_threshold_and_distance_threshold_decide_what_takes_part():
    a, b = [d(0, CAR, 10, score=0.5)], [d(0, CAR, 10, score=0.1), d(1, CAR, 40, score=0.2)]
    assert frame_diff(a, b, 2.0, 0.3)["only_a"] == 1                      # B's detections are below the threshold
    assert frame_diff(a, b, 2.0, 0.05)["score"] == 1.0                    # now B's second detection counts, the first matches
    near = ([d(0, CAR, 10)], [d(0, CAR, 13)])
    assert frame_diff(*near, 2.0, 0.3)["score"] == 2.0 and frame_diff(*near, 4.0, 0.3)["score"] == 0.75


# ------------------------------------------------------------------------------------------------ runs, job, routes


def _run(runs: str, rid: str, shift: dict[tuple[str, int], tuple[str, float]] | None = None, seqs=("s1", "s2"), n: int = 12) -> None:
    """Two cars and a pedestrian per frame; ``shift[(seq, frame)] = ('move' | 'drop' | 'cls', amount)`` plants the difference."""
    b = BundleBuilder(runs, rid)
    for s in seqs:
        for i in range(n):
            dets = [d(0, CAR, 10 + 0.1 * i), d(1, CAR, 30), d(2, PED, 20, 3)]
            what = (shift or {}).get((s, i))
            if what and what[0] == "move":
                dets[0] = d(0, CAR, 10 + 0.1 * i + what[1])
            elif what and what[0] == "drop":
                dets.pop(1)
            elif what and what[0] == "cls":
                dets[2] = d(2, CAR, 20, 3)
            b.add_frame(s, i, [], dets)
    b.write()


@pytest.fixture(scope="module")
def runs() -> str:
    root = helpers.tmpdir()
    _run(root, "base")
    _run(root, "same")
    _run(root, "var", {("s1", 3): ("move", 1.0), ("s1", 5): ("drop", 0), ("s2", 7): ("cls", 0), ("s2", 8): ("move", 0.5)})
    _run(root, "other", seqs=("z",))
    return root


@pytest.fixture()
def reg(tmp_path):
    prev = R.set_registry(R.SettingsRegistry(WS, env={}, user_file=str(tmp_path / "u.toml")))
    yield R.registry()
    R.set_registry(prev)


def _compute(store: Store, a: str, b: str, thr: tuple[float, float] = (2.0, 0.3)) -> dict:
    ra, rb = store.get(a), store.get(b)
    spec = JOB.RunDiffSpec(ra, rb, {"dist_thr": thr[0], "score_thr": thr[1]}, (run_signature(ra), run_signature(rb)), JOB.common_frames(ra, rb))
    return spec.merge(dict(zip((u.id for u in spec.units), spec.compute(spec.units), strict=True)), {})


def test_identical_runs_have_no_difference(runs):
    doc = _compute(Store(runs), "base", "same")
    assert doc["totals"]["score"] == 0 and doc["top"] == [] and doc["totals"]["frames"] == 24 and doc["totals"]["differing"] == 0
    assert doc["errors"] == [] and "not say which run is better" in doc["note"]


def test_the_planted_differences_are_ranked_and_totalled(runs):
    doc = _compute(Store(runs), "base", "var")
    t = doc["totals"]
    assert (t["only_a"], t["only_b"], t["class_changed"], t["moved"], t["differing"]) == (1, 0, 1, 2, 4)
    assert t["score"] == pytest.approx(1.0 + 1.0 + 0.5 + 0.25) and t["score_per_frame"] == round(t["score"] / 24, 4)
    assert [(r["seq"], r["frame"]) for r in doc["top"]] == [("s1", 5), ("s2", 7), ("s1", 3), ("s2", 8)]      # ties: sequence, then frame
    assert doc["top"][0]["only_a"] == 1 and doc["top"][1]["class_changed"] == 1 and doc["top"][3]["moved_mean"] == 0.5
    assert [s["seq"] for s in doc["sequences"]] == ["s1", "s2"] and max(p[1] for p in doc["sequences"][0]["series"]) == 1.0


def test_the_ranking_is_sorted_and_limited():
    assert JOB.series([(i, float(i % 7)) for i in range(1000)]) and len(JOB.series([(i, 1.0) for i in range(1000)])) <= JOB.SERIES_POINTS
    units = [{"seq": "s", "totals": {**dict.fromkeys(JOB.COUNTS, 0), "frames": 60, "differing": 60, "score": 60.0},
              "top": [{"seq": "s", "frame": i, "score": float(i)} for i in range(60, 0, -1)][:JOB.TOP_FRAMES], "series": []}]
    doc = JOB.merge_units({}, units)
    assert len(doc["top"]) == JOB.TOP_FRAMES and doc["top"][0]["score"] == 60.0


def test_runs_that_cannot_be_compared_are_refused(runs):
    store = Store(runs)
    with pytest.raises(BadRequest, match="same run"):
        JOB.common_frames(store.get("base"), store.get("base"))
    with pytest.raises(BadRequest, match="share no frame"):
        JOB.common_frames(store.get("base"), store.get("other"))


class _Server:
    def __init__(self, runs: str, tmp_path) -> None:
        self.srv = make_server(App(runs, str(tmp_path / "sessions"), os.path.join(WS, "frontend")), "127.0.0.1", 0)
        self.port = self.srv.server_address[1]
        threading.Thread(target=self.srv.serve_forever, daemon=True).start()

    def call(self, method: str, path: str, body: Any = None, headers: dict | None = None) -> tuple[int, Any]:
        c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=120)
        c.request(method, path, json.dumps(body) if body is not None else None,
                  {**({"Content-Type": "application/json"} if body is not None else {}), **(headers or {})})
        r = c.getresponse()
        data = r.read()
        c.close()
        return r.status, json.loads(data or b"null")

    def post(self, body: dict) -> tuple[int, Any]:
        st, doc = self.call("POST", "/api/x/run_diff/frames", {**body, "wait": 60})
        for _ in range(300):
            if st != 202:
                break
            time.sleep(0.2)
            st, doc = self.call("POST", "/api/x/run_diff/frames", {**body, "wait": 5})
        return st, doc

    def close(self) -> None:
        self.srv.shutdown()
        self.srv.server_close()


def test_the_feature_is_off_by_default_and_does_no_work(runs, reg, tmp_path):
    decl = next(x for x in SETTINGS if x["key"] == "run_diff.enabled")
    assert decl["default"] is False and not decl.get("locked") and decl["description"]
    assert R.registry().resolve(None)["run_diff.enabled"]["value"] is False
    s = _Server(runs, tmp_path)
    try:
        st, doc = s.call("GET", "/api/x/run_diff")
        assert st == 200 and doc["enabled"] is False and doc["routes"] == []
        st, err = s.call("POST", "/api/x/run_diff/frames", {"a": "base", "b": "var"})
        assert st == 404 and "run_diff.enabled" in err["error"]["message"]
        assert s.call("GET", "/api/x/player/fields")[0] == 200
    finally:
        s.close()


def test_the_route_runs_the_job_caches_and_guards_the_origin(runs, reg, tmp_path):
    reg.set_values({"run_diff.enabled": True})
    s = _Server(runs, tmp_path)
    try:
        assert s.call("GET", "/api/x/run_diff")[1]["enabled"] is True
        st, doc = s.post({"a": "base", "b": "var"})
        assert st == 200 and doc["totals"]["differing"] == 4 and doc["params"] == {"dist_thr": 2.0, "score_thr": 0.3}
        assert s.post({"a": "base", "b": "var"})[1] == doc                                  # from the cache
        assert s.post({"a": "base", "b": "var", "dist_thr": 4})[1]["params"]["dist_thr"] == 4.0      # thresholds are part of the key
        assert s.post({"a": "base", "b": "same"})[1]["totals"]["score"] == 0
        assert s.call("POST", "/api/x/run_diff/frames", {"a": "base"})[0] == 400
        assert s.post({"a": "base", "b": "other"})[0] == 400
        st, _ = s.call("POST", "/api/x/run_diff/frames", {"a": "base", "b": "var"}, {"Origin": "http://attacker.example"})
        assert st == 403
    finally:
        s.close()


def test_the_extension_is_registered():
    assert ext.get("run_diff") is not None
