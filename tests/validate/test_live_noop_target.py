"""W38 B6: live check L2.2 (drop + no-op scale) uses a feature map the run has, so a 1v5r run (no lidar) reports
PASS or FAIL, never "not run"; the default sweep targets are the run's own sensor groups."""
from __future__ import annotations

import json
from typing import Any

import pytest
from gpuval import bundles as B  # pyrefly: ignore[missing-import]
from gpuval.stages import live as LV  # pyrefly: ignore[missing-import]

CAM = {"id": "CAM_FRONT_s8", "sensor": "CAM_FRONT", "kind": "camera", "stride": 8}
RADAR = {"id": "radar", "sensor": "radar", "kind": "bev", "stride": None}
LIDAR = {"id": "lidar_s8", "sensor": "lidar", "kind": "bev", "stride": 8}


def _run(tmp_path, fms: list[dict]):
    (tmp_path / "manifest.json").write_text(json.dumps({"model": {"feature_maps": fms}}), encoding="utf-8")
    return tmp_path


class FakeSc:
    def __init__(self) -> None:
        self.checks: dict[str, Any] = {}

    def ok(self, id: str, title: str, cond: bool | None, **kw: Any) -> bool:
        self.checks[id] = ("SKIP" if cond is None else "PASS" if cond else "FAIL", kw.get("value"))
        return bool(cond)

    def check(self, id: str, title: str, status: str, *a: Any, **kw: Any) -> None:
        self.checks[id] = (status, None)


class FakeSrv:
    """A model server that scores slot 3 as 0.5 and refuses ``scale_input`` on the lidar group when it has none."""

    def __init__(self, has_lidar: bool) -> None:
        self.has_lidar = has_lidar
        self.sent: list[list[dict]] = []

    def call(self, method: str, path: str, body: dict | None = None, **kw: Any):
        ivs = (body or {}).get("interventions") or []
        self.sent.append(ivs)
        if any(iv.get("op") == "scale_input" and iv.get("target") == "lidar" for iv in ivs) and not self.has_lidar:
            return 422, {}, {"error": "this model has no lidar feature map"}, 1.0
        return 200, {}, {"slots": {"3": {"new": [{"score": 0.5}]}}}, 1.0


def test_noop_target_is_a_camera_map_of_the_run(tmp_path):
    assert B.noop_scale_target(_run(tmp_path, [RADAR, CAM])) == "CAM_FRONT_s8"
    assert B.noop_scale_target(_run(tmp_path, [RADAR])) == "radar"
    assert B.noop_scale_target(_run(tmp_path, [])) is None
    assert B.sweep_targets(_run(tmp_path, [CAM, RADAR])) == ["camera_all", "radar"]
    assert B.sweep_targets(_run(tmp_path, [CAM, LIDAR, RADAR])) == ["camera_all", "lidar", "radar"]


@pytest.mark.parametrize("fms,has_lidar", [([CAM, RADAR], False), ([CAM, LIDAR], True)])
def test_l2_livehooks_path_never_reports_not_run_when_a_slot_was_dropped(tmp_path, monkeypatch, fms, has_lidar):
    bundle = _run(tmp_path, fms)
    monkeypatch.setattr(B, "ablation_rows", lambda *a, **k: {3: {"drop:camera_all": 0.5}})
    monkeypatch.setattr(LV, "_score", lambda res, slot: 0.5 if isinstance(res, dict) and "slots" in res else None)
    sc, srv = FakeSc(), FakeSrv(has_lidar)
    LV._l2(sc, srv, "sid", bundle, "s", 0, 1e-3, {})  # type: ignore[arg-type]
    status, value = sc.checks["L2_livehooks_path"]
    assert status == "PASS", (status, value)
    scales = [iv for ivs in srv.sent for iv in ivs if iv["op"] == "scale_input"]
    assert scales and (has_lidar or all(iv["target"] != "lidar" for iv in scales))


def test_l2_reports_fail_when_the_combined_request_is_refused(tmp_path, monkeypatch):
    bundle = _run(tmp_path, [CAM, RADAR])
    monkeypatch.setattr(B, "ablation_rows", lambda *a, **k: {3: {"drop:camera_all": 0.5}})
    monkeypatch.setattr(LV, "_score", lambda res, slot: 0.5 if isinstance(res, dict) and "slots" in res else None)

    class Refusing(FakeSrv):
        def call(self, method, path, body=None, **kw):
            if len((body or {}).get("interventions") or []) == 2:
                return 422, {}, {"error": "x"}, 1.0
            return super().call(method, path, body)

    sc = FakeSc()
    LV._l2(sc, Refusing(False), "sid", bundle, "s", 0, 1e-3, {})  # type: ignore[arg-type]
    assert sc.checks["L2_livehooks_path"][0] == "FAIL"
