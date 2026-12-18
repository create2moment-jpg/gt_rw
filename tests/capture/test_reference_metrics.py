"""run_capture --reference-metrics (W38 phase C): the reference's DetectionMetric fed through the task's own metric
registries (fakes, no torch), the manifest section, and the refusals."""
from __future__ import annotations

import json
from types import SimpleNamespace as NS

import pytest
from gtdebug_capture import reference_metrics as RM
from gtdebug_capture import run_capture as rc
from gtdebug_capture.bundle_writer import BundleError, BundleWriter


class FakeMetric:
    """Records what the evaluator was fed; ``compute`` returns the reference's shape {subset: {metric: value}}."""

    def __init__(self, fail_updates: bool = False):
        self.storage_folder = "/somewhere/outside"
        self.plot_folder = "/somewhere/plots"
        self._class_confusion_metric = object()
        self.calls: list[tuple] = []
        self.fail_updates = fail_updates

    def update(self, preds, gt):
        if self.fail_updates:
            raise KeyError("BOX_3D")
        self.calls.append((preds, gt))

    def compute(self):
        n = len(self.calls)
        return {"rear": {"car.AP": 0.1, "all.mAP": 0.5 + n / 100, "all.mATE": float("nan"), "car.num_samples": 7, "all.num_samples": 7, "per_dist": Arr([1, 2]),
                         "frame": object()}}


class Scalar:
    def __init__(self, v):
        self.v = v

    def item(self):
        return self.v

    def numel(self):
        return 1


class Arr:
    def __init__(self, v):
        self.v = v

    def tolist(self):
        return self.v

    def numel(self):
        return len(self.v)


def reg(identifier, metric=None):
    return NS(metric_identifier=identifier, metric=metric or FakeMetric(),
              predictions_access_function=lambda p: ("preds", p), targets_access_function=lambda b: ("gt", b))


def test_only_the_detection_metrics_are_selected_with_their_sector_names():
    regs = [reg("sparse_detection_nuscenes_detection"), reg("sparse_detection_nuscenes_detection_fov_fc1"),
            reg("sparse_detection_nuscenes_detection_fov_radar-only"), reg("sparse_detection_motmetrics_tracking"),
            reg("sparse_detection_elliptic_detection"), reg("nuscenes_detection")]
    assert sorted(RM.select_registries(regs)) == ["all", "fc1", "radar-only"]
    assert RM.sector_of("t_nuscenes_detection_fov_") is None


def test_updates_go_through_the_access_functions_and_compute_is_cleaned():
    full, fc1 = reg("t_nuscenes_detection"), reg("t_nuscenes_detection_fov_fc1")
    rm = RM.ReferenceMetrics({"all": full, "fc1": fc1}, score_threshold=0.3)
    assert full.metric.storage_folder is None and full.metric.plot_folder is None      # nothing written outside
    assert full.metric._class_confusion_metric is None
    for i in range(3):
        rm.update({"task": i}, {"batch": i})
    assert full.metric.calls[1] == (("preds", {"task": 1}), ("gt", {"batch": 1}))
    out = rm.finish()
    json.dumps(out)                                                                   # JSON safe
    assert out["forwards"] == 3 and out["score_threshold"] == 0.3
    m = out["sectors"]["all"]["rear"]
    assert m["all.mAP"] == pytest.approx(0.53) and m["all.mATE"] is None            # NaN -> null; the reference's own key names
    assert m["all.num_samples"] == 7 and m["car.AP"] == 0.1
    assert m["per_dist"] == [1, 2] and m["frame"] is None                           # short arrays kept, objects dropped
    assert "errors" not in out and "evaluator" in out


def test_a_failing_evaluator_never_stops_the_capture_and_is_reported():
    bad, good = reg("t_nuscenes_detection_fov_fc1", FakeMetric(fail_updates=True)), reg("t_nuscenes_detection")
    rm = RM.ReferenceMetrics({"fc1": bad, "all": good})
    for _ in range(5):
        rm.update({}, {})
    out = rm.finish()
    assert "fc1" in out["errors"] and "KeyError" in out["errors"]["fc1"] and "fc1" not in out["sectors"]
    assert "all" in out["sectors"]
    boom = RM.ReferenceMetrics({"all": reg("t_nuscenes_detection")})
    out2 = boom.finish(compute=lambda m: (_ for _ in ()).throw(RuntimeError("no GT")))
    assert out2["errors"]["all"].startswith("compute failed: RuntimeError") and out2["sectors"] == {}


def test_skipped_without_ground_truth_or_a_model():
    assert "no ground truth" in (RM.skip_reason(NS(source="scene")) or "")
    assert "no detections" in (RM.skip_reason(NS(no_model=True)) or "")
    assert RM.skip_reason(NS(source="loomy")) is None
    notes: list[str] = []
    caps = {"sd": {"task": NS(metrics=[reg("sd_nuscenes_detection")], _config=NS(eval_objectness_threshold=0.3))}}
    assert RM.attach(caps, NS(source="scene"), notes=notes.append) == {} and "skipped" in notes[0]
    got = RM.attach(caps, NS(source="loomy"), notes=notes.append)
    assert list(got) == ["sd"] and got["sd"].score_threshold == 0.3
    assert RM.attach({"sd": {"task": NS(metrics=[])}}, NS(source="loomy"), notes=notes.append) == {}
    assert "no detection metric" in notes[-1]


def test_off_by_default_and_the_flag_parses():
    assert rc.parse_args(["--checkpoint", "x.ckpt"]).reference_metrics is False
    assert rc.parse_args(["--checkpoint", "x.ckpt", "--reference-metrics"]).reference_metrics is True


def test_the_manifest_section_is_written_and_bumps_the_schema(tmp_path):
    w = BundleWriter(tmp_path / "run", run_id="r", live=False)
    assert "reference_metrics" not in w.manifest() and w.manifest()["schema_version"] == "1.1.0"
    w.set_extra("reference_metrics", {"sectors": {"all": {"rear": {"mean_ap": 0.5}}}})
    m = w.manifest()
    assert m["reference_metrics"]["sectors"]["all"]["rear"]["mean_ap"] == 0.5 and m["schema_version"] == "1.5.0"
    with pytest.raises(BundleError):
        w.set_extra("model", {})


def test_a_parallel_merge_drops_the_partial_numbers(tmp_path):
    from gtdebug_capture.parallel_plan import merge_parts

    parts = []
    for i in range(2):
        w = BundleWriter(tmp_path / f"p{i}", run_id=f"p{i}", live=False)
        w.update_model(classes=["car"])
        w.begin_sequence(f"s{i}")
        w.set_extra("reference_metrics", {"sectors": {}})
        w.finalize()
        parts.append(w.run_dir)
    res = merge_parts(parts, tmp_path / "merged", "merged")
    man = json.loads((tmp_path / "merged" / "manifest.json").read_text(encoding="utf-8"))
    assert res["parts"] == 2 and "reference_metrics" not in man
    assert any(n.get("id") == "REFERENCE-METRICS" for n in man["model"]["notes"])


def test_the_reference_key_names_pass_through_unchanged_and_all_keys_survive_the_cap(monkeypatch):
    monkeypatch.setattr(RM, "MAX_KEYS_PER_SUBSET", 5)
    real = {f"car.AP_per_distance_{i}": 0.1 * i for i in range(20)}
    real.update({"car.AP": 0.2, "all.mAP": 0.4, "all.mATE": 0.5, "all.mASE": 0.1, "all.mAOE": 0.2, "all.mAVE": 0.3,
                 "all.mAAE": 0.05, "car.num_samples": 9, "all.num_samples": 9})
    out = RM.clean({"rear": real})["rear"]
    assert len(out) == 5 and set(out) <= set(real)
    assert {"all.mAP", "all.mATE", "all.mASE", "all.mAOE", "all.mAVE"} == set(out)   # the all.* keys come first
    assert "nd_score" not in out and "mean_ap" not in out


def test_finish_runs_the_compute_inside_the_given_grad_context():
    events: list[str] = []

    class Ctx:
        def __enter__(self):
            events.append("enter")

        def __exit__(self, *a):
            events.append("exit")

    class M(FakeMetric):
        def compute(self):
            events.append("compute")
            return {"rear": {"all.mAP": 0.5}}

    rm = RM.ReferenceMetrics({"all": reg("t_nuscenes_detection", M())})
    out = rm.finish(context=Ctx)
    assert events == ["enter", "compute", "exit"] and out["sectors"]["all"]["rear"]["all.mAP"] == 0.5
    assert RM.ReferenceMetrics({"all": reg("t_nuscenes_detection", M())}).finish()["sectors"]["all"]   # no context: as before
    assert "confusion" in (RM.ReferenceMetrics.finish.__doc__ or "")   # the dropped subclass confusion output is documented
