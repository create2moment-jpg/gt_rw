"""GT class normalisation (capture) and the repair tool for existing bundles."""
import json
from pathlib import Path

from gtdebug_capture.convert import cover_classes, max_detection_class, normalise_gt_classes
from gtdebug_capture.fix_gt_classes import fix_bundle


def test_normalise_ignore_class_and_max_id():
    gt = [{"cls": 2}, {"cls": -1, "ignore": False}, {"cls": 7}]
    assert normalise_gt_classes(gt) == 7
    assert gt[1] == {"cls": 0, "ignore": True, "cls_raw": -1}
    assert gt[0]["cls"] == 2 and gt[2]["cls"] == 7
    assert cover_classes(["a", "b"], 3) == ["a", "b", "id_2", "id_3"]
    assert cover_classes(["a", "b"], -1) == ["a", "b"]


def _bundle(tmp: Path) -> Path:
    run = tmp / "run"
    (run / "frames" / "s0").mkdir(parents=True)
    (run / "manifest.json").write_text(json.dumps({"model": {"classes": ["c0", "c1", "c2", "c3", "c4"]},
                                                   "source": {"notes": ""}}), encoding="utf-8")
    (run / "frames" / "s0" / "000000.json").write_text(json.dumps({"gt": [{"cls": 1}, {"cls": -1}, {"cls": 6}]}),
                                                       encoding="utf-8")
    (run / "frames" / "s0" / "000001.json").write_text(json.dumps({"gt": [{"cls": 0}]}), encoding="utf-8")
    return run


def test_fix_bundle_rewrites_frames_and_classes(tmp_path):
    run = _bundle(tmp_path)
    dry = fix_bundle(run, dry_run=True)
    assert dry["frames_changed"] == 1 and dry["classes_added"] == ["id_5", "id_6"]
    assert json.loads((run / "frames" / "s0" / "000000.json").read_text())["gt"][1]["cls"] == -1   # untouched
    rep = fix_bundle(run)
    assert rep["ignore_boxes_fixed"] == 1
    f0 = json.loads((run / "frames" / "s0" / "000000.json").read_text())
    assert f0["gt"][1] == {"cls": 0, "ignore": True, "cls_raw": -1}
    m = json.loads((run / "manifest.json").read_text())
    assert m["model"]["classes"][-2:] == ["id_5", "id_6"] and "fix_gt_classes" in m["source"]["notes"]
    again = fix_bundle(run)                         # idempotent
    assert again["frames_changed"] == 0 and again["classes_added"] == []


def test_detection_subclass_ids_are_covered(tmp_path):
    """Model detections are raw label ids: with predict_subclasses a Van id exceeds the 5 parent classes."""
    assert max_detection_class([{"cls": 2}, {"cls": 9}]) == 9
    assert max_detection_class([]) == -1
    run = tmp_path / "run"
    (run / "frames" / "s0").mkdir(parents=True)
    (run / "manifest.json").write_text(json.dumps({"model": {"classes": ["c0", "c1", "c2", "c3", "c4"]},
                                                   "source": {}}), encoding="utf-8")
    (run / "frames" / "s0" / "000000.json").write_text(json.dumps({"gt": [{"cls": 1}],
                                                                   "detections": [{"cls": 3}, {"cls": 8}]}),
                                                       encoding="utf-8")
    rep = fix_bundle(run)
    assert rep["max_class_id"] == 8 and rep["classes_added"] == ["id_5", "id_6", "id_7", "id_8"]
    assert len(json.loads((run / "manifest.json").read_text())["model"]["classes"]) == 9


def test_point_tensors_shape_and_empty_cloud():
    from gtdebug_capture.run_capture import point_tensors
    t = point_tensors({"radar": ("f32", [[1.0, 2.0, 0.5, 9.0], [3.0, 4.0, 0.1, 1.0]], 4), "ref_lidar": ("f16", [], 5)})
    assert t["s0.radar.points"] == ("f32", [[1.0, 2.0, 0.5, 9.0], [3.0, 4.0, 0.1, 1.0]], [2, 4])
    assert t["s0.ref_lidar.points"] == ("f16", [], [0, 5])           # an empty cloud keeps its field count
