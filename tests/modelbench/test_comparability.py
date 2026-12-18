"""What may be ranked together: flags, pools, velocity, subclass labels, evaluator code, model kinds, config names."""
import json

from bench_helpers import make_bundle
from gtdebug_backend.modelbench import evaluate
from gtdebug_backend.modelbench.exchange import PredictionFrame, make_header, write_predictions
from gtdebug_backend.modelbench.gtdata import bundle_detections, open_bundle
from helpers import det, gt

LABELS = [gt(0, 0, 10.0, 0.0), gt(1, 2, 20.0, 3.0)]


def box(i, cls, score, x, y, velocity=(1.0, 0.5)):
    return {**det(i, i, cls, score, x, y), "velocity": list(velocity)}


def good(velocity=(1.0, 0.5)):
    return [box(0, 0, 0.9, 10.0, 0.0, velocity), box(1, 2, 0.8, 20.0, 3.0, velocity)]


def freeze(env, **bundle):
    make_bundle(env, **{"gts": LABELS, "dets": good(), **bundle})
    assert env.cli("contract", "freeze", "--gt-run", "gt_run", "--name", "c1") == 0


def results(env, model, contract="c1"):
    paths = sorted((env.results / contract / model).glob("*.json"))
    return [json.loads(p.read_text(encoding="utf-8")) for p in paths]


def report(env, capsys, fmt="json"):
    capsys.readouterr()
    assert env.cli("report", "--contract", "c1", "--format", fmt) == 0
    out = capsys.readouterr().out
    return json.loads(out) if fmt == "json" else out


def export(env, run, model, drop=0, velocity=True):
    frames = sorted(bundle_detections(open_bundle(run, str(env.runs))).items())[drop:]
    rows = []
    for _, f in frames:
        dets = f.detections
        if not velocity:
            dets = tuple(d.__class__(d.cls_name, d.score, d.center, d.size, d.yaw) for d in dets)
        rows.append(PredictionFrame(f.seq_id, f.index, f.timestamp_ns, dets))
    path = env.runs / f"{run}_{model}_{drop}_{velocity}.jsonl"
    write_predictions(path, make_header(model, "c1"), rows)
    return str(path)


def score(env, model, predictions, *extra):
    return env.cli("eval", "--contract", "c1", "--model", model, "--predictions", predictions, "--gt-run", "gt_run",
                   *extra)


def test_flagged_results_are_not_ranked_and_the_newest_clean_one_wins(env, capsys):
    freeze(env)
    assert score(env, "sparse4d-v3", export(env, "gt_run", "sparse4d-v3")) == 0
    (clean,) = results(env, "sparse4d-v3")
    folder = env.results / "c1" / "sparse4d-v3"
    newer = {**clean, "id": "newer", "created": "2999-01-01T00:00:00+00:00"}
    (folder / "newer.json").write_text(json.dumps(newer), encoding="utf-8")
    # a still newer partial result, and a drifted one of our model, which has no clean result
    assert score(env, "sparse4d-v3", export(env, "gt_run", "sparse4d-v3", drop=1), "--allow-partial") == 0
    partial = next(r for r in results(env, "sparse4d-v3") if "partial_coverage" in r["flags"])
    (folder / f"{partial['id']}.json").write_text(json.dumps({**partial, "created": "3000-01-01T00:00:00+00:00"}),
                                                  encoding="utf-8")
    (env.reference / "pkg" / "labels.py").write_text("# changed\n", encoding="utf-8")
    assert env.cli("eval", "--contract", "c1", "--model", "ours-gt", "--run", "gt_run", "--allow-drift") == 0

    data = report(env, capsys)
    ranked = [r for league in data["leagues"] for r in league["results"]]
    assert [(r["model"]["id"], r["id"]) for r in ranked] == [("sparse4d-v3", "newer")]
    assert sorted(r["model"]["id"] for r in data["not_comparable"]) == ["ours-gt", "sparse4d-v3"]
    text = report(env, capsys, "markdown")
    ranked_part, flagged_part = text.split("## Not comparable")
    assert "ours-gt" not in ranked_part and "ours-gt" in flagged_part
    assert "| car | 2 |" in ranked_part                       # label count of the clean result (partial has 1)
    assert "1 of 2" in flagged_part


def test_pool_size_is_recorded_and_a_short_pool_flagged(env, capsys):
    freeze(env)
    assert env.cli("eval", "--contract", "c1", "--model", "ours-gt", "--run", "gt_run") == 0
    (r,) = results(env, "ours-gt")
    assert (r["coverage"]["max_detections_per_frame"], r["coverage"]["top_k"]) == (2, 256)
    assert "pool_below_top_k" in r["flags"]
    assert "max det/frame" in report(env, capsys, "markdown")


def test_tied_share_is_reported(env):
    freeze(env, dets=[box(0, 0, 0.5, 10.0, 0.0), box(1, 0, 0.5, 40.0, 0.0), box(2, 2, 0.5, 20.0, 3.0)])
    assert env.cli("eval", "--contract", "c1", "--model", "ours-gt", "--run", "gt_run") == 0
    (r,) = results(env, "ours-gt")
    assert r["coverage"]["tied_score_share"] == 1.0          # per class over all frames: both frames repeat 0.5


def test_absent_velocity_is_treated_alike_and_favours_nobody(env, capsys):
    """A capture writes [0, 0] when a model has no velocity; a predictions file omits it."""
    freeze(env)
    make_bundle(env, "no_vel", gts=LABELS, dets=good(velocity=(0.0, 0.0)))
    assert env.cli("eval", "--contract", "c1", "--model", "ours-gt", "--run", "no_vel") == 0
    assert score(env, "sparse4d-v3", export(env, "gt_run", "sparse4d-v3", velocity=False)) == 0
    (bundle,), (jsonl,) = results(env, "ours-gt"), results(env, "sparse4d-v3")
    for r in (bundle, jsonl):
        assert "velocity_unavailable" in r["flags"]
        scope = r["metrics"]["all"]
        assert scope["tp_errors"]["ave"] is None and scope["nds_ws"] is None
        assert scope["operating"]["tp_errors"]["ave"] is None
    assert bundle["metrics"] == jsonl["metrics"]
    # a model with velocity in the same league is compared on the same composite
    make_bundle(env, "a0", gts=LABELS, dets=good(), source={"config_name": "f4d_poc_baseline_ft"})
    assert env.cli("eval", "--contract", "c1", "--model", "f4d-a0", "--run", "a0") == 0
    (with_velocity,) = results(env, "f4d-a0")
    assert with_velocity["metrics"]["all"]["nds_ws"] is not None
    assert with_velocity["metrics"]["all"]["nds_ws_no_ave"] == bundle["metrics"]["all"]["nds_ws_no_ave"]
    assert "| model | mAP | nds_ws_no_ave |" in report(env, capsys, "markdown")


def test_partly_missing_velocity_cannot_be_scored(env):
    freeze(env)
    dets = [box(0, 0, 0.9, 10.0, 0.0), box(1, 2, 0.8, 20.0, 3.0)]
    make_bundle(env, "mixed", gts=LABELS, dets=dets)
    path = export(env, "mixed", "sparse4d-v3")
    with open(path, encoding="utf-8") as fh:
        lines = fh.read().splitlines()
    first = json.loads(lines[1])
    del first["detections"][1]["velocity"]
    lines[1] = json.dumps(first)
    with open(path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")
    assert score(env, "sparse4d-v3", path) == 0
    assert "velocity_unavailable" in results(env, "sparse4d-v3")[0]["flags"]


def test_subclass_labels_are_mapped_to_parents_and_counted(env):
    """Like the reference metric: Bus (id 5) counts as LargeVehicle; an id without a parent is not scored."""
    classes = ["id_0", "PassengerCar", "LargeVehicle", "RidableVehicle", "Pedestrian",
               *[f"id_{k}" for k in range(5, 13)]]
    labels = [gt(0, 1, 10.0, 0.0), gt(1, 5, 20.0, 3.0), gt(2, 12, 60.0, 0.0)]
    dets = [box(0, 1, 0.9, 10.0, 0.0), box(1, 5, 0.8, 20.0, 3.0), box(2, 12, 0.7, 60.0, 0.0)]
    freeze(env, gts=labels, dets=dets, model={"classes": classes})
    assert env.cli("eval", "--contract", "c1", "--model", "ours-gt", "--run", "gt_run") == 0
    (r,) = results(env, "ours-gt")
    scored = r["metrics"]["all"]["classes"]
    assert sorted(scored) == ["LargeVehicle", "PassengerCar", "Pedestrian", "RidableVehicle"]
    assert scored["LargeVehicle"]["num_gt"] == 2 and scored["LargeVehicle"]["mean_ap"] == 1.0
    assert scored["PassengerCar"]["mean_ap"] == 1.0
    cov = r["coverage"]
    assert (cov["subclass_gt_mapped"], cov["subclass_gt_not_scored"]) == (2, 2)      # two frames
    assert (cov["subclass_detections_mapped"], cov["subclass_detections_not_scored"]) == (2, 2)
    assert "subclass_labels" in r["flags"]
    # an outside model must name a real class
    frames = bundle_detections(open_bundle("gt_run", str(env.runs))).values()
    path = env.runs / "ids.jsonl"
    write_predictions(path, make_header("sparse4d-v3", "c1"), frames)
    assert score(env, "sparse4d-v3", str(path)) == 1


def test_results_of_other_evaluator_code_are_excluded(env, capsys, monkeypatch):
    freeze(env)
    assert env.cli("eval", "--contract", "c1", "--model", "ours-gt", "--run", "gt_run") == 0
    (r,) = results(env, "ours-gt")
    assert r["source_sha256"] == evaluate.source_fingerprint()
    assert report(env, capsys)["excluded"] == []
    monkeypatch.setattr(evaluate, "_NUMERIC_FUNCTIONS", evaluate._NUMERIC_FUNCTIONS[:-1])   # "the code changed"
    data = report(env, capsys)
    assert data["leagues"] == [] and "evaluator source differs" in data["excluded"][0]["reason"]


def test_result_records_the_reference_used_for_the_drift_check(env):
    (env.reference / ".git").mkdir()
    (env.reference / ".git" / "HEAD").write_text("abcdef0123456789abcdef0123456789abcdef01\n", encoding="utf-8")
    freeze(env)
    assert env.cli("eval", "--contract", "c1", "--model", "ours-gt", "--run", "gt_run") == 0
    assert results(env, "ours-gt")[0]["reference"] == {"path": str(env.reference), "commit": "abcdef0"}


def test_model_kinds_decide_what_can_be_scored(env, capsys):
    freeze(env)
    assert env.cli("eval", "--contract", "c1", "--model", "sparse4d-v3", "--run", "gt_run") == 1
    assert "use --predictions" in capsys.readouterr().err
    for extra in (("--run", "gt_run"), ("--predictions", "x.jsonl", "--gt-run", "gt_run")):
        assert env.cli("eval", "--contract", "c1", "--model", "foundation4d", *extra) == 1
        assert "paper_only" in capsys.readouterr().err
    assert not env.results.exists()


def test_a_variant_with_its_own_config_name_is_not_drift(env):
    """An f4d arm: other config, checkpoint, image calibration and ids, same frames, labels, classes and range."""
    freeze(env, source={"config_name": "sparse_detection_temporal_ground_truth_loomy"})
    cameras = [{"id": "cam_a", "image_size": [728, 728], "intrinsics": {"fu": 1, "fv": 1, "u0": 1, "v0": 1},
                "R": [[1, 0, 0], [0, 1, 0], [0, 0, 1]], "t": [0, 0, 0]}]
    make_bundle(env, "f4d_a3", gts=LABELS, dets=good(), extra={"cameras": cameras},
                source={"config_name": "f4d_poc_xview", "checkpoint_sha256": "f" * 64})
    assert env.cli("contract", "check", "--name", "c1", "--gt-run", "f4d_a3") == 0
    assert env.cli("eval", "--contract", "c1", "--model", "f4d-a3", "--run", "f4d_a3") == 0
    (r,) = results(env, "f4d-a3")
    assert "drift" not in r["flags"] and r["drift"] == []
    assert r["input"]["config_name"] == "f4d_poc_xview"
    assert r["model"]["status"] == "arm A3: untrained, unmeasured"


def test_a_capture_cannot_be_ranked_under_another_config(env, capsys):
    freeze(env)
    make_bundle(env, "a3", gts=LABELS, dets=good(), source={"config_name": "f4d_poc_xview"})
    make_bundle(env, "unnamed", gts=LABELS, dets=good(), source={"config_name": None})
    for model, run in (("f4d-a2", "a3"), ("ours-gt", "a3"), ("ours-gt", "unnamed")):
        assert env.cli("eval", "--contract", "c1", "--model", model, "--run", run) == 1
        assert "is registered for config" in capsys.readouterr().err
    assert not env.results.exists()
    assert env.cli("eval", "--contract", "c1", "--model", "f4d-a3", "--run", "a3") == 0


def test_a0_and_a1_are_told_apart_by_the_checkpoint(env, capsys):
    freeze(env)
    for run, sha in (("a0", "a" * 64), ("a1", "b" * 64)):
        make_bundle(env, run, gts=LABELS, dets=good(),
                    source={"config_name": "f4d_poc_baseline_ft", "checkpoint_sha256": sha})
        assert env.cli("eval", "--contract", "c1", "--model", f"f4d-{run}", "--run", run) == 0
    text = report(env, capsys, "markdown")
    assert "| aaaaaaaaaaaa |" in text and "| bbbbbbbbbbbb |" in text
    assert report(env, capsys)["shared_weights"] == []
    # the A0 capture scored again under the A1 name: newer, so it is the ranked one
    assert env.cli("eval", "--contract", "c1", "--model", "f4d-a1", "--run", "a0") == 0
    assert report(env, capsys)["shared_weights"] == [["f4d-a0", "f4d-a1"]]
    assert "Same config and checkpoint ranked under several names: f4d-a0, f4d-a1" in report(env, capsys, "markdown")


def test_an_older_clean_result_says_that_the_newest_is_flagged(env, capsys):
    freeze(env)
    assert score(env, "sparse4d-v3", export(env, "gt_run", "sparse4d-v3")) == 0
    assert "OLDER RUN SHOWN" not in report(env, capsys, "markdown")
    assert score(env, "sparse4d-v3", export(env, "gt_run", "sparse4d-v3", drop=1), "--allow-partial") == 0
    (row,) = report(env, capsys)["leagues"][0]["results"]
    assert row["flags"] != ["partial_coverage"] and row["newer_flagged"]["flags"].count("partial_coverage") == 1
    ranked = report(env, capsys, "markdown").split("## Not comparable")[0]
    assert "OLDER RUN SHOWN" in ranked and "not comparable (partial_coverage)" in ranked
    # a clean run after the flagged one removes the note
    assert score(env, "sparse4d-v3", export(env, "gt_run", "sparse4d-v3")) == 0
    assert "OLDER RUN SHOWN" not in report(env, capsys, "markdown")
