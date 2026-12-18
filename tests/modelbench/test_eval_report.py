"""End to end on synthetic bundles: freeze, check, evaluate (bundle and JSONL), report."""
import json
import os
import subprocess
import sys

from bench_helpers import SHIPPED, WS
from gtdebug_backend.modelbench import contract as contracts
from gtdebug_backend.modelbench.exchange import PredictionFrame, make_header, write_predictions
from gtdebug_backend.modelbench.gtdata import bundle_detections, open_bundle
from helpers import synth_runs


def freeze_synth(env) -> str:
    run = synth_runs()["a"]                                  # shared fixture cache: read-only
    assert env.cli("contract", "freeze", "--gt-run", run, "--name", "synth") == 0
    assert env.cli("contract", "check", "--name", "synth", "--gt-run", run) == 0
    return run


def results(env, model):
    return [json.loads(p.read_text(encoding="utf-8")) for p in sorted((env.results / "synth" / model).glob("*.json"))]


def export(env, run, model="sparse4d-v3", drop=0) -> str:
    frames = sorted(bundle_detections(open_bundle(run, str(env.runs))).items())[drop:]
    path = env.runs / f"{model}_{drop}.jsonl"
    # reversed detection order: the evaluator must not depend on it
    write_predictions(path, make_header(model, "synth"),
                      [PredictionFrame(f.seq_id, f.index, f.timestamp_ns, f.detections[::-1]) for _, f in frames])
    return str(path)


def test_bundle_path_equals_jsonl_round_trip(env):
    run = freeze_synth(env)
    assert env.cli("eval", "--contract", "synth", "--model", "ours-gt", "--run", run) == 0
    assert env.cli("eval", "--contract", "synth", "--model", "sparse4d-v3", "--predictions", export(env, run),
                   "--gt-run", run) == 0
    (ours,), (jsonl,) = results(env, "ours-gt"), results(env, "sparse4d-v3")
    assert ours["metrics"] == jsonl["metrics"]
    assert ours["coverage"] == jsonl["coverage"]
    assert ours["input"]["kind"] == "bundle" and jsonl["input"]["kind"] == "predictions"
    assert ours["flags"] == [] and ours["contract"]["sha256"] == jsonl["contract"]["sha256"]
    assert 0.0 < ours["metrics"]["all"]["mAP"] <= 1.0
    assert len(ours["metrics"]["bins"]) == 8


def test_partial_coverage_drift_and_refusals(env):
    run = freeze_synth(env)
    partial = export(env, run, drop=3)
    args = ("eval", "--contract", "synth", "--model", "sparse4d-v3", "--predictions", partial, "--gt-run", run)
    assert env.cli(*args) == 1
    assert env.cli(*args, "--allow-partial") == 0
    (r,) = results(env, "sparse4d-v3")
    assert r["flags"] == ["partial_coverage"]
    assert r["coverage"]["frames_scored"] == r["coverage"]["frames_gt"] - 3

    (env.reference / "pkg" / "labels.py").write_text("# changed\n", encoding="utf-8")
    assert env.cli("eval", "--contract", "synth", "--model", "ours-gt", "--run", run) == 3
    assert env.cli("eval", "--contract", "synth", "--model", "ours-gt", "--run", run, "--allow-drift") == 0
    (r,) = results(env, "ours-gt")
    assert r["flags"] == ["drift"] and r["drift"][0]["item"] == "reference:pkg/labels.py"

    assert env.cli("eval", "--contract", "synth", "--model", "unregistered", "--run", run, "--allow-drift") == 1
    assert env.cli("eval", "--contract", "synth", "--model", "ours-gt") == 2
    assert env.cli("eval", "--contract", "synth", "--model", "ours-gt", "--predictions", partial) == 2
    assert env.cli("eval", "--contract", "synth", "--model", "ours-gt", "--run", run, "--gt-run", run) == 2
    # a predictions file made for another model
    assert env.cli("eval", "--contract", "synth", "--model", "ours-gt", "--predictions", partial, "--gt-run", run,
                   "--allow-drift", "--allow-partial") == 1
    assert env.cli("eval", "--contract", "absent", "--model", "ours-gt", "--run", run) == 1


def test_report_leagues_published_and_excluded(env, capsys):
    run = freeze_synth(env)
    assert env.cli("eval", "--contract", "synth", "--model", "ours-gt", "--run", run) == 0
    assert env.cli("eval", "--contract", "synth", "--model", "sparse4d-v3", "--predictions", export(env, run),
                   "--gt-run", run) == 0
    # a result of another contract sha must never be mixed in
    (ours,) = results(env, "ours-gt")
    stale = {**ours, "id": "stale", "contract": {"name": "synth", "sha256": "0" * 64}}
    (env.results / "synth" / "ours-gt" / "stale.json").write_text(json.dumps(stale), encoding="utf-8")
    (env.results / "synth" / "ours-gt" / "junk.json").write_text("{", encoding="utf-8")
    capsys.readouterr()
    assert env.cli("report", "--contract", "synth", "--format", "json") == 0
    report = json.loads(capsys.readouterr().out)
    assert [(lg["sensors"], lg["causal"]) for lg in report["leagues"]] == [(["camera"], True),
                                                                         (["camera", "lidar"], False)]
    assert [len(lg["results"]) for lg in report["leagues"]] == [1, 1]
    assert {e["reason"].split(":")[0] for e in report["excluded"]} == {"another contract sha", "unreadable"}
    assert report["published"]["label"] == "other dataset, not comparable"
    assert env.cli("report", "--contract", "synth") == 0
    text = capsys.readouterr().out
    for part in ("## League: camera + lidar, non-causal", "Operating point: score >= 0.3, match distance 2 m",
                 "### By range", "## Published numbers (other dataset, not comparable)", "foundation4d"):
        assert part in text
    contract = contracts.load_contract(env.config, "synth")
    assert report["contract"]["sha256"] == contracts.contract_sha256(contract)


def test_script_entry_point_runs_isolated(env):
    entry = WS / "backend" / "gtdebug_backend" / "modelbench" / "__main__.py"
    done = subprocess.run([sys.executable, "-I", "-B", str(entry), "--config-dir", str(SHIPPED), "registry", "check",
                           "--today", "2026-12-08"], cwd=env.runs, capture_output=True, text=True, timeout=120,
                          env=dict(os.environ))
    assert done.returncode == 0, done.stderr
    assert "registry: 11 model(s)" in done.stdout
    usage = subprocess.run([sys.executable, "-I", "-B", str(entry), "nonsense"], cwd=env.runs, capture_output=True,
                           timeout=120)
    assert usage.returncode == 2
