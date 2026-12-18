"""Contract freeze / check / acknowledge against a temporary fake reference."""
import json

import pytest
from bench_helpers import GT_CONFIG, WATCHED, make_bundle
from gtdebug_backend.modelbench import BenchError, ConflictError
from gtdebug_backend.modelbench import contract as contracts
from gtdebug_backend.modelbench.gtdata import load_gt, open_bundle
from helpers import CLASSES, gt


def freeze(env, name="c1", **kw):
    return contracts.freeze(name, make_bundle(env), env.config, env.reference, **kw)


def items(env, gt_data=None, name="c1"):
    contract = contracts.load_contract(env.config, name)
    return [d.item for d in contracts.check(contract, env.config, env.reference, gt_data)]


def test_freeze_records_the_bundle_and_checks_clean(env):
    contract = freeze(env)
    assert contract["classes"] == CLASSES and contract["eval_classes"] == CLASSES
    assert contract["bev_range"]["x"] == [-96.0, 192.0]
    assert contract["gt_source"]["split_shas"] == ["abc1234"] and contract["gt_source"]["config_name"] == GT_CONFIG
    assert contract["frames"]["count"] == 2
    assert sorted(contract["reference"]["watched"]) == sorted(WATCHED)
    assert contract["reference"]["commit"] is None                     # no .git in the fake reference
    assert items(env, load_gt(open_bundle("gt_run", str(env.runs)))) == []


def test_reference_commit_is_read_from_git_files(env):
    (env.reference / ".git").mkdir()
    (env.reference / ".git" / "HEAD").write_text("0123456789abcdef0123456789abcdef01234567\n", encoding="utf-8")
    assert freeze(env)["reference"]["commit"] == "0123456"


def test_drift_acknowledge_and_missing_file(env):
    before = contracts.contract_sha256(freeze(env))
    watched = env.reference / WATCHED[0]
    watched.write_text("# changed\n", encoding="utf-8")
    assert items(env) == [f"reference:{WATCHED[0]}"]
    assert env.cli("contract", "check", "--name", "c1") == 3
    assert env.cli("contract", "acknowledge", "--name", "c1", "--file", WATCHED[0], "--reason", "comment only") == 0
    assert items(env) == [] and env.cli("contract", "check", "--name", "c1") == 0
    contract = contracts.load_contract(env.config, "c1")
    assert contracts.contract_sha256(contract) == before               # results stay comparable
    assert contract["acknowledgements"][0]["reason"] == "comment only"
    watched.unlink()
    assert items(env) == [f"reference:{WATCHED[0]}"]
    with pytest.raises(ConflictError):
        contracts.acknowledge("c1", WATCHED[0], "gone", env.config, env.reference)


def test_acknowledge_refusals(env):
    freeze(env)
    for file, reason in (("pkg/other.py", "x"), (WATCHED[0], "x"), (WATCHED[0], "  ")):
        with pytest.raises(BenchError):
            contracts.acknowledge("c1", file, reason, env.config, env.reference)


@pytest.mark.parametrize("change, expected", [
    ({"model": {"classes": ["car", "van", "pedestrian", "cyclist"]}}, {"classes"}),
    ({"model": {"bev_range": {"x": [-96, 96], "y": [-48, 48], "z": [-5, 5]}}}, {"bev_range"}),
    ({"frames": 3}, {"frames", "gt"}),
    ({"gts": [gt(0, 0, 10.5, 0.0), gt(1, 2, 20.0, 3.0)]}, {"gt"}),
    ({"source": {"split_shas": ["fff0000"]}}, {"split_shas"}),
    ({"source": {"task_id": "other"}}, {"task_id"}),
])
def test_bundle_differences(env, change, expected):
    freeze(env)
    changed = make_bundle(env, "changed", **change)
    assert expected <= set(items(env, changed))
    assert env.cli("contract", "check", "--name", "c1", "--gt-run", "changed") == 3


def test_capture_options_do_not_change_the_ground_truth(env):
    """Ego pose, camera calibration and ids depend on how a capture was run, not on the labels."""
    freeze(env)
    pose = [[1, 0, 0, 5], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]]
    gts = [gt(5, 2, 20.0, 3.0, track_id=99), gt(6, 0, 10.0, 0.0)]
    assert items(env, make_bundle(env, "recapture", gts=gts, extra={"ego_pose": pose},
                                  source={"checkpoint": "new.ckpt"})) == []


def test_placeholder_class_ids_are_never_scored_classes(env):
    classes = [*CLASSES, "id_4"]
    contract = contracts.freeze("c1", make_bundle(env, model={"classes": classes}), env.config, env.reference)
    assert contract["classes"] == classes and contract["eval_classes"] == CLASSES
    assert items(env, make_bundle(env, "plain")) == []


def test_protocol_file_change_is_drift_and_the_frozen_protocol_is_used(env):
    contract = freeze(env)
    path = env.config / "protocol_v1.toml"
    path.write_text(path.read_text(encoding="utf-8").replace("operating_score = 0.3", "operating_score = 0.5"),
                    encoding="utf-8")
    assert items(env) == ["protocol:protocol_v1.toml"]
    assert contracts.protocol_of(contract).operating_score == 0.3
    tampered = {**contract, "protocol": {**contract["protocol"], "top_k": 10}}
    with pytest.raises(ConflictError):
        contracts.protocol_of(tampered)


def test_contracts_are_immutable_and_can_be_superseded(env):
    freeze(env)
    assert env.cli("contract", "freeze", "--gt-run", "gt_run", "--name", "c1") == 3
    assert env.cli("contract", "freeze", "--gt-run", "gt_run", "--name", "c2", "--supersede", "c1") == 0
    c2 = json.loads((env.config / "contracts" / "c2.json").read_text(encoding="utf-8"))
    assert c2["supersedes"]["name"] == "c1"
    assert contracts.superseded_by(env.config, "c1") == ["c2"]
    with pytest.raises(BenchError):
        freeze(env, "../escape")


def test_freeze_refusals(env):
    with pytest.raises(BenchError, match="no ground-truth"):
        contracts.freeze("c1", make_bundle(env, "empty", gts=[]), env.config, env.reference)
    gt_data = make_bundle(env, "norange", model={"bev_range": None})
    with pytest.raises(BenchError, match="bev_range"):
        contracts.freeze("c1", gt_data, env.config, env.reference)
    (env.reference / WATCHED[1]).unlink()
    with pytest.raises(BenchError, match="not found"):
        freeze(env)
    assert not (env.config / "contracts").exists()


def test_unconfigured_reference_is_refused(env, monkeypatch):
    monkeypatch.setattr(contracts.integrity(), "load_config", lambda: {"reference": {"path": ""}})
    with pytest.raises(BenchError, match="not configured"):
        contracts.reference_path(None)
    with pytest.raises(BenchError, match="not configured"):
        contracts.reference_path("")
    with pytest.raises(BenchError, match="does not exist"):
        contracts.reference_path(str(env.reference / "nowhere"))
    make_bundle(env)
    from gtdebug_backend.modelbench.cli import main

    assert main(["--config-dir", str(env.config), "--runs-dir", str(env.runs), "contract", "freeze",
                 "--gt-run", "gt_run", "--name", "c1"]) == 1
    assert not (env.config / "contracts").exists()


def test_nothing_is_written_under_the_reference(env):
    make_bundle(env)
    before = env.reference_snapshot()
    assert env.cli("contract", "freeze", "--gt-run", "gt_run", "--name", "c1") == 0
    assert env.cli("contract", "check", "--name", "c1", "--gt-run", "gt_run") == 0
    assert env.cli("eval", "--contract", "c1", "--model", "ours-gt", "--run", "gt_run") == 0
    assert env.cli("report", "--contract", "c1", "--out", str(env.results / "report.md")) == 0
    assert env.cli("report", "--contract", "c1", "--out", str(env.reference / "report.md")) == 1
    assert env.reference_snapshot() == before
    with pytest.raises(BenchError, match="REFUSING"):
        contracts.write_text(env.reference / "pkg" / "x.json", "{}", env.reference)
    inside = env.__class__(env.reference, env.config, env.reference / "results", env.runs)
    assert inside.cli("eval", "--contract", "c1", "--model", "ours-gt", "--run", "gt_run") == 1
    assert env.reference_snapshot() == before


def test_result_flags_classes_without_labels(env):
    make_bundle(env)                                          # labels for two of the four classes
    assert env.cli("contract", "freeze", "--gt-run", "gt_run", "--name", "c1") == 0
    assert env.cli("eval", "--contract", "c1", "--model", "ours-gt", "--run", "gt_run") == 0
    (path,) = (env.results / "c1" / "ours-gt").glob("*.json")
    assert "classes_without_gt" in json.loads(path.read_text(encoding="utf-8"))["flags"]
