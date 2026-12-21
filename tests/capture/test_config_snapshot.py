"""manifest.source.config: the workbench configuration recorded with a run (card P3.2); a record only, never a reason to lose a run."""
from __future__ import annotations

import json
from argparse import Namespace

import pytest
from gtdebug_capture import config_snapshot as CS
from gtdebug_capture import run_capture as rc


def snapshot(tmp_path, **over) -> str:
    doc = {"schema": CS.SCHEMA, "solution": "demo", "plugins": {"app.aeb": "1.0.0"}, "values": {"eval.score_thr": 0.3, "x": ["ü"]}}
    doc["hash"] = CS.digest(doc)
    p = tmp_path / "c.json"
    p.write_text(json.dumps({**doc, **over}), encoding="utf-8")
    return str(p)


def test_it_is_read_from_the_command_line_or_the_environment(tmp_path):
    p = snapshot(tmp_path)
    rec = CS.resolve(p, {})
    assert rec == CS.resolve(None, {CS.ENV: p}) and rec is not None
    assert rec["solution"] == "demo" and set(rec) == {"solution", "plugins", "values", "hash"}
    assert CS.source_field(Namespace(config_record=rec)) == {"config": rec}


def test_without_one_the_manifest_is_unchanged():
    assert CS.resolve(None, {}) is None and CS.resolve(None, {CS.ENV: ""}) is None
    assert CS.source_field(Namespace(config_record=None)) == {} and CS.source_field(Namespace()) == {}


@pytest.mark.parametrize("over", [{"values": {"eval.score_thr": 0.9}}, {"schema": "x/1"}, {"plugins": None}, {"solution": 3}])
def test_a_bad_file_stops_the_command_line_and_is_only_noted_from_the_environment(tmp_path, capsys, over):
    p = snapshot(tmp_path, **over)
    with pytest.raises(CS.SnapshotError):
        CS.resolve(p, {})
    assert CS.resolve(None, {CS.ENV: p}) is None and "not recorded" in capsys.readouterr().err
    with pytest.raises(SystemExit, match="--config-snapshot"):
        rc.main(["--checkpoint", "x", "--config-snapshot", p])


def test_the_hash_rule_is_the_one_of_the_workbench():
    doc = {"solution": "demo", "plugins": {"app.aeb": "1.0.0"}, "values": {"x": ["\u00fc"], "eval.score_thr": 0.3}}
    assert CS.digest(doc) == "f61fc556531af795c9fc214e68a341a1fdcaabcb5cf344cb9f9cbf0123717261"     # same document and value in tests/backend/test_solutions.py


def test_a_missing_file(tmp_path):
    assert CS.resolve(None, {CS.ENV: str(tmp_path / "none")}) is None


def test_the_format_is_the_one_of_the_workbench():
    import ast
    from pathlib import Path
    src = (Path(__file__).resolve().parents[2] / "backend" / "gtdebug_backend" / "solutions" / "snapshot.py").read_text(encoding="utf-8")
    ns = {n.targets[0].id: ast.literal_eval(n.value) for n in ast.parse(src).body  # type: ignore[attr-defined]
          if isinstance(n, ast.Assign) and isinstance(n.value, ast.Constant)}
    assert (ns["SCHEMA"], ns["ENV"]) == (CS.SCHEMA, CS.ENV)
