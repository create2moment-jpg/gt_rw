"""Run Control: which commands offer the run time profiler, and where the field is."""
from __future__ import annotations

import sys
from pathlib import Path

WS = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(WS / "backend"), str(WS / "integrations")]

from gtwb_integ_ref import launch_commands as LC  # noqa: E402

IN_SIGHT = {"scene_facts", "dataset_check", "aeb_overnight", "eval_capture", "overnight", "live_server", "head_replay", "validate"}
ADVANCED = {"sensors_remote", "sensors_local", "sensors_stdlib", "mirror_split", "data_checks", "metrics", "bundle_check", "aeb_report", "take_run", "data_quality"}
# no program to measure (shell, a list, a dry run; one that only starts others, which the sampler does not follow),
# seconds long, or a profile field of its own (the bench)
WITHOUT = {"capture_bench", "fix_classes", "scene_probe", "dry_run", "prepare_testdata", "debug_why_failed", "debug_what_now", "debug_left_out", "list_stages", "compare_ap", "check_checkpoints", "record_training", "head_choices"}


def test_every_command_is_decided() -> None:
    fields = {c.id: [p for p in c.params if p.name == "RUN_PROFILER"] for c in LC.CATALOG if not c.hidden}
    assert {c for c, p in fields.items() if p and not p[0].advanced} == IN_SIGHT
    assert {c for c, p in fields.items() if p and p[0].advanced} == ADVANCED
    assert {c for c, p in fields.items() if not p} == WITHOUT   # a new command: put it where it belongs
    assert all((p[0].default, p[0].kind) == (("basic", "choice") if c == "overnight" else ("0", "bool")) and p[0].help for c, p in fields.items() if p)


def test_there_is_one_field_for_one_thing() -> None:
    for c in LC.CATALOG:
        assert sum("PROFILE" in p.name and p.name != "AEB_PROFILE" and not p.name.startswith("EVAL_AEB") for p in c.params) <= 1, c.id
