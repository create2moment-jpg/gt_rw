"""config/validation.toml + validation.local.toml defaults for the validator CLI."""
import argparse
from pathlib import Path

import pytest
from gpuval import cli  # pyrefly: ignore[missing-import]


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser()
    p.add_argument("--config-name", dest="config_name", default="builtin")
    p.add_argument("--split", default="TINY_VAL")
    p.add_argument("--frames", type=int, default=20)
    p.add_argument("--checkpoint", default=None)
    p.add_argument("--overrides", nargs="*", action="extend", default=[])
    return p


def test_precedence_and_overrides_concatenate(tmp_path: Path):
    (tmp_path / "validation.toml").write_text('[defaults]\nconfig-name = "repo"\nsplit = "TINY_VAL"\n'
                                              'overrides = ["a=1"]\n', encoding="utf-8")
    (tmp_path / "validation.local.toml").write_text('[defaults]\nsplit = "VALIDATION"\ncheckpoint = "/c.ckpt"\n'
                                                    'overrides = ["loomy_data_config.use_local_dataset=False"]\n',
                                                    encoding="utf-8")
    p = _parser()
    d, used = cli.load_defaults_files(p, tmp_path)
    assert len(used) == 2
    p.set_defaults(**d)
    a = p.parse_args(["--overrides", "b=2"])
    assert (a.config_name, a.split, a.checkpoint, a.frames) == ("repo", "VALIDATION", "/c.ckpt", 20)
    assert a.overrides == ["a=1", "loomy_data_config.use_local_dataset=False", "b=2"]
    assert p.parse_args(["--split", "TEST"]).split == "TEST"          # command line wins


def test_unknown_key_and_bad_overrides_are_refused(tmp_path: Path):
    (tmp_path / "validation.toml").write_text('[defaults]\nno_such_option = 1\n', encoding="utf-8")
    with pytest.raises(SystemExit):
        cli.load_defaults_files(_parser(), tmp_path)
    (tmp_path / "validation.toml").write_text('[defaults]\noverrides = "a=1"\n', encoding="utf-8")
    with pytest.raises(SystemExit):
        cli.load_defaults_files(_parser(), tmp_path)


def test_no_files_is_fine(tmp_path: Path):
    assert cli.load_defaults_files(_parser(), tmp_path) == ({}, [])


def test_real_cli_reads_repo_file_and_opt_out():
    a = cli.parse_args(["--dry-run"])
    assert a.config_name == "sparse_detection_temporal_ground_truth_loomy"
    assert any(f.endswith("validation.toml") for f in a.defaults_files)
    assert cli.parse_args(["--dry-run", "--no-defaults-file"]).defaults_files == []


def test_lidar_guess_and_override():
    from gpuval.stages import data as D  # pyrefly: ignore[missing-import]

    class R:
        def __init__(self, **kw):
            self.s = argparse.Namespace(**kw)

    assert D.config_has_lidar(R(config_name="sparse_detection_temporal_ground_truth_loomy", has_lidar=None))
    assert not D.config_has_lidar(R(config_name="sparse_detection_temporal_1v5r_loomy_trifocal", has_lidar=None))
    assert not D.config_has_lidar(R(config_name="sparse_detection_temporal_ground_truth_loomy_camera_only",
                                    has_lidar=None))
    assert D.config_has_lidar(R(config_name="sparse_detection_temporal_1v5r_loomy", has_lidar=True))
    a = cli.parse_args(["--dry-run", "--no-lidar"])
    assert a.has_lidar is False and cli.parse_args(["--dry-run"]).has_lidar is None


def test_underscore_option_spelling_is_accepted():
    a = cli.parse_args(["--dry-run", "--config_name", "sparse_detection_temporal_1v5r_loomy_trifocal",
                        "--overrides", "loomy_data_config.use_local_dataset=False", "--bundle_report"])
    assert a.config_name == "sparse_detection_temporal_1v5r_loomy_trifocal"
    assert a.bundle_report is True
    assert "loomy_data_config.use_local_dataset=False" in a.overrides   # values are never rewritten


def test_sequences_option_default_and_value():
    assert cli.parse_args(["--dry-run"]).sequences == "1"
    assert cli.parse_args(["--dry-run", "--sequences", "3", "--frames", "40"]).sequences == "3"
    assert cli.parse_args(["--dry-run", "--sequences", "a,b"]).sequences == "a,b"


def test_split_sha_reaches_every_data_command():
    from gpuval.stages import common  # pyrefly: ignore[missing-import]
    a = cli.parse_args(["--dry-run", "--split-sha", "abcdef1,0123456"])
    assert a.split_sha == "abcdef1,0123456"
    argv = common.data_argv(type("R", (), {"s": a})())
    assert argv[argv.index("--split_sha") + 1] == "abcdef1,0123456"
    assert "--split_sha" not in common.data_argv(type("R", (), {"s": cli.parse_args(["--dry-run"])})())


def test_num_workers_reach_the_captures():
    from gpuval.stages import common  # pyrefly: ignore[missing-import]
    a = cli.parse_args(["--dry-run", "--num-workers", "8"])
    argv = common.data_argv(type("R", (), {"s": a})())
    assert argv[argv.index("--num_workers") + 1] == "8"
    assert "--num_workers" not in common.data_argv(type("R", (), {"s": cli.parse_args(["--dry-run"])})())
