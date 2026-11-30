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
