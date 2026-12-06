"""Data sources of a config (gtdebug_capture.data_source, owner request 2026-12-06: local / remote dataset per config,
as loomy_browser's azure / local switch). The config building needs the model environment; describe() is pure."""
from __future__ import annotations

import json
from types import SimpleNamespace

from gtdebug_capture import data_source as ds


def _ldc(**kw):
    base = {"dataset_basepath": "abfs://c/gt", "dataset_name": "gt", "dataset_version": {"TEST": 3, "TINY_VAL": None},
            "local_dataset_basepath": None, "local_dataset_name": None, "local_dataset_version": None}
    return SimpleNamespace(**{**base, **kw})


def test_remote_and_missing_local(tmp_path):
    out = ds.describe(_ldc(), "cfg", None, tmp_path / "no_mirrors")
    assert out["remote"] == {"basepath": "abfs://c/gt", "name": "gt", "versions": {"TEST": 3, "TINY_VAL": None}}
    assert out["local"]["basepath"] is None and out["local"]["exists"] is False
    assert out["mirrors"] == {}


def test_local_folder_splits(tmp_path):
    (tmp_path / "tiny_test" / "dataset_index").mkdir(parents=True)
    (tmp_path / "test").mkdir()   # no dataset_index: not a split
    out = ds.describe(_ldc(local_dataset_basepath="/elsewhere"), "cfg", str(tmp_path), None)
    loc = out["local"]
    assert (loc["basepath"], loc["from"], loc["config_basepath"]) == (str(tmp_path), "data_root", "/elsewhere")
    assert loc["exists"] and loc["splits"] == ["TINY_VAL"] and not loc["flat"] and not loc["relative"]


def test_relative_local_path_is_flagged():
    out = ds.describe(_ldc(local_dataset_basepath="./_LOCAL_LOOMY_TEST_DIR/x"), "cfg", None, None)
    assert out["local"]["relative"] and "absolute" in out["local"]["note"]


def test_mirrors_per_split(tmp_path):
    root = tmp_path / "mirrors"
    m = root / "gt_test" / "v3" / "sha_abc"
    (m / "test" / "dataset_index").mkdir(parents=True)
    manifest = {"state": "complete", "finished_utc": "2026-12-01T10:00:00Z",
                "request": {"config_name": "cfg", "split": "TEST", "split_shas": ["abc1234"]},
                "selection": {"key": "sha_abc"},
                "local": {"index": str(m / "test" / "dataset_index"), "version": 1, "recordings": 4}}
    (m / "mirror_manifest.json").write_text(json.dumps(manifest))
    out = ds.describe(_ldc(), "cfg", None, root)
    assert list(out["mirrors"]) == ["TEST"]
    row = out["mirrors"]["TEST"][0]
    assert (row["dir"], row["recordings"], row["split_shas"]) == (str(m), 4, ["abc1234"])
    assert ds.describe(_ldc(), "other_cfg", None, root)["mirrors"] == {}
