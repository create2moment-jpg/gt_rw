"""A local mirror: data_lake at the mirror root, absolute paths in the catalog, usage folder and dataset chosen by settings."""

from __future__ import annotations

import json

import pytest

from sensor_state_loomy.catalog import Catalog, CatalogError


def mirror(tmp_path, usage="test", datasets=("dyo_v1",)):
    root = tmp_path / "mirror"
    for d in datasets:
        (root / usage / "dataset" / f"{d.rsplit('_', 1)[0]}_{usage}_{d.rsplit('_', 1)[1]}").mkdir(parents=True)
    (root / usage / "dataset_index").mkdir()
    (root / "data_lake").mkdir()
    return root


def datum(path, digest="ab" * 32, kind="JsonData"):
    return {"storage_location": json.dumps({"file_path": str(path)}), "data_type": kind, "digest": digest}


def test_lake_at_the_mirror_root_and_absolute_stored_path(tmp_path):
    root = mirror(tmp_path)
    (root / "data_lake" / ("ab" * 32 + ".json")).write_text("{}", encoding="utf-8")
    cat = Catalog(str(root), "test")
    assert cat.datum_path(datum(root / "data_lake" / ("ab" * 32 + ".json"))) == root / "data_lake" / ("ab" * 32 + ".json")
    # a stored path that no longer exists falls back to the lake by digest
    assert cat.datum_path(datum("/srv/gone/x.json")) == root / "data_lake" / ("ab" * 32 + ".json")


def test_stored_location_wins_over_the_usage_lake(tmp_path):
    root = mirror(tmp_path)
    (root / "test" / "data_lake").mkdir()
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    f = elsewhere / "named_by_catalog.json"
    f.write_text("{}", encoding="utf-8")
    assert Catalog(str(root), "test").datum_path(datum(f)) == f


def test_relative_stored_path_is_read_against_the_folders_above(tmp_path):
    root = mirror(tmp_path)
    (tmp_path / "rel").mkdir()
    (tmp_path / "rel" / "x.json").write_text("{}", encoding="utf-8")
    assert Catalog(str(root), "test").datum_path(datum("rel/x.json", digest="cd" * 32)) == tmp_path / "rel" / "x.json"


def test_usage_dataset_name_and_version_are_settings(tmp_path):
    root = mirror(tmp_path, "val", ("dyo_v1", "dyo_v3", "other_v2"))
    assert Catalog(str(root), "val", "dyo")._tables == {} and Catalog(str(root), "val", "other", 2) is not None
    with pytest.raises(CatalogError, match="name 'nope'"):
        Catalog(str(root), "val", "nope")
    with pytest.raises(CatalogError, match=r"usage 'train'|no 'dataset' folder"):
        Catalog(str(root), "train")
    newest = Catalog._find_dataset(root / "val", "val", "dyo", 0)
    assert newest is not None and newest.name == "dyo_val_v3"
    found = Catalog._find_dataset(root / "val", "val", "dyo", 1)
    assert found is not None and found.name == "dyo_val_v1"


def test_no_lake_anywhere_is_a_clean_error_without_the_folder_name(tmp_path):
    root = mirror(tmp_path)
    (root / "data_lake").rmdir()
    with pytest.raises(CatalogError) as e:
        Catalog(str(root), "test")
    assert "mirror" not in str(e.value) and str(tmp_path.name) not in str(e.value)
