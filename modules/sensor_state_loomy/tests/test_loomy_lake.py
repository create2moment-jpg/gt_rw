"""Where the data lake is: next to the split (nested by 4 characters, as the offline conversion writes it), somewhere else
(``lake_dir``), or under another root than the one stored in the catalog (``path_map``). Synthetic dataset only."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest
from sensor_state.core.spec import LinkConfig
from synthetic_dataset import LABEL_STREAM, write_dataset

from sensor_state_loomy import Params, _factory
from sensor_state_loomy.catalog import Catalog, CatalogError, _parse_map


@pytest.fixture()
def data(tmp_path: Path) -> Path:
    write_dataset(tmp_path / "d", recordings=2, frames=3)
    return tmp_path / "d"


def label_datum(cat: Catalog) -> dict:
    rec = cat.recordings()[0]
    stream = cat.stream(rec, LABEL_STREAM)
    assert stream is not None
    return cat.samples(stream)[0]["annotation"]


def test_a_nested_lake_next_to_the_split_is_found(data: Path):
    cat = Catalog(str(data), "train")
    path = cat.datum_path(label_datum(cat))
    assert path.is_file() and path.parent != data / "train" / "data_lake"  # found below the first 4 characters


def test_a_lake_in_another_folder_is_found_with_lake_dir(data: Path, tmp_path: Path):
    shutil.move(str(data / "train" / "data_lake"), str(tmp_path / "mounted_lake"))
    with pytest.raises(CatalogError, match="no data_lake"):
        Catalog(str(data), "train")
    cat = Catalog(str(data), "train", lake_dir=str(tmp_path / "mounted_lake"))
    assert cat.datum_path(label_datum(cat)).is_file()
    reader = _factory(str(data), Params(lake_dir=str(tmp_path / "mounted_lake")), LinkConfig())
    assert reader.streams()[LABEL_STREAM] == 2


def test_a_stored_path_under_another_root_is_mapped(data: Path, tmp_path: Path):
    cat = Catalog(str(data), "train")
    real = cat.datum_path(label_datum(cat))
    datum = {"storage_location": json.dumps({"file_path": "/old/machine/root/" + real.relative_to(data).as_posix()}),
             "data_type": "JsonData", "digest": "0" * 64}
    assert not Catalog(str(data), "train").datum_path(datum).is_file()
    mapped = Catalog(str(data), "train", path_map=f"/old/machine/root={data.as_posix()}")
    assert mapped.datum_path(datum) == Path(data.as_posix()) / real.relative_to(data)


def test_the_map_text_is_checked():
    assert _parse_map("") is None
    mapped = _parse_map("/a=/b;/c=/d")
    assert mapped is not None and mapped(Path("/c/x/y.json")).as_posix() == "/d/x/y.json" and mapped(Path("/z/q")).as_posix() == "/z/q"
    for bad in ("nothing", "=x"):
        with pytest.raises(CatalogError):
            _parse_map(bad)
