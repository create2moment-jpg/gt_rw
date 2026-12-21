"""Planted personal data must not appear in any file of a store or in any command line output."""

from __future__ import annotations

import json
import os
from pathlib import Path

import pyarrow.parquet as pq
import pytest
from helpers import moving_scene, reader_of

import sensor_state
from sensor_state import cli
from sensor_state.readers.synthetic import SceneRecording

FAKE_VIN = "WVWZZZ1JZXW000001"
FAKE_NAME = "FAKE-RECORDING-NAME-20990101"
FAKE_FILE = "FAKE_SPLIT_FILE_20990101.scene"
FAKE_LAT, FAKE_LON = "48.123456", "11.654321"
PLANTED = [FAKE_VIN, FAKE_NAME, FAKE_FILE, FAKE_LAT, FAKE_LON, "48.12345", "11.65432"]


def planted_scene() -> SceneRecording:
    scene = moving_scene()
    scene.private = {"vin": FAKE_VIN, "name": FAKE_NAME, "split_file_name": FAKE_FILE, "loc_lat": float(FAKE_LAT),
                     "loc_lon": float(FAKE_LON)}
    return scene


def decoded_values(root: Path):
    """Every string and number of every Parquet file, and every column name."""
    for p in (root / "facts").glob("*.parquet"):
        t = pq.read_table(p)
        yield from t.column_names
        for col in t.column_names:
            for v in t.column(col).to_pylist():
                if v is not None:
                    yield str(v)


def assert_clean(root: Path, outputs: list[str]) -> None:
    texts = list(outputs)
    for p in root.rglob("*"):
        if p.is_file():
            raw = p.read_bytes()
            texts.append(raw.decode("latin-1"))
            if p.suffix == ".json":
                texts.append(raw.decode("utf-8"))
    texts += list(decoded_values(root))
    for needle in PLANTED:
        assert not any(needle.lower() in t.lower() for t in texts), f"'{needle}' leaked"


def test_planted_values_are_in_no_file_and_no_output(tmp_path, capsys):
    out = tmp_path / "store"
    sensor_state.build(out=str(out), reader=reader_of(planted_scene()))
    outputs: list[str] = []
    for args in (["list", "--store", str(out)], ["validate", "--store", str(out)], ["schema"], ["config"], ["doctor"]):
        for flag in ([], ["--json"]):
            cli.main([*args, *flag])
            c = capsys.readouterr()
            outputs += [c.out, c.err]
    cli.main(["build", "--reader", "synthetic", "--data", "basic", "--out", str(tmp_path / "other"), "--json", "--progress"])
    c = capsys.readouterr()
    outputs += [c.out, c.err]
    assert_clean(out, outputs)


def test_a_reader_that_leaks_metadata_is_refused(tmp_path):
    """Defence in depth: a metadata key that looks like personal data fails the recording fact."""
    scene = moving_scene()
    scene.extra = {"loc_lat": float(FAKE_LAT)}
    res = sensor_state.build(out=str(tmp_path / "s"), reader=reader_of(scene))
    assert res.exit_code == 1 and any("personal data" in p.text for p in res.problems)
    assert FAKE_LAT not in json.dumps([p.as_dict() for p in res.problems])


SAMPLE = os.environ.get("SENSOR_STATE_LOOMY_SAMPLE")


@pytest.mark.skipif(not SAMPLE, reason="SENSOR_STATE_LOOMY_SAMPLE is not set")
def test_real_sample_store_contains_no_personal_data(tmp_path, capsys):
    from sensor_state.core.spec import LinkConfig
    from sensor_state.readers.loomy.reader import LoomyReader

    rd = LoomyReader(SAMPLE, "train", LinkConfig())
    needles: set[str] = set()
    for row in rd._rows:
        for k in ("vin", "vehicle_name", "syscal_name", "name", "split_file_name"):
            if row.get(k):
                needles.add(str(row[k]))
        mp = row.get("map") or {}
        for k in ("loc_lat", "loc_lon"):
            if mp.get(k) is not None:
                needles.add(f"{mp[k]:.4f}")
        for k in ("geo_city", "geo_street", "geo_state"):
            for v in mp.get(k) or []:
                needles.add(str(v))
    needles = {n for n in needles if len(n) >= 4}
    assert len(needles) >= 5
    out = tmp_path / "s"
    code = cli.main(["build", "--reader", "loomy", "--data", SAMPLE, "--out", str(out), "--json", "--progress"])
    outputs = [(c := capsys.readouterr()).out, c.err]
    assert code == 0
    for args in (["list", "--store", str(out)], ["validate", "--store", str(out)], ["config"], ["doctor"]):
        cli.main([*args, "--json"])
        outputs += [(c := capsys.readouterr()).out, c.err]
    texts = list(outputs) + list(decoded_values(out))
    for p in out.rglob("*"):
        if p.is_file():
            texts.append(p.read_bytes().decode("latin-1"))
    for needle in needles:
        assert not any(needle.lower() in t.lower() for t in texts), "personal value of the real sample leaked"
