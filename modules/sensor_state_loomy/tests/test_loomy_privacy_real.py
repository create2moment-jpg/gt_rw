"""No personal value of the real sample appears in any output or file of a store built from it (skipped without the sample)."""

from __future__ import annotations

import os
from pathlib import Path

import pyarrow.parquet as pq
import pytest
from helpers import PLUGIN
from sensor_state import cli

SAMPLE = os.environ.get("SENSOR_STATE_LOOMY_SAMPLE", "")


def decoded_values(root: Path):
    """Every string and number of every Parquet file, and every column name."""
    for p in (root / "objects").glob("*.parquet"):
        t = pq.read_table(p)
        yield from t.column_names
        for col in t.column_names:
            for v in t.column(col).to_pylist():
                if v is not None:
                    yield str(v)


@pytest.mark.skipif(not SAMPLE, reason="SENSOR_STATE_LOOMY_SAMPLE is not set")
def test_real_sample_store_contains_no_personal_data(tmp_path, capsys):
    from sensor_state.core.spec import LinkConfig

    from sensor_state_loomy.reader import LoomyReader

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
    code = cli.main(["build", "--plugin", PLUGIN, "--reader", "loomy", "--data", SAMPLE, "--out", str(out), "--json", "--progress"])
    outputs = [(c := capsys.readouterr()).out, c.err]
    assert code == 0
    for args in (["list", "--store", str(out)], ["validate", "--store", str(out)], ["config"], ["doctor"],
                 ["views", "--store", str(out)], ["capabilities"]):
        cli.main([*args, "--plugin", PLUGIN, "--json"])
        outputs += [(c := capsys.readouterr()).out, c.err]
    texts = list(outputs) + list(decoded_values(out))
    for p in out.rglob("*"):
        if p.is_file():
            texts.append(p.read_bytes().decode("latin-1"))
    for needle in needles:
        assert not any(needle.lower() in t.lower() for t in texts), "personal value of the real sample leaked"
