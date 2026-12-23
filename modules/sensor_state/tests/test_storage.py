"""Storage: locations, one commit approach, formats, secrets, views and gc (no network)."""

from __future__ import annotations

import json
from pathlib import Path

import pyarrow.parquet as pq
import pytest
from helpers import GuardedHandler, lidar_scene, manifest, moving_scene, reader_of, register_guarded, tree

import sensor_state
from sensor_state import cli
from sensor_state.core.errors import Result
from sensor_state.core.redact import redact_location, scrub

ALL = ["recording", "frame", "object", "track", "frame_scene", "object_motion", "object_path", "object_radar", "object_radar_point", "frame_radar", "recording_sensors",
       "object_lidar", "object_camera", "object_camera_part", "frame_camera", "object_visibility", "object_history"]  # in the order of the build


def build(out, overrides=(), **kw) -> Result:
    return sensor_state.build(out=str(out), reader=reader_of(moving_scene(), lidar_scene()), overrides=list(overrides), **kw)


def guarded(tmp_path, fail_at=None):
    handler = GuardedHandler(fail_at)
    register_guarded("guard", tmp_path / "s", handler)
    return "guard://acct/ss/v1", handler


# -- one commit approach everywhere ---------------------------------------------------------------------------------
def test_object_storage_never_renames_or_copies_and_resumes_after_a_failure_at_every_writing_step(tmp_path):
    loc, h = guarded(tmp_path)
    assert build(loc).exit_code == 0
    total = h.n
    assert "move" not in h.calls and "copy_file" not in h.calls and total > 20
    assert sensor_state.validate(store=loc).exit_code == 0
    ok = tree(tmp_path / "s")
    for step in range(1, total + 1, 3):  # a failure at every third writing call, then a second try
        import shutil

        shutil.rmtree(tmp_path / "s", ignore_errors=True)
        loc, h = guarded(tmp_path, fail_at=step)
        res = build(loc)
        assert res.exit_code in (1, 4), step  # reported, never raised
        again = build(loc)
        assert again.exit_code == 0, (step, again.problems)
        assert sensor_state.validate(store=loc).exit_code == 0
        assert {k: v for k, v in tree(tmp_path / "s").items() if "/objects/" in "/" + k and k.endswith(".parquet")} == \
            {k: v for k, v in ok.items() if "/objects/" in "/" + k and k.endswith(".parquet")}  # same objects, byte for byte


def test_local_small_files_go_through_a_temporary_file_and_one_rename(tmp_path, monkeypatch):
    import os

    calls = []
    real = os.replace

    def spy(a, b):
        calls.append((str(a), str(b)))
        return real(a, b)

    monkeypatch.setattr(os, "replace", spy)
    build(tmp_path / "s")
    assert calls and all(a.endswith(".partial") and a.startswith(b + ".") for a, b in calls)
    assert len({a for a, _ in calls}) == len(calls)  # a name of its own each time: two processes never share one
    assert {Path(b).parent.name for _, b in calls} >= {"objects", "catalog", "s"}  # objects, catalog entry, store.json
    assert any(Path(b).name == "manifest.json" for _, b in calls)
    assert not list((tmp_path / "s").rglob("*.partial"))


def test_the_manifest_is_written_last_and_the_catalog_after_it(tmp_path, monkeypatch):
    order = []
    from sensor_state.store.location import Location

    real = Location.put_small

    def spy(self, path, data):
        order.append("datasets" if path.endswith("/manifest.json") else path.rsplit("/", 2)[-2])
        return real(self, path, data)

    monkeypatch.setattr(Location, "put_small", spy)
    build(tmp_path / "s")
    kinds = order
    assert kinds[-2:] == ["datasets", "catalog"] and kinds.index("datasets") > max(i for i, k in enumerate(kinds) if k == "objects")


def test_old_settings_are_refused(tmp_path):
    for old in ("store.commit=swap", "store.keep_builds=2", "store.lock_timeout_s=3"):
        res = build(tmp_path / "s", [old])
        assert res.exit_code == 2 and not (tmp_path / "s").exists()


# -- views and gc -------------------------------------------------------------------------------------------------
def test_views_for_duckdb_and_spark_list_every_table_and_work(tmp_path):
    import duckdb

    out = tmp_path / "s"
    build(out)
    res = sensor_state.views(store=str(out), dialect="duckdb")
    assert res.exit_code == 0 and set(res.result["statements"]) == {*ALL, "objects"}
    f = out / res.result["file"]
    assert f.exists() and f.read_text(encoding="utf-8").count("CREATE OR REPLACE VIEW") == len(ALL) + 1
    con = duckdb.connect()
    con.execute(f.read_text(encoding="utf-8"))
    assert con.execute("SELECT count(*) FROM object").fetchall()[0][0] == 6
    sp = sensor_state.views(store=str(out), dialect="spark")
    assert sp.exit_code == 0 and "UNION ALL BY NAME" in sp.result["statements"]["object"] and "parquet.`" in sp.result["statements"]["object"]
    assert sensor_state.views(store=str(out), dialect="oracle").exit_code == 2


def test_gc_removes_only_objects_that_no_version_lists_and_only_when_asked(tmp_path):
    out = tmp_path / "s"
    build(out)
    build(out, overrides=["facts.object_radar.margin_m=0.5", "facts.object_radar_point.margin_m=0.5"])
    before = {p.name for p in (out / "objects").iterdir()}
    assert sensor_state.gc(store=str(out), dry_run=True).result["unused"] == []  # both versions still list theirs
    (out / "objects" / "stray.parquet").write_bytes(b"x" * 10)
    (out / "objects" / "stray.json").write_text("{}", encoding="utf-8")
    dry = sensor_state.gc(store=str(out), dry_run=True)
    assert sorted(dry.result["unused"]) == ["objects/stray.json", "objects/stray.parquet"] and (out / "objects" / "stray.parquet").exists()
    res = sensor_state.gc(store=str(out))
    assert res.exit_code == 0 and not (out / "objects" / "stray.parquet").exists()
    assert {p.name for p in (out / "objects").iterdir()} == before
    assert sensor_state.validate(store=str(out)).exit_code == 0
    assert sensor_state.gc(store=str(tmp_path / "none")).exit_code == 2


# -- secrets -------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("key", ["password", "account_key", "sas_token", "token", "client_secret", "credential",
                                 "storage_account_key", "SAS"])
def test_secret_looking_keys_are_refused_everywhere(tmp_path, key):
    for section in ("store", "store.parquet"):
        res = build(tmp_path / "s", [f"{section}.{key}=PLANTED-VALUE-1"])
        assert res.exit_code == 2 and "credential" in res.problems[0].text and "PLANTED-VALUE-1" not in str(res.problems)
    f = tmp_path / "mine.toml"
    f.write_text(f'[store]\n{key} = "PLANTED-VALUE-2"\n', encoding="utf-8")
    res = build(tmp_path / "s", config_file=str(f))
    assert res.exit_code == 2 and "PLANTED-VALUE-2" not in str(res.problems) and not (tmp_path / "s").exists()
    assert build(tmp_path / "s", ["store.parquet.compression=snappy"]).exit_code == 0  # not a secret


# -- redaction -----------------------------------------------------------------------------------------------------
def test_redaction_helpers():
    assert redact_location("abfs://user:secret@acct.dfs.core.windows.net/a/b?sig=XYZ#f") == "abfs://acct.dfs.core.windows.net/a/b"
    assert redact_location("s3://bucket/key?token=1") == "s3://bucket/key"
    assert redact_location("D:/data/store") == "D:/data/store" and redact_location("/data/s") == "/data/s"
    assert scrub("cannot open 'abfs://u:pw@h/p?sig=S' (x)") == "cannot open 'abfs://h/p' (x)"


@pytest.mark.parametrize(("text", "want"), [
    ("cannot open 'E:/Max Muster/night store/x.parquet' (gone)", "cannot open 'x.parquet' (gone)"),
    ("cannot open /data/Max Muster/a, b/x.parquet: no such file", "cannot open x.parquet: no such file"),
    ("read \\\\?\\D:\\Max Muster\\a b\\x.json, \\\\server\\Max Muster\\y.json", "read x.json, y.json"),
    (repr("D:\\Max Muster\\a b\\x.json"), "'x.json'"),
    ("D:/Muster's data/x.json", "x.json"),
    ("store E:/Max Muster/s1 to /srv/Max Muster/s2 --out D:/Max Muster/", "store s1 to s2 --out <path>"),
    ("/data/Max Muster/run 1/2/x.csv and/or E:/a b/y.csv", "x.csv and/or y.csv"),
])
def test_a_path_with_spaces_goes_whole(text, want):
    assert scrub(text) == want


@pytest.mark.parametrize("text", ["precision and/or recall", "1/2 of the boxes, 3 / 4", "on 2026/12/23 or 23/12/2026", "10 m/s, 3 m/s² and 36 km/h", "AP over 0.5 / 1 / 2 m",
                                  "use /tmp for 10 m/s", "a //x and /verbose", "ratio 16:9/4", "n/a", "checkpoint a.ckpt", "~/x"])
def test_a_normal_sentence_stays(text):
    assert scrub(text) == text
    assert scrub(f"read E:/a b/x.csv, {text}") == f"read x.csv, {text}"


def test_words_behind_a_folder_without_an_ending_stay():
    assert scrub("store E:/Max Muster/s1 has 1/2 and/or 10 m/s") == "store s1 has 1/2 and/or 10 m/s"


def test_planted_uri_secrets_appear_in_no_output_and_no_file(tmp_path, capsys):
    guarded(tmp_path)
    uri = "guard://user:PLANTPW@acct.dfs.core.windows.net/ss/v1?sig=PLANTSIG&se=2099"
    outputs = [json.dumps(build(uri).result)]
    for args in (["list", "--store", uri], ["validate", "--store", uri], ["config", "--set", f"store.location={uri}"],
                 ["build", "--reader", "synthetic", "--data", "basic", "--out", uri, "--json", "--progress"],
                 ["build", "--reader", "synthetic", "--data", "basic", "--out", uri, "--dry-run"]):
        for flag in ([], ["--json"]):
            cli.main([*args, *flag])
            c = capsys.readouterr()
            outputs += [c.out, c.err]
    from sensor_state.store import register_scheme

    def failing(u):
        raise RuntimeError(f"cannot reach {u}")

    register_scheme("broken", failing)
    for flag in ([], ["--json"]):
        code = cli.main(["list", "--store", "broken://user:PLANTPW@h/p?sig=PLANTSIG", *flag])
        c = capsys.readouterr()
        assert code == 2
        outputs += [c.out, c.err]
    texts = [*outputs, *(b.decode("latin-1") for b in tree(tmp_path / "s").values())]
    assert any("acct.dfs.core.windows.net/ss/v1" in t for t in texts)  # the redacted location is shown
    for needle in ("PLANTPW", "PLANTSIG", "user:", "se=2099"):
        assert not any(needle in t for t in texts), f"'{needle}' leaked"
    assert manifest(tmp_path / "s")["store"]["location"] == "guard://acct.dfs.core.windows.net/ss/v1"


# -- formats and options -------------------------------------------------------------------------------------------
def test_unknown_format_is_a_config_error_that_lists_the_known_ones(tmp_path):
    res = build(tmp_path / "s", ["store.format=delta"])
    assert res.exit_code == 2 and "delta" in res.problems[0].text and "known formats: parquet" in res.problems[0].text
    assert not (tmp_path / "s").exists()
    assert build(tmp_path / "s", ["store.parquet.compression=nonsense"]).exit_code == 2
    assert build(tmp_path / "s", ["store.parquet.row_group_size=3"]).exit_code == 2  # misspelled option


def test_parquet_options_are_used_and_noted_in_the_manifest(tmp_path):
    out = tmp_path / "s"
    res = build(out, ["store.parquet.compression=snappy", "store.parquet.row_group_rows=2"])
    assert res.exit_code == 0
    file = next(iter(manifest(out)["files"]["object"]["recordings"].values()))["file"]
    pf = pq.ParquetFile(out / file)
    assert pf.metadata.num_row_groups == 2 and pf.metadata.row_group(0).column(0).compression == "SNAPPY"
    assert manifest(out)["store"]["format_options"] == {"compression": "snappy", "compression_level": 3,
                                                        "row_group_rows": 2}
    cfg = sensor_state.show_config().result["values"]
    assert "commit" not in cfg["store"] and cfg["store.parquet"]["compression"] == "zstd"


def test_out_overrides_store_location_and_location_alone_is_enough(tmp_path):
    f = tmp_path / "mine.toml"
    f.write_text(f'[store]\nlocation = "{(tmp_path / "from_config").as_posix()}"\n', encoding="utf-8")
    assert sensor_state.build(reader=reader_of(moving_scene()), config_file=str(f)).exit_code == 0
    assert (tmp_path / "from_config" / "store.json").exists()
    assert build(tmp_path / "from_out", config_file=str(f)).exit_code == 0
    assert (tmp_path / "from_out" / "store.json").exists()
    none = sensor_state.build(reader=reader_of(moving_scene()))
    assert none.exit_code == 2 and "no store location" in none.problems[0].text
