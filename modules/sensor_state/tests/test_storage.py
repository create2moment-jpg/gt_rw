"""Configurable storage: commit strategies, locations, table formats, secrets (no network)."""

from __future__ import annotations

import json
from pathlib import Path

import pyarrow.parquet as pq
import pytest
from helpers import GuardedHandler, lidar_scene, moving_scene, reader_of, register_guarded, tree

import sensor_state
from sensor_state import cli
from sensor_state.core.errors import Result
from sensor_state.core.redact import redact_location, scrub

ALL = ["recording", "frame", "object", "track", "object_motion", "object_radar", "object_lidar", "object_camera",
       "object_history"]
VERSIONED = ["store.commit=versioned"]


def build(out, overrides=(), **kw) -> Result:
    return sensor_state.build(out=str(out), reader=reader_of(moving_scene(), lidar_scene()), overrides=list(overrides), **kw)


def manifest(root: Path) -> dict:
    return json.loads((root / "manifest.json").read_text(encoding="utf-8"))


def builds(root: Path) -> list[str]:
    return sorted(p.name for p in (root / "builds").iterdir()) if (root / "builds").exists() else []


# -- versioned on a local folder ----------------------------------------------------------------------------------
def test_versioned_layout_and_readers_follow_the_manifest(tmp_path):
    out = tmp_path / "s"
    res = build(out, VERSIONED)
    assert res.exit_code == 0 and res.result["store"]["commit"] == "versioned"
    m = manifest(out)
    bid = m["store"]["build_id"]
    assert m["store"]["build_dir"] == f"builds/{bid}" and builds(out) == [bid] and not (out / "facts").exists()
    assert m["files"]["object"]["path"] == f"builds/{bid}/facts/object.parquet"
    assert m["store"]["format"] == "parquet" and m["store"]["format_options"]["compression"] == "zstd"
    assert sensor_state.validate(store=str(out)).exit_code == 0
    assert sensor_state.list_contents(store=str(out)).result["store"]["tables"]["object"]["rows"] == 6
    assert build(out, VERSIONED).result["status"] == "nothing_to_do"


def test_versioned_reuse_points_to_the_earlier_file_and_copies_nothing(tmp_path):
    out = tmp_path / "s"
    build(out, VERSIONED)
    first = manifest(out)["store"]["build_id"]
    res = build(out, [*VERSIONED, "facts.object_radar.margin_m=0.5"])
    assert res.result["recomputed"] == ["object_radar"]
    m = manifest(out)
    new = m["store"]["build_id"]
    assert sorted(p.name for p in (out / "builds" / new / "facts").iterdir()) == ["object_radar.parquet"]
    assert m["files"]["object"]["path"] == f"builds/{first}/facts/object.parquet"
    assert m["files"]["object_radar"]["path"] == f"builds/{new}/facts/object_radar.parquet"
    assert sensor_state.validate(store=str(out)).exit_code == 0


def test_keep_builds_cleanup_never_deletes_a_file_the_manifest_points_to(tmp_path):
    out = tmp_path / "s"
    build(out, VERSIONED)
    first = manifest(out)["store"]["build_id"]
    build(out, [*VERSIONED, "facts.object_radar.margin_m=0.5"])
    build(out, [*VERSIONED, "facts.object_lidar.margin_m=0.2"])
    m = manifest(out)
    assert first in builds(out)  # still used by other groups
    assert first in {e["path"].split("/")[1] for e in m["files"].values()}
    assert sensor_state.validate(store=str(out)).exit_code == 0
    # every group written again: older builds go, one older build is kept (keep_builds = 1)
    build(out, [*VERSIONED, "link.max_offset_ms=40"])
    m = manifest(out)
    assert builds(out) == sorted(m["store"]["builds"]) and len(builds(out)) == 2
    assert sensor_state.validate(store=str(out)).exit_code == 0
    build(out, [*VERSIONED, "link.max_offset_ms=30", "store.keep_builds=0"])
    assert builds(out) == [manifest(out)["store"]["build_id"]]
    assert sensor_state.validate(store=str(out)).exit_code == 0


def test_part_1_store_is_still_read_and_swap_can_change_to_versioned(tmp_path):
    out = tmp_path / "s"
    build(out)  # auto on a local folder: swap, fixed paths
    m = manifest(out)
    assert m["store"]["commit"] == "swap" and m["files"]["object"]["path"] == "facts/object.parquet"
    m.pop("store")
    m["schema_version"] = "1.0"  # what part 1 wrote
    (out / "manifest.json").write_text(json.dumps(m), encoding="utf-8")
    assert sensor_state.validate(store=str(out)).exit_code == 0
    assert build(out).result["status"] == "nothing_to_do"
    res = build(out, [*VERSIONED, "facts.object_radar.margin_m=0.5"])
    assert res.exit_code == 0
    m = manifest(out)
    assert m["files"]["object"]["path"] == "facts/object.parquet"  # reused in place
    assert m["files"]["object_radar"]["path"].startswith("builds/")
    assert sensor_state.validate(store=str(out)).exit_code == 0
    back = build(out, ["facts.object_radar.margin_m=0.4"])  # versioned -> swap: files are copied to fixed paths
    assert back.exit_code == 0 and manifest(out)["files"]["object"]["path"] == "facts/object.parquet"
    assert not (out / "builds").exists() and sensor_state.validate(store=str(out)).exit_code == 0


# -- another filesystem: no rename, no copy -----------------------------------------------------------------------
def guarded(tmp_path, fail_at=None):
    handler = GuardedHandler(fail_at)
    register_guarded("guard", tmp_path / "s", handler)
    return "guard://acct/ss/v1", handler


def test_versioned_on_other_storage_never_renames_or_copies(tmp_path):
    loc, h = guarded(tmp_path)
    for over in ([], ["facts.object_radar.margin_m=0.5"], ["link.max_offset_ms=40"], ["link.max_offset_ms=30"]):
        res = build(loc, over)
        assert res.exit_code == 0 and res.result["store"]["commit"] == "versioned"  # auto: not local
    assert "move" not in h.calls and "copy_file" not in h.calls
    assert sensor_state.validate(store=loc).exit_code == 0
    assert sensor_state.list_contents(store=loc).result["store"]["store"]["commit"] == "versioned"
    assert build(loc, ["link.max_offset_ms=30"], dry_run=True).result["status"] == "dry_run"
    assert len(builds(tmp_path / "s")) == 2


def test_swap_needs_a_local_folder(tmp_path):
    loc, _ = guarded(tmp_path)
    res = build(loc, ["store.commit=swap"])
    assert res.exit_code == 2 and "local folder" in res.problems[0].text
    assert not (tmp_path / "s").exists()


def snapshot_of(root: Path) -> dict[str, bytes]:
    return tree(root)


def test_interrupted_versioned_build_at_every_step_keeps_the_last_build(tmp_path):
    over = ["facts.object_radar.margin_m=0.5"]
    failed = 0
    for n in range(1, 300):
        root = tmp_path / f"s{n}"
        handler = GuardedHandler()
        register_guarded("guard", root, handler)
        build("guard://acct/ss", [])
        before = snapshot_of(root)
        handler = GuardedHandler(fail_at=n)
        register_guarded("guard", root, handler)
        res = build("guard://acct/ss", over)
        if handler.n < n:  # the build has no n-th writing call: every step has been tried
            assert res.exit_code == 0
            break
        if res.exit_code != 0:
            failed += 1
            assert res.problems[0].code == "FAILED" and snapshot_of(root) == before, f"changed after failure {n}"
            assert manifest(root)["files"]["object_radar"]["params"]["margin_m"] == 0.3
        else:  # failed only in the cleanup after the final manifest: the build is final
            assert manifest(root)["files"]["object_radar"]["params"]["margin_m"] == 0.5
        assert sensor_state.validate(store="guard://acct/ss").exit_code == 0
    else:
        pytest.fail("the build never finished")
    assert failed >= 3  # create folder, write table, write manifest


def test_interrupted_swap_at_every_step_keeps_the_old_store(tmp_path, monkeypatch):
    out = tmp_path / "s"
    build(out)
    before = tree(out)
    import os

    real = os.replace
    for k in (1, 2, 3):
        calls = []

        def replace(a, b, k=k, calls=calls):
            calls.append(a)
            if len(calls) == k:
                raise OSError("injected")
            return real(a, b)

        monkeypatch.setattr("sensor_state.store.commit.os.replace", replace)
        res = build(out, ["facts.object_radar.margin_m=0.5"])
        assert res.exit_code == 4, k
        assert tree(out) == before, f"changed after failure of rename {k}"
        assert sensor_state.validate(store=str(out)).exit_code == 0
    monkeypatch.undo()
    assert build(out, ["facts.object_radar.margin_m=0.5"]).exit_code == 0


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
    assert build(tmp_path / "s", ["store.keep_builds=2"]).exit_code == 0  # not a secret


# -- redaction -----------------------------------------------------------------------------------------------------
def test_redaction_helpers():
    assert redact_location("abfs://user:secret@acct.dfs.core.windows.net/a/b?sig=XYZ#f") == "abfs://acct.dfs.core.windows.net/a/b"
    assert redact_location("s3://bucket/key?token=1") == "s3://bucket/key"
    assert redact_location("D:/data/store") == "D:/data/store" and redact_location("/data/s") == "/data/s"
    assert scrub("cannot open 'abfs://u:pw@h/p?sig=S' (x)") == "cannot open 'abfs://h/p' (x)"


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
    assert build(tmp_path / "s", ["store.commit=sideways"]).exit_code == 2
    assert build(tmp_path / "s", ["store.parquet.row_group_size=3"]).exit_code == 2  # misspelled option


def test_parquet_options_are_used_and_noted_in_the_manifest(tmp_path):
    out = tmp_path / "s"
    res = build(out, ["store.parquet.compression=snappy", "store.parquet.row_group_rows=2"])
    assert res.exit_code == 0
    pf = pq.ParquetFile(out / "facts" / "object.parquet")
    assert pf.metadata.num_row_groups == 3 and pf.metadata.row_group(0).column(0).compression == "SNAPPY"
    assert manifest(out)["store"]["format_options"] == {"compression": "snappy", "compression_level": 3,
                                                        "row_group_rows": 2}
    cfg = sensor_state.show_config().result["values"]
    assert cfg["store"]["commit"] == "auto" and cfg["store.parquet"]["compression"] == "zstd"


def test_out_overrides_store_location_and_location_alone_is_enough(tmp_path):
    f = tmp_path / "mine.toml"
    f.write_text(f'[store]\nlocation = "{(tmp_path / "from_config").as_posix()}"\n', encoding="utf-8")
    assert sensor_state.build(reader=reader_of(moving_scene()), config_file=str(f)).exit_code == 0
    assert (tmp_path / "from_config" / "manifest.json").exists()
    assert build(tmp_path / "from_out", config_file=str(f)).exit_code == 0
    assert (tmp_path / "from_out" / "manifest.json").exists()
    none = sensor_state.build(reader=reader_of(moving_scene()))
    assert none.exit_code == 2 and "no store location" in none.problems[0].text
