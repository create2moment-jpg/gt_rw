"""W33 step 4, local mirror of a remote Loomy split / split SHAs (gtdebug_capture.mirror), without torch or Loomy:
remote index URL / dataset name / version from a config, partition selection from a recordings table (pyarrow), the
download plan, the capture options (incl. the local version override), manifest reuse, dry-run output, the run path
with a fake Loomy environment, the stdlib lookup used by commands/25_eval_capture.sh and the command
assembly of 25 (EVAL_DATA=mirror) and 16 (needs sh)."""
from __future__ import annotations

import argparse
import enum
import json
import os
import shutil
import stat
import subprocess
import sys
import tempfile
import types
from pathlib import Path

import pytest
from gtdebug_capture import mirror as M

WS = Path(__file__).resolve().parents[2]
HAVE_SH = shutil.which("sh") is not None   # Linux, or Git Bash on the Windows dev box


class Usage(enum.Enum):          # stands in for xcontract Usage (keys of dataset_version dicts)
    TRAINING = 1
    TEST = 3
    TINY_VAL = 7


def _config(versions=None, local_versions=None, basepath="https://acc.blob.core.windows.net/cat/ada/6",
            name="release_multitask"):
    ldc = types.SimpleNamespace(dataset_basepath=basepath, dataset_name=name,
                                dataset_version=versions if versions is not None else {Usage.TEST: 153},
                                local_dataset_version=local_versions)
    return types.SimpleNamespace(loomy_data_config=ldc)


def _rows():
    return [
        {"recording_id": "r1", "name": "rec1", "split_hash": "aaaaaaa111", "partition_id": 3},
        {"recording_id": "r2", "name": "rec2", "split_hash": "aaaaaaa111", "partition_id": 3},
        {"recording_id": "r3", "name": "rec3", "split_hash": "bbbbbbb222", "partition_id": 5},
        {"recording_id": "r4", "name": "rec4", "split_hash": "ccccccc333", "partition_id": 5},
        {"recording_id": "r5", "name": "rec5", "split_hash": "ccccccc999", "partition_id": 6},
    ]


# --------------------------------------------------------------------------------------------- resolution
def test_usage_folder_and_versions():
    assert M.usage_folder("TEST") == "test" and M.usage_folder("TINY_VAL") == "tiny_test"
    assert M.usage_folder("TEST", {Usage.TEST: "test"}) == "test"
    with pytest.raises(M.MirrorError):
        M.usage_folder("NOPE")
    assert M.version_for({Usage.TEST: 153, Usage.TRAINING: None}, "TEST") == (True, 153)
    assert M.version_for({Usage.TRAINING: None}, "TRAINING") == (True, None)
    assert M.version_for({Usage.TRAINING: 1}, "TEST") == (False, None)
    assert M.version_for(None, "TEST") == (False, None)
    assert M.enum_name("Usage.TEST") == "TEST" and M.enum_name(Usage.TEST) == "TEST"


def test_remote_from_config_index_url_and_name():
    r = M.remote_from_config(_config(local_versions={Usage.TEST: 1}), "TEST")
    # xtorch_common/datasets/loomy/dataset.py: <basepath>/<usage>/dataset_index and <name>_<usage>
    assert r.index_url == "https://acc.blob.core.windows.net/cat/ada/6/test/dataset_index"
    assert r.full_name == "release_multitask_test"
    assert (r.version_spec, r.local_version_dict, r.local_version) == (153, True, 1)
    latest = M.remote_from_config(_config(versions={Usage.TEST: None}), "TEST")
    assert latest.version_spec is None and latest.local_version_dict is False
    with pytest.raises(M.MirrorError, match="no entry for TINY_VAL"):
        M.remote_from_config(_config(), "TINY_VAL")
    with pytest.raises(M.MirrorError):
        M.remote_from_config(types.SimpleNamespace(), "TEST")


def test_default_dir_and_selection_key(tmp_path):
    r = M.remote_from_config(_config(), "TEST")
    k1 = M.selection_key(["bbbbbbb", "aaaaaaa"])
    assert k1 == M.selection_key(["aaaaaaa", "bbbbbbb", "aaaaaaa"]) and k1.startswith("sha-")
    assert M.selection_key([]) == "all"
    assert M.default_mirror_dir(tmp_path, r, ["aaaaaaa"]) == tmp_path / "release_multitask_test" / "v153" / \
        M.selection_key(["aaaaaaa"])
    r.version_spec = None
    assert M.default_mirror_dir(tmp_path, r, []).parts[-2:] == ("latest", "all")


# --------------------------------------------------------------------------------------------- partitions
def test_select_partitions_from_pyarrow_table():
    pa = pytest.importorskip("pyarrow")
    table = pa.Table.from_pylist(_rows())
    sel = M.select_partitions(table, ["aaaaaaa", "bbbbbbb222", "ddddddd"])
    assert sel.partitions == {3: 2, 5: 1}
    assert sel.recordings == 3 and sel.resolved == ["aaaaaaa111", "bbbbbbb222"]
    assert sel.unresolved == ["ddddddd"] and sel.names == ["rec1", "rec2", "rec3"]
    amb = M.select_partitions(table, ["ccccccc"])          # a prefix of two split hashes: both, reported
    assert amb.ambiguous == {"ccccccc": ["ccccccc333", "ccccccc999"]} and amb.partitions == {5: 1, 6: 1}
    whole = M.select_partitions(table, [])
    assert whole.whole_split and whole.recordings == 5 and whole.partitions == {3: 2, 5: 2, 6: 1}


def test_select_partitions_rows_and_missing_partition():
    assert M.select_partitions(_rows(), ["bbbbbbb"]).partitions == {5: 1}
    with pytest.raises(M.MirrorError, match="partition_id"):
        M.select_partitions([{"split_hash": "aaaaaaa1", "partition_id": None}], ["aaaaaaa"])


def test_download_plan():
    r = M.remote_from_config(_config(), "TEST")
    out = Path("/nvme/mirror")
    one = M.download_plan(r, 153, M.select_partitions(_rows(), ["aaaaaaa"]), out)
    assert one["partition_id"] == 3 and one["split_hashes"] == ["aaaaaaa111"] and one["dataset_version"] == 153
    assert one["input_storage"]["catalog_directory_path"] == "https://acc.blob.core.windows.net/cat/ada/6/test"
    assert one["input_storage"]["dataset_name"] == "release_multitask_test"
    assert one["output_storage"]["catalog_directory_path"] == str(out / "test")
    assert one["output_storage"]["data_lake_directory_path"] == str(out)
    assert one["output_storage"]["num_partitions"] == 1 and one["streams"] is None
    two = M.download_plan(r, 153, M.select_partitions(_rows(), ["aaaaaaa", "bbbbbbb"]), out, ["a", "b"])
    assert two["partition_id"] is None and two["streams"] == ["a", "b"]
    whole = M.download_plan(r, 153, M.select_partitions(_rows()[:1], []), out)
    assert whole["partition_id"] is None and whole["split_hashes"] == []


def test_version_override_and_capture_args():
    r = M.remote_from_config(_config(local_versions={Usage.TEST: 1}), "TEST")
    assert M.version_override("TEST", 1, r) is None                       # the config's local version matches
    assert M.version_override("TEST", 2, r) == "loomy_data_config.local_dataset_version.TEST=2"
    no_dict = M.remote_from_config(_config(local_versions=None), "TEST")  # would fall back to the REMOTE version
    assert M.version_override("TEST", 1, no_dict) == "loomy_data_config.local_dataset_version.TEST=1"
    no_key = M.remote_from_config(_config(local_versions={Usage.TRAINING: 1}), "TEST")   # None = latest: fine
    assert M.version_override("TEST", 1, no_key) is None
    m: dict = {"local": {"basepath": "/m/x", "dataset_name": "release_multitask", "version_override": None}}
    assert M.capture_args(m) == ["--data_root", "/m/x", "--dataset_name", "release_multitask"]
    m["local"]["version_override"] = "loomy_data_config.local_dataset_version.TEST=2"
    assert M.capture_args(m)[-2:] == ["--overrides", "loomy_data_config.local_dataset_version.TEST=2"]
    with pytest.raises(M.MirrorError):
        M.capture_args({"local": None})


# --------------------------------------------------------------------------------------------- manifest reuse
def _complete_manifest(out: Path, remote: M.RemoteDataset, requested, resolved, config="cfg", split="TEST"):
    idx = M.local_index_path(out, remote.folder)
    idx.mkdir(parents=True, exist_ok=True)
    m = {"schema": M.MIRROR_SCHEMA, "state": "complete", "finished_utc": "2026-11-30T10:00:00Z",
         "request": {"config_name": config, "split": split, "streams": None, "split_shas": requested},
         "remote": {**remote.as_dict(), "version": 153},
         "selection": {"requested_split_shas": requested, "resolved_split_shas": resolved},
         "local": {"basepath": str(out), "dataset_name": remote.name, "full_name": remote.full_name, "version": 1,
                   "index": str(idx), "recordings": 2, "version_override": None}}
    M.write_manifest(out, m)
    return m


def test_reuse_rules(tmp_path):
    r = M.remote_from_config(_config(), "TEST")
    out = tmp_path / "m"
    assert M.reuse_reason(None, r, ["aaaaaaa"]) == (False, "no manifest")
    m = _complete_manifest(out, r, ["aaaaaaa"], ["aaaaaaa111"])
    assert M.read_manifest(out) == m
    assert M.reuse_reason(m, r, ["aaaaaaa"])[0]
    assert M.reuse_reason(m, r, ["aaaaaaa111"])[0]                   # a longer SHA of the same split
    assert not M.reuse_reason(m, r, ["bbbbbbb"])[0]                  # not in the mirror
    assert not M.reuse_reason(m, r, [])[0]                           # whole split asked, mirror holds one SHA
    assert not M.reuse_reason(m, r, ["aaaaaaa"], ["image_fc1"])[0]   # other streams
    other = M.remote_from_config(_config(versions={Usage.TEST: 154}), "TEST")
    assert "version_spec" in M.reuse_reason(m, other, ["aaaaaaa"])[1]
    assert not M.reuse_reason({**m, "state": "failed"}, r, ["aaaaaaa"])[0]
    shutil.rmtree(M.local_index_path(out, "test"))
    assert "index missing" in M.reuse_reason(m, r, ["aaaaaaa"])[1]
    whole = {**m, "selection": {"requested_split_shas": [], "resolved_split_shas": []}}
    assert M.covers(whole, ["zzzzzzz"]) and M.covers(whole, [])


def test_lock_refuses_live_owner_and_takes_stale(tmp_path):
    d = tmp_path / "m"
    with M.mirror_lock(d) as p:
        assert p.exists()
        with pytest.raises(M.MirrorError, match="another mirror run"), M.mirror_lock(d):
            pass
    assert not (d / M.LOCK_NAME).exists()
    (d / M.LOCK_NAME).write_text("999999999 host\n", encoding="utf-8")   # dead pid
    with M.mirror_lock(d):
        pass


# --------------------------------------------------------------------------------------------- execute (fake env)
class FakeEnv:
    """The LoomyEnv surface: config build, reference names, index metadata, recordings, download, local checks."""

    def __init__(self, config, rows, local_rows=None, eff=None):
        self.config, self.rows = config, rows
        self.local_rows = local_rows
        self.eff = eff
        self.downloads: list[dict] = []
        self.built: list[list[str]] = []
        self.out = None

    def check_output(self, out):
        self.out = out

    def build_config(self, config_name, split, overrides):
        self.built.append(list(overrides))
        return self.config

    def usage_mapping(self):
        return {Usage.TEST: "test", Usage.TINY_VAL: "tiny_test"}

    def reference_names(self, basepath, name, split):
        folder = M.usage_folder(split, self.usage_mapping())
        return M.index_url(basepath, folder), M.full_dataset_name(name, folder)

    def dataset_metadata(self, index, full_name, version):
        return {"version": version or 160, "recordings": 5,
                "partitions": {3: {"recordings": 40, "samples": 9000}, 5: {"recordings": 30, "samples": 7000}}}

    def recordings(self, index, full_name, version):
        if str(index).startswith("https://"):
            return self.rows, types.SimpleNamespace(__name__="AdaRecording")
        return (self.local_rows if self.local_rows is not None else self.picked), None

    def download(self, plan, rtype):
        self.downloads.append(plan)
        hs = set(plan["split_hashes"])
        self.picked = [r for r in self.rows if not hs or r["split_hash"] in hs]
        M.local_index_path(Path(plan["output_storage"]["catalog_directory_path"]).parent, "test").mkdir(
            parents=True, exist_ok=True)

    def local_version(self, index, full_name):
        return 1

    def effective_dataset(self, config_name, split, overrides, cap_args):
        if self.eff is not None:
            return self.eff
        return {"basepath": cap_args[1], "name": cap_args[3], "version": 1}


def _opts(**kw):
    base = {"config_name": "cfg", "split": "TEST", "split_sha": ["aaaaaaa"], "all": False, "overrides": [],
            "out": None, "run": False, "no_index": False, "streams": None}
    base.update(kw)
    return argparse.Namespace(**base)


def test_dry_run_prints_plan_and_writes_nothing(tmp_path, capsys):
    env = FakeEnv(_config(local_versions={Usage.TEST: 1}), _rows())
    assert M.execute(_opts(split_sha=["aaaaaaa", "bbbbbbb"]), env, tmp_path) == 0
    out = capsys.readouterr().out
    assert "remote:    https://acc.blob.core.windows.net/cat/ada/6/test/dataset_index" in out
    assert "dataset:   release_multitask_test, version 153" in out
    assert "3 recording(s) in 2 partition(s) [3, 5]" in out
    assert "70 recording(s), 16000 samples" in out and "no byte sizes" in out
    assert "dry run: nothing downloaded" in out and "partition_id=None" in out
    assert env.downloads == [] and not any(tmp_path.iterdir())
    assert env.built == [["loomy_data_config.use_local_dataset=False"]]   # the remote fields, capture's own code


def test_dry_run_no_index_and_whole_split_guard(tmp_path, capsys):
    env = FakeEnv(_config(), _rows())
    assert M.execute(_opts(split_sha=[], no_index=True), env, tmp_path) == 0
    out = capsys.readouterr().out
    assert "not resolved (--no-index" in out and "WARN: no --split_sha" in out
    with pytest.raises(M.MirrorError, match="--all"):
        M.execute(_opts(split_sha=[], run=True), env, tmp_path)
    with pytest.raises(M.MirrorError, match="none of the split SHAs"):
        M.execute(_opts(split_sha=["fffffff"]), env, tmp_path)


def test_run_writes_manifest_then_reuses(tmp_path, capsys):
    env = FakeEnv(_config(local_versions={Usage.TEST: 1}), _rows())
    assert M.execute(_opts(run=True), env, tmp_path) == 0
    out_dir = M.default_mirror_dir(tmp_path, M.remote_from_config(env.config, "TEST"), ["aaaaaaa"])
    m = M.read_manifest(out_dir)
    assert m and m["state"] == "complete" and m["remote"]["version"] == 153
    assert m["selection"]["partitions"] == {"3": 2} and m["selection"]["resolved_split_shas"] == ["aaaaaaa111"]
    assert m["method"]["plan"]["partition_id"] == 3 and m["method"]["call"] == M.DOWNLOAD_CALL
    assert m["local"]["version"] == 1 and m["local"]["recordings"] == 2 and m["local"]["version_override"] is None
    assert m["self_check"]["ok"] and not (out_dir / M.LOCK_NAME).exists()
    text = capsys.readouterr().out
    assert "mirror complete" in text and "EVAL_DATA=mirror EVAL_CONFIG=cfg EVAL_SPLIT=TEST SPLIT_SHA=aaaaaaa" in text
    assert f"--data_root {out_dir}" in text or f"--data_root '{out_dir}'" in text
    assert len(env.downloads) == 1
    # second call: same request -> no index read, no download
    env2 = FakeEnv(_config(local_versions={Usage.TEST: 1}), [])
    assert M.execute(_opts(run=True), env2, tmp_path) == 0
    assert env2.downloads == [] and "nothing to download" in capsys.readouterr().out


def test_run_failure_marks_manifest_failed(tmp_path):
    env = FakeEnv(_config(), _rows(), local_rows=[])           # the download produced no recordings
    with pytest.raises(M.MirrorError, match="lacks split hashes"):
        M.execute(_opts(run=True), env, tmp_path)
    out_dir = M.default_mirror_dir(tmp_path, M.remote_from_config(env.config, "TEST"), ["aaaaaaa"])
    m = M.read_manifest(out_dir)
    assert m and m["state"] == "failed" and "lacks split hashes" in m["error"]
    env_bad = FakeEnv(_config(), _rows(), eff={"basepath": "/elsewhere", "name": "x", "version": 153})
    with pytest.raises(M.MirrorError, match="would not read the mirror"):
        M.execute(_opts(run=True, out=str(tmp_path / "o2")), env_bad, tmp_path)


def test_run_without_local_version_dict_adds_override(tmp_path):
    env = FakeEnv(_config(local_versions=None), _rows())
    M.execute(_opts(run=True), env, tmp_path)
    m = M.read_manifest(M.default_mirror_dir(tmp_path, M.remote_from_config(env.config, "TEST"), ["aaaaaaa"]))
    assert m and M.capture_args(m)[-1] == "loomy_data_config.local_dataset_version.TEST=1"


# --------------------------------------------------------------------------------------------- stdlib lookup
def test_lookup_capture_args_and_find(tmp_path, capsys):
    r = M.remote_from_config(_config(), "TEST")
    d = M.default_mirror_dir(tmp_path, r, ["aaaaaaa"])
    _complete_manifest(d, r, ["aaaaaaa"], ["aaaaaaa111"], config="cfg")
    assert M.main(["--capture-args", str(d)]) == 0
    assert capsys.readouterr().out.splitlines() == ["--data_root", str(d), "--dataset_name", "release_multitask"]
    base = ["--config_name", "cfg", "--split", "TEST", "--root", str(tmp_path)]
    assert M.main(["--capture-args-for", *base, "--split_sha", "aaaaaaa111"]) == 0
    assert capsys.readouterr().out.splitlines()[1] == str(d)
    assert M.main(["--capture-args-for", *base, "--split_sha", "bbbbbbb"]) == 2
    assert "no complete mirror" in capsys.readouterr().err
    assert M.main(["--capture-args-for", "--config_name", "other", "--split", "TEST", "--root", str(tmp_path)]) == 2
    assert M.main(["--find", *base]) == 0 and str(d) in capsys.readouterr().out
    assert M.main(["--capture-args", str(tmp_path / "missing")]) == 2


# --------------------------------------------------------------------------------------------- commands (POSIX)
def _fake_ws(tmp: Path, real_py: str) -> tuple[Path, dict]:
    ws = tmp / "ws"
    (ws / "commands").mkdir(parents=True)
    for n in ("_common.sh", "25_eval_capture.sh", "16_mirror_split.sh"):
        shutil.copy(WS / "commands" / n, ws / "commands" / n)
    shutil.copytree(WS / "adapters" / "capture" / "gtdebug_capture", ws / "adapters" / "capture" / "gtdebug_capture",
                    ignore=shutil.ignore_patterns("__pycache__"))
    ref = tmp / "ref"
    (ref / "loomy" / "src").mkdir(parents=True)
    fake = tmp / "fakepy"
    fake.write_text("#!/bin/sh\n"
                    'case "$*" in\n'
                    '  *"import torch"*) exit 0 ;;\n'
                    f'  *"gtdebug_capture.mirror --capture-args"*) exec "{real_py}" "$@" ;;\n'
                    '  *) echo "ARGV: $*"; echo "PP: $PYTHONPATH"; exit 0 ;;\n'
                    "esac\n", encoding="utf-8")
    fake.chmod(fake.stat().st_mode | stat.S_IEXEC)
    env = {**os.environ, "GTVAL_PYTHON": str(fake), "GTDEBUG_REFERENCE_PATH": str(ref), "HEARTBEAT_S": "0",
           "COMMAND_RUNS_ROOT": str(tmp / "runs"), "NO_COLOR": "1", "PYTHONDONTWRITEBYTECODE": "1"}
    return ws, env


@pytest.mark.skipif(not HAVE_SH, reason="needs a POSIX sh")
def test_commands_assembly():
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        ws, env = _fake_ws(tmp, sys.executable)
        root = tmp / "mirrors"
        r = M.remote_from_config(_config(), "TEST")
        d = M.default_mirror_dir(root, r, ["aaaaaaa"])
        _complete_manifest(d, r, ["aaaaaaa"], ["aaaaaaa111"], config="sparse_detection_temporal_1v5r_loomy_trifocal")
        e25 = {**env, "EVAL_DATA": "mirror", "MIRROR_ROOT": str(root), "SPLIT_SHA": "aaaaaaa",
               "TRIFOCAL_CHECKPOINT_PATH": "/ck.ckpt"}
        p = subprocess.run(["sh", str(ws / "commands" / "25_eval_capture.sh")], env=e25, capture_output=True,
                           text=True, timeout=120)
        assert p.returncode == 0, p.stdout + p.stderr
        argv = next(line for line in p.stdout.splitlines() if "ARGV:" in line)
        assert f"--data_root {d} --dataset_name release_multitask --split_sha aaaaaaa" in argv
        # default EVAL_PARALLEL=auto: run_parallel sizes the captures from the config's eval batch
        assert "gtdebug_capture.run_parallel --parallel auto --" in argv and "use_local_dataset=False" not in argv
        p = subprocess.run(["sh", str(ws / "commands" / "25_eval_capture.sh")], env={**e25, "SPLIT_SHA": "bbbbbbb"},
                           capture_output=True, text=True, timeout=120)
        assert p.returncode == 2 and "no complete mirror" in p.stderr
        e16 = {**env, "REMOTE_SPLIT": "TEST", "SPLIT_SHA": "aaaaaaa", "MIRROR_ROOT": str(root)}
        p = subprocess.run(["sh", str(ws / "commands" / "16_mirror_split.sh")], env=e16, capture_output=True,
                           text=True, timeout=120)
        assert p.returncode == 0, p.stdout + p.stderr
        argv = next(line for line in p.stdout.splitlines() if "ARGV:" in line)
        assert "-m gtdebug_capture.mirror --config_name sparse_detection_temporal_1v5r_loomy_trifocal --split TEST " \
               f"--split_sha aaaaaaa --root {root}" in argv and "--run" not in argv
        assert "dry run only" in p.stdout
        p = subprocess.run(["sh", str(ws / "commands" / "16_mirror_split.sh")], env={**e16, "MIRROR_RUN": "1"},
                           capture_output=True, text=True, timeout=120)
        assert p.returncode == 0 and "--run" in next(x for x in p.stdout.splitlines() if "ARGV:" in x)


def test_manifest_is_json_and_atomic(tmp_path):
    p = M.write_manifest(tmp_path / "m", {"schema": 1, "x": [1, 2]})
    assert json.loads(p.read_text(encoding="utf-8")) == {"schema": 1, "x": [1, 2]}
    assert [q.name for q in (tmp_path / "m").iterdir()] == [M.MANIFEST_NAME]
