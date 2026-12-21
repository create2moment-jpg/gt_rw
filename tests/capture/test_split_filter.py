"""--split_sha: parsing, prefix matching, installing the filter on a config's task iterators (the config's own recording
filter keeps running first), the filter the Loomy dataset looks up by name, and the run_capture option."""
from __future__ import annotations

import dataclasses
import json
import sys
import types

import pytest
from gtdebug_capture import run_capture as rc
from gtdebug_capture import split_filter as SF


class _Col:
    def __init__(self, vals):
        self.vals = list(vals)

    def map(self, fn):
        return _Col(fn(v) for v in self.vals)

    def astype(self, _t):
        return self

    def __iter__(self):
        return iter(self.vals)


class _Table:
    """The pandas operations the filter uses: len, columns, t["col"].map(...).astype(bool), t[mask]."""

    def __init__(self, rows):
        self.rows = list(rows)
        self.columns = ["split_hash", "name"] if self.rows else []

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, key):
        if isinstance(key, str):
            return _Col(r[key] for r in self.rows)
        return _Table(r for r, keep in zip(self.rows, key.vals, strict=True) if keep)


def test_parse_and_match():
    assert SF.parse_shas("abcdef1, abcdef1 ;0123456789") == ["abcdef1", "0123456789"]
    assert SF.parse_shas(["a1b2c3d", "e4f5a6b7"]) == ["a1b2c3d", "e4f5a6b7"]
    assert SF.parse_shas(None) == [] and SF.parse_shas("") == []
    for bad in ("abc", "abc$def123", "x" * 129):
        with pytest.raises(ValueError):
            SF.parse_shas(bad)
    assert SF.matches("abcdef1234", ["abcdef1"]) and SF.matches("abcdef1", ["abcdef1"])
    assert not SF.matches("abcdef1234", ["bcdef12"]) and not SF.matches(None, ["abcdef1"])


@dataclasses.dataclass
class _Iter:
    task_identifiers: list
    recording_filter_module_name: str = ""
    recording_filter_function_name: str = ""


def _own_filter(recordings, *, usage=None):   # stands in for the GT config's label filter
    return _Table(r for r in recordings.rows if r["name"] != "auto_only") if usage == "TEST" else recordings


def test_install_chains_the_configs_own_filter(monkeypatch):
    mod = types.ModuleType("fake_cfg_filters")
    mod.own = _own_filter  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "fake_cfg_filters", mod)
    for k in (SF.ENV_SHAS, SF.ENV_CHAIN):
        monkeypatch.delenv(k, raising=False)
    iters = {"main": _Iter(["dyo"], "fake_cfg_filters", "own"), "second": _Iter(["dyo"])}
    config = types.SimpleNamespace(loomy_data_config=types.SimpleNamespace(iterator_configs=iters))
    note = SF.install(config, ["abcdef1"])
    assert "2 iterator(s)" in note and "main: own" in note and "second: no filter" in note
    assert iters["main"].recording_filter_module_name == SF.MODULE
    assert [i.recording_filter_function_name for i in iters.values()] == ["keep_split_shas_0", "keep_split_shas_1"]
    assert json.loads(__import__("os").environ[SF.ENV_CHAIN])["0"] == ["fake_cfg_filters", "own"]

    # what xtorch_common's multimodal dataset does: import the module with the name in the fromlist, then call it
    names = [iters["main"].recording_filter_function_name, iters["second"].recording_filter_function_name]
    m = __import__(SF.MODULE, globals(), locals(), names[:1], 0)
    f0, f1 = (getattr(m, n) for n in names)
    table = _Table([{"split_hash": "abcdef1999", "name": "a"}, {"split_hash": "abcdef1000", "name": "auto_only"},
                    {"split_hash": "ffffff0000", "name": "c"}])
    assert [r["name"] for r in f0(table, task_name="dyo", usage="TEST").rows] == ["a"]       # own filter, then SHA
    assert [r["name"] for r in f1(table).rows] == ["a", "auto_only"]                          # SHA only
    bad = SF.FUNC_PREFIX + "x"
    with pytest.raises(AttributeError):
        getattr(m, bad)


def test_install_needs_iterators():
    with pytest.raises(SystemExit):
        SF.install(types.SimpleNamespace(loomy_data_config=types.SimpleNamespace(iterator_configs={})), ["abcdef1"])


def test_run_capture_option():
    a = rc.parse_args(["--checkpoint", "x.ckpt", "--split_sha", "abcdef1,0123456", "--split-sha", "fedcba9"])
    assert rc.split_shas(a) == ["abcdef1", "0123456", "fedcba9"]
    assert rc.split_shas(rc.parse_args(["--checkpoint", "x.ckpt"])) == []
    with pytest.raises(SystemExit):
        rc.split_shas(rc.parse_args(["--checkpoint", "x.ckpt", "--split_sha", "nope"]))


def test_shard_parse_and_stable_split():
    assert SF.parse_shard("1/4") == (1, 4) and SF.parse_shard("0/1") is None and SF.parse_shard(None) is None
    for bad in ("4/4", "x/2", "1", "-1/3"):
        with pytest.raises(ValueError):
            SF.parse_shard(bad)
    names = [f"rec_{i}" for i in range(200)]
    shards = [SF.shard_of(n, 4) for n in names]
    assert shards == [SF.shard_of(n, 4) for n in names]          # stable
    assert all(shards.count(k) > 20 for k in range(4))           # every shard gets a share
    t = _Table([{"split_hash": "abcdef1", "name": n} for n in names])
    parts = [SF.keep_shard(t, (k, 4)) for k in range(4)]
    assert sorted(r["name"] for p in parts for r in p.rows) == sorted(names)   # each recording exactly once


def test_run_capture_shard_option():
    assert rc.shard_arg(rc.parse_args(["--checkpoint", "x.ckpt", "--shard", "2/3"])) == (2, 3)
    with pytest.raises(SystemExit):
        rc.shard_arg(rc.parse_args(["--checkpoint", "x.ckpt", "--shard", "3/3"]))


def test_parallel_child_argvs():
    from gtdebug_capture import run_parallel as RP

    cap = ["--config_name", "c", "--checkpoint", "k", "--sequences", "8", "--max_frames", "20", "--run_id", "eval_x"]
    argvs = RP.child_argvs(cap, 3)
    assert [RP.option(a, "--shard") for a in argvs] == ["0/3", "1/3", "2/3"]
    assert [RP.option(a, "--run_id") for a in argvs] == ["eval_x_p0", "eval_x_p1", "eval_x_p2"]
    assert all(RP.option(a, "--sequences") == "3" for a in argvs)                       # ceil(8 / 3)
    assert all(a.count("--run_id") == 1 and RP.option(a, "--max_frames") == "20" for a in argvs)
    named = RP.child_argvs(["--sequences", "s1,s2", "--run_id", "r"], 2)
    assert RP.option(named[0], "--sequences") == "s1,s2"
    with pytest.raises(SystemExit):
        RP.child_argvs(["--shard", "0/2"], 2)


def test_run_parallel_end_to_end_with_a_stand_in(tmp_path, monkeypatch):
    """Prefixed output of every process, worst exit code, each child got its shard (stand-in for run_capture)."""
    import os
    import subprocess

    (tmp_path / "fake_capture.py").write_text(
        "import sys\nargs = sys.argv[1:]\nshard = args[args.index('--shard') + 1]\n"
        "print('frame 1 of shard', shard, flush=True)\nsys.exit(3 if shard.startswith('1/') else 0)\n",
        encoding="utf-8")
    env = dict(os.environ, GTDEBUG_PARALLEL_CHILD="fake_capture",
               PYTHONPATH=os.pathsep.join([str(tmp_path), os.path.join(os.path.dirname(__file__), "..", "..",
                                                                       "adapters", "capture")]))
    r = subprocess.run([sys.executable, "-B", "-m", "gtdebug_capture.run_parallel", "--parallel", "2", "--mode", "processes", "--",
                        "--run_id", "r", "--sequences", "4"], capture_output=True, text=True, env=env, timeout=60)
    assert r.returncode == 3, r.stdout + r.stderr
    assert "[p0] frame 1 of shard 0/2" in r.stdout and "[p1] frame 1 of shard 1/2" in r.stdout
    assert "p1 exit 3: bundle artifacts/runs/r_p1" in r.stdout


def test_the_filter_notes_each_kept_recordings_split_sha_and_sequences_get_it(tmp_path, monkeypatch):
    """Every Loomy capture: name -> split_hash of the kept recordings is noted (even with no --split_sha), read back per sequence."""
    d = tmp_path / "split_map"
    cfg = types.SimpleNamespace(loomy_data_config=types.SimpleNamespace(iterator_configs={"a": {}}))
    monkeypatch.delenv(SF.ENV_SHAS, raising=False)
    note = SF.install(cfg, [], None, map_dir=str(d))
    assert "notes the split SHA" in note
    t = _Table([{"split_hash": "a" * 40, "name": "rec_one"}, {"split_hash": "b" * 40, "name": "daa6c5dee0a0"}])
    out = SF.keep_split_shas_0(t)
    assert len(out) == 2                                                    # nothing filtered without a SHA
    m = SF.load_map(d)
    assert m == {"rec_one": "a" * 40, "daa6c5dee0a0": "b" * 40}
    assert SF.split_of("rec_one", m) == "a" * 40
    assert SF.split_of("daa6c5dee0a0_4392a2310", m) == "b" * 40             # a sequence named <recording>_<suffix>
    assert SF.split_of("unknown", m) == "" and SF.split_of("", m) == ""
    w = types.SimpleNamespace(_sequences={"s1": {"id": "s1", "name": "rec_one"}, "s2": {"id": "s2", "name": "zzz"}})
    assert rc.tag_split_shas(w, d) == 1 and w._sequences["s1"]["split_sha"] == "a" * 40 and "split_sha" not in w._sequences["s2"]
    assert SF.install(types.SimpleNamespace(loomy_data_config=None), [], None) == ""       # no iterators, nothing asked: no filter, no error
    (d / "map_bad.json").write_text("{not json", encoding="utf-8")
    assert SF.load_map(d)["rec_one"] == "a" * 40                             # a broken file is skipped
