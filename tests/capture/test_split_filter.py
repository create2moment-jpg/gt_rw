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
