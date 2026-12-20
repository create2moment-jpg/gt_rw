"""Loomy shuffle / seed options (gtdebug_capture/loomy_sampling.py): off by default, mapping to the data config, the manifest record,
refusal of frame shuffling for a model capture, and the same seed giving the same selection (fake reference)."""
from __future__ import annotations

import enum
import random
import sys
import tempfile
import types
from pathlib import Path
from typing import Any

import pytest
from bundle_reader import read_json
from gtdebug_capture import loomy_sampling as ls
from gtdebug_capture import run_capture as rc
from gtdebug_capture import sensor_export as se


class FakeShuffle(enum.StrEnum):
    FRAME = "Frame"
    RECORDING = "Recording"
    PARTITION = "Partition"
    NONE = "None"


class FakeUtilities(types.ModuleType):
    ShuffleLevel: Any = FakeShuffle


class Ldc:
    def __init__(self, level=FakeShuffle.NONE, seed=123456):
        self.shuffle_level, self.seed = level, seed


class Cfg:
    def __init__(self, **kw):
        self.loomy_data_config = Ldc(**kw)


@pytest.fixture
def fake_reference(monkeypatch):
    for name in ("xtorch_extensions", "xtorch_extensions.datasets", "xtorch_extensions.datasets.loomy"):
        monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
    monkeypatch.setitem(sys.modules, "xtorch_extensions.datasets.loomy.utilities",
                        FakeUtilities("xtorch_extensions.datasets.loomy.utilities"))


def parse(*a):
    return rc.parse_args(list(a))


def pick_recordings(level, seed, names, n):
    """Stands in for the reference iterator: RECORDING shuffles the recording order with the seeded rng, NONE keeps it."""
    order = list(names)
    if level == FakeShuffle.RECORDING:
        random.Random(seed).shuffle(order)
    return order[:n]


def test_off_by_default_nothing_requested_and_cli_parses():
    a = parse()
    assert a.loomy_shuffle is None and a.loomy_seed is None and not ls.requested(a)
    assert not hasattr(a, "loomy_sampling")
    b = parse("--loomy-shuffle", "recording", "--loomy-seed", "42")
    assert (b.loomy_shuffle, b.loomy_seed) == ("recording", 42) and ls.requested(b)
    assert parse("--loomy_shuffle", "recording").loomy_shuffle == "recording"
    for gone in ("frame", "partition", "random"):   # only none | recording are offered
        with pytest.raises(SystemExit):
            parse("--loomy-shuffle", gone)
    ls.check_args(a, scene=True)      # off: nothing is checked


def test_apply_sets_level_and_seed_and_returns_the_record(fake_reference):
    cfg = Cfg()
    notes, rec = ls.apply(cfg, parse("--loomy-shuffle", "recording", "--loomy-seed", "7", "--sequences", "5"))
    assert cfg.loomy_data_config.shuffle_level is FakeShuffle.RECORDING and cfg.loomy_data_config.seed == 7
    assert rec == {"shuffle": "recording", "seed": 7, "shuffle_requested": "recording", "seed_requested": 7,
                   "config_shuffle": "none", "shard": None}
    _n, rec2 = ls.apply(Cfg(), parse("--loomy-shuffle", "recording", "--loomy-seed", "7", "--shard", "2/4"))
    assert rec2["shard"] == "2/4"            # the shard count is recorded next to the seed
    assert any("5 random recordings" in n or "first 5 recordings" in n for n in notes)


def test_without_a_seed_the_configs_seed_is_recorded(fake_reference):
    cfg = Cfg(seed=99)
    notes, rec = ls.apply(cfg, parse("--loomy-shuffle", "recording"))
    assert rec["seed"] == 99 and rec["seed_requested"] is None and "random per process" in notes[0]
    cfg2 = Cfg(level=FakeShuffle.FRAME, seed=5)
    _n, rec2 = ls.apply(cfg2, parse("--loomy-seed", "6"))     # only the seed: the config's own level stays
    assert cfg2.loomy_data_config.shuffle_level is FakeShuffle.FRAME and rec2["shuffle"] == "frame" and rec2["seed"] == 6


def test_the_same_seed_gives_the_same_selection(fake_reference):
    names = [f"rec{n:02d}" for n in range(30)]
    got = []
    for seed in ("11", "11", "12"):
        cfg = Cfg()
        ls.apply(cfg, parse("--loomy-shuffle", "recording", "--loomy-seed", seed))
        got.append(pick_recordings(cfg.loomy_data_config.shuffle_level, cfg.loomy_data_config.seed, names, 5))
    assert got[0] == got[1] and got[0] != got[2] and got[0] != names[:5]
    off = Cfg()
    assert pick_recordings(off.loomy_data_config.shuffle_level, off.loomy_data_config.seed, names, 5) == names[:5]


def test_checks_scene_and_seed_range():
    ls.check_args(parse("--loomy-shuffle", "recording"), scene=False)
    with pytest.raises(ls.SamplingError, match="Loomy dataset"):
        ls.check_args(parse("--loomy-shuffle", "recording"), scene=True)
    with pytest.raises(ls.SamplingError, match="between 0"):
        ls.check_args(parse("--loomy-seed", str(2 ** 32)), scene=False)
    ls.check_args(parse("--loomy-seed", str(2 ** 32 - 1)), scene=False)


def test_no_loomy_config_is_one_clear_error():
    with pytest.raises(ls.SamplingError, match="no loomy_data_config"):
        ls.apply(types.SimpleNamespace(loomy_data_config=None), parse("--loomy-seed", "1"))


def test_the_record_is_written_to_the_manifest_source():
    with tempfile.TemporaryDirectory() as tmp:
        d = Path(tmp) / "run"
        rec = {"shuffle": "recording", "seed": 7, "shuffle_requested": "recording", "seed_requested": 7, "config_shuffle": "none"}
        w = se.sensor_writer(d, run_id="r", source={"kind": "sensor_export", "config_name": "c", "sampling": rec})
        w.begin_sequence("s")
        w.finalize()
        assert read_json(d / "manifest.json")["source"]["sampling"] == rec


def test_only_the_loomy_sampling_module_touches_the_reference_inside_apply():
    import ast
    tree = ast.parse(Path(ls.__file__).read_text(encoding="utf-8"))
    top = {a.name.split(".")[0] for n in tree.body if isinstance(n, ast.Import) for a in n.names}
    top |= {(n.module or "").split(".")[0] for n in tree.body if isinstance(n, ast.ImportFrom)}
    assert top <= {"__future__", "typing"}
