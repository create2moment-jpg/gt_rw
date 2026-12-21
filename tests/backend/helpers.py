"""Shared test helpers: paths, temp dirs (under artifacts/runs/_tmp_tests), crafted bundles, and the shared
synthetic fixture runs (fixture_cache.py: generated once, reused across classes, files, processes and sessions;
READ-ONLY, private_copy / private_runs for a test that changes a run)."""
from __future__ import annotations

import atexit
import os
import sys
import tempfile
import threading
import unittest
from typing import ClassVar

WS = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
BACKEND = os.path.join(WS, "backend")
INTEGRATIONS = os.path.join(WS, "integrations")      # the package gtwb_integ_ref (the plugin loader adds it too)
INTEGRATION_PRESENT = os.path.isfile(os.path.join(INTEGRATIONS, "gtwb_integ_ref", "__init__.py"))      # not in the product export
SYNTH = os.path.join(WS, "tools", "synth")
for p in (BACKEND, INTEGRATIONS, SYNTH):
    if p not in sys.path:
        sys.path.insert(0, p)
sys.dont_write_bytecode = True

# Tests that read the curated knowledge files (knowledge/ is not part of the product export) or the adapters/capture package skip there.
needs_knowledge = unittest.skipUnless(os.path.isfile(os.path.join(WS, "knowledge", "sensor_hints.json")),
                                      "needs knowledge/sensor_hints.json (knowledge/ is not in the product export)")
needs_capture = unittest.skipUnless(os.path.isdir(os.path.join(WS, "adapters", "capture", "gtdebug_capture")),
                                    "needs adapters/capture (not in the product export)")

from fixture_cache import cached_dir, cached_result, fixture_run, fixture_runs, private_copy, private_runs  # noqa: E402,F401
from gtdebug_backend.writer import write_json, write_tensor_bundle  # noqa: E402

TMP_ROOT = os.path.join(WS, "artifacts", "runs", "_tmp_tests")
_tmps: list[tempfile.TemporaryDirectory] = []


def switch_off_plugins(monkeypatch, *ids: str) -> None:
    """The shared plugin registry with these plugins switched off (as the setting plugins.disabled does)."""
    from gtdebug_backend import plugins
    monkeypatch.setattr(plugins.registry(), "_get", lambda key, default: list(ids) if key == "plugins.disabled" else default)


class StandInSourceKinds:
    """A neutral stand-in for the ``source_kinds`` data module an integration provides (``plugins.source_props``): the
    product tests never name a data supplier; the integration's own values are tested in tests/integration."""
    SENSOR_TIMING_KEY = "timing"
    REGENERABLE_SOURCE_KINDS = ("dataset_export",)
    PREPROCESSED_EGO_KIND = "preprocessed"

    class _RuntimeSource:
        def __init__(self, name, kind, cfg):
            self.name, self.kind = name, kind

        def needs(self):
            return ["the model environment provides this source"]

    SOURCE_KINDS: ClassVar[dict] = {"runtime_source": _RuntimeSource}


def standin_source_kinds():
    """Context manager: the shared plugin registry offers StandInSourceKinds as ``source_kinds`` while it is active."""
    from unittest import mock

    from gtdebug_backend import plugins
    reg = plugins.registry()
    real = reg.data_module
    return mock.patch.object(reg, "data_module", lambda name: StandInSourceKinds if name == "source_kinds" else real(name))


def tmpdir() -> str:
    os.makedirs(TMP_ROOT, exist_ok=True)
    t = tempfile.TemporaryDirectory(dir=TMP_ROOT)
    _tmps.append(t)
    return t.name


@atexit.register
def _cleanup():
    for t in _tmps:
        try:
            t.cleanup()
        except OSError:
            pass
    try:
        os.rmdir(TMP_ROOT)
    except OSError:
        pass


CLASSES = ["car", "truck", "pedestrian", "cyclist"]


def gt(id, cls, x, y, track_id=None, ignore=False, size=(4.0, 2.0, 1.5), yaw=0.0):
    return {"id": id, "track_id": id if track_id is None else track_id, "cls": cls, "center": [x, y, 0.75],
            "size": list(size), "yaw": yaw, "velocity": [0.0, 0.0], "ignore": ignore, "manual": False}


def det(id, query, cls, score, x, y, track_id=-1, size=(4.0, 2.0, 1.5), yaw=0.0):
    return {"id": id, "query": query, "cls": cls, "score": score, "center": [x, y, 0.75], "size": list(size),
            "yaw": yaw, "velocity": [0.0, 0.0], "track_id": track_id}


class BundleBuilder:
    """Write a small schema-v1 bundle by hand."""

    def __init__(self, runs_dir: str, run_id: str = "crafted", nl: int = 8, nm: int = 4, layers: int = 2,
                 cameras=("cam_a", "cam_b", "cam_c")):
        self.dir = os.path.join(runs_dir, run_id)
        self.run_id = run_id
        self.nl, self.nm, self.L = nl, nm, layers
        self.cameras = list(cameras)
        self.seqs: dict[str, list] = {}
        self.manifest_overrides: dict = {}
        self.model_extra: dict = {}   # schema 1.1 model fields (slot_groups, capabilities, ...); sets 1.1.0

    def manifest(self) -> dict:
        m = {"schema": "gtdebug.artifact", "schema_version": "1.0.0", "run_id": self.run_id,
             "created": "2026-01-01T00:00:00Z",
             "source": {"kind": "synthetic", "capture_level": "detailed"},
             "model": {"num_learned_queries": self.nl, "num_memory_tokens": self.nm, "num_layers": self.L,
                       "embed_dim": 8, "classes": CLASSES, "bev_range": {"x": [-96, 192], "y": [-48, 48], "z": [-5, 5]},
                       "cameras": [{"id": c, "model": "cylindrical", "image_size": [100, 50]} for c in self.cameras],
                       "feature_maps": [{"id": c + "_s16", "sensor": c, "kind": "camera"} for c in self.cameras]},
             "sequences": [{"id": s, "frames": [{"index": i, "timestamp_ns": i * 100} for i in sorted(fr)]}
                           for s, fr in self.seqs.items()]}
        m["model"].update(self.model_extra)
        if self.model_extra:
            m["schema_version"] = "1.1.0"
        m.update(self.manifest_overrides)
        return m

    def add_frame(self, seq: str, index: int, gts: list, dets: list, mss=None, tensors=None, extra=None):
        self.seqs.setdefault(seq, [])
        self.seqs[seq].append(index)
        fid = f"{index:06d}"
        fr = {"seq_id": seq, "index": index, "timestamp_ns": index * 100, "ego_pose": None, "cameras": [],
              "gt": gts, "detections": dets,
              "memory_selected_slots": mss if mss is not None else (list(range(self.nm)) if self.nm else None),
              "tensors": f"tensors/{seq}/{fid}.bin", "dn": None}
        if extra:
            fr.update(extra)
        write_json(os.path.join(self.dir, "frames", seq, fid + ".json"), fr)
        if tensors is not None:
            write_tensor_bundle(os.path.join(self.dir, "tensors", seq, fid + ".bin"),
                                os.path.join(self.dir, "tensors", seq, fid + ".idx.json"), tensors)
        return fr

    def write(self):
        write_json(os.path.join(self.dir, "manifest.json"), self.manifest(), indent=1)
        return self.dir


_synth_lock = threading.Lock()
_synth: dict = {}

SYNTH_A = dict(seed=7, variant="a", n_seq=1, n_frames=24, images=True, quiet=True)
SYNTH_B = dict(seed=7, variant="b", n_seq=1, n_frames=24, images=False, quiet=True)


def synth_runs() -> dict:
    """runs/synth_a (variant a, images) and runs/synth_b (variant b) from the shared fixture cache (READ-ONLY: use
    private_runs(runs_dir) to change them). Returns {"runs_dir", "a", "b", "frames", "seqs"}."""
    with _synth_lock:
        if not _synth:
            runs = fixture_runs({"synth_a": SYNTH_A, "synth_b": SYNTH_B})
            _synth.update({"root": os.path.dirname(runs), "runs_dir": runs, "a": os.path.join(runs, "synth_a"),
                           "b": os.path.join(runs, "synth_b"), "frames": 24, "seqs": ["seq_0001"]})
        return dict(_synth)


_profile_runs: dict = {}


def synth_profile_runs() -> dict:
    """Small release / nontemporal synthetic runs (fixture cache, READ-ONLY): {"runs_dir", "release", "nontemporal"}."""
    with _synth_lock:
        if not _profile_runs:
            kw = dict(seed=5, variant="a", n_seq=1, n_frames=12, images=False, quiet=True)
            runs = fixture_runs({"synth_" + prof: dict(kw, profile=prof) for prof in ("release", "nontemporal")})
            _profile_runs.update({"runs_dir": runs, "release": "synth_release", "nontemporal": "synth_nontemporal"})
        return dict(_profile_runs)


TINY_1V5R_GT = dict(seed=11, variant="c", n_seq=1, n_frames=24, images=False, quiet=True, profile="online_1v5r_gt",
                    sensors=True, explain=True)
_tiny_1v5r: dict = {}


def tiny_1v5r_gt_runs() -> dict:
    """tiny_1v5r_gt (B8): a 1v5r run WITH ground truth, explain tensors, sensor points and the metric FOV sectors in the
    manifest (fixture cache, READ-ONLY): {"runs_dir", "run", "run_id", "gt_runs_dir", "gt_run"}. ``gt_run`` is the
    lidar GT regression fixture (profile "explain", same size) next to it."""
    with _synth_lock:
        if not _tiny_1v5r:
            gt_args = dict(seed=11, variant="a", n_seq=1, n_frames=24, images=False, quiet=True, profile="explain",
                           sensors=True, explain=True)
            runs = fixture_runs({"tiny_1v5r_gt": TINY_1V5R_GT, "tiny_gt_lidar": gt_args})
            _tiny_1v5r.update({"runs_dir": runs, "run": os.path.join(runs, "tiny_1v5r_gt"), "run_id": "tiny_1v5r_gt",
                               "gt_runs_dir": runs, "gt_run": os.path.join(runs, "tiny_gt_lidar")})
        return dict(_tiny_1v5r)


def studies_doc(runs_dir: str, key: str) -> dict:
    """Every study on one run of ``runs_dir`` (default params, no run B): the result document. Module level so a
    test can run independent runs on a process pool (spawn re-imports this module by name)."""
    from gtdebug_backend.hypotheses import Params
    from gtdebug_backend.store import Store
    from gtdebug_backend.studies import run_studies
    return run_studies(Store(runs_dir).get(key), Params())
