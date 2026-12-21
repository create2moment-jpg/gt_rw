"""Schema v1 stays readable, and every field of a bundle has exactly one owner (cards P4.1 and P4.2)."""
from __future__ import annotations

import copy
import glob
import json
import os
import re
from pathlib import Path
from typing import Any

import fixture_cache
import helpers
import pytest
from gtdebug_backend import bundle, plugins
from gtdebug_backend.api.bundle import PARTS, claims
from gtdebug_backend.api.errors import SchemaError, StoreError
from gtdebug_backend.plugins import PluginRegistry
from gtdebug_backend.store import Run, Store, validate_manifest

README = Path(helpers.WS) / "schemas" / "README.md"
# The reference integration owns part of the schema (``integ.ref`` namespace); the product export has no integration.
INTEGRATION = helpers.INTEGRATION_PRESENT
needs_integration = pytest.mark.skipif(not INTEGRATION, reason="needs the reference integration (not in the product export)")
CORE_NAMESPACES = {"core", "det3d", "sq", "s"}
NAMESPACES = CORE_NAMESPACES | ({"integ.ref"} if INTEGRATION else set())

MODEL = {"num_learned_queries": 4, "num_memory_tokens": 2, "num_layers": 2, "classes": ["car", "ped"],
         "cameras": [{"id": "front"}], "feature_maps": [{"id": "f"}]}
FRAME = {"seq_id": "s", "index": 0,
         "gt": [{"id": 0, "cls": 0, "center": [1, 2, 3], "size": [4, 2, 1], "yaw": 0}],
         "detections": [{"id": 0, "query": 5, "cls": 1, "score": 0.5, "center": [1, 2, 3], "size": [4, 2, 1], "yaw": 0.1}]}


def manifest(version: str = "1.0.0", **model: Any) -> dict:
    return {"schema": "gtdebug.artifact", "schema_version": version, "run_id": "r", "model": {**copy.deepcopy(MODEL), **model},
            "sequences": [{"id": "s", "frames": [{"index": 0}]}]}


def write_run(root: Path, m: dict, frame: dict | None = None) -> Run:
    (root / "frames" / "s").mkdir(parents=True, exist_ok=True)
    (root / "manifest.json").write_text(json.dumps(m), encoding="utf-8")
    (root / "frames" / "s" / "000000.json").write_text(json.dumps(frame or FRAME), encoding="utf-8")
    return Run(str(root), "r")


def problems(fn, *args) -> list[str]:
    with pytest.raises(SchemaError) as e:
        fn(*args)
    return e.value.problems


# ------------------------------------------------------------------------------------------- versions


@pytest.mark.parametrize("version", ["1.0.0", "1.1.0", "1.2.0", "1.3.0", "1.4.0", "1.5.0", "1.9.3"])
def test_a_minimal_run_of_every_minor_opens_with_the_defaults(tmp_path, version):
    r = write_run(tmp_path / "r", manifest(version))
    assert [(g["kind"], g["start"], g["count"]) for g in r.profile["slot_groups"]] == [("learned", 0, 4), ("memory", 4, 2)]
    assert r.caps["temporal_memory"] is True and r.num_slots == 6 and r.slot_kind(5) == "memory"
    fr = r.frame("s", 0)
    assert fr["cameras"] == [] and fr["dn"] is None
    assert fr["gt"][0] | {"track_id": -1, "ignore": False, "manual": False, "velocity_known": False, "velocity": [0.0, 0.0]} == fr["gt"][0]
    assert fr["detections"][0]["track_id"] == -1 and r.resolved_profile()["capabilities"]["self_attention"] is False


def test_another_major_is_refused():
    assert problems(validate_manifest, manifest("2.0.0")) == ["schema_version: major 2 not supported (reader supports 1.x)"]


# ------------------------------------------------------------------------------------------- what is refused


@pytest.mark.parametrize(("change", "line"), [
    ({"num_layers": 0}, "model.num_layers: expected positive integer"),
    ({"num_memory_tokens": -1}, "model.num_memory_tokens: expected non-negative integer (0 = no temporal memory)"),
    ({"classes": []}, "model.classes: expected non-empty list of strings"),
    ({"cameras": 3}, "model.cameras: expected list"),
    ({"cameras": [{"id": "a", "model": "pinhole"}]}, "model.cameras[0].model: only 'cylindrical' / 'deformed_cylinder' are supported"),
    ({"feature_maps": [{}]}, "model.feature_maps: expected list of objects with string id"),
    ({"notes": 1}, "model.notes: expected list of objects with string text"),
    ({"config_name": 1}, "model.config_name: expected string"),
    ({"head_type": 1}, "model.head_type: expected string"),
    ({"slot_groups": [{"id": [], "kind": "learned", "start": 0, "count": 4}, {"kind": "memory", "start": 4, "count": 2}]},
     "model.slot_groups[0].id: expected non-empty string"),
    ({"capabilities": {"memory_size": 9}}, "model.capabilities.memory_size: 9 != memory slot count 2"),
])
def test_manifest_problems(change, line):
    assert problems(validate_manifest, manifest(**change)) == [line]


def test_plain_text_notes_are_normalised():
    m = manifest(notes=["hello"])
    validate_manifest(m)
    assert m["model"]["notes"] == [{"id": "N1", "level": "info", "text": "hello"}]


@pytest.mark.parametrize(("path", "value", "line"), [
    (("seq_id",), "t", "seq_id: 't' does not match path sequence 's'"),
    (("index",), 1, "index: 1 does not match path index 0"),
    (("gt",), None, "gt: expected list"),
    (("gt", 0, "yaw"), "x", "gt[0].yaw: expected number"),
    (("gt", 0, "cls"), 2, "gt[0].cls: expected integer in [0, 2)"),
    (("detections", 0, "center"), [1, 2], "detections[0].center: expected 3 numbers"),
    (("detections", 0, "score"), None, "detections[0].score: expected number"),
    (("detections", 0, "query"), 6, "detections[0].query: expected integer in [0, 6)"),
    (("memory_selected_slots",), [1], "memory_selected_slots: expected list of 2 integers (capabilities.memory_size)"),
    (("memory_selected_slots",), [1, 6], "memory_selected_slots: values must be integers in [0, 6)"),
    (("cameras",), [{"id": "front", "image_size": [1, 1], "intrinsics": {}, "R": []}], "cameras[0].t: missing"),
])
def test_frame_problems(tmp_path, path, value, line):
    fr = copy.deepcopy(FRAME)
    at: Any = fr
    for k in path[:-1]:
        at = at[k]
    at[path[-1]] = value
    r = write_run(tmp_path / "r", manifest(), fr)
    assert problems(r.frame, "s", 0) == [line]


def test_a_detection_without_its_query_is_refused(tmp_path):
    fr = copy.deepcopy(FRAME)
    del fr["detections"][0]["query"]
    assert problems(write_run(tmp_path / "r", manifest(), fr).frame, "s", 0) == ["detections[0].query: missing"]


# ------------------------------------------------------------------------------------------- ownership


def owners(part: str, path: str) -> list[str]:
    """The namespaces whose most specific entry covers a field."""
    hits = {b.ns.id: claims(b.ns, part, path) for b in bundle.namespaces()}
    best = max(hits.values())
    return [i for i, n in hits.items() if n == best and best]


def fields_of(run: str) -> set[tuple[str, str]]:
    m = json.loads(Path(run, "manifest.json").read_text(encoding="utf-8"))
    out = {("manifest", k) for k in m if k != "model"} | {("manifest", f"model.{k}") for k in m["model"]}
    for f in glob.glob(os.path.join(run, "frames", "*", "*.json")):
        fr = json.loads(Path(f).read_text(encoding="utf-8"))
        out |= {("frame", k) for k in fr} | {("frame", f"detections.{k}") for d in fr["detections"] for k in d}
    for f in glob.glob(os.path.join(run, "tensors", "*", "*.idx.json")):
        out |= {("tensors", k) for k in json.loads(Path(f).read_text(encoding="utf-8"))["tensors"]}
    return out


@pytest.mark.parametrize("args", [
    {}, {"sensors": True}, {"explain": True}, {"recorder": True, "patches": True, "sensors": True},
    pytest.param({"profile": "online_1v5r_gt"}, marks=needs_integration),      # its tensors are owned by the integration
], ids=["base", "sensors", "explain", "recorder", "1v5r"])
def test_every_field_the_generator_writes_has_one_owner(args):
    run = fixture_cache.fixture_run("own", n_seq=1, n_frames=12, images=False, quiet=True, **args)
    found = fields_of(run)
    assert len(found) > 20
    assert {f: owners(*f) for f in found if len(owners(*f)) != 1} == {}


@needs_integration
def test_every_documented_tensor_has_one_owner():
    """Every name in the first column of a tensor table (a row with a dtype), and the ones the 1.5 text names."""
    text = README.read_text(encoding="utf-8")
    rows = [ln.split("|") for ln in text.splitlines() if ln.startswith("| `") and re.search(r"\b(u8|i32|f16|f32)\b", ln)]
    names = {n for r in rows for n in re.findall(r"`([a-z][a-z0-9_]*\.[^`]*)`", r[1])} | set(re.findall(r"`(r\.prop\.[a-z_]+)`", text))
    assert len(names) > 70 and {"fm.<feature_map_id>", "q.slot_type", "r.prop.score"} <= names
    assert {n: owners("tensors", n) for n in names if len(owners("tensors", n)) != 1} == {}


# What the capture writes and the synthetic generator does not (adapters/capture: run_capture, sensor_export, bundle_writer,
# scene_source, recorder; the integration's direct reader).
CAPTURE_ONLY = {
    "manifest": {"training": "core", "reference_metrics": "det3d", "model.camera_export": "s", "model.explain": "sq", "model.patches": "sq"},
    "frame": {"capture_checks": "core", "recorder": "core", "source_frame_idx": "core", "aux_detections": "sq", "rel_ego": "s",
              "ego_motion": "s", "sensor_stats": "s"},
}


@pytest.mark.parametrize("part", list(CAPTURE_ONLY))
def test_every_field_only_the_capture_writes_has_its_owner(part):
    assert {f: owners(part, f) for f in CAPTURE_ONLY[part]} == {f: [o] for f, o in CAPTURE_ONLY[part].items()}


@needs_integration
def test_every_field_only_the_capture_writes_has_its_integration_owner():
    from gtdebug_backend.plugins.source_props import source_props

    timing_key = source_props().sensor_timing_key      # the frame key the integration declares for the sensor stream timing
    only = {"manifest": {"model.fov_metric_ranges_deg": "integ.ref", "model.fov_sector_cameras": "integ.ref", "model.label_stream": "integ.ref",
                         "model.radar_detection_range": "integ.ref", "model.radar_proposals": "integ.ref"},
            "frame": {timing_key: "integ.ref"}}
    for part, fields in only.items():
        assert {f: owners(part, f) for f in fields} == {f: [o] for f, o in fields.items()}


def test_who_owns_what():
    assert owners("frame", "detections.query") == ["sq"] and owners("frame", "detections.score") == ["det3d"]
    assert owners("manifest", "model.capabilities.subclasses") == ["det3d"] and owners("manifest", "model.capabilities.radar_queries") == ["sq"]
    if INTEGRATION:
        assert owners("manifest", "model.label_stream") == ["integ.ref"] and owners("tensors", "r.prop.score") == ["integ.ref"]
    assert owners("manifest", "model.unknown") == []
    assert {b.ns.id for b in bundle.namespaces()} == NAMESPACES
    assert all(set(b.ns.owns) <= set(PARTS) and b.ns.version == "1.0.0" for b in bundle.namespaces())


# ------------------------------------------------------------------------------------------- plugins

CODE = '''
from gtdebug_backend.api.bundle import Namespace


def check(m):
    if m["run_id"] == "crash":
        raise RuntimeError("boom")
    return ["model.lane: expected list"] if not isinstance(m["model"].get("lane", []), list) else []


NAMESPACE = Namespace(id="lanes", version="1.0.0", owns={"manifest": ("model.lane",)}, check_manifest=check, view=lambda run: run.key)
TWIN = Namespace(id="sq", version="1.0.0")
THIEF = Namespace(id="thief", version="1.0.0", owns={"frame": ("gt",)})
PART_THIEF = Namespace(id="thief", version="1.0.0", owns={"frame": ("detections.score",)})
BROAD = Namespace(id="thief", version="1.0.0", owns={"manifest": ("model.*",)})
TENSOR_THIEF = Namespace(id="thief", version="1.0.0", owns={"tensors": ("q.mine.*",)})
NO_OWNS = Namespace(id="x", version="1.0.0", owns=None)
LIST_OWNS = Namespace(id="x", version="1.0.0", owns={"manifest": None})
LIST_ID = Namespace(id=[], version="1.0.0")


def leave(*a):
    raise SystemExit(1)


def later(*a):
    yield "x"
    raise RuntimeError("late")


def bad(fn):
    return Namespace(id="odd", version="1.0.0", check_manifest=fn, check_relations=fn, check_frame=fn, prepare_frame=fn, view=fn)


GIVES_NONE, GIVES_TRUE, GIVES_TEXT = bad(lambda *a: None), bad(lambda *a: True), bad(lambda *a: "bad")
GIVES_NUMBERS, LEAVES, LATER = bad(lambda *a: [1]), bad(leave), bad(later)
READS = Namespace(id="reads", version="1.0.0", view=lambda run: (run.num_slots, run.classes, run.view("sq").slots.num_slots))
'''


@pytest.fixture
def plugin(tmp_path, monkeypatch, request):
    """A local plugin with the namespace(s) named by the parameter; returns (its registry, the switched-off ids)."""
    name = f"gtwb_ns_{abs(hash(request.node.name)) % 10**8}"
    pkg = tmp_path / "plugins" / name
    pkg.mkdir(parents=True)
    (pkg / "__init__.py").write_text("")
    (pkg / "schema.py").write_text(CODE)
    targets = ", ".join(f'"{name}.schema:{x}"' for x in getattr(request, "param", ["NAMESPACE"]))
    (pkg / "plugin.toml").write_text('[plugin]\nid="task.lanes"\nkind="task"\nversion="1.0.0"\napi=">=1.1,<2"\ndescription="d"\n'
                                     f'[provides]\nschemas=[{targets}]\n')
    monkeypatch.setattr("sys.path", [*__import__("sys").path])
    off: list[str] = []
    reg = PluginRegistry(local_dir=tmp_path / "plugins", entry_points=list,
                         get_setting=lambda k, d: off if k == "plugins.disabled" else d)
    prev = plugins.set_registry(reg)
    yield reg, off
    plugins.set_registry(prev)


def test_a_plugin_checks_and_reads_its_own_fields(tmp_path, plugin):
    _, off = plugin
    assert write_run(tmp_path / "a", manifest(lane=[1])).view("lanes") == "r"
    bad = manifest(lane=1)
    assert problems(validate_manifest, bad) == ["model.lane: expected list"]
    off.append("task.lanes")
    validate_manifest(bad)
    with pytest.raises(StoreError, match="no view"):
        write_run(tmp_path / "b", manifest()).view("lanes")


def test_a_crash_in_plugin_code_does_not_keep_a_run_closed(plugin):
    """... and the plugin is no longer marked once its check works again."""
    reg, _ = plugin
    validate_manifest(manifest() | {"run_id": "crash"})
    state, why = reg.states()["task.lanes"]
    assert state == "error" and "boom" in why
    validate_manifest(manifest())
    assert reg.states()["task.lanes"] == ("active", None)


@pytest.mark.parametrize("plugin", [["GIVES_NONE"], ["GIVES_TRUE"], ["GIVES_TEXT"], ["GIVES_NUMBERS"], ["LEAVES"], ["LATER"]], indirect=True)
def test_no_answer_of_plugin_code_breaks_a_run_or_the_run_list(tmp_path, plugin):
    reg, _ = plugin
    write_run(tmp_path / "runs" / "r", manifest())
    store = Store(str(tmp_path / "runs"))
    assert [r["run_id"] for r in store.list_runs()] == ["r"] and store.get("r").frame("s", 0)["dn"] is None
    assert reg.states()["task.lanes"][0] == "error"


@pytest.mark.parametrize("plugin", [["READS"]], indirect=True)
def test_a_view_of_a_plugin_sees_a_complete_run(tmp_path, plugin):
    assert write_run(tmp_path / "a", manifest()).view("reads") == (6, ["car", "ped"], 6)


@pytest.mark.parametrize("plugin", [["TWIN"], ["THIEF"], ["PART_THIEF"], ["BROAD"], ["TENSOR_THIEF"], ["NO_OWNS"], ["LIST_OWNS"], ["LIST_ID"], ["CODE_THAT_IS_NOT_THERE"], ["check"]], indirect=True)
def test_a_namespace_that_clashes_is_not_used(tmp_path, plugin):
    reg, _ = plugin
    assert write_run(tmp_path / "a", manifest()).slots.num_slots == 6
    assert reg.states()["task.lanes"][0] == "error"
    assert {b.ns.id for b in bundle.namespaces()} == NAMESPACES


def test_built_in_checks_do_not_depend_on_a_switch(plugin):
    _, off = plugin
    off += ["family.sparse_query", "sensor.player"]
    assert problems(validate_manifest, manifest(num_layers=0, cameras=3)) == [
        "model.num_layers: expected positive integer", "model.cameras: expected list"]


def without(tmp_path: Path, *ids: str) -> PluginRegistry:
    from gtdebug_backend.plugins import loader

    folder = tmp_path / "builtin"
    folder.mkdir()
    for f in loader.BUILTIN_DIR.glob("*.toml"):
        if f.stem not in ids:
            (folder / f.name).write_bytes(f.read_bytes())
    return PluginRegistry(folder, tmp_path / "none", list, lambda k, d: d)


def test_runs_open_without_the_reference_integration(tmp_path):
    prev = plugins.set_registry(without(tmp_path, "integ.ref"))
    try:
        assert write_run(tmp_path / "a", manifest("1.5.0", label_stream="X")).profile["label_stream"] == "X"
    finally:
        plugins.set_registry(prev)


def test_without_the_sensor_namespace_runs_are_refused_not_misread(tmp_path):
    prev = plugins.set_registry(without(tmp_path, "sensor.player"))
    try:
        with pytest.raises(StoreError, match=r"namespace s$"):
            write_run(tmp_path / "a", manifest())
    finally:
        plugins.set_registry(prev)


def test_a_missing_v1_namespace_says_so(tmp_path):
    prev = plugins.set_registry(PluginRegistry(tmp_path / "empty", tmp_path / "none", list, lambda k, d: d))
    try:
        with pytest.raises(StoreError, match="namespace det3d, sq, s"):
            validate_manifest(manifest())
    finally:
        plugins.set_registry(prev)
