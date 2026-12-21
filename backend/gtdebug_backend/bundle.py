"""The bundle core and the namespaces around it (schemas/README.md "Core and namespaces", card P4.1).

The core checks what every run has, whatever model wrote it. The rest is asked from the namespaces of the plugins:

- built-in ones always take part: whether a run can be read never depends on a switch in the GUI;
- those of other plugins take part while their plugin is switched on. A crash in their code is that plugin's error and does not
  keep a run from opening; a problem they *report* does.
"""
from __future__ import annotations

import re
from collections.abc import Callable, Mapping
from typing import Any

from . import SCHEMA_NAME, SUPPORTED_SCHEMA_MAJOR
from .api.bundle import PARTS, Namespace, claims, is_int
from .api.errors import SchemaError, StoreError
from .plugins import registry as plugin_registry

SEQ_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.\-]{0,127}$")
V1 = ("det3d", "sq", "s")      # schema v1 is core + these: without one of them no run is read at all

CORE = Namespace(
    id="core", version="1.0.0",
    owns={"manifest": ("schema", "schema_version", "run_id", "created", "source", "sequences", "synthetic", "training",
                       "model.config_name", "model.task_id", "model.notes"),
          "frame": ("seq_id", "index", "timestamp_ns", "tensors", "capture_checks", "recorder", "source_frame_idx", "synthetic_*"),
          "tensors": ("synthetic.*",)})


class Bound:
    """A namespace with the plugin it came from (None = the core). Nothing a plugin of somebody else does reaches the caller."""

    def __init__(self, ns: Namespace, plugin: Any = None, target: str = ""):
        self.ns, self._plugin, self._target = ns, plugin, target
        self._trusted = plugin is None or plugin.origin == "builtin"

    def call(self, name: str, *args: Any) -> Any:
        """The result of one optional function of the namespace; None when it has none or (a plugin's own) crashed."""
        return self._run(name, args, lambda x: x, None)

    def check(self, name: str, *args: Any) -> list[str]:
        """The problems one check function found."""
        return self._run(name, args, _lines, [])

    def _run(self, name: str, args: tuple[Any, ...], convert: Callable[[Any], Any], default: Any) -> Any:
        fn = getattr(self.ns, name)
        if fn is None:
            return default
        if self._trusted:
            return fn(*args)
        key = f"{self._target}.{name}"
        try:
            out = convert(fn(*args))
        except (Exception, SystemExit) as e:
            plugin_registry().report(self._plugin, key, f"{type(e).__name__}: {e}")
            return default
        self._plugin.runtime.pop(key, None)        # it works (again): the plugin is no longer marked for this
        return out


def _lines(x: Any) -> list[str]:
    if not isinstance(x, list) or not all(isinstance(v, str) for v in x):
        raise TypeError("a check must return a list of texts (empty = valid)")
    return x


def namespaces() -> list[Bound]:
    """The core and the namespaces of the plugins. One that repeats an id or a field of an earlier one is not used."""
    reg = plugin_registry()
    out = [Bound(CORE)]
    for plugin, target in reg.schema_targets():
        ns = reg.load(plugin, target)
        if ns is None:
            continue                    # the plugin shows the error
        why = _shape(ns) or _clash(ns, [b.ns for b in out], builtin=plugin.origin == "builtin")
        if why:
            reg.report(plugin, f"{target} (fields)", why)
            continue
        plugin.runtime.pop(f"{target} (fields)", None)       # an earlier clash is gone
        out.append(Bound(ns, plugin, target))
    missing = [i for i in V1 if i not in {b.ns.id for b in out}]
    if missing:
        raise StoreError(f"runs cannot be read: no usable plugin provides the bundle namespace {', '.join(missing)}")
    return out


def _shape(ns: Any) -> str:
    if not isinstance(ns, Namespace):
        return "expected an api.bundle.Namespace"
    if not isinstance(ns.id, str) or not ns.id or not isinstance(ns.version, str):
        return "id and version must be text"
    if not isinstance(ns.owns, Mapping) or not set(ns.owns) <= set(PARTS) or not all(
            isinstance(v, tuple) and all(isinstance(p, str) and p for p in v) for v in ns.owns.values()):
        return f"owns must map {', '.join(PARTS)} to tuples of field paths"
    return ""


def _clash(ns: Namespace, have: list[Namespace], builtin: bool) -> str:
    for h in have:
        if h.id == ns.id:
            return f"bundle namespace {ns.id!r} already exists"
        for part in PARTS:
            for path in ns.owns.get(part, ()):
                if not builtin and any(claims(ns, part, p.removesuffix("*")) for p in h.owns.get(part, ())):
                    return f"{part} field {path!r}: too broad, it covers fields of namespace {h.id!r}"
                # built-in namespaces may split an object (detections.query is not det3d's); others may not take a part of one
                if path in h.owns.get(part, ()) if builtin else claims(h, part, path.removesuffix("*")):
                    return f"{part} field {path!r} already belongs to namespace {h.id!r}"
    return ""


def check_manifest(m: Any, source: str = "manifest.json", spaces: list[Bound] | None = None) -> None:
    """Raise :class:`SchemaError` with every problem of a manifest. Plain-text notes are normalised in place."""
    if not isinstance(m, dict):
        raise SchemaError(source, ["top level: expected object"])
    spaces = namespaces() if spaces is None else spaces
    p = _core_manifest(m)
    if isinstance(m.get("model"), dict):
        for b in spaces:
            p += b.check("check_manifest", m)
        if not p:
            for b in spaces:
                p += b.check("check_relations", m)
    if p:
        raise SchemaError(source, p)


def _core_manifest(m: dict[str, Any]) -> list[str]:
    p: list[str] = []
    if m.get("schema") != SCHEMA_NAME:
        p.append(f"schema: expected '{SCHEMA_NAME}', got {m.get('schema')!r}")
    ver = m.get("schema_version")
    if not isinstance(ver, str) or not re.match(r"^\d+\.\d+\.\d+$", ver):
        p.append(f"schema_version: expected semver string, got {ver!r}")
    elif int(ver.split(".")[0]) != SUPPORTED_SCHEMA_MAJOR:
        p.append(f"schema_version: major {ver.split('.')[0]} not supported (reader supports {SUPPORTED_SCHEMA_MAJOR}.x)")
    if not isinstance(m.get("run_id"), str) or not m.get("run_id"):
        p.append("run_id: expected non-empty string")
    model = m.get("model")
    if not isinstance(model, dict):
        p.append("model: expected object")
    else:
        notes = model.get("notes")
        if isinstance(notes, list) and any(isinstance(n, str) for n in notes):
            # plain-text notes (merged parallel captures and head-only re-runs of 2026-12-05) read as note objects
            notes = model["notes"] = [n if not isinstance(n, str) else {"id": f"N{i + 1}", "level": "info", "text": n}
                                      for i, n in enumerate(notes)]
        if notes is not None and (not isinstance(notes, list) or not all(
                isinstance(n, dict) and isinstance(n.get("text"), str) for n in notes)):
            p.append("model.notes: expected list of objects with string text")
        p += [f"model.{k}: expected string" for k in ("config_name", "task_id")
              if model.get(k) is not None and not isinstance(model.get(k), str)]
    return p + _sequences(m.get("sequences"))


def _sequences(seqs: Any) -> list[str]:
    if not isinstance(seqs, list):
        return ["sequences: expected list"]
    p: list[str] = []
    seen: set[str] = set()
    for i, s in enumerate(seqs):
        if not isinstance(s, dict) or not isinstance(s.get("id"), str):
            p.append(f"sequences[{i}].id: expected string")
            continue
        if not SEQ_ID_RE.match(s["id"]):
            p.append(f"sequences[{i}].id: invalid characters in {s['id']!r}")
        if s["id"] in seen:
            p.append(f"sequences[{i}].id: duplicate {s['id']!r}")
        seen.add(s["id"])
        fr = s.get("frames")
        if not isinstance(fr, list):
            p.append(f"sequences[{i}].frames: expected list")
            continue
        for j, f in enumerate(fr):
            if not isinstance(f, dict) or not is_int(f.get("index")) or f["index"] < 0:
                p.append(f"sequences[{i}].frames[{j}].index: expected non-negative integer")
                break
    return p


def check_frame(fr: Any, source: str, run: Any, seq_id: str, index: int) -> None:
    """Raise :class:`SchemaError` with every problem of a frame of ``run`` (a ``store.Run``)."""
    if not isinstance(fr, dict):
        raise SchemaError(source, ["top level: expected object"])
    p: list[str] = []
    if not isinstance(fr.get("seq_id"), str):
        p.append("seq_id: expected string")
    elif fr["seq_id"] != seq_id:
        p.append(f"seq_id: {fr['seq_id']!r} does not match path sequence {seq_id!r}")
    if not is_int(fr.get("index")):
        p.append("index: expected integer")
    elif fr["index"] != index:
        p.append(f"index: {fr['index']} does not match path index {index}")
    for b in run.namespaces:
        p += b.check("check_frame", run, fr)
    if p:
        raise SchemaError(source, p)
