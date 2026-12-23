"""Combine dataset versions into one new version (DR-25): only a manifest is written; fact files are shared.

Versions of this store, or of another store (their missing fact files are copied in first, with a hash check), are
joined when they are the same kind of data: same layout, label set, clock, reader, settings and fact group versions
and parameters. The result does not depend on the order, and its id is the id a build of all recordings at once would
get. Nothing is visible until the manifest and the catalog entry are written, last.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import os
import re
import secrets
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from typing import Any

from sensor_state.core import keys
from sensor_state.core.errors import Problem, UsageError
from sensor_state.store.location import Location
from sensor_state.store.manifest import catalog_ids, read_unit, safe_rel
from sensor_state.store.store import FsStore

_REC = re.compile(r"recording ([0-9a-f]{12})")
_SAME = ("layout_version", "core_table_version", "dataset_name", "label_set", "frame_clock")
_GROUP_SAME = ("version", "level", "key", "spine", "needs", "sensors", "params", "columns")


def _refuse(what: str, a: tuple[str, Any], b: tuple[str, Any], fix: str) -> UsageError:
    return UsageError(f"cannot combine: {what} differs: version {a[0][:12]} has {a[1]!r}, version {b[0][:12]} has {b[1]!r}. {fix}")


def _check_alike(ms: Sequence[tuple[str, Mapping[str, Any]]]) -> None:
    (ida, a), rest = ms[0], ms[1:]
    for idb, b in rest:
        for k in _SAME:
            if a.get(k) != b.get(k):
                raise _refuse(k, (ida, a.get(k)), (idb, b.get(k)),
                              "Only data made the same way can be combined: build both with the same settings.")
        ra, rb = {k: v for k, v in a["reader"].items() if k != "content_version"}, {k: v for k, v in b["reader"].items() if k != "content_version"}
        if ra != rb:
            raise _refuse("the reader (name, version or parameters)", (ida, ra), (idb, rb), "Use the same reader and reader settings.")
        if a["base"] != b["base"]:
            diff = sorted(k for k in {*a["base"], *b["base"]} if a["base"].get(k) != b["base"].get(k))
            raise _refuse(f"the build settings ({', '.join(diff)})", (ida, {k: a["base"].get(k) for k in diff}),
                          (idb, {k: b["base"].get(k) for k in diff}), "Build both with the same link and reader settings.")
        fa, fb = a.get("store", {}).get("format"), b.get("store", {}).get("format")
        if fa != fb:
            raise _refuse("the table format", (ida, fa), (idb, fb), "Both versions must use the same table format.")
        missing = sorted(set(a["files"]) ^ set(b["files"]))
        if missing:
            holder = ida if missing[0] in a["files"] else idb
            lacking = idb if holder == ida else ida
            raise UsageError(f"cannot combine: fact group '{missing[0]}' is in version {holder[:12]} but not in version {lacking[:12]}. "
                             f"Run build again over the recordings of version {lacking[:12]} with the same full list of fact groups as version "
                             f"{holder[:12]} (only the missing groups are computed), then combine the version this gives with {holder[:12]}.")
        for g in a["files"]:
            for k in _GROUP_SAME:
                if a["files"][g].get(k) != b["files"][g].get(k):
                    raise _refuse(f"{k} of fact group '{g}'", (ida, a["files"][g].get(k)), (idb, b["files"][g].get(k)),
                                  f"Build both versions with the same version and settings of '{g}' (--set facts.{g}.<key>=...).")


def _union(ms: Sequence[tuple[str, Mapping[str, Any]]], prefer: str | None
           ) -> tuple[dict[str, dict[str, tuple[str, Any]]], dict[str, set[str]]]:
    """Per group: recording -> (version, file entry), taken once; recordings with different content need ``prefer``.
    And the failed recordings per group."""
    chosen: dict[str, dict[str, tuple[str, Any]]] = {}
    failed: dict[str, set[str]] = {}
    conflicts: dict[str, list[str]] = {}
    for g in ms[0][1]["files"]:
        recs: dict[str, dict[str, Any]] = {}
        known: set[str] = set()
        for vid, m in ms:
            e = m["files"][g]
            known |= set(e["failed_recordings"]) | set(e["recordings"])
            for rec, f in e["recordings"].items():
                recs.setdefault(rec, {})[vid] = f
        chosen[g] = {}
        for rec, by_version in sorted(recs.items()):
            if len({f["fp"] for f in by_version.values()}) == 1 or len({f["sha256"] for f in by_version.values()}) == 1:  # or one content under an old and a new name
                vid = min(by_version)  # the same content in all of them: the first id, so the order never matters
                chosen[g][rec] = (vid, by_version[vid])
            elif prefer in by_version:
                chosen[g][rec] = (prefer, by_version[prefer])
            else:
                conflicts.setdefault(rec, []).extend(sorted(v[:12] for v in by_version))
        failed[g] = known - set(chosen[g]) - set(conflicts)
    if conflicts:
        names = ", ".join(f"{r[:12]} (in versions {', '.join(sorted(set(v)))})" for r, v in sorted(conflicts.items())[:10])
        raise UsageError(f"cannot combine: {len(conflicts)} recording(s) have different content in the versions (corrected "
                         f"labels or data): {names}. Use --prefer VERSION to say which version wins.")
    return chosen, failed


def _group_entry(src: Mapping[str, Any], recs: dict[str, Any], failed: set[str]) -> dict[str, Any]:
    rows = sum(e["rows"] for e in recs.values())
    cols = list(src["columns"])
    unknown = {c: (sum((e["unknown_share"].get(c) or 0.0) * e["rows"] for e in recs.values()) / rows if rows else None) for c in cols}
    entry = {k: src[k] for k in (*_GROUP_SAME, "not_computed_columns")}
    return {**entry, "complete": not failed, "failed_recordings": sorted(failed), "rows": rows, "unknown_share": unknown,
            "recordings": dict(sorted(recs.items()))}


class Objects:
    """The size of every file in ``objects/`` of one store from ONE listing (not one call per object: with 10^5 recordings
    that is the difference between seconds and hours on object storage)."""

    def __init__(self, loc: Location) -> None:
        from pyarrow import fs as pafs

        self.sizes = {i.base_name: i.size for i in loc.fs.get_file_info(pafs.FileSelector(loc.path("objects"), allow_not_found=True))
                      if i.type == pafs.FileType.File}

    def finished(self, rel: str, size: int) -> bool:
        """The small file exists and the data file has the size in the manifest."""
        name = rel.rsplit("/", 1)[-1]
        return self.sizes.get(name) == size and f"{name.rsplit('.', 1)[0]}.json" in self.sizes


def _copy(src: Location, rel: str, dst: Location, out: str) -> str:
    """Copy one file and return the sha256 of what was read."""
    h = hashlib.sha256()
    with src.fs.open_input_stream(src.path(rel)) as source, dst.fs.open_output_stream(out) as sink:
        while block := source.read(1 << 20):
            h.update(block)
            sink.write(block)
    return h.hexdigest()


def copy_object(src: Location, dst: Location, f: Mapping[str, Any], here: Objects, *,
                refusal: str = "cannot combine: the file {file} of the other store differs from its manifest (damaged); "
                               "nothing was added. Build that version again, then combine.") -> bool:
    """Copy the data file of one object and then its small file. True when copied. The file gets its name only after its hash was checked, so a
    damaged source never touches a file that is there. ``refusal``: the text of the error for a damaged file."""
    rel = safe_rel(f["file"])
    meta_rel = rel.rsplit(".", 1)[0] + ".json"
    if here.finished(rel, f["bytes"]):
        return False
    dst.fs.create_dir(dst.path("objects"), recursive=True)
    out = dst.path(rel)
    if dst.is_local:
        tmp = f"{out}.{secrets.token_hex(4)}.partial"  # a name of its own: another process may copy the same file now
        try:
            if _copy(src, rel, dst, tmp) != f["sha256"]:
                raise UsageError(refusal.format(file=rel))
            try:
                os.replace(tmp, out)
            except OSError:  # Windows: another process has the file open or puts it there now; the same content is as good
                if not dst.is_file(out) or dst.sha256(out) != f["sha256"]:
                    raise
        finally:
            with contextlib.suppress(OSError):
                os.remove(tmp)
    elif src.sha256(src.path(rel)) != f["sha256"] or _copy(src, rel, dst, out) != f["sha256"]:  # object storage has no rename: checked before it is written
        raise UsageError(refusal.format(file=rel))
    dst.put_small(dst.path(meta_rel), src.read_bytes(src.path(meta_rel)))  # last: only now is the object finished
    return True


def _check_here(here: Objects, f: Mapping[str, Any], vid: str) -> None:
    rel = safe_rel(f["file"])
    if not here.finished(rel, f["bytes"]):
        raise UsageError(f"cannot combine: file {rel} of version {vid[:12]} is missing or damaged in this store; "
                         "run validate and build that version again")


def _problems(ms: Sequence[tuple[str, Mapping[str, Any]]], files: Mapping[str, Any], skipped: set[str]) -> list[dict[str, Any]]:
    """Problems of the sources that still hold (those about recordings that are complete now are dropped), then the
    incomplete groups."""
    done = {r[:12] for r in set.intersection(*(set(e["recordings"]) for e in files.values()))} - {r[:12] for r in skipped}
    seen: set[str] = set()
    out: list[dict[str, Any]] = []
    for _, m in ms:
        for p in m.get("problems", []):
            hit = _REC.search(p.get("where", ""))
            text = json.dumps(p, sort_keys=True)
            if p["code"] == "GROUP_INCOMPLETE" or (hit and hit.group(1) in done) or text in seen:
                continue
            seen.add(text)
            out.append(p)
    for g, e in sorted(files.items()):
        if not e["complete"]:
            out.append(Problem("GROUP_INCOMPLETE", g, f"{len(e['failed_recordings'])} recording(s) have no rows").as_dict())
    return sorted(out, key=lambda p: json.dumps(p, sort_keys=True))


def combine(loc: Location, versions: Sequence[str], *, other: Location | None = None, prefer: str | None = None
            ) -> tuple[dict[str, Any], list[Problem]]:
    """Write one new dataset version that is the union of ``versions`` (ids in this store; with ``other``, an id that
    is not here is looked up in the other store and its files are copied in). Returns the result and problems."""
    if not versions:
        raise UsageError("combine needs at least one version (--versions A B ...)")
    here = set(catalog_ids(loc, "dataset"))
    ms: list[tuple[str, dict[str, Any], Location]] = []
    for vid in sorted(set(versions)):
        place = loc if vid in here else other if other is not None and read_unit(other, "dataset", vid) is not None else None
        if place is None:
            raise UsageError(f"there is no dataset version '{vid}'" + (" in either store" if other is not None else " in this store"))
        ms.append((vid, read_unit(place, "dataset", vid)[1], place))  # type: ignore[index]
    if prefer is not None and prefer not in {v for v, _, _ in ms}:
        raise UsageError(f"--prefer {prefer}: that version is not one of the versions to combine")
    pairs = [(v, m) for v, m, _ in ms]
    _check_alike(pairs)
    chosen, failed = _union(pairs, prefer)
    where = {v: p for v, _, p in ms}
    copied = 0
    listing_here = Objects(loc)
    for recs in chosen.values():  # files first (the missing ones are copied), manifest and catalog last
        for vid, f in recs.values():
            if where[vid] is loc:
                _check_here(listing_here, f, vid)
            else:
                copied += copy_object(where[vid], loc, f, listing_here)
    first = pairs[0][1]
    files = {g: _group_entry(first["files"][g], {r: f for r, (_, f) in recs.items()}, failed[g]) for g, recs in sorted(chosen.items())}
    skipped = set().union(*(set(m.get("skipped_recordings", [])) for _, m in pairs)) - set.intersection(
        *(set(e["recordings"]) for e in files.values()))
    all_recs = set().union(*(set(e["recordings"]) | set(e["failed_recordings"]) for e in files.values()))
    listing = sorted((g, rec, e["fp"]) for g, ent in files.items() for rec, e in ent["recordings"].items())
    version_id = keys.fingerprint(json.dumps([listing, [[g, e["failed_recordings"]] for g, e in sorted(files.items())],
                                              first["dataset_name"], first["base"]], sort_keys=True, default=str))
    sources = sorted(v for v, _, _ in ms)
    result: dict[str, Any] = {"status": "combined", "dataset_version": version_id, "combined_from": sources,
                              "recordings": len(all_recs), "copied_files": copied,
                              "rows": {g: e["rows"] for g, e in files.items()}}
    if loc.is_file(loc.path("datasets", version_id, "manifest.json")) and version_id in here:
        return {**result, "status": "nothing_to_do"}, []
    problems = _problems(pairs, files, skipped)
    manifest = {**{k: first[k] for k in ("layout_version", "core_table_version", "tool_version", "dataset_name", "label_set",
                                         "frame_clock", "base", "config", "config_hash")},
                "dataset_version": version_id,
                "reader": {**first["reader"], "content_version": keys.fingerprint(*sorted(m["reader"]["content_version"] for _, m in pairs))},
                "created_utc": datetime.now(UTC).isoformat(timespec="seconds"),
                "recordings": {"n": len(all_recs)}, "files": files, "problems": problems,
                "skipped_recordings": sorted(skipped), "combined_from": sources,
                "store": {**first.get("store", {}), "location": loc.redacted}}
    FsStore(loc, None, None).commit("dataset", version_id, manifest,  # type: ignore[arg-type]
                                    {"dataset_name": first["dataset_name"], "label_set": first["label_set"],
                                     "recordings": len(all_recs), "combined_from": sources})
    return result, [Problem(p["code"], p["where"], p["text"]) for p in problems]
