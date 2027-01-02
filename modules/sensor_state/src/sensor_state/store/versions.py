"""What changed between two dataset versions of a store (DR-40, DR-51). Reads only.

Every build writes a dataset version, also one of a few sequences or after a change of a fact group. A user means other DATA by "version", so
builds of one dataset (name and split) count as one here when they have the same number and the same content of every sequence they share, or
other numbers and the same content of all. Only versions of the same name and split are compared. Which one is older says the number of the
dataset when both have one, else the build time. ``changes`` compares the content ids in the manifests first; only files that differ are read,
one sequence at a time. Labels are compared in the frames both versions have, frames are counted apart. No answer names a sequence.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping, Sequence
from typing import Any

import duckdb
import pyarrow as pa

from sensor_state.core.errors import UsageError
from sensor_state.store.duckdb_compat import connect
from sensor_state.store.formats import get_format
from sensor_state.store.location import Location
from sensor_state.store.manifest import append_catalog, catalog_entries, catalog_ids, home, read_unit, safe_rel

MAX_VERSIONS = 50  # the newest ones are looked at
# A label "moved" when it is off by this much. Less changes nothing that is measured: the smallest match distance is 0.5 m, and labels that are
# written again differ by rounding. 2 degrees move the corner of a 5 m long car by 0.09 m, so the limits mean about the same.
MOVED_M, RESIZED_M, TURNED_DEG = 0.1, 0.1, 2.0
IGNORE = "ignore region"
NO_SENSOR = {"ego"}  # odometry: every other stream a fact group reads is sensor data
COUNTS = ("new", "gone", "moved", "class_changed", "renumbered", "slightly", "before", "after")
_BASE = ("core_table_version", "reader", "reader_version", "link", "label_set", "frame_clock")
_COLUMNS = ["frame_key", "kind", "track_id", "class", "x_m", "y_m", "z_m", "length_m", "width_m", "height_m", "yaw_deg"]

_OFF = f"(d >= {MOVED_M} or size_d >= {RESIZED_M} or yaw_d >= {TURNED_DEG})"
_JOIN = f"""
create or replace temp table j as
select coalesce(o.frame_key, n.frame_key) frame_key, o.track_id is not null has_o, n.track_id is not null has_n, row_number() over () id,
       case when o.kind = 'ignore' then '{IGNORE}' else coalesce(o.class, 'no class') end oc,
       case when n.kind = 'ignore' then '{IGNORE}' else coalesce(n.class, 'no class') end nc,
       o.x_m ox, o.y_m oy, o.z_m oz, n.x_m nx, n.y_m ny, n.z_m nz, sqrt((ox - nx)^2 + (oy - ny)^2 + (oz - nz)^2) d,
       greatest(abs(o.length_m - n.length_m), abs(o.width_m - n.width_m), abs(o.height_m - n.height_m)) size_d,
       abs(((n.yaw_deg - o.yaw_deg) % 360 + 540) % 360 - 180) yaw_d
from o full join n on o.frame_key = n.frame_key and o.kind = n.kind and o.track_id = n.track_id"""
# a label that is gone and a new one of its class at the same place are one label with another track number: each the nearest of the other
_RENUMBERED = f"""
create or replace temp table r as
with p as (select g.id gid, w.id wid, sqrt((g.ox - w.nx)^2 + (g.oy - w.ny)^2 + (g.oz - w.nz)^2) d
           from j g join j w on g.frame_key = w.frame_key and g.oc = w.nc and not g.has_n and not w.has_o)
select gid, wid from p where d < {MOVED_M}
qualify row_number() over (partition by gid order by d, wid) = 1 and row_number() over (partition by wid order by d, gid) = 1"""
_COUNT = f"""
select case when has_n then nc else oc end, count(*) filter (not has_o and id not in (select wid from r)),
       count(*) filter (not has_n and id not in (select gid from r)), count(*) filter (has_o and has_n and {_OFF}),
       count(*) filter (has_o and has_n and oc <> nc), count(*) filter (id in (select wid from r)),
       count(*) filter (has_o and has_n and (d > 0 or size_d > 0 or yaw_d > 0) and not {_OFF})
from j group by 1"""

Unit = tuple[str, dict[str, Any]]  # id and manifest


def _groups(m: Mapping[str, Any]) -> dict[str, Any]:
    files = m.get("files")
    return {g: e for g, e in files.items() if isinstance(e, dict) and isinstance(e.get("recordings"), dict)} if isinstance(files, dict) else {}


def _sequences(m: Mapping[str, Any]) -> set[str]:
    return {r for e in _groups(m).values() for r in e["recordings"]}


def _dataset(m: Mapping[str, Any]) -> tuple[str, int | None, str | None]:
    """(name, number, split) of the dataset as the user knows it: what the reader was told, else the name in the manifest."""
    p = (m.get("reader") or {}).get("params") or {}
    number = p.get("catalog_version")
    return str(p.get("catalog_name") or m.get("dataset_name") or "dataset"), number if isinstance(number, int) and number > 0 else None, p.get("split") or None


def _same_way(a: Mapping[str, Any], b: Mapping[str, Any]) -> tuple[list[str], list[str]]:
    """(fact groups made in the same way in both, so that other content means other data; groups of both that were not)."""
    ga, gb = _groups(a), _groups(b)
    alike = all((a.get("base") or {}).get(k) == (b.get("base") or {}).get(k) for k in _BASE)

    def check(g: str) -> bool:
        return g in ga and g in gb and all(ga[g].get(k) == gb[g].get(k) for k in ("version", "params", "needs")) and all(check(n) for n in ga[g].get("needs") or [])

    ok = [g for g in ga if alike and check(g)]
    return ok, [g for g in ga if g in gb and g not in ok]


def _differs(a: Mapping[str, Any], b: Mapping[str, Any], groups: Sequence[str], rec: str) -> list[str]:
    pairs = ((g, a["files"][g]["recordings"].get(rec), b["files"][g]["recordings"].get(rec)) for g in groups)
    return [g for g, x, y in pairs if x and y and x["sha256"] != y["sha256"]]


def _number(u: Unit) -> int | None:
    return _dataset(u[1])[1]


def _lineage(m: Mapping[str, Any]) -> tuple[str, str | None]:
    name, _, split = _dataset(m)
    return name, split


def _fits(a: Mapping[str, Any], b: Mapping[str, Any]) -> bool:
    """No sequence has other content in ``b`` than in ``a``."""
    if _lineage(a) != _lineage(b) or any((a.get("base") or {}).get(k) != (b.get("base") or {}).get(k) for k in ("label_set", "frame_clock")):
        return False
    groups, _ = _same_way(a, b)
    return not any(_differs(a, b, groups, r) for r in _sequences(a) & _sequences(b))


def _line(u: Unit) -> dict[str, Any]:
    name, number, split = _dataset(u[1])
    rows = _groups(u[1]).get("object", {}).get("rows")
    return {"id": u[0], "dataset": name, "number": number, "split": split, "created_utc": u[1].get("created_utc"),
            "sequences": len(_sequences(u[1])), "labels": rows if isinstance(rows, int) else None}


def _in_order(found: list[list[Unit]]) -> list[list[Unit]]:
    """``found`` (newest build first) with the numbered versions of each dataset by their number. One without a number keeps its place, and
    so do versions of one number: there only the build time tells which is newer."""
    out = list(found)
    for lineage in {_lineage(g[0][1]) for g in found}:
        at = [i for i, g in enumerate(found) if _lineage(g[0][1]) == lineage and _number(g[0]) is not None]
        for i, g in zip(at, sorted((found[i] for i in at), key=lambda g: -(_number(g[0]) or 0)), strict=True):
            out[i] = g
    return out


def _by_data(loc: Location) -> list[list[Unit]]:
    """The newest builds, those with the same data in one list, the largest first; the lists newest first. A damaged one is left out."""
    units: list[Unit] = []
    for ident in reversed(catalog_ids(loc, "dataset")[-MAX_VERSIONS:]):
        try:
            units.append(read_unit(loc, "dataset", ident))  # type: ignore[arg-type]
        except UsageError:
            continue
    units.sort(key=lambda u: str(u[1].get("created_utc") or ""), reverse=True)  # by build: ``use`` enters an old one again without making its data newer
    numbers: list[list[Unit]] = []  # builds of one number of the dataset, also of a part of its sequences
    for u in units:
        home = next((g for g in numbers if _dataset(g[0][1]) == _dataset(u[1]) and all(_fits(u[1], m) for _, m in g)), None)
        if home is None:
            numbers.append([u])
        else:
            home.append(u)
    out: list[list[Unit]] = []
    for g in numbers:
        g.sort(key=lambda u: -len(_sequences(u[1])))  # stable: of equal ones the newest stays first
        m = g[0][1]
        same = next((o for o in out if _sequences(o[0][1]) == _sequences(m) and "object" in _same_way(o[0][1], m)[0] and _fits(o[0][1], m)), None)
        if same is None:
            out.append(g)
        elif (_number(g[0]) or 0) > (_number(same[0]) or 0):
            same[:0] = g  # another number, the same data: the highest number stands for it
        else:
            same += g
    return _in_order(out)


def list_versions(loc: Location) -> list[dict[str, Any]]:
    """The versions that differ in their data, newest first; ``ids``: every dataset version with this data."""
    return [{**_line(g[0]), "ids": [i for i, _ in g]} for g in _by_data(loc)]


def _find(loc: Location, ident: str) -> Unit:
    hits = [i for i in catalog_ids(loc, "dataset") if ident and i.startswith(ident)]
    if len(hits) != 1:
        raise UsageError(f"{'several dataset versions begin' if hits else 'no dataset version of this store begins'} with '{ident[:40]}'; see `versions --store ...`")
    return read_unit(loc, "dataset", hits[0])  # type: ignore[return-value]


def use(loc: Location, ident: str) -> dict[str, Any]:
    """Make a dataset version the one that is used when none is named, for every command and every host: it gets a new catalog entry, which makes it
    the newest. Nothing else is written. Match sets stay with the version they were made on, so a run may have to be matched again."""
    chosen, manifest = _find(loc, ident)
    groups = _groups(manifest)
    if not groups or manifest.get("failed_recordings") or manifest.get("skipped_recordings") or any(not e.get("complete", True) or e.get("failed_recordings") for e in groups.values()):
        raise UsageError(f"dataset version {chosen[:8]} is not complete, so it cannot be the one in use: build it again first (what is there is kept)")
    entries = catalog_entries(loc, "dataset")
    before = entries[-1]["id"]
    if before != chosen:
        entry = next(e for e in entries if e["id"] == chosen)
        append_catalog(loc, "dataset", chosen, {k: v for k, v in entry.items() if k not in ("kind", "id", "created_utc")})
    return {"version": _line((chosen, manifest)), "previous": before, "status": "nothing_to_do" if before == chosen else "in_use"}


def _labels(con: duckdb.DuckDBPyConnection, old: pa.Table, new: pa.Table, out: dict[str, Counter[str]]) -> bool:
    """Add the differences of the labels of one sequence to ``out`` (class -> counts); True when there is one of any size."""
    con.register("o", old.select(_COLUMNS))
    con.register("n", new.select(_COLUMNS))
    con.execute(_JOIN)
    con.execute(_RENUMBERED)
    rows = con.execute(_COUNT).fetchall()
    con.unregister("o")
    con.unregister("n")
    for c, *counts in rows:
        out.setdefault(c, Counter()).update(dict(zip(COUNTS, counts, strict=False)))
    return any(any(counts) for _, *counts in rows)


def _frames(t: pa.Table) -> set[str]:
    return set(t.column("frame_key").to_pylist())


def _inside(t: pa.Table, frames: set[str]) -> pa.Table:
    """The labels of ``t`` in these frames."""
    return t.filter(pa.array([k in frames for k in t.column("frame_key").to_pylist()], pa.bool_()))


def _per_class(t: pa.Table) -> Counter[str]:
    return Counter(IGNORE if k == "ignore" else c or "no class" for k, c in zip(t.column("kind").to_pylist(), t.column("class").to_pylist(), strict=True))


def _kind(t: pa.Table | None) -> str:
    return str((t.column("label_kind").to_pylist() if t is not None else [None])[0] or "unknown")


def changes(loc: Location, old: str | None = None, new: str | None = None) -> dict[str, Any]:
    """What is different in ``new`` compared with ``old`` (ids or their first characters; none: the two newest versions that differ)."""
    if old is None or new is None:
        found = _by_data(loc)
        pair = next(((g, o) for i, g in enumerate(found) for o in found[i + 1:] if _lineage(o[0][1]) == _lineage(g[0][1])), None)
        if pair is None:
            raise UsageError("this store has only one version of the data, so there is nothing to compare")
        uo, un = pair[1][0], pair[0][0]
    else:
        uo, un = _find(loc, old), _find(loc, new)
        if _lineage(uo[1]) != _lineage(un[1]):
            raise UsageError(f"these are not versions of one dataset: {_title(_line(uo))} and {_title(_line(un))}. Name two with the same name and split")
    mo, mn = uo[1], un[1]
    a, b = _sequences(mo), _sequences(mn)
    groups, not_compared = _same_way(mo, mn)
    bo, bn = mo.get("base") or {}, mn.get("base") or {}
    clock = bo.get("frame_clock") == bn.get("frame_clock")
    unseen = any(set(_groups(m)[g].get("sensors") or []) - NO_SENSOR for m in (mo, mn) for g in not_compared)  # sensor data may differ and nothing here shows it

    def table(m: Mapping[str, Any], group: str, rec: str) -> pa.Table | None:
        e = _groups(m).get(group, {}).get("recordings", {}).get(rec)
        fmt = get_format((m.get("store") or {}).get("format", "parquet"))
        return None if e is None else fmt.read(loc.fs, home(loc, m).path(safe_rel(e["file"])))

    labels: dict[str, Counter[str]] = {}
    kinds: Counter[tuple[str, str]] = Counter()
    n = Counter(new=len(b - a), gone=len(a - b), changed=0, same=0, same_labels_only=0, not_compared=0)
    frames = Counter(new=0, gone=0, labels_in_new=0, labels_in_gone=0)
    same_labels = other_times = 0
    equal = "same_labels_only" if unseen else "same"
    con = connect(threads=2)
    try:
        for rec in sorted(a & b):
            differ = _differs(mo, mn, groups, rec)
            if not differ and all(g in groups for g in ("object", "recording", "frame")):
                n[equal] += 1
                continue
            to, tn, fo, fn = (table(m, g, rec) for g in ("object", "frame") for m in (mo, mn))
            if to is None or tn is None or fo is None or fn is None or not clock:
                n["not_compared"] += 1
                continue
            old_frames, new_frames = _frames(fo), _frames(fn)
            both = old_frames & new_frames
            if not both and old_frames | new_frames:  # other times, not other labels: nothing can be joined
                n["not_compared"] += 1
                other_times += 1
                continue
            other = old_frames != new_frames
            if other:
                all_old, all_new = len(to), len(tn)
                to, tn = _inside(to, both), _inside(tn, both)
                frames.update(new=len(new_frames - both), gone=len(old_frames - both), labels_in_new=all_new - len(tn), labels_in_gone=all_old - len(to))
            changed = ("object" in differ or "object" not in groups) and _labels(con, to, tn, labels)
            if "recording" in differ or "recording" not in groups:
                kind = _kind(table(mo, "recording", rec)), _kind(table(mn, "recording", rec))
                kinds[kind] += kind[0] != kind[1]
                changed = changed or kind[0] != kind[1]
            changed = changed or other
            if not changed:  # the boxes are as before: did anything else change, or was a file only written again?
                changed = any((x := table(mo, g, rec)) is not None and (y := table(mn, g, rec)) is not None and not x.equals(y) for g in differ)
                same_labels += changed
            n["changed" if changed else equal] += 1
            for t, k in ((to, "before"), (tn, "after")) if changed else ():
                for c, v in _per_class(t).items():
                    labels.setdefault(c, Counter())[k] += v
    finally:
        con.close()
    out: dict[str, Any] = {
        "old": _line(uo), "new": _line(un), "sequences": dict(n),
        "labels": {c: {k: v[k] for k in COUNTS} for c, v in sorted(labels.items(), key=lambda x: (-max(x[1]["before"], x[1]["after"]), x[0])) if any(v.values())},
        "label_kinds": [{"before": k[0], "after": k[1], "sequences": v} for k, v in sorted(kinds.items()) if v],
        "same_labels": same_labels, "not_compared": sorted(not_compared), "frames": dict(frames), "other_frame_times": other_times,
        "sensor_data_compared": not unseen, "label_processor_changed": bo.get("label_set") != bn.get("label_set"),
    }
    return {**out, "words": words(out)}


# -- words -----------------------------------------------------------------------------------------------------------
_WHAT = (("new", "new"), ("gone", "gone"), ("moved", "moved"), ("class_changed", "with another class"), ("renumbered", "with another track number"))


def _n(n: int, one: str) -> str:
    return f"{n:,} {one}{'' if n == 1 else 's'}"


def _parts(v: Mapping[str, int]) -> str:
    return ", ".join(f"{v[k]:,} {t}" for k, t in _WHAT if v[k])


def words(c: Mapping[str, Any]) -> list[str]:
    s, f, out = c["sequences"], c["frames"], []
    before, now = c["old"]["number"], c["new"]["number"]
    if before and now and before > now:  # only when they were named this way round
        out.append(f"Read backwards: version {before} is newer than version {now}.")
    more = (("same_labels_only", "with the same labels (sensor data not compared)"), ("not_compared", "not compared"))
    out.append("Sequences: " + ", ".join([*(f"{s[k]:,} {t}" for k, t in (("new", "new"), ("gone", "gone"), ("changed", "changed"), ("same", "the same"))),
                                          *(f"{s[k]:,} {t}" for k, t in more if s[k])]) + ".")
    if f["new"] or f["gone"]:
        out.append("Frames: " + ", ".join(f"{f[k]:,} {k} with {_n(f[f'labels_in_{k}'], 'label')}" for k in ("new", "gone") if f[k]) + ". Their labels are counted only here.")
    if any(_parts(v) for v in c["labels"].values()):
        out.append("Labels in the changed sequences:")
        out += [f"{k}: {_parts(v)} ({v['before']:,} before, {v['after']:,} now)" for k, v in c["labels"].items() if _parts(v)]
        out.append(f"Moved: the centre by {MOVED_M} m, the size by {RESIZED_M} m or the heading by {TURNED_DEG:g} degrees, or more.")
    if tiny := sum(v["slightly"] for v in c["labels"].values()):
        out.append(f"{_n(tiny, 'label')} changed by less than that ({MOVED_M} m, {TURNED_DEG:g} degrees): not counted as moved.")
    out += [f"{_n(k['sequences'], 'sequence')} went from {k['before']} to {k['after']} labels." for k in c["label_kinds"]]
    if c["same_labels"]:
        out.append(f"{_n(c['same_labels'], 'changed sequence')} with the same boxes: sensor data, calibration or other facts changed.")
    if c["other_frame_times"]:
        out.append(f"{_n(c['other_frame_times'], 'sequence')} not compared, other frame times: no frame has the same time in both versions.")
    if rest := s["not_compared"] - c["other_frame_times"]:
        out.append(f"{_n(rest, 'sequence')} not compared: labels are missing in one version, or come from another label stream.")
    if not c["sensor_data_compared"]:
        out.append(f"Sensor data not compared: {'the labels come from another label processor' if c['label_processor_changed'] else 'its facts were calculated in another way'}. "
                   "Changed radar, camera or lidar data would not show here.")
    if c["not_compared"]:
        out.append(f"Calculated in another way (tool version, settings or label processor), so not compared: {', '.join(c['not_compared'])}. The labels were compared.")
    return out


def _title(v: Mapping[str, Any]) -> str:
    return v["dataset"] + (f", version {v['number']}" if v["number"] else "") + (f", {v['split']}" if v["split"] else "")


def render_versions(result: Mapping[str, Any]) -> str:
    if "used" in result:
        u = result["used"]
        return f"In use {'already' if u['status'] == 'nothing_to_do' else 'now'}: {_title(u['version'])} ({u['version']['id'][:8]})"
    if "changes" in result:
        c = result["changes"]
        return "\n".join([f"From {_title(c['old'])} ({c['old']['id'][:8]}) to {_title(c['new'])} ({c['new']['id'][:8]})", *(f"  {w}" for w in c["words"])])
    return "\n".join([f"Versions with different data: {len(result['versions'])}", *(
        f"  {v['id'][:8]}  {str(v['created_utc'] or '')[:10]}  {_title(v)}: {_n(v['sequences'], 'sequence')}, {_n(v['labels'] or 0, 'label')}" for v in result["versions"])])
