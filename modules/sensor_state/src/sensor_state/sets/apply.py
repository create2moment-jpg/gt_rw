"""A sensor set on an open connection (SENSOR_SETS.md, section 3; DR-36): which set answers, and ``objects`` with its values.

``SensorFacts`` belongs to one DuckDB connection that has the views of a dataset version. ``select`` says which set the view
``objects`` (and everything built on it) shows; ``ensure`` computes it into a TEMP table, once per set and connection, and only when a
question reads a column that depends on sensors. A query that reads one without ``ensure`` fails, it never gets other values.
Nothing is written to the store.

Memory: the table is filled in batches of recordings (an object belongs to one recording, so batches never meet), therefore the
size of the radar table does not matter; what DuckDB itself needs is under its own memory limit, and it spills as in every other query.
"""

from __future__ import annotations

import re
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, replace
from functools import cached_property
from typing import Any

import duckdb

from sensor_state.core.errors import UsageError
from sensor_state.sets import mask_sql as ms
from sensor_state.sets.files import load_set
from sensor_state.sets.model import ALL, SensorSet, SetError
from sensor_state.sets.resolve import DEFAULT_SET, resolve
from sensor_state.store.location import Location
from sensor_state.store.manifest import catalog_entries, read_unit, safe_rel
from sensor_state.store.views import data_base, objects_view, view_sql

OWN, AS_BUILT, AS_BUILT_NAME = "own", "as-built", "as built"
BATCH_ROWS = 4_000_000  # rows of the tables per sensor in one step
BATCH_RECORDINGS = 200
NOT_READY = "SENSOR_SET_NOT_READY: "
AGAIN_NOTE = "camera_again, camera_again_s and camera_gap_s are unknown under this set (they are stored for the cameras of the build only)"

SILENT_NOTE = ("this store does not tell which radar was silent and which camera had no image in a frame: there the values read as 0 or outside the "
               "view, not as unknown; run Build scene facts again to add the two small tables")


class StoreTooOld(SetError):
    """The store has only totals, no tables per sensor (DR-34)."""

    code = "SET_STORE_OLD"


@dataclass(frozen=True)
class Chosen:
    """A set that answers. ``set`` None: the totals as built. ``model``: the set of the run even when the totals are as built, so
    that ``why`` can tell whether they describe what the model saw."""

    set: SensorSet | None
    source: str  # asked | assigned | config_name | default | as_built
    built_cameras: str | tuple[str, ...]
    notes: tuple[str, ...] = ()
    model: SensorSet | None = None

    @property
    def name(self) -> str:
        return AS_BUILT_NAME if self.set is None else self.set.name

    @property
    def key(self) -> str:
        return AS_BUILT if self.set is None else self.set.fingerprint

    def values(self) -> dict[str, Any]:
        """The fields of ``sensor_set`` in an answer, without ``notes`` and ``selection``."""
        s = self.set or SensorSet(name=AS_BUILT_NAME, cameras=self.built_cameras, radars=ALL, lidar=True)
        v = s.values()
        return {"name": self.name, "fingerprint": self.set.fingerprint if self.set else None, "cameras": v["cameras"], "radars": v["radars"],
                "lidar": v["lidar"], "camera_range_m": v["camera_range_m"], "radar_max_age_ms": v["radar_max_age_ms"], "source": self.source}


def _shown(names: str | Sequence[Any]) -> str:
    return names if isinstance(names, str) else ", ".join(str(n) for n in names)


def with_parts(loc: Location, manifest: Mapping[str, Any]) -> tuple[Mapping[str, Any], str]:
    """(manifest, what to do). A version from before the tables per sensor takes them from the newest version that has them for the SAME
    objects: the stored object, frame and motion tables of every recording have the same fingerprint there, so the keys and the boxes are
    equal and the run need not be matched again. The manifest is then a copy with these tables; nothing is written. Otherwise the text
    says which step is missing: matching again, or building."""
    built = ms.Built(manifest["files"])
    if built.maskable or "object" not in manifest["files"]:
        return manifest, ""
    mine = manifest["files"]
    same = [g for g in ("object", "frame", "object_motion") if g in mine]
    recs = set(mine["object"]["recordings"])
    advice = "run Build scene facts again (it adds the missing tables)"
    for e in reversed(catalog_entries(loc, "dataset")):
        if e.get("dataset_name") != manifest.get("dataset_name") or e.get("label_set") != manifest.get("label_set"):
            continue
        unit = read_unit(loc, "dataset", e["id"])
        if unit is None or not ms.Built(unit[1]["files"]).maskable:
            continue
        other = unit[1]["files"]
        if recs and all(other.get(g, {}).get("recordings", {}).get(k, {}).get("fp") == mine[g]["recordings"].get(k, {}).get("fp") for g in same for k in recs):
            added = {g: {**other[g], "recordings": {k: v for k, v in other[g]["recordings"].items() if k in recs},
                         "failed_recordings": sorted(recs - set(other[g]["recordings"]))} for g in (*ms.PART_TABLES, *ms.FRAME_TABLES) if g in other}
            return {**manifest, "files": {**mine, **added}}, ""
        advice = ("newer scene facts have them, but for other recordings or changed labels: match this model again (no GPU, no new evaluation): "
                  "python -m sensor_state match --store <store> --run {run}")
    return manifest, advice


def choose(loc: Location, built: ms.Built, run: str | None, asked: str | None, *, advice: str = "run Build scene facts again (it adds the missing tables)",
           noted: ms.Built | None = None) -> Chosen:
    """The set that answers: ``asked`` is a set name, ``own`` / None (the run's own) or ``as-built``. ``run`` None: a store without a run.
    ``advice``: the missing step (:func:`with_parts`). ``noted``: the part of the version the notes are about (one recording)."""
    advice = advice.replace("{run}", run or "<run>")
    word = None if asked is None else asked.strip().lower().replace("_", "-").replace(" ", "-")
    if word == AS_BUILT:
        return Chosen(None, "as_built", built.cameras)
    if word not in (None, OWN):
        given = load_set(str(asked), loc).set
        if not built.maskable:
            raise StoreTooOld(f"this store holds totals for cameras {_shown(built.cameras)} only; {advice}, or ask with 'as built'")
        return _with_notes(Chosen(given, "asked", built.cameras, (), given), noted or built)
    if run is None:
        found, source, notes = load_set(DEFAULT_SET, loc).set, "default", (f"no run was named: set '{DEFAULT_SET}' is used",)
    else:
        own = resolve(loc, run)
        found, source, notes = own.set, str(own.source), own.notes
    if not built.maskable:
        why = f"this store has no tables per sensor, so the totals are used as built (cameras {_shown(built.cameras)}), not set '{found.name}'; {advice}"
        return Chosen(None, "as_built", built.cameras, (*notes, why), found if run is not None else None)
    return _with_notes(Chosen(found, source, built.cameras, notes, found), noted or built)


def _with_notes(c: Chosen, built: ms.Built) -> Chosen:
    notes = list(c.notes)
    if c.set is not None and "object_history" in built.files and not built.same_cameras(c.set):
        notes.append(AGAIN_NOTE)
    elif c.set is not None and "object_history" in built.files and built.images_missing:
        notes.append(f"camera images are missing in {built.images_missing} of {len(built.files['frame_camera']['recordings'])} recordings: where the camera "
                     "belongs to this set, camera_again, camera_again_s and camera_gap_s are unknown for that recording; everywhere else they are known")
    if c.set is not None and not built.equals(c.set) and not all(built.has(g) for g in ms.FRAME_TABLES):
        notes.append(SILENT_NOTE)
    return replace(c, notes=tuple(notes))


class SensorFacts:
    """The sensor columns of ``objects`` on one connection. Make it after the views of the dataset version exist."""

    def __init__(self, con: duckdb.DuckDBPyConnection, loc: Location, manifest: Mapping[str, Any], run_id: str | None, asked: str | None = None) -> None:
        own_files = manifest["files"]
        manifest, self.advice = with_parts(loc, manifest)
        self.con, self.loc, self.manifest, self.run_id = con, loc, manifest, run_id
        self.built = ms.Built(manifest["files"])
        for sql in view_sql(loc, {"files": {g: e for g, e in manifest["files"].items() if own_files.get(g) is not e}}, "duckdb").values():
            con.execute(sql)  # the tables per sensor that a newer version lends
        self._ready: dict[str, str] = {}  # fingerprint -> TEMP table
        self._extra: dict[str, tuple[str, ...]] = {}  # fingerprint -> notes found while computing
        self.sensor_columns = frozenset(c for cols in self.built.columns().values() for c in cols)
        self.current = self.choose(asked)
        self.select(self.current)

    @cached_property
    def own(self) -> Chosen:
        """The run's own set, whatever was asked."""
        return self.choose(None)

    def choose(self, asked: str | None) -> Chosen:
        return choose(self.loc, self.built, self.run_id, asked, advice=self.advice)

    # ------------------------------------------------------------------------------------------------------------ the view
    def _stored(self, c: Chosen) -> bool:
        return c.set is None or self.built.equals(c.set)

    def select(self, c: Chosen) -> None:
        """Make ``objects`` show this set (cheap: nothing is computed)."""
        self.current = c
        if self._stored(c):
            self._objects(None)
            return
        table = self._ready.get(c.key)
        body = f"SELECT * FROM {table}" if table else ms.not_ready_sql(self.built, NOT_READY)
        self.con.execute(f"CREATE OR REPLACE TEMP VIEW {ms.SENSOR_VIEW} AS {body}")
        self._objects(ms.SENSOR_VIEW)

    def _objects(self, view: str | None) -> None:
        sql = objects_view(self.manifest, "duckdb") if view is None else objects_view(self.manifest, "duckdb", view, self.built.columns())
        if sql is not None:
            self.con.execute(sql)

    def reads_sensors(self, text: str) -> bool:
        """Does a condition or a SELECT name a column that depends on sensors, or take every column (``*``)?"""
        words = {w.lower() for w in re.findall(r"[A-Za-z_][A-Za-z0-9_]*", text)}
        star = re.search(r"\bcolumns\s*\(|(?:select|,|\.|distinct)\s*\*", text, re.IGNORECASE)
        return bool(words & self.sensor_columns) or star is not None

    def ensure(self, text: str | None = None) -> None:
        """Compute the selected set if ``text`` reads sensor columns (None: in any case) and it is not computed yet."""
        c = self.current
        if self._stored(c) or c.key in self._ready or (text is not None and not self.reads_sensors(text)):
            return
        assert c.set is not None
        table = f"sensor_mask_{c.key[:16]}"
        first = True
        for tables in self._batches(c.set):
            select = ms.sensor_view_sql(c.set, self.built, tables)
            self.con.execute(f"CREATE OR REPLACE TEMP TABLE {table} AS {select}" if first else f"INSERT INTO {table} {select}")
            first = False
        if first:
            self.con.execute(f"CREATE OR REPLACE TEMP TABLE {table} AS {ms.sensor_view_sql(c.set, self.built)} LIMIT 0")
        self._ready[c.key] = table  # only now: an interrupted run starts again
        self._extra[c.key] = self._not_there(c.set)
        self.select(c)

    def _batches(self, s: SensorSet) -> Iterator[dict[str, str]]:
        """Table -> its files of a few recordings. The files per recording are read, not the compact copy: only they can be split."""
        base, files = data_base(self.loc), self.manifest["files"]
        names = [t for t in ms.tables_read(s, self.built) if t in files]
        weigh = [t for t in names if t in ("object", "object_camera_part", "object_radar_point")]
        batch: list[str] = []
        rows = 0

        def relations(keys: Sequence[str]) -> dict[str, str]:
            out = {}
            for t in names:
                got = [files[t]["recordings"][k]["file"] for k in keys if k in files.get(t, {}).get("recordings", {})]
                listing = ", ".join(ms.lit(f"{base}/{safe_rel(f)}") for f in got)
                out[t] = f"read_parquet([{listing}], union_by_name = true)" if got else f"({ms.empty_table(ms.NEEDED[t])})"
            return out

        for key in sorted(files["object"]["recordings"]):
            n = sum(int(files[t]["recordings"].get(key, {}).get("rows", 0)) for t in weigh)
            if batch and (rows + n > BATCH_ROWS or len(batch) >= BATCH_RECORDINGS):
                yield relations(batch)
                batch, rows = [], 0
            batch.append(key)
            rows += n
        if batch:
            yield relations(batch)

    def _not_there(self, s: SensorSet) -> tuple[str, ...]:
        """Which sensors of the set are missing in how many recordings. It changes no value (a build with the same names gives the same),
        but often it is a typing error. A recording with a stand-in camera lacks none."""
        rows = self.con.execute("SELECT cameras, radar_ids FROM recording_sensors").fetchall()
        out = []
        for kind, want, i in (("camera", s.cameras, 0), ("radar", s.radars, 1)):
            have = [str(r[i] or "").split(",") for r in rows]
            for x in () if isinstance(want, str) else want:
                lost = sum(1 for h in have if str(x) not in h and not h[0].startswith("fov:"))
                if lost:
                    out.append(f"{kind} {x} of set '{s.name}' is missing in {lost} of {len(rows)} recordings")
        return tuple(out)

    # ------------------------------------------------------------------------------------------------------------ for `why`
    def camera_view_known(self) -> tuple[bool, bool, str]:
        """Does ``camera_visibility`` describe what the model's cameras see? (seen is known, not seen is known, note). Both under a set. As
        built, it depends on which cameras the totals count: more than the model has say nothing; fewer say "seen" (another camera can only
        add to it), but never "not seen"."""
        model = None if self.current.set is not None else self.current.model or (self.own.model if self.run_id is not None else None)
        have = self.built.cameras
        if model is None or model.cameras == have:
            return True, True, ""
        reads = "every camera" if model.cameras == ALL else _shown(model.cameras) + " only"
        what = "for every camera" if have == ALL else f"for the cameras {_shown(have)}"
        fix = f"Ask with the run's own set{'' if self.built.maskable else '; before that: ' + self.advice.replace('{run}', self.run_id or '<run>')}"
        text = f"the camera facts are as built, {what}, but the model reads {reads} (set '{model.name}'): "
        if have != ALL and (model.cameras == ALL or set(have) < set(model.cameras)):
            return True, False, (text + "an object these cameras do not see may be in view of another one, so \"outside the camera\" and \"hidden\" are "
                                 "not told (only the range is). " + fix)
        return False, False, text + "what the model's camera sees is not known, so the sensor causes are not told (only the range is). " + fix

    def notes(self, c: Chosen) -> list[str]:
        return [*c.notes, *self._extra.get(c.key, ())]


@dataclass(frozen=True)
class RunName:
    index: int
    run_id: str
    run_name: str


def align(facts: Sequence[SensorFacts], asked: str | None) -> Chosen:
    """One set for the choice of the objects: the one asked for, else the own set of the first run. Every connection shows it then."""
    pick = facts[0].own if asked is None else facts[0].choose(asked)
    for f in facts:
        f.select(pick)
    return pick


def describe(facts: Sequence[SensorFacts], pick: Chosen, runs: Sequence[RunName] = (), asked: str | None = None) -> dict[str, Any]:
    """The field ``sensor_set`` of an answer (SENSOR_SETS.md, "Contract of the mask")."""
    out: dict[str, Any] = {**pick.values(), "notes": facts[0].notes(pick), "selection": None}
    if len(runs) != 2 or len(facts) != 2:
        return out
    own = [f.own for f in facts]
    same = len({pick.key, *(o.key for o in own)}) == 1
    text = f"the objects of both runs are chosen with set '{pick.name}'"
    if not same:
        text += "; " + ", ".join(f"run {'AB'[r.index]} uses set '{o.name}'" for r, o in zip(runs, own, strict=True)) + ": `why` explains each run with its own set"
    by = "first_run" if asked is None or asked.strip().lower() == OWN else "asked"
    out["selection"] = {"chosen_by": by, "same": same, "text": text,
                        "runs": [{"index": r.index, "run_id": r.run_id, "run_name": r.run_name, **o.values()} for r, o in zip(runs, own, strict=True)]}
    return out


def view_statements(loc: Location, manifest: Mapping[str, Any], statements: Mapping[str, str], c: Chosen) -> dict[str, str]:
    """The statements of ``views --sensor-set`` in the order they must run: the tables, then ``sensor_view``, ``sensor_lines`` and ``objects``.
    ``statements``: those of the tables (``view_sql``); a group without files (it failed) becomes an empty view."""
    built = ms.Built(manifest["files"])
    out = {g: statements.get(g) or f"CREATE OR REPLACE VIEW {g} AS {ms.empty_table(e['columns'])};" for g, e in sorted(manifest["files"].items())}
    if "object" not in out:
        raise UsageError("this dataset version has no object table: there is nothing a sensor set could say")
    stored = c.set is None or built.equals(c.set)
    body = ms.as_built_sql(built) if c.set is None or stored else ms.sensor_view_sql(c.set, built)
    out[ms.SENSOR_VIEW] = f"CREATE OR REPLACE VIEW {ms.SENSOR_VIEW} AS {body};"
    if built.maskable:
        out[ms.SENSOR_LINES] = f"CREATE OR REPLACE VIEW {ms.SENSOR_LINES} AS {ms.sensor_lines_sql(c.set, built)};"
    joined = objects_view(manifest, "duckdb") if stored else objects_view(manifest, "duckdb", ms.SENSOR_VIEW, built.columns())
    if joined is not None:
        out["objects"] = joined
    return out
