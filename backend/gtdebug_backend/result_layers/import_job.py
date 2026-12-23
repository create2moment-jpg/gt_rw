"""Add results (RESULT_LAYERS.md section 5): a finished folder of the project's prediction saver goes into the sensor state store
and becomes a layer. Pick (browse), look (check, writes nothing), import (add-run per chunk, then match at 0.5, 1, 2 and 4 m, one
background job), watch (state), stop (cancel).

FOR THE ROUTES (ext/result_layers.py wires them; one ``ImportJob`` per app, e.g. in ``app.ext_state``)::

    job = ImportJob(roots=lambda: launcher.browse_roots()["roots"],        # launcher_browse.Root rows: the allowed roots
                    store_root=<callable returning the store Path>,
                    busy=lambda: metrics.match.state()["state"] == "running",   # optional: no import beside a "match again"
                    on_done=<callable(result dict)>)                       # optional: keep name / role / slot of the new layer

    GET  import/browse?root=&rel=   -> job.browse(root, rel)    no root: the roots; strict_guard
    POST import/check   {form}      -> job.check(doc)           writes nothing; strict_guard + require_json
    POST import/start   {form}      -> job.start(doc)           launch_gate + strict_guard + require_json (as ``match again``)
    GET  import/state               -> job.state()
    POST import/cancel              -> job.cancel()             launch_gate + require_json

``form`` = {root, rel, name, role, checkpoint_sha256, config_name, change_note, limits{max_boxes, range_x_min_m, ...}}. ``root`` is
the id ``browse`` gave for an allowed root, ``rel`` a path of folder names below it: never a path of its own. A state
``done`` carries ``result`` = {run_id, match_set_id, name, role, recordings, ...}; ``on_done`` gets the same dict. Errors are
``api.errors`` (BadRequest / Forbidden / NotFound / Busy); the text is meant for people.

Security: the folder is resolved below a root with realpath and must stay inside it (links that leave are refused, credential
folders are never listed); the module is started with argument lists only (``--option=value``, never a shell, never imported);
every form value is checked against a pattern first. The files are read read-only with DuckDB, external access off but the
folders asked for (the format is in the docstring of ``sensor_state.runs.readers.project_parquet``).
"""
from __future__ import annotations

import bisect
import contextlib
import hashlib
import json
import math
import os
import re
import tempfile
import threading
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .. import launcher_browse as LB
from .. import procrun
from ..api.errors import BadRequest, Forbidden, NotFound, StoreError
from ..sensor_state_view import catalog as CAT
from ..sensor_state_view import linked as LK
from ..sensor_state_view import metrics_cli as CLI
from ..sensor_state_view import results as R
from ..sensor_state_view.metrics_run import Busy
from ..sensor_state_view.settings import value

ADD_RUN = ("-m", "sensor_state", "add-run")
FIELDS = {"root", "rel", "name", "role", "checkpoint_sha256", "config_name", "change_note", "limits", "same_model", "adopt"}
ID_RE = re.compile(r"^[A-Za-z0-9_.-]{1,80}$")
ROLES = ("", "online", "offline", "reference")
LIMIT_FIELDS = ("max_boxes", "range_x_min_m", "range_x_max_m", "range_y_min_m", "range_y_max_m")
NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9 ._()+-]{0,63}$")
CONFIG_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._/+ -]{0,119}$")
SHA_RE = re.compile(r"^[0-9a-f]{64}$")
SEQ_RE = re.compile(r"^([0-9a-f]{64})(?:_.*)?$", re.IGNORECASE)
CHUNK_RE = re.compile(r"^(.*)_c\d+$")
MAX_DEPTH = 3                 # chunks/<chunk>/dump below the picked folder
MAX_CHUNKS = 500
SCAN_CAP = 5000               # folder entries read while looking for chunk folders
LIST_CAP = 400
SAMPLE = 30                   # recordings whose frame times are compared with the store
LINK_TOL_NS = 50_000_000      # the module's default link offset (50 ms)
MAX_JSON = 5 * 2**20


def _rec(level: str, code: str, text: str, fix: str = "") -> dict[str, str]:
    return {"level": level, "code": code, "text": text, "fix": fix}


# ------------------------------------------------------------------------------------------------------ folders
def root_id(path: str) -> str:
    """The id of an allowed root that the page sends back; it changes when the root's real path changes."""
    return hashlib.sha256(LB.norm(path).encode("utf-8")).hexdigest()[:12]


def _rel_parts(rel: object) -> list[str]:
    if not isinstance(rel, str) or len(rel) > 1024 or "\0" in rel:
        raise BadRequest("rel: folder names below the root, separated by /")
    parts = [p for p in rel.split("/") if p]
    if len(parts) > 30 or any(p in (".", "..") or "\\" in p or ":" in p or len(p) > 255 or p.casefold() in LB.DENY_NAMES for p in parts):
        raise Forbidden("this folder cannot be opened here")
    return parts


class Folders:
    """Resolves (root id, names below it) to a real folder inside the root. The one place a path is made from a request."""

    def __init__(self, roots: Callable[[], Sequence[LB.Root]]) -> None:
        self._roots = roots

    def listing(self) -> list[dict[str, Any]]:
        return [{"id": root_id(r["path"]), "label": r["label"] or r["path"], "path": r["path"]} for r in self._roots() if r["exists"]]

    def resolve(self, root: object, rel: object) -> Path:
        row = next((r for r in self._roots() if r["exists"] and isinstance(root, str) and root_id(r["path"]) == root), None)
        if row is None:
            raise Forbidden("This folder list is out of date or the folder is not allowed. Close the dialog and open it again.")
        real = os.path.realpath(os.path.join(row["path"], *_rel_parts(rel)))
        if not LB.within(os.path.normcase(real), [LB.norm(row["path"])]) or LB._denied(real):
            raise Forbidden("This folder is outside the allowed folders (or a link leads out of them).")
        if not os.path.isdir(real):
            raise NotFound("This folder does not exist (any more).")
        return Path(real)


def _is_dir(e: os.DirEntry[str]) -> bool:
    try:
        return e.is_dir(follow_symlinks=False) and not LB._is_link(e)
    except OSError:
        return False


def find_chunks(folder: Path) -> list[Path]:
    """The saver folders (holding predictions.parquet) in ``folder`` or up to ``MAX_DEPTH`` levels below it; never through links."""
    if (folder / "predictions.parquet").is_file():
        return [folder]
    out: list[Path] = []
    stack = [(folder, 0)]
    seen = 0
    while stack and seen < SCAN_CAP and len(out) < MAX_CHUNKS:
        d, depth = stack.pop()
        try:
            with os.scandir(d) as it:
                entries = list(it)
        except OSError:
            continue
        for e in entries:
            seen += 1
            if e.name.startswith(".") or e.name.casefold() in LB.DENY_NAMES or not _is_dir(e):
                continue
            p = Path(e.path)
            if (p / "predictions.parquet").is_file():
                out.append(p)
            elif depth + 1 < MAX_DEPTH:
                stack.append((p, depth + 1))
    return sorted(out, key=lambda p: p.as_posix().casefold())


def _chunk_label(folder: Path, chunk: Path) -> str:
    rel = chunk.relative_to(folder).as_posix()
    return rel if rel != "." else chunk.name


# ------------------------------------------------------------------------------------------------------ form
@dataclass(frozen=True)
class Form:
    name: str = ""
    role: str = ""
    sha: str = ""
    config: str = ""
    note: str = ""
    limits: dict[str, float] = field(default_factory=dict)
    same_model: bool = False        # the user confirmed that several result folders are parts of one model
    adopt: str = ""                 # id of a run of the store whose model facts are taken over (hash, config name, family)

    def family(self) -> str:
        """The model name the module is given when neither a hash nor a config name tells which model it is."""
        return re.sub(r"[^a-z0-9._-]+", "-", self.name.lower()).strip("-") or "model"


def parse_form(doc: dict[str, Any], need_name: bool) -> Form:
    extra = set(doc) - FIELDS
    if extra:
        raise BadRequest(f"unknown field {sorted(extra)[0]!r}")
    name = str(doc.get("name") or "").strip()
    if (need_name or name) and not NAME_RE.match(name):
        raise BadRequest("name: 1 to 64 letters, digits, spaces and . _ ( ) + - (it starts with a letter or digit)")
    role = doc.get("role") or ""
    if role not in ROLES:
        raise BadRequest("role: online, offline or reference")
    sha = str(doc.get("checkpoint_sha256") or "").strip().lower()
    if sha and not SHA_RE.match(sha):
        raise BadRequest("checkpoint_sha256: 64 hexadecimal characters")
    config = str(doc.get("config_name") or "").strip()
    if config and not CONFIG_RE.match(config):
        raise BadRequest("config_name: letters, digits and . _ / + - only, up to 120 characters")
    note = str(doc.get("change_note") or "").strip()
    if len(note) > 300 or any(ord(c) < 32 for c in note):
        raise BadRequest("change_note: one line of at most 300 characters")
    raw = doc.get("limits") or {}
    if not isinstance(raw, dict) or set(raw) - set(LIMIT_FIELDS):
        raise BadRequest(f"limits: only {', '.join(LIMIT_FIELDS)}")
    limits: dict[str, float] = {}
    for k, v in raw.items():
        if v is None or v == "":
            continue
        if isinstance(v, bool) or not isinstance(v, int | float) or not math.isfinite(v) or abs(v) > 100000:
            raise BadRequest(f"limits.{k}: a number")
        if k == "max_boxes" and (v < 1 or v != int(v)):
            raise BadRequest("limits.max_boxes: a whole number from 1")
        limits[k] = float(v)
    for axis in "xy":
        lo, hi = limits.get(f"range_{axis}_min_m"), limits.get(f"range_{axis}_max_m")
        if lo is not None and hi is not None and lo >= hi:
            raise BadRequest(f"limits: range_{axis}_min_m must be smaller than range_{axis}_max_m")
    adopt = str(doc.get("adopt") or "")
    if adopt and not ID_RE.match(adopt):
        raise BadRequest("adopt: not a run id")
    return Form(name, role, sha, config, note, limits, doc.get("same_model") is True, adopt)


# ------------------------------------------------------------------------------------------------------ reading
def _connect(dirs: Sequence[Path]) -> Any:
    import duckdb
    con = duckdb.connect(":memory:", config={"threads": 1, "autoinstall_known_extensions": False, "autoload_known_extensions": False})
    con.execute("SET allowed_directories = ?", [[d.resolve().as_posix() for d in dirs]])
    con.execute("SET enable_external_access = false")
    return con


@dataclass
class Chunk:
    path: Path
    label: str
    sequences: dict[str, str] = field(default_factory=dict)      # recording key -> sequence name
    frames: int = 0
    boxes: int = 0
    lowest: float | None = None
    threshold: float | None = None
    max_boxes: int | None = None
    refused: int = 0
    settings: dict[str, Any] = field(default_factory=dict)     # what the module stores as reader settings (schema_version, stage)


def read_chunk(path: Path, label: str, deep: bool, problems: list[dict[str, str]]) -> Chunk | None:
    """What one saver folder holds. Problems that stop the import are errors; the folder is then None."""
    import duckdb
    c = Chunk(path, label)
    for need in ("predictions.parquet", "frames.parquet"):
        if not (path / need).is_file():
            why = " Without it an empty frame cannot be told from a frame the model never saw." if need == "frames.parquet" else ""
            problems.append(_rec("error", "NO_FILE", f"{label}: {need} is missing.{why}", "Pick the folder the evaluation wrote, after it finished."))
            return None
    manifest: dict[str, Any] = {}
    mf = path / "dataset_manifest.json"
    if mf.is_file():
        try:
            if mf.stat().st_size > MAX_JSON:
                raise ValueError("too large")
            doc = json.loads(mf.read_text(encoding="utf-8"))
            manifest = doc if isinstance(doc, dict) else {}
        except (OSError, ValueError):
            problems.append(_rec("error", "BAD_MANIFEST", f"{label}: dataset_manifest.json cannot be read.", "The evaluation may have stopped while writing; run it again."))
            return None
        if str(manifest.get("schema_version", "")).split(".")[0] != "4":
            problems.append(_rec("error", "SCHEMA", f"{label}: the files are of version {manifest.get('schema_version')!r}, the importer reads 4.x.", "Update the workbench or evaluate with the same saver version."))
            return None
        thr = (manifest.get("configuration") or {}).get("confidence_threshold")
        c.threshold = float(thr) if isinstance(thr, int | float) and not isinstance(thr, bool) else None
        c.settings = {"schema_version": manifest.get("schema_version"), "stage": manifest.get("stage")}
    else:
        problems.append(_rec("warning", "NO_MANIFEST", f"{label}: dataset_manifest.json is missing, so the lowest stored score is not told by the files.", "Fine if you know it; the observed lowest score is used."))
    con = _connect([path])
    try:
        preds, frames = (path / "predictions.parquet").as_posix(), (path / "frames.parquet").as_posix()
        for seq, n in con.execute("SELECT sequence_id, count(*) FROM read_parquet(?) GROUP BY 1", [frames]).fetchall():
            m = SEQ_RE.match(str(seq))
            if m is None:
                c.refused += 1
            elif m.group(1).lower() not in c.sequences:
                c.sequences[m.group(1).lower()] = str(seq)
                c.frames += int(n)
        row = con.execute("SELECT count(*), min(confidence) FROM read_parquet(?)", [preds]).fetchone()
        c.boxes, c.lowest = int(row[0]), (None if row[1] is None else float(row[1]))
        if deep and c.boxes:
            mx = con.execute("SELECT max(n) FROM (SELECT count(*) AS n FROM read_parquet(?) GROUP BY sequence_id, frame_number)", [preds]).fetchone()
            c.max_boxes = int(mx[0]) if mx and mx[0] is not None else None
    except duckdb.Error as e:
        problems.append(_rec("error", "NOT_SAVER", f"{label}: this is not what the project's saver writes ({str(e).splitlines()[0][:160]}).", "Pick the folder that holds predictions.parquet and frames.parquet."))
        return None
    finally:
        con.close()
    total = manifest.get("total_predictions")
    if isinstance(total, int) and total != c.boxes:
        problems.append(_rec("warning", "CUT", f"{label}: the manifest counts {total} boxes, the file has {c.boxes}. The file may be cut.", "Check that the evaluation finished; import only after it did."))
    if c.refused:
        problems.append(_rec("warning", "NAMES", f"{label}: {c.refused} sequence name(s) are recording names, not split hashes; they are left out.", ""))
    if not c.sequences:
        problems.append(_rec("error", "EMPTY", f"{label}: no recording in the frames file.", "The evaluation wrote nothing; look at its log."))
        return None
    return c


@dataclass
class StoreFacts:
    version: str = ""
    keys: set[str] = field(default_factory=set)
    frame_files: dict[str, list[Path]] = field(default_factory=dict)
    has_times: bool = False
    root: Path = field(default_factory=Path)


def read_store(root: Path, problems: list[dict[str, str]]) -> StoreFacts | None:
    try:
        v = CAT.open_version(root, None)
    except StoreError as e:
        problems.append(_rec("error", "STORE", e.message, "Set the store folder in the settings, or build the store first."))
        return None
    g = v.groups.get("frame") or next((x for x in v.groups.values() if x.spine), None)
    if g is None:
        problems.append(_rec("error", "STORE", "The store has no frame facts, so results cannot be linked to it.", "Build the store with the sensor_state command line."))
        return None
    keys = {k for k in g.files if k}
    if "" in g.files and {"recording_key"} <= set(g.columns):
        con = _connect(LK.folders(root))
        try:
            keys |= {str(r[0]) for r in con.execute("SELECT DISTINCT recording_key FROM read_parquet(?)", [[p.as_posix() for p in g.files[""]]]).fetchall()}
        except Exception:
            pass
        finally:
            con.close()
    return StoreFacts(v.id, keys, {k: v_ for k, v_ in g.files.items() if k}, {"frame_time_ns", "labelled"} <= set(g.columns), root)


def link_share(store: StoreFacts, chunks: list[Chunk], keys: Sequence[str]) -> tuple[int, int, int]:
    """(recordings compared, saver frames, frames without a labelled store frame within 50 ms), over an even sample of ``keys``."""
    pick = [keys[int(i * len(keys) / SAMPLE)] for i in range(SAMPLE)] if len(keys) > SAMPLE else list(keys)
    done = frames = lost = 0
    for key in pick:
        files = store.frame_files.get(key)
        chunk = next((c for c in chunks if key in c.sequences), None)
        if not files or chunk is None:
            continue
        try:
            con = _connect(LK.folders(store.root))
            try:
                theirs = sorted(int(r[0]) for r in con.execute("SELECT frame_time_ns FROM read_parquet(?) WHERE labelled AND recording_key = ?", [[p.as_posix() for p in files], key]).fetchall())
            finally:
                con.close()
            con = _connect([chunk.path])
            try:
                mine = [int(r[0]) for r in con.execute("SELECT frame_id FROM read_parquet(?) WHERE sequence_id = ?", [(chunk.path / "frames.parquet").as_posix(), chunk.sequences[key]]).fetchall()]
            finally:
                con.close()
        except Exception:
            continue
        for t in mine:
            i = bisect.bisect_left(theirs, t)
            frames += 1
            if not any(0 <= j < len(theirs) and abs(theirs[j] - t) <= LINK_TOL_NS for j in (i - 1, i)):
                lost += 1
        done += 1
    return done, frames, lost


@dataclass(frozen=True)
class Identity:
    """The model facts ``add-run`` will be given. The module's run family hashes exactly these (plus limits and reader settings)."""
    sha: str | None = None
    config: str | None = None
    family: str | None = None

    def of_run(self, m: dict[str, Any]) -> bool:
        return (m.get("checkpoint_sha256"), m.get("config_name"), m.get("model_family")) == (self.sha, self.config, self.family)


def identity_of(form: Form, adopted: dict[str, Any] | None) -> Identity:
    if adopted is not None:
        return Identity(adopted.get("checkpoint_sha256"), adopted.get("config_name"), adopted.get("model_family"))
    sha, config = form.sha or None, form.config or None
    return Identity(sha, config, None if sha or config else form.family())


def find_model(root: Path, ident: Identity) -> tuple[dict[str, Any] | None, list[dict[str, Any]]]:
    """(the newest run with exactly these model facts, runs that share a hash or config name but not all facts)."""
    best: dict[str, Any] | None = None
    similar: list[dict[str, Any]] = []
    try:
        entries = R._entries(root, "run")
    except OSError:
        return None, []
    for e in entries:
        try:
            m = R.manifest(root, "run", e["id"])
        except StoreError:
            continue
        if ident.of_run(m):
            best = m
            continue
        differs = [n for n, a_, b_ in (("checkpoint hash", ident.sha, m.get("checkpoint_sha256")), ("config name", ident.config, m.get("config_name"))) if a_ != b_]
        shares = (ident.sha is not None and ident.sha == m.get("checkpoint_sha256")) or (ident.config is not None and ident.config == m.get("config_name"))
        if shares and differs:
            similar.append({"run_id": m.get("run_id"), "run_name": m.get("run_name"), "differs": differs,
                            "checkpoint_sha256": m.get("checkpoint_sha256"), "config_name": m.get("config_name")})
    return best, similar[-5:]


def one_night(folder: Path, found: list[Path]) -> bool:
    """Result folders that are recognisably parts of one night: every path has one ``<model>_cNNN`` folder, the same model name and
    the same layout around it (``chunks/m_c000/dump`` and ``chunks/m_c001/dump``; not ``online/...`` beside ``offline/...``)."""
    shapes: set[tuple[str, ...]] = set()
    names: set[str] = set()
    for p in found:
        parts = p.relative_to(folder).parts
        hits = [i for i, x in enumerate(parts) if CHUNK_RE.match(x)]
        if len(hits) != 1:
            return False
        m = CHUNK_RE.match(parts[hits[0]])
        names.add(m.group(1) if m else "")
        shapes.add((*parts[:hits[0]], "<c>", *parts[hits[0] + 1:]))
    return len(shapes) == 1 and len(names) == 1


# ------------------------------------------------------------------------------------------------------ the check
@dataclass
class Scan:
    folder: Path
    chunks: list[Chunk]
    store: StoreFacts | None
    plan: list[tuple[Chunk, list[str]]]
    left_out: int
    problems: list[dict[str, str]]
    report: dict[str, Any]
    identity: Identity = field(default_factory=Identity)
    limits: dict[str, float] = field(default_factory=dict)

    @property
    def ok(self) -> bool:
        return not any(p["level"] == "error" for p in self.problems)


def scan(folders: Folders, store_root: Path, doc: dict[str, Any], need_name: bool, deep: bool) -> Scan:
    form = parse_form(doc, need_name)
    folder = folders.resolve(doc.get("root"), doc.get("rel"))
    problems: list[dict[str, str]] = []
    report: dict[str, Any] = {"kind": "none", "chunks": [], "found": None, "store": None, "link": None, "model": None, "prefill": {}, "plan": None}
    found = find_chunks(folder)
    chunks: list[Chunk] = []
    if not found:
        problems.append(_rec("error", "NO_RESULT", "No saver result in this folder (no predictions.parquet here or up to three folders below).",
                             "Pick the folder the evaluation wrote; for the night run the folder that holds the chunk folders."))
    else:
        report["kind"] = "saver" if found == [folder] else "chunks"
        report["chunks"] = [_chunk_label(folder, p) for p in found][:60]
        if len(found) > 1 and not form.same_model and not one_night(folder, found):
            base = _rel_parts(doc.get("rel"))
            report["candidates"] = [{"label": _chunk_label(folder, p), "parts": [*base, *p.relative_to(folder).parts]} for p in found][:60]
            shown = ", ".join(_chunk_label(folder, p) for p in found[:6]) + (" ..." if len(found) > 6 else "")
            problems.append(_rec("error", "SEVERAL_FOLDERS", f"This folder holds {len(found)} result folders that do not look like the chunks of one night ({shown}).",
                                 "Pick one of them, or confirm that they are parts of one model."))
        else:
            chunks = [c for p in found if (c := read_chunk(p, _chunk_label(folder, p), deep, problems)) is not None]
    store = read_store(store_root, problems)
    try:
        CLI.module_source()
    except StoreError as e:
        problems.append(_rec("error", "MODULE", e.message, ""))
    owner: dict[str, Chunk] = {}
    for c in chunks:
        for k in c.sequences:
            owner.setdefault(k, c)
    keys = sorted(owner)
    if chunks:
        low = [c.lowest for c in chunks if c.lowest is not None]
        thr = [c.threshold for c in chunks if c.threshold is not None]
        report["found"] = {"recordings": len(keys), "frames": sum(c.frames for c in chunks), "boxes": sum(c.boxes for c in chunks),
                           "lowest_score": min(low) if low else None, "threshold": min(thr) if thr else None,
                           "observed_max_boxes": max((c.max_boxes or 0 for c in chunks), default=0) or None,
                           "repeated": sum(len(c.sequences) for c in chunks) - len(keys)}
        if report["found"]["repeated"]:
            problems.append(_rec("warning" if form.same_model else "info", "REPEATED", f"{report['found']['repeated']} recording(s) are in more than one folder; the first folder's copy is used.", ""))
        if len({c.threshold for c in chunks}) > 1:
            problems.append(_rec("error", "THRESHOLDS", "The chunks were saved with different score thresholds, so they are not one model's run.", "Evaluate again with one threshold."))
    known = [k for k in keys if store is not None and k in store.keys]
    left_out = len(keys) - len(known) if store is not None else 0
    if store is not None:
        report["store"] = {"recordings": len(store.keys), "dataset_version": store.version, "known": len(known), "unknown": left_out}
        if keys and not known:
            problems.append(_rec("error", "NO_OVERLAP", f"None of the {len(keys)} recordings is in the store ({len(store.keys)} recordings). Wrong dataset or split?",
                                 "Build the store for the dataset these results were made on, or pick other results."))
        elif left_out:
            problems.append(_rec("warning", "UNKNOWN_RECORDINGS", f"{left_out} of {len(keys)} recordings are not in the store and are left out.",
                                 "Add them to the store first (build), then import again."))
        if deep and known and store.has_times:
            n, frames, lost = link_share(store, chunks, known)
            report["link"] = {"recordings_compared": n, "frames": frames, "unlinked": lost}
            if frames and lost == frames:
                problems.append(_rec("error", "NO_LINK", "No frame of the results lies within 50 ms of a frame of the store: results and store do not belong together.",
                                     "Check the dataset version and the clock offset; the match cannot work like this."))
            elif frames and lost / frames > 0.02:
                problems.append(_rec("warning", "FEW_LINK", f"{lost} of {frames} frames (sampled) have no store frame within 50 ms; their labels count as not evaluated.", "Check the clock offset."))
        elif deep and known and not store.has_times:
            problems.append(_rec("info", "NO_TIMES", "The store lists no frame times, so the link by time is not checked.", ""))
    plan = []
    for c in chunks:
        mine = [k for k in known if owner[k] is c]
        if mine:
            plan.append((c, mine))
    report["plan"] = {"steps": len(plan) + 1 if plan else 0, "recordings": len(known)}
    adopted: dict[str, Any] | None = None
    if form.adopt and store is not None:
        try:
            adopted = R.manifest(store_root, "run", form.adopt)
        except StoreError as e:
            raise BadRequest("The run to take the model facts from is not in the store any more. Check again.") from e
    ident = identity_of(form, adopted)
    model, similar = find_model(store_root, ident) if store is not None and (form.name or form.sha or form.config or adopted) else (None, [])
    lim: dict[str, Any] = (model or {}).get("limits") or {}
    limits = dict(form.limits)
    if model is not None:                    # the same model: its stored limits are used, or the module would make a separate run
        report["prefill"] = {k: lim[k] for k in LIMIT_FIELDS if isinstance(lim.get(k), int | float)}
        for k, v in report["prefill"].items():
            limits.setdefault(k, float(v))
    thr = report["found"] and report["found"]["threshold"]
    if model is not None:
        have = set((model.get("files") or {}).get("prediction", {}).get("recordings", {}))
        clash = [k for k in LIMIT_FIELDS if (limits.get(k) if k in limits else None) != (float(lim[k]) if isinstance(lim.get(k), int | float) else None)]
        if isinstance(lim.get("score_min"), int | float) and thr is not None and abs(lim["score_min"] - thr) > 1e-12:
            clash.append("score_min")
        old = (model.get("reader") or {}).get("settings") or {}
        clash += [k for c in chunks[:1] for k, v in c.settings.items() if k in old and old[k] != v and v is not None]
        report["model"] = {"mode": "new" if clash else "append", "by": "model facts" if not adopted else "its stored facts",
                           "run_id": model.get("run_id"), "run_name": model.get("run_name"), "recordings": len(have), "new": len(set(known) - have), "limits": lim}
        if clash:
            problems.append(_rec("warning", "OTHER_LIMITS", f"{', '.join(clash)} differ from the model already in the store; this becomes a separate run, not an append.",
                                 "Use the same limits to add to the existing model."))
        elif known and not set(known) - have:
            problems.append(_rec("info", "ALREADY", "Every recording is already in this model's run; importing only completes the match.", ""))
    elif store is not None:
        report["model"] = {"mode": "new", "by": "", "run_id": None, "run_name": form.name, "recordings": 0, "new": len(known), "limits": {}}
        if not (form.sha or form.config) and not adopted:
            problems.append(_rec("info", "NO_HASH", "No checkpoint hash or config name: the name identifies the model. Give the hash to keep one colour for it later.", ""))
    if similar:
        report["similar"] = similar
        for x in similar[:3]:
            problems.append(_rec("warning", "SIMILAR_MODEL", f"The run \"{x['run_name'] or x['run_id']}\" has the same model but another {' and '.join(x['differs'])}. "
                                 "Different facts make a separate model, so this import would not add to it.", "Use its values to add to it, or go on to make a new model."))
    if chunks:
        unknown = [n for n in LIMIT_FIELDS if n not in limits]
        if unknown:
            problems.append(_rec("info", "LIMITS_UNKNOWN", f"Not told by the files and not given: {', '.join(unknown)}. They stay unknown, so a box cut by a limit cannot be told from a miss.", ""))
    return Scan(folder, chunks, store, plan, left_out, problems, report, ident, limits)


# ------------------------------------------------------------------------------------------------------ the job
class _Stop(Exception):
    pass


class ImportJob:
    """One import at a time, in the background. See the header for what the routes call."""

    def __init__(self, roots: Callable[[], Sequence[LB.Root]], store_root: Callable[[], Path], *,
                 busy: Callable[[], bool] = lambda: False, on_done: Callable[[dict[str, Any]], None] | None = None,
                 time_limit_s: Callable[[], float] | None = None) -> None:
        self.folders = Folders(roots)
        self._store = store_root
        self._busy = busy
        self._on_done = on_done
        self._limit = time_limit_s or (lambda: 60.0 * float(value("sensor_state.match_timeout_min")))
        self._lock = threading.Lock()
        self._state: dict[str, Any] = {"state": "idle"}
        self._proc: procrun.Popen | None = None
        self._cancel = False

    # -------------------------------------------------------------------------------- what the routes call
    def browse(self, root: str = "", rel: str = "") -> dict[str, Any]:
        if not root:
            return {"roots": self.folders.listing()}
        folder = self.folders.resolve(root, rel)
        dirs: list[dict[str, Any]] = []
        try:
            with os.scandir(folder) as it:
                for n, e in enumerate(it):
                    if n >= LB.LIST_SCAN_MAX:
                        break
                    if e.name.startswith(".") or e.name.casefold() in LB.DENY_NAMES or "\\" in e.name or ":" in e.name or not _is_dir(e):
                        continue
                    dirs.append({"name": e.name, "saver": (Path(e.path) / "predictions.parquet").is_file()})
        except PermissionError as e:
            raise Forbidden("Permission denied for this folder.") from e
        except OSError as e:
            raise NotFound(f"This folder cannot be read ({e.strerror or e}).") from e
        dirs.sort(key=lambda d: d["name"].casefold())
        parts = _rel_parts(rel)
        found = find_chunks(folder)
        return {"root": root, "rel": "/".join(parts), "parts": parts, "dirs": dirs[:LIST_CAP], "truncated": len(dirs) > LIST_CAP,
                "here": {"kind": "none" if not found else "saver" if found == [folder] else "chunks", "chunks": len(found)}}

    def check(self, doc: dict[str, Any]) -> dict[str, Any]:
        """What is in the folder and what the import would do. Writes nothing."""
        s = scan(self.folders, self._store(), doc, need_name=False, deep=True)
        return {"ok": s.ok and bool(s.plan), "problems": s.problems, **s.report}

    def start(self, doc: dict[str, Any]) -> dict[str, Any]:
        form = parse_form(doc, need_name=True)
        CLI.module_source()
        if self._busy():
            raise Busy("A matching is running; wait for it or stop it first.")
        with self._lock:
            if self._state["state"] == "running":
                raise Busy("An import is already running; wait for it or stop it first.")
        s = scan(self.folders, self._store(), doc, need_name=True, deep=False)
        err = next((p for p in s.problems if p["level"] == "error"), None)
        if err is not None:
            raise BadRequest(err["text"] + (" " + err["fix"] if err["fix"] else ""))
        if not s.plan:
            raise BadRequest("Nothing to import.")
        with self._lock:
            if self._state["state"] == "running":
                raise Busy("An import is already running; wait for it or stop it first.")
            self._cancel = False
            self._state = {"state": "running", "started": time.time(), "step": 0, "steps": len(s.plan) + 1, "text": "Starting", "name": form.name, "warnings": []}
        threading.Thread(target=self._work, args=(s, form, self._store(), self._limit()), name="result-layers-import", daemon=True).start()
        return self.state()

    def state(self) -> dict[str, Any]:
        with self._lock:
            s = dict(self._state)
        if s["state"] == "running":
            s["seconds"] = round(time.time() - s["started"], 1)
        return s

    def cancel(self) -> dict[str, Any]:
        with self._lock:
            self._cancel = True
            proc = self._proc
        if proc is not None:
            with contextlib.suppress(OSError):
                proc.kill()
        return self.state()

    # -------------------------------------------------------------------------------- the background work
    def _set(self, **kw: Any) -> None:
        with self._lock:
            self._state = {**self._state, **kw}

    def _call(self, argv: list[str], deadline: float) -> tuple[dict[str, Any], list[str]]:
        """One module command: (its result, its problem texts). Exit 0 and 1 (problems) count as an answer."""
        env = CLI.environment()
        with self._lock:
            if self._cancel:
                raise _Stop("cancelled")
            proc = procrun.start(argv, env=env, stdout=procrun.PIPE, stderr=procrun.PIPE)
            self._proc = proc
        try:
            out, err = proc.communicate(timeout=max(1.0, deadline - time.time()))
        except procrun.TimeoutExpired:
            proc.kill()
            proc.communicate()
            raise _Stop("timeout") from None
        finally:
            with self._lock:
                self._proc = None
        if self._cancel:
            raise _Stop("cancelled")
        try:
            doc = json.loads(out)
        except ValueError:
            doc = None
        result = doc.get("result") if isinstance(doc, dict) else None
        texts = [str(p.get("text", "")) for p in (doc.get("problems") or []) if isinstance(p, dict)] if isinstance(doc, dict) else []
        if proc.returncode not in (0, 1) or not isinstance(result, dict):
            lines = [x for x in err.decode("utf-8", "replace").splitlines() if x.strip()]
            raise StoreError(" ".join(t for t in texts if t) or f"The sensor_state module stopped with an error (code {proc.returncode}): {(lines or ['no message'])[-1][:300]}")
        return result, [t for t in texts if t]

    def _work(self, s: Scan, form: Form, root: Path, limit_s: float) -> None:
        deadline = time.time() + limit_s
        warnings: list[str] = []
        out: dict[str, Any]
        try:
            run_id = ""
            added = 0
            with tempfile.TemporaryDirectory(prefix="gtwb_import_") as tmp:
                for i, (chunk, keys) in enumerate(s.plan):
                    self._set(step=i, text=f"Adding recordings {i + 1} of {len(s.plan)} ({chunk.label})", warnings=warnings[:10])
                    f = Path(tmp) / f"recordings_{i}.txt"
                    f.write_text("\n".join(keys) + "\n", encoding="utf-8", newline="\n")
                    res, texts = self._call(CLI.command(ADD_RUN, *self._add_args(root, chunk, f, form, s.identity, s.limits)), deadline)
                    run_id = str(res.get("run_id") or run_id)
                    added += len(keys)
                    warnings += [t for t in texts if t not in warnings]
                if not run_id:
                    raise StoreError("The module returned no run; nothing was added.")
                self._set(step=len(s.plan), text="Matching at 0.5, 1, 2 and 4 m", warnings=warnings[:10])
                facts = CAT.default_version(root)                    # the scene facts the tool shows, not simply the newest ones
                res, texts = self._call(CLI.command(CLI.MATCH, *LK.store_args(root), f"--run={run_id}", *([f"--dataset-version={facts}"] if facts else []), "--workers=auto", "--json"), deadline)
            warnings += [t for t in texts if t not in warnings]
            sid = str(res.get("match_set_id") or "")
            failed: list[str] = []
            if sid:
                with contextlib.suppress(StoreError):
                    failed = [str(x) for x in R.manifest(root, "match", sid).get("failed_recordings") or []]
            linked = int(res.get("frames_linked") or 0)
            result = {"run_id": run_id, "match_set_id": sid, "name": form.name, "role": form.role, "recordings": added, "frames_linked": linked,
                      "frames_not_linked": int(res.get("frames_not_linked") or 0), "failed_recordings": len(failed), "status": res.get("status")}
            if failed:
                out = {"state": "incomplete", "result": result, "message": f"{len(failed)} recording(s) could not be matched, so the layer is not complete. Press Import again: only those are matched again."}
            elif res.get("status") == "matched" and not linked:
                out = {"state": "failed", "message": "No frame of the results links to a frame of the store by time, so nothing could be scored. Check the dataset version.", "result": result}
            else:
                out = {"state": "done", "result": result}
                self._finish(result, out)
        except _Stop as e:
            out = {"state": "cancelled" if str(e) == "cancelled" else "failed",
                   "message": "Stopped. What was already added stays in the store; press Import again to continue." if str(e) == "cancelled"
                   else "Stopped at the time limit. What was already added stays; press Import again to continue, or raise sensor_state.match_timeout_min in the settings."}
        except StoreError as e:
            out = {"state": "failed", "message": e.message}
        except Exception as e:                                       # a thread: the browser must learn that it ended
            out = {"state": "failed", "message": f"{type(e).__name__}: {e}"}
        with self._lock:
            self._state = {**self._state, **out, "warnings": warnings[:10], "step": self._state.get("steps", 0),
                           "seconds": round(time.time() - self._state["started"], 1)}

    def _finish(self, result: dict[str, Any], out: dict[str, Any]) -> None:
        if self._on_done is None:
            return
        try:
            self._on_done(result)
        except Exception as e:                                       # the layer is in the store; only its settings failed
            out["message"] = f"The results are imported, but the layer could not be set up ({type(e).__name__}: {e}). Reload the list of layers."

    @staticmethod
    def _add_args(root: Path, chunk: Chunk, recordings: Path, form: Form, ident: Identity, limits: dict[str, float]) -> list[str]:
        a = [*LK.store_args(root), "--reader=project_parquet", f"--data={chunk.path}", f"--recordings={recordings}", f"--run-name={form.name}",
             "--append=latest", "--json"]
        if ident.sha:
            a.append(f"--checkpoint-sha256={ident.sha}")
        if ident.config:
            a.append(f"--config-name={ident.config}")
        if ident.family:
            a.append(f"--model-family={ident.family}")
        if form.note:
            a.append(f"--change-note={form.note}")
        for k, v in sorted(limits.items()):
            a.append(f"--limit={k}={int(v) if k == 'max_boxes' else v!r}")
        return a


__all__ = ["Folders", "Form", "ImportJob", "find_chunks", "parse_form", "root_id", "scan"]
