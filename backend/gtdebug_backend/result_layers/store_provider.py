"""Result layers out of the sensor state store. Read only, with the reader, the path check and the version cache of ``sensor_state_view``.

A layer is one match set of a run family on the dataset version the player shows: of the newest run that covers the recording, its newest one. Pairs and support come from the stored rows of ``match``;
nothing is matched or scored here. Frames whose boxes do not fit the cap are given as not evaluated, so that no miss is invented.
"""
from __future__ import annotations

import math
import re
import threading
from collections import OrderedDict
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from ..api.errors import BadRequest, NotFound
from ..guard.singleflight import SingleFlight
from ..resources.registry import MappingCache
from ..sensor_state_view import results as R
from ..sensor_state_view.catalog import ID_RE, _file_entries, _stamp
from ..sensor_state_view.metrics import DistanceMissing
from ..sensor_state_view.safepath import inside
from ..sensor_state_view.service import View
from ..sensor_state_view.state import StateReader
from . import merge
from .labels import NOTHING, notes_of
from .port import BOX_COLUMNS, MAX_LAYERS, LayerInfo, LayerRecording, Merged

MAX_BOXES = 120_000            # of all chosen layers together (60 frames x 8 layers x 224 boxes fit)
CACHE = 4
_KEY = re.compile(r"^[A-Za-z0-9_.:-]{1,128}$")
_flights = SingleFlight(timeout_s=120.0)
_LINKED = "recording_key = ? AND frame_key IS NOT NULL AND link_status <> 'no_frame'"
_BOX_SQL = f"""
SELECT f.frame_key, p.prediction_key, p.pred_class, p.score, p.pred_x_m, p.pred_y_m, p.pred_z_m, p.pred_length_m, p.pred_width_m, p.pred_height_m,
       p.pred_yaw_deg, p.pred_track_id, m.object_key, m.result
FROM read_parquet(?) p
JOIN (SELECT frame_key, prediction_time_ns FROM read_parquet(?) WHERE {_LINKED}) f ON f.prediction_time_ns = p.prediction_time_ns
LEFT JOIN (SELECT prediction_key, object_key, result FROM read_parquet(?) WHERE rule_id = ? AND recording_key = ? AND prediction_key IS NOT NULL) m
       ON m.prediction_key = p.prediction_key
WHERE p.recording_key = ? AND f.frame_key IN (SELECT unnest(?::VARCHAR[]))
ORDER BY p.prediction_time_ns, p.pred_index
"""


def _m(v: float | None) -> float:
    """Metres with a millimetre, so that the answer stays small."""
    return round(v, 3) if v is not None and math.isfinite(v) else 0.0


def model_key(run: dict[str, Any]) -> str:
    """The identity of the model behind a run manifest (with ``id``): checkpoint and config, or the run family where no checkpoint is known."""
    sha, config = str(run.get("checkpoint_sha256") or ""), re.sub(r"[^A-Za-z0-9_.-]", "_", str(run.get("config_name") or ""))[:60]
    return f"ckpt:{sha[:64]}:{config}" if sha else f"family:{run.get('run_family_id') or run['id']}"


def family_of(run: dict[str, Any]) -> str:
    """The identity of a layer over time: a run that grows gets a new id, its family stays; other limits make another family."""
    return str(run.get("run_family_id") or run["id"])


def release_limits(run: dict[str, Any], match: dict[str, Any]) -> tuple[float, float, dict[str, float]]:
    """(lowest score stored, score limit of the strict rule, its limits per class) of a match set that has a rule with the same class."""
    rules = {k: r for k, r in (match.get("rules") or {}).items() if isinstance(r, dict) and r.get("same_class")}
    floor = R.lowest_score(run) or 0.0
    strict = rules.get("strict") or rules[sorted(rules)[0]]
    return floor, max(floor, float(strict.get("score_min") or 0.0)), {str(c): max(floor, float(v)) for c, v in (strict.get("by_class") or {}).items()}


def store_models(root: Path) -> list[tuple[str, str]]:
    """(model key, run name) of every readable run of the store, oldest first, each model once."""
    out: dict[str, str] = {}
    for e in R._entries(root, "run"):
        try:
            run = R.brief(root, e, "run")
        except (BadRequest, NotFound):
            continue                              # one damaged run hides only itself
        out.setdefault(model_key(run), str(run.get("run_name") or run["id"][:12]))
    return list(out.items())


NOT_JUDGED = {"not_supported": 1, "ignored": 2, "outside_range": 3}   # LayerRecording.label_why


class StoreLayers:
    """``ResultLayerProvider`` over the store folder of the settings. One per server; safe from several threads."""

    def __init__(self, view: View) -> None:
        self._view = view
        self._lock = threading.RLock()
        self._cache: OrderedDict[tuple, Merged] = OrderedDict()
        self._reg = MappingCache("result_layers.merged", self._cache, max_items=CACHE, lock=self._lock)
        self._known: tuple[tuple, list[tuple[str, str]]] | None = None
        self._noted: tuple[tuple, dict[str, dict[str, Any]]] | None = None

    # ------------------------------------------------------------------------------------------------ which layers there are
    def layers(self, recording_key: str) -> tuple[str, list[LayerInfo]]:
        rk = self._recording_key(recording_key)
        reader = self._view.reader(None)
        out = [self._info(reader, run, match, rk) for run, match in self._sets(reader, rk)]
        return reader.v.id, [x for x in out if x is not None]

    def models(self) -> list[tuple[str, str]]:
        """(model key, run name) of every run in the store, oldest first. A colour is proposed over this list, so that it is the same on every recording."""
        root = self._view.reader(None).v.root
        key = (str(root), _stamp(root))
        with self._lock:
            if self._known is not None and self._known[0] == key:
                return self._known[1]
        got = store_models(root)
        with self._lock:
            self._known = (key, got)
        return got

    def _said(self, root: Path) -> dict[str, dict[str, Any]]:
        """run id -> what is noted about it beside the run (``labels.py``)."""
        key = (str(root), _stamp(root))
        with self._lock:
            if self._noted is not None and self._noted[0] == key:
                return self._noted[1]
        got = notes_of(root)
        with self._lock:
            self._noted = (key, got)
        return got

    @staticmethod
    def _recording_key(text: str) -> str:
        if not isinstance(text, str) or not _KEY.match(text):
            raise BadRequest("recording_key: the key of one recording")
        return text

    def _sets(self, reader: StateReader, rk: str) -> list[tuple[dict[str, Any], dict[str, Any]]]:
        """(run manifest, match manifest) of every run family that covers the recording, oldest family first: the newest run of the family that covers
        it, and of that run the newest match set. Matching an older run again therefore never hides the recordings or boxes of a later one."""
        root = reader.v.root
        catalog = R._catalog(root)
        runs = {e["id"]: e for e in R._entries(root, "run", catalog)}
        age = {rid: n for n, rid in enumerate(runs)}
        newest: dict[str, tuple[dict[str, Any], dict[str, Any]]] = {}
        for e in R._entries(root, "match", catalog):
            if e.get("dataset_version") != reader.v.id:
                continue
            try:
                match = self._cut(root, e, "match", rk)
                run_id = str(match.get("run_id") or "")
                if run_id not in runs or not (self._files(root, match, "run_frame", rk) and self._files(root, match, "match", rk)):
                    continue
                run = self._cut(root, runs[run_id], "run", rk)
                if not self._files(root, run, "prediction", rk):
                    continue
            except (BadRequest, NotFound):
                continue                          # one damaged run hides only itself
            before = newest.get(family_of(run))
            if before is None or age.get(run_id, -1) >= age.get(before[0]["id"], -1):
                newest[family_of(run)] = (run, match)                           # takes the place, the order stays
        return list(newest.values())

    @staticmethod
    def _cut(root: Path, e: dict[str, Any], kind: str, rk: str) -> dict[str, Any]:
        """The manifest of a catalog entry with the files of one recording only (it is not read again for the next recording)."""
        files = {table: {"files": [{"recording_key": k, "file": p.file, "rows": p.rows} for k in ("", rk) for p in recs.get(k, [])]}
                 for table, recs in R.parts(root, e, kind).items()}
        return {**R.brief(root, e, kind), "files": files}

    @staticmethod
    def _files(root: Path, manifest: dict[str, Any], table: str, rk: str) -> list[str]:
        files = manifest.get("files")
        entry = files.get(table) if isinstance(files, dict) else None
        paths = [inside(root, rel) for k, rel, _ in _file_entries(entry or {}) if k in ("", rk)]
        return [p.as_posix() for p in paths if p.is_file()]

    def _info(self, reader: StateReader, run: dict[str, Any], match: dict[str, Any], rk: str) -> LayerInfo | None:
        from .catalogue import meta_of  # here: the catalogue reads through this module
        if not R.distances(match):
            return None
        floor, base, by_class = release_limits(run, match)
        limits = {k: v for k, v in (run.get("limits") or {}).items() if v is not None}
        release: float | dict[str, float] = {**dict.fromkeys(limits.get("classes") or [], base), **by_class} if by_class else base
        n = self._sql(reader, f"SELECT count(*) FROM read_parquet(?) WHERE {_LINKED}", [self._files(reader.v.root, match, "run_frame", rk), rk])[0][0]
        return LayerInfo(match["id"], run["id"], str(run.get("run_name") or run["id"][:12]), model_key(run), floor, release, tuple(R.distances(match)), limits,
                         int(n), run.get("source_kind") == "synthetic", {**meta_of(run), **self._said(reader.v.root).get(run["id"], NOTHING)},
                         family_of(run), base, match["evaluation_range"] if isinstance(match.get("evaluation_range"), dict) else None)

    @staticmethod
    def _sql(reader: StateReader, sql: str, params: list[Any]) -> list[tuple]:
        """Rows of a query on the reader's connection, which may read the store folder and nothing else."""
        import duckdb
        cur = reader.con.cursor()
        try:
            return cur.execute(sql, params).fetchall()
        except duckdb.Error as e:
            raise BadRequest(f"the results in the store cannot be read: {str(e).splitlines()[0][:200]}") from e
        finally:
            cur.close()

    # ------------------------------------------------------------------------------------------------ one recording
    def recording(self, recording_key: str, layer_ids: Sequence[str], distance_m: float) -> Merged:
        rk, ids, d = self._recording_key(recording_key), list(layer_ids), float(distance_m)
        if not 1 <= len(ids) <= MAX_LAYERS or len(set(ids)) != len(ids) or not all(isinstance(i, str) and ID_RE.match(i) for i in ids):
            raise BadRequest(f"layers: 1 to {MAX_LAYERS} different layers, by their id")
        if not (math.isfinite(d) and 0.05 <= d <= 100):
            raise BadRequest("distance is a number from 0.05 to 100 (metres)")
        reader = self._view.reader(None)
        key = (str(reader.v.root), reader.v.id, _stamp(reader.v.root), rk, tuple(ids), d)
        with self._lock:
            hit = self._cache.get(key)
            self._reg.touch(hit is not None)
            if hit is not None:
                self._cache.move_to_end(key)
                return hit
        got = _flights.do(("layers", *key), lambda: self._read(reader, rk, ids, d))
        with self._lock:
            self._cache[key] = got
        self._reg.added(key)
        return got

    def _read(self, reader: StateReader, rk: str, ids: list[str], distance: float) -> Merged:
        root = reader.v.root
        have = {m["id"]: (r, m) for r, m in self._sets(reader, rk)}
        for i in ids:
            if i not in have:
                raise NotFound("a chosen model result does not cover this recording, or a newer one took its place; load the list again")
        rules = {i: self._rule(*have[i], distance) for i in ids}
        frames = [{"frame_key": f["frame_key"], "index": f.get("frame_index"), "time_ns": f["frame_time_ns"]} for f in reader.frames(rk)]
        at = {f["frame_key"]: i for i, f in enumerate(frames)}
        labels = self._labels(reader, rk, at)
        label_at = {k: i for i, k in enumerate(labels["object_key"])}

        evaluated = {i: [0] * len(frames) for i in ids}
        sizes = [0] * len(frames)
        unlabelled: set[int] = set()                      # frames without labels in a recording that has some: nothing to judge there
        for i in ids:
            for fk, status, n in self._sql(reader, f"SELECT frame_key, link_status, n_predictions FROM read_parquet(?) WHERE {_LINKED}",
                                           [self._files(root, have[i][1], "run_frame", rk), rk]):
                if fk not in at:
                    continue
                evaluated[i][at[fk]] = 1
                sizes[at[fk]] += int(n or 0)
                if status == "not_labelled" and label_at:
                    unlabelled.add(at[fk])
        total, cut = 0, len(frames)
        for k, n in enumerate(sizes):
            total += n
            if total > MAX_BOXES:
                cut = k
                break
        wanted = [f["frame_key"] for f in frames[:cut]]

        layers: dict[str, LayerRecording] = {}
        for i in ids:
            run, match = have[i]
            matched = self._files(root, match, "match", rk)
            supported, why = [1] * len(label_at), [0] * len(label_at)
            for ok, said in self._sql(reader, "SELECT object_key, result FROM read_parquet(?) WHERE rule_id = ? AND recording_key = ? AND result IN ('not_supported', 'ignored', 'outside_range') "
                                           "AND object_key IS NOT NULL", [matched, rules[i], rk]):
                if ok in label_at:
                    supported[label_at[ok]], why[label_at[ok]] = 0, NOT_JUDGED[said]
            rec = layers[i] = LayerRecording([e if k < cut else 0 for k, e in enumerate(evaluated[i])], supported, why)
            cols: list[list[Any]] = [rec.boxes[c] for c in BOX_COLUMNS]
            for fk, pk, cls, score, x, y, z, length, width, height, yaw, track, ok, result in self._sql(
                    reader, _BOX_SQL, [self._files(root, run, "prediction", rk), self._files(root, match, "run_frame", rk), rk, matched, rules[i], rk, rk, wanted]):
                if fk not in at or None in (score, x, y):
                    continue
                fits = result not in ("not_supported", "ignored", "outside_range") and at[fk] not in unlabelled
                row = (pk, at[fk], cls, score, _m(x), _m(y), _m(z), _m(length), _m(width), _m(height), round(math.radians(yaw or 0.0), 5), track,
                       label_at.get(ok, -1), 1 if fits else 0)
                for col, v in zip(cols, row, strict=True):
                    col.append(v)
        self._cluster(list(layers.values()), distance)
        return Merged(frames, labels, layers, cut < len(frames))

    @staticmethod
    def _cluster(layers: list[LayerRecording], distance: float) -> None:
        cols = [[v for rec in layers for v in rec.boxes[c]] for c in ("frame", "class", "score", "x", "y")]
        who = [n for n, rec in enumerate(layers) for _ in rec.boxes["key"]]
        got = merge.clusters(cols[0], cols[1], cols[2], cols[3], cols[4], who, distance)
        start = 0
        for rec in layers:
            n = len(rec.boxes["key"])
            rec.boxes["cluster"] = got[start:start + n]
            start += n

    @staticmethod
    def _rule(run: dict[str, Any], match: dict[str, Any], distance: float) -> str:
        """A rule of the match set with this distance and the same class. All such rules have the same pairs: only their score limits differ."""
        for rid, r in sorted((match.get("rules") or {}).items()):
            if isinstance(r, dict) and r.get("same_class") and abs(float(r.get("distance_m") or 0) - distance) < 1e-9:
                return rid
        have = R.distances(match)
        raise DistanceMissing(f"{run.get('run_name') or run['id'][:12]} was not matched with {distance:g} m (it has {', '.join(f'{d:g}' for d in have)} m). "
                              "Match it again with this distance in Query & Cohorts, or choose another distance.", {"match_set_id": match["id"], "distances": have})

    def _labels(self, reader: StateReader, rk: str, at: dict[str, int]) -> dict[str, list[Any]]:
        """The labels of the recording, frame by frame, with their boxes (axes and units as the boxes of the layers)."""
        g = reader.base
        track, kind = ("track_id" if "track_id" in g.columns else "NULL"), ("kind" if "kind" in g.columns else "'object'")
        files = reader._files(g, rk)
        rows = self._sql(reader, f"SELECT object_key, frame_key, class, {track}, {kind}, x_m, y_m, z_m, length_m, width_m, height_m, yaw_deg "
                                 "FROM read_parquet(?, union_by_name = true) WHERE recording_key = ?", [files, rk]) if files else []
        rows = sorted((r for r in rows if r[1] in at), key=lambda r: (at[r[1]], r[0]))
        out = {"object_key": [r[0] for r in rows], "frame": [at[r[1]] for r in rows], "class": [r[2] for r in rows], "track": [r[3] for r in rows],
               "ignore": [0 if r[4] == "object" else 1 for r in rows]}
        for n, c in enumerate(("x", "y", "z", "l", "w", "h"), start=5):
            out[c] = [_m(r[n]) for r in rows]
        return {**out, "yaw": [round(math.radians(r[11] or 0.0), 5) for r in rows]}
