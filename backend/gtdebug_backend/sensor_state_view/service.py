"""What the routes of the sensor state view answer (card S4.1). One ``View`` per server (``app.ext_state``)."""
from __future__ import annotations

import bisect
import threading
from collections import OrderedDict
from pathlib import Path
from typing import Any

from ..api.errors import BadRequest, NotFound
from ..guard.singleflight import SingleFlight
from . import catalog as C
from . import query as Q
from . import runs as RUNS
from . import scene as S
from .settings import value
from .state import EGO, StateReader

BUILD_HELP = ("Build a store with the module's command line: python -m sensor_state build --reader NAME --data <dataset folder> "
              "--out <store folder> (then python -m sensor_state list --store <store folder> --json shows the versions). "
              "Put the store folder and the dataset folder in the Sensor state settings of the player.")
ROUTE = "/api/x/sensor_state"
MAX_FRAME_CACHE = 512
LINK_MS = 50                    # a frame of a run and a stored frame are the same moment within this time
_flights = SingleFlight(timeout_s=120.0)


def settings_doc() -> dict[str, Any]:
    return {"enabled": bool(value("sensor_state.enabled")), "store_folder": str(value("sensor_state.store_folder") or ""),
            "dataset_folder": str(value("sensor_state.dataset_folder") or ""), "split": str(value("sensor_state.split") or ""),
            "cache_mb": int(value("sensor_state.cache_mb"))}


def enabled() -> bool:
    try:
        return bool(value("sensor_state.enabled"))
    except ImportError:
        return False


class View:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._versions = C.VersionCache()
        self._readers: OrderedDict[tuple[str, str], StateReader] = OrderedDict()
        self._frames: OrderedDict[tuple[str, str, str], dict[str, Any]] = OrderedDict()

    # ------------------------------------------------------------------------------------------------ folders
    def store_root(self) -> Path:
        folder = str(value("sensor_state.store_folder") or "").strip()
        if not folder:
            raise BadRequest("The sensor state store folder is not set. Enter it in the Sensor state settings of the player (the folder that contains "
                             "catalog/ and datasets/). " + BUILD_HELP, {"fix": "set sensor_state.store_folder"})
        p = Path(folder)
        if not p.is_dir():
            raise NotFound(f"The sensor state store folder {folder!r} does not exist here. Correct it in the Sensor state settings of the player. "
                           + BUILD_HELP, {"fix": "set sensor_state.store_folder"})
        return p

    def reader(self, version: str | None) -> StateReader:
        root = self.store_root()
        v = self._versions.get(root, version)
        key = (str(root), v.id)
        with self._lock:
            hit = self._readers.get(key)
            if hit is not None and hit.v is v:
                self._readers.move_to_end(key)
                return hit

        def build() -> StateReader:
            r = StateReader(v)
            with self._lock:
                self._readers[key] = r
                self._readers.move_to_end(key)
                while len(self._readers) > 3:
                    self._readers.popitem(last=False)
            # A replaced or evicted reader is only dropped, never closed here: a request may still be using it. DuckDB closes the
            # connection when the last user lets go of it.
            return r

        return _flights.do(("reader", *key, id(v)), build)

    # ------------------------------------------------------------------------------------------------ routes
    def status(self) -> dict[str, Any]:
        cfg = settings_doc()
        out: dict[str, Any] = {"settings": cfg, "help": BUILD_HELP, "route": ROUTE,
                               "integration": S.provider() is not None, "original_run": next(iter(RUNS.run_keys()), None)}
        try:
            root = self.store_root()
            entries = C.list_versions(root)
            if not entries:
                out["store"] = {"state": "empty", "message": "The store folder holds no finished dataset version yet. " + BUILD_HELP}
            else:
                v = self._versions.get(root, None)
                out["store"] = {"state": "ok", "versions": len(entries), "default_version": v.id, "complete": v.complete,
                                "problems": v.problems, "groups": sorted(v.groups)}
        except (BadRequest, NotFound) as e:
            out["store"] = {"state": "problem", "message": e.message}
        if not cfg["dataset_folder"].strip():
            out["dataset"] = {"state": "not_set", "message": "The original dataset folder is not set: the facts work on run bundles of the same recordings only."}
        elif S.provider() is None:
            out["dataset"] = {"state": "no_integration", "message": "No integration offers the original data of a dataset: the facts work on run bundles of the same recordings only."}
        elif not Path(cfg["dataset_folder"]).is_dir():
            out["dataset"] = {"state": "missing", "message": f"The dataset folder {cfg['dataset_folder']!r} does not exist here. Correct it in the Sensor state settings of the player."}
        else:
            out["dataset"] = {"state": "set", "message": "Offered as a read-only run; read when a frame is shown."}
        return out

    def versions(self) -> dict[str, Any]:
        root = self.store_root()
        entries = C.list_versions(root)
        rows = [C.version_summary(root, e) for e in entries]
        pick = next((r["id"] for r in reversed(rows) if r["complete"]), rows[-1]["id"] if rows else None)
        return {"versions": list(reversed(rows)), "default": pick}

    def recordings(self, version: str | None) -> dict[str, Any]:
        r = self.reader(version)
        return {"version": r.v.id, **r.recordings()}

    def columns(self, version: str | None) -> dict[str, Any]:
        r = self.reader(version)
        return {"version": r.v.id, "key": r.key, "columns": r.columns_doc(), "defaults": r.default_columns(),
                "groups": [{"group": g.name, "level": g.level, "rows": g.total_rows(), "complete": g.complete,
                            "not_computed": sorted(g.not_computed), "params": g.params, "columns": list(g.columns)}
                           for g in r.v.groups.values()],
                "problems": r.v.problems, "limits": {"max_rows": Q.MAX_LIMIT, "max_filters": Q.MAX_FILTERS, "ops": list(Q.OPS)}}

    def rows(self, q: dict) -> dict[str, Any]:
        r = self.reader(_q(q, "version") or None)
        filters = Q.parse_filters(_qs(q, "f"), r.types)
        cols = [c for c in _q(q, "cols").split(",") if c] or None
        offset, limit = Q.page(_q(q, "offset"), _q(q, "limit"))
        out = r.rows(cols, filters, _q(q, "sort") or None, _q(q, "dir") or None, offset, limit)
        out["version"] = r.v.id
        return out

    def values(self, q: dict) -> dict[str, Any]:
        r = self.reader(_q(q, "version") or None)
        return r.values(_q(q, "column"))

    def frame_facts(self, q: dict) -> dict[str, Any]:
        r = self.reader(_q(q, "version") or None)
        rk, fk = self._keys(q)
        out = {"version": r.v.id, "recording_key": rk, "frame_key": fk, **self._frame(r, rk, fk), **r.frame_facts(rk, fk)}
        return out

    def bundle(self, q: dict) -> dict[str, Any]:
        r = self.reader(_q(q, "version") or None)
        rk = _q(q, "recording_key")
        if not rk or len(rk) > 128:
            raise BadRequest("recording_key is required")
        out = r.recording_bundle(rk, [c for c in _q(q, "cols").split(",") if c])
        out["version"] = r.v.id
        return out

    def lookup(self, q: dict) -> dict[str, Any]:
        r = self.reader(_q(q, "version") or None)
        rk, fk, tid = _q(q, "recording_key") or None, _q(q, "frame_key") or None, q.get("track_id")
        if fk is None and rk and _q(q, "frame_time_ns"):
            try:
                tns = int(_q(q, "frame_time_ns"))
                tol = int(_q(q, "tolerance_ms") or 50) * 1_000_000
            except ValueError:
                raise BadRequest("frame_time_ns and tolerance_ms must be whole numbers") from None
            fk = r.find_frame(rk, tns, max(0, tol))["frame_key"]
        out = r.lookup(_q(q, "object_key") or None, rk, fk, _q(q, "track_id") if tid not in (None, "") else None)
        out["version"] = r.v.id
        return out

    def object(self, q: dict) -> dict[str, Any]:
        r = self.reader(_q(q, "version") or None)
        key = _q(q, "object_key")
        if not key:
            raise BadRequest("object_key is required")
        out = r.object_detail(key, _q(q, "recording_key") or None)
        out["version"] = r.v.id
        return out

    def _frame(self, r: StateReader, recording_key: str, frame_key: str) -> dict[str, Any]:
        k = (r.v.id, recording_key, frame_key)
        with self._lock:
            hit = self._frames.get(k)
            if hit is not None:
                self._frames.move_to_end(k)
                return hit
        info = r.frame(recording_key, frame_key)
        with self._lock:
            self._frames[k] = info
            while len(self._frames) > MAX_FRAME_CACHE:
                self._frames.popitem(last=False)
        return info

    def _keys(self, q: dict) -> tuple[str, str]:
        rk, fk = _q(q, "recording_key"), _q(q, "frame_key")
        if not rk or not fk:
            raise BadRequest("recording_key and frame_key are required")
        if len(rk) > 128 or len(fk) > 128:
            raise BadRequest("recording_key or frame_key is too long")
        return rk, fk

    # ------------------------------------------------------------------------------------------------ the link to a run
    def link(self, run: Any, seq: str, version: str | None) -> dict[str, Any]:
        """How a sequence of a run (bundle or original data) meets the store: the recording by its split hash, each frame by the
        nearest label time. ``ok`` False with the reason when it cannot be matched."""
        info = next((x for x in run.manifest.get("sequences") or [] if x.get("id") == seq), None)
        if info is None:
            raise NotFound(f"run {run.key!r}: unknown sequence {seq!r}")
        r = self.reader(version)
        out: dict[str, Any] = {"ok": False, "version": r.v.id, "run": run.key, "seq": seq, "recording_key": None, "tolerance_ms": LINK_MS}
        key = info.get("split_sha")
        if not key:
            return {**out, "reason": "This run does not say which recording of the dataset the sequence is (no split hash in its manifest), so stored "
                                     "facts cannot be matched. Runs captured or exported again carry it."}
        if key not in r.base.files:
            return {**out, "recording_key": key, "reason": "This recording is not in the sensor state store. Add it to the store (python -m sensor_state build "
                                                           "... --append), or choose the store that was built from this dataset."}
        rows = r.frames(key)
        times = [x["frame_time_ns"] for x in rows]
        frames = []
        for f in info.get("frames") or []:
            t = f.get("timestamp_ns")
            i = _nearest(times, int(t)) if isinstance(t, int) and times else None
            if i is not None and abs(times[i] - t) <= LINK_MS * 1_000_000:
                frames.append({"index": f["index"], "frame_key": rows[i]["frame_key"], "frame_index": rows[i].get("frame_index"),
                               "offset_ms": round((times[i] - t) / 1e6, 3)})
        path = next((g.params for g in r.v.groups.values() if "lane_rel" in g.columns), {})
        out.update(ok=bool(frames), recording_key=key, frames=frames, ego=[{k: x.get(k) for k in ("frame_index", "frame_time_ns", *EGO)} for x in rows],
                   lane={"width_m": path.get("lane_width_m"), "max_lanes": path.get("max_lanes"), "extend": _extension(path)})
        if not frames:
            out["reason"] = f"The recording is in the store, but no frame of this run is within {LINK_MS} ms of a stored frame."
        return out


def _extension(params: dict[str, Any]) -> dict[str, Any] | None:
    """The settings the store extended the driven path with, None when it did not (older stores, or switched off)."""
    out = {k: params.get(f"extend_{k}") for k in ("min_m", "max_m", "time_s", "turn_deg")}
    return {**out, "path_min_m": params.get("ego_min_length_m")} if any(out.values()) else None


def _nearest(times: list[int], t: int) -> int:
    """Index of the time nearest to ``t`` in an ascending list; the earlier one on a tie."""
    i = bisect.bisect_left(times, t)
    near = [j for j in (i - 1, i) if 0 <= j < len(times)]
    return min(near, key=lambda j: (abs(times[j] - t), times[j]))


def _q(q: dict, k: str) -> str:
    v = q.get(k)
    if isinstance(v, list):
        v = v[-1] if v else ""
    return "" if v is None else str(v)


def _qs(q: dict, k: str) -> list[str]:
    v = q.get(k)
    return [str(x) for x in v] if isinstance(v, list) else ([str(v)] if v not in (None, "") else [])
