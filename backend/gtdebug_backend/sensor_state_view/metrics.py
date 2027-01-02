"""Metrics for a selection (METRICS.md): what the ``metrics`` routes answer. The numbers come from the sensor_state module, started as its
own process (``metrics_cli``, ``metrics_run``); here a request is checked, translated into arguments and its answer kept.
"""
from __future__ import annotations

import os
import re
import tempfile
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

from ..api.errors import BadRequest, StoreError
from . import linked as LK
from . import metrics_cli as CLI
from . import query_files as FILES
from . import results as R
from . import sets as SETS
from .catalog import default_version, set_stamp
from .metrics_missing import MissingLabels
from .metrics_run import AnswerCache, Busy, Cancelled, Runner, parse_match
from .metrics_text import MAX_TEXT, condition_parts, is_select
from .settings import value

LISTS = ("misses", "false", "hits", "edge")
MAX_RUNS = 4          # as the module: one table with a row per model; lists and causes stay with one or two
FIELDS = {"text", "runs", "score", "distance", "any_class", "by", "list", "label_kind", "sensor_set", "client"}
_COLUMN = re.compile(r"^[A-Za-z_][A-Za-z0-9_]{0,63}$")
_CLIENT = re.compile(r"^[A-Za-z0-9_-]{1,64}$")
COLUMNS_SQL = ("SELECT table_name, column_name, data_type FROM information_schema.columns "
               "WHERE table_name IN ('label_v', 'box_v', 'frame_v', 'match_v') ORDER BY table_name, ordinal_position")


class DistanceMissing(StoreError):
    status = 409
    code = "distance_missing"


class NoResults(StoreError):
    status = 409
    code = "no_match_set"


def client_of(doc: dict[str, Any]) -> str:
    c = doc.get("client", "")
    if not isinstance(c, str) or not _CLIENT.match(c):
        raise BadRequest("client: the name of the asking browser tab is missing")
    return c


def _number(doc: dict[str, Any], key: str, lo: float, hi: float) -> float | None:
    v = doc.get(key)
    if v is None:
        return None
    if isinstance(v, bool) or not isinstance(v, int | float) or not lo <= v <= hi:
        raise BadRequest(f"{key} is a number from {lo:g} to {hi:g}")
    return float(v)


def _range_args(doc: Any) -> list[str]:
    """An evaluation range {all_m, by_class, grid?} as arguments."""
    by_class = doc.get("by_class", {}) if isinstance(doc, dict) else None
    if not isinstance(by_class, dict) or len(by_class) > 200 or not all(0 < len(c.strip()) <= 100 and c.isprintable() for c in by_class):
        raise BadRequest("evaluation_range: {all_m, by_class} with metres")
    everything = {"all_m": doc.get("all_m"), **{f"class {c}": v for c, v in by_class.items()}}
    metres = {k: _number(everything, k, 0.001, 1e6) for k in everything}
    if None in metres.values():
        raise BadRequest("evaluation_range: {all_m, by_class} with metres")
    return [f"--evaluation-range={metres['all_m']!r}", *(f"--evaluation-range={c}={metres[f'class {c}']!r}" for c in by_class), *_grid_args(doc.get("grid"))]


def _grid_args(grid: Any) -> list[str]:
    if grid is None:
        return []
    sides = [_number(grid, k, -1e6, 1e6) for k in ("x_min", "x_max", "y_min", "y_max")] if isinstance(grid, dict) else [None]
    if None in sides:
        raise BadRequest("evaluation_range.grid: {x_min, x_max, y_min, y_max} with metres")
    return ["--evaluation-grid", *(repr(v) for v in sides if v is not None), *(["--grid-cuts-boxes"] if grid.get("boxes") is True else [])]


class Request:
    """A checked request. ``args`` are its command line arguments (without the text of a complete SELECT, which goes into a file). ``most``: how many
    runs may be given; what compares two (``why``) keeps two."""

    def __init__(self, doc: dict[str, Any], root: Path, most: int = 2) -> None:
        extra = set(doc) - FIELDS
        if extra:
            raise BadRequest(f"unknown field {sorted(extra)[0]!r}")
        text = doc.get("text", "")
        if not isinstance(text, str) or len(text) > MAX_TEXT or "\0" in text:
            raise BadRequest(f"the query is a text of at most {MAX_TEXT} characters")
        self.text = text.replace("\r\n", "\n").strip()
        self.client = client_of(doc)
        self.select = is_select(self.text)
        runs = doc.get("runs")
        sets = {r["match_set_id"]: r for r in R.overview(root)["match_sets"]}
        self.runs: list[str]
        if self.select and not sets and (runs is None or runs == []):
            self.runs = []                       # a complete SELECT on facts needs no run: the module runs it on the facts alone
        else:
            if not isinstance(runs, list) or not 1 <= len(runs) <= most or not all(isinstance(r, str) for r in runs) or len(set(runs)) != len(runs):
                raise BadRequest("runs: one match set, or two different ones to compare" if most == 2 else f"runs: 1 to {most} different match sets")
            if not sets:
                raise NoResults("This store has no matched run yet, so there is nothing to score. A complete SELECT on facts "
                                "(for example the stats_ queries) runs without one.")
            for r in runs:
                if r not in sets:
                    raise BadRequest("this match set is not in the store any more; load the list of runs again")
            self.runs = runs[:1] if self.select else runs
        self.rows = [sets[r] for r in self.runs]
        self.score = _number(doc, "score", 0.0, 1.0)
        self.distance = _number(doc, "distance", 0.05, 100.0) or 2.0
        self.any_class = doc.get("any_class", False) is True
        self.by = doc.get("by") or ""
        self.list = doc.get("list") or ""
        self.kind = doc.get("label_kind") or ""
        self.sensor_set = SETS.check_name(doc["sensor_set"]) if doc.get("sensor_set") else ""      # "" = the set of the run itself
        if not isinstance(self.by, str) or (self.by and not _COLUMN.match(self.by)):
            raise BadRequest("by: the name of one fact")
        if self.list and self.list not in LISTS:
            raise BadRequest(f"list: one of {', '.join(LISTS)}")
        if self.list and len(self.runs) > 2:
            raise BadRequest("A list shows one model, or two that are compared. Open one of the models against the first one to see its list.")
        if not isinstance(self.kind, str) or not re.fullmatch(r"[A-Za-z0-9_ -]{0,40}", self.kind):
            raise BadRequest("label_kind: not a kind of label")
        self._check_match()

    def _check_match(self) -> None:
        """A limit or a distance the stored matches cannot answer. Three or more runs: the refusal names all of them, so that one repair is enough."""
        if self.score is not None:
            high = [(r["lowest_score"], r["run_name"]) for r in self.rows if r.get("lowest_score") is not None and self.score < r["lowest_score"] - 1e-12]
            if high:
                low, name = max(high) if len(self.rows) > 2 else high[0]
                raise BadRequest(f"{name} stored no boxes with a score under {low:g}, so a lower limit would show nothing new. The lowest "
                                 f"useful limit is {low:g}.", {"lowest_score": low})
        have = [r.get("distances") or [] for r in self.rows]
        lacking = [] if self.any_class else [i for i, ds in enumerate(have) if ds and not any(abs(self.distance - d) < 1e-9 for d in ds)]
        if not lacking:
            return
        if len(self.rows) > 2:
            shared = [d for d in have[lacking[0]] if all(not ds or d in ds for ds in have)]
            raise DistanceMissing(f"{' and '.join(self.rows[i]['run_name'] for i in lacking)} {'was' if len(lacking) == 1 else 'were'} not matched with {self.distance:g} m. "
                                  "Match again with this distance; the match sets you have stay.",
                                  {"match": [{"index": i, "match_set_id": self.rows[i]["match_set_id"]} for i in lacking], "distances": shared})
        r, ds = self.rows[lacking[0]], have[lacking[0]]
        raise DistanceMissing(f"{r['run_name']} was not matched with {self.distance:g} m (it has {', '.join(f'{d:g}' for d in ds)} m). Match it "
                              "again with this distance; the match set you have stays.", {"match_set_id": r["match_set_id"], "distances": ds})

    def key(self, root: Path) -> tuple:
        return (str(root), set_stamp(root), tuple(self.runs), self.text, self.score, self.distance, self.any_class, self.by, self.list, self.kind, self.sensor_set)

    def args(self, root: Path) -> list[str]:
        a = [*LK.store_args(root), *(f"--run={r}" for r in self.runs), f"--distance={self.distance!r}", "--json"]
        if self.score is not None:
            a.append(f"--score={self.score!r}")
        if self.any_class:
            a.append("--any-class")
        if self.sensor_set:
            a.append(f"--sensor-set={self.sensor_set}")
        if self.select:
            return a
        if self.text:
            a += [f"--where={p}" for p in condition_parts(self.text)]        # one argument each: a text that starts with "-" is no option
        if self.kind:
            a.append(f"--where=label_kind = '{self.kind}'")
        if self.list:
            return [*a, f"--list={self.list}"]
        if self.by:
            a.append(f"--by={self.by}")
        return a if self.any_class or len(self.runs) > 2 else [*a, "--relax"]


class Metrics:
    def __init__(self, root: Callable[[], Path]) -> None:
        self._root = root
        self._runner = Runner()
        self._cache = AnswerCache()
        self.match = MatchJob()
        self.missing_labels = MissingLabels(root, self._runner, self._cache)

    # ------------------------------------------------------------------------------------------------ what there is
    def overview(self) -> dict[str, Any]:
        root = self._root()
        out = {**R.overview(root), "module": True, "timeout_s": int(value("sensor_state.metrics_timeout_s"))}
        try:
            CLI.module_source()
        except CLI.ModuleMissing as e:
            out.update(module=False, module_message=e.message)
        return out

    def columns(self, doc: dict[str, Any]) -> dict[str, Any]:
        """The facts a condition may use: the columns of the module's own views, and which of them boxes have too."""
        got = self.run({"text": COLUMNS_SQL, "runs": doc.get("runs"), "client": client_of(doc)})["answer"]["table"]["rows"]
        views: dict[str, dict[str, str]] = {}
        for view, name, typ in got:
            views.setdefault(view, {})[name] = typ
        label, both, frame = (views.get(v, {}) for v in ("label_v", "box_v", "frame_v"))
        return {"columns": [{"name": n, "type": t, "of": "scene" if n in frame else "both" if n in both else "label"} for n, t in label.items()],
                "pairs": list(views.get("match_v", {}))}

    # ------------------------------------------------------------------------------------------------ calculate
    def run(self, doc: dict[str, Any]) -> dict[str, Any]:
        root = self._root()
        q = Request(doc, root, MAX_RUNS)
        key = q.key(root)
        hit = self._cache.get(key)
        if hit is not None:
            return {**hit, "cached": True}
        timeout = float(value("sensor_state.metrics_timeout_s"))
        began = time.monotonic()
        if q.select:
            with tempfile.TemporaryDirectory(prefix="gtwb_query_") as tmp:
                f = Path(tmp) / "query.sql"
                f.write_text(q.text + "\n", encoding="utf-8", newline="\n")
                got = self._start(q, key, [*q.args(root), f"--file={f}"], timeout)
        else:
            got = self._start(q, key, q.args(root), timeout)
        if "answer" in got:                                       # somebody else calculated the same while this one waited
            return {**got, "cached": True}
        out = {"answer": got, "seconds": round(time.monotonic() - began, 2), "cached": False,
               "synthetic": [r["run_name"] for r in q.rows if r["synthetic"]]}
        self._cache.put(key, out)
        return out

    def _start(self, q: Request, key: tuple, args: list[str], timeout: float) -> Any:
        return self._runner.run(q.client, CLI.command(CLI.METRICS, *args), timeout, done=lambda: self._cache.get(key))

    def weakspots(self, doc: dict[str, Any]) -> dict[str, Any]:
        from . import metrics_weak
        return metrics_weak.run(self, doc)

    def why(self, doc: dict[str, Any]) -> dict[str, Any]:
        from . import metrics_why
        return metrics_why.run(self, doc)

    def turning(self, doc: dict[str, Any]) -> dict[str, Any]:
        from . import metrics_turning
        return metrics_turning.run(self, doc)

    def scenarios(self, doc: dict[str, Any]) -> dict[str, Any]:
        from . import metrics_scenarios
        return metrics_scenarios.run(self, doc)

    def gt_quality(self, doc: dict[str, Any]) -> dict[str, Any]:
        from . import metrics_gt_quality
        return metrics_gt_quality.run(self, doc)

    def gt_quality_key(self) -> tuple:
        from . import metrics_gt_quality
        return metrics_gt_quality.key(self)

    def report(self, doc: dict[str, Any]) -> dict[str, Any]:
        from . import metrics_report
        return metrics_report.run(self, doc)

    def cancel(self, doc: dict[str, Any]) -> dict[str, Any]:
        return {"cancelled": self._runner.cancel(client_of(doc))}

    def box(self, run_id: str, recording_key: str, prediction_key: str) -> dict[str, Any]:
        if not all(0 < len(x) <= 128 for x in (run_id, recording_key, prediction_key)):
            raise BadRequest("run_id, recording_key and prediction_key are required")
        return R.box(self._root(), run_id, recording_key, prediction_key)

    # ------------------------------------------------------------------------------------------------ match again
    def match_again(self, doc: dict[str, Any]) -> dict[str, Any]:
        """Match a run with the four distances. Adds a match set to the store; nothing in it is changed or deleted. ``evaluation_range`` (m): noted for
        the run, and what lies farther away counts nowhere. ``to_compare`` true: the match set once more within ``evaluation_range`` ({all_m, by_class, grid?}, from
        the refusal ``ranges_differ``), only for the comparison; the run keeps its own range and numbers."""
        root = self._root()
        if doc.get("to_compare") is True:
            R.manifest(root, "match", str(doc.get("match_set_id")))
            args = [*LK.store_args(root), f"--to-compare={doc['match_set_id']}", "--json", *_range_args(doc.get("evaluation_range"))]
            return self.match.start(args, "", 60.0 * float(value("sensor_state.match_timeout_min")))
        ms, run = doc.get("match_set_id"), doc.get("run_id")
        metres = _number(doc, "evaluation_range", 1.0, 1000.0)
        if isinstance(ms, str):
            m = R.manifest(root, "match", ms)
            run, version, rules = str(m.get("run_id")), str(m.get("dataset_version")), R.rules_with(m)
        elif isinstance(run, str):
            version, rules = default_version(root) or "", ""      # the scene facts the tool shows; the newest ones may not be complete
        else:
            raise BadRequest("match_set_id or run_id is required")
        low = R.lowest_score(R.manifest(root, "run", run))
        args = [*LK.store_args(root), f"--run={run}", "--json", *([f"--dataset-version={version}"] if version else []), *([f"--path-score-min={low!r}"] if low is not None else []),
                *([f"--evaluation-range={metres!r}"] if metres is not None else [])]
        return self.match.start(args, rules, 60.0 * float(value("sensor_state.match_timeout_min")))


class MatchJob:
    """One matching at a time, in the background (a large store takes minutes); the browser asks for its state."""

    def __init__(self) -> None:
        self._runner = Runner()
        self._lock = threading.Lock()
        self._state: dict[str, Any] = {"state": "idle"}

    def state(self) -> dict[str, Any]:
        with self._lock:
            s = dict(self._state)
        if s["state"] == "running":
            s["seconds"] = round(time.time() - s["started"], 1)
        return s

    def cancel(self) -> dict[str, Any]:
        self._runner.cancel("match")
        return self.state()

    def start(self, args: list[str], rules: str, timeout: float) -> dict[str, Any]:
        CLI.module_source()                                       # refused here, not in the background
        with self._lock:
            if self._state["state"] == "running":
                raise Busy("A matching is already running; wait for it or stop it first.")
            self._state = {"state": "running", "started": time.time()}
        threading.Thread(target=self._work, args=(args, rules, timeout), name="sensor-state-match", daemon=True).start()
        return self.state()

    def _work(self, args: list[str], rules: str, timeout: float) -> None:
        out: dict[str, Any]
        try:
            with tempfile.TemporaryDirectory(prefix="gtwb_match_") as tmp:
                if rules:
                    f = os.path.join(tmp, "rules.toml")
                    Path(f).write_text(rules, encoding="utf-8", newline="\n")
                    args = [*args, f"--rules={f}"]
                got = self._runner.run("match", CLI.command(CLI.MATCH, *args), timeout, read=parse_match)
            out = {"state": "done", "match_set_id": got.get("match_set_id"), **({"note": got["note"]} if got.get("note") else {})}
        except Cancelled:
            out = {"state": "cancelled", "message": "Stopped. The store is as it was."}
        except StoreError as e:
            out = {"state": "failed", "message": e.message.replace("sensor_state.metrics_timeout_s", "sensor_state.match_timeout_min")}
        except Exception as e:                                    # a thread: the browser must learn that it ended
            out = {"state": "failed", "message": f"{type(e).__name__}: {e}"}
        with self._lock:
            self._state = {**out, "seconds": round(time.time() - self._state["started"], 1)}


def queries() -> dict[str, Any]:
    return FILES.listing()


def save_query(doc: dict[str, Any]) -> dict[str, Any]:
    return FILES.save(doc)
