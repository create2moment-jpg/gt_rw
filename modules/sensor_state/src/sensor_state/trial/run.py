"""The steps of the trial (README of the trial folder): doctor, build on N recordings, validate, add-run and match (when predictions
are given), metrics with a few named filters, and one report. Every step is a call of the commands of :mod:`sensor_state.app`;
nothing here knows a dataset. The state is a small file in the work folder: a step that finished with the same inputs is not done
again, and a stopped step (a build) continues where it stopped because the commands do. Only the work folder is written."""

from __future__ import annotations

import hashlib
import json
import os
import platform
import shutil
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

import duckdb
import numpy
import pyarrow

from sensor_state import __version__, app
from sensor_state.core.errors import EXIT_PROBLEMS, Problem, Result, SensorStateError, UsageError
from sensor_state.runtime import resources
from sensor_state.store import open_existing, read_unit
from sensor_state.trial import report as rep

REPORT_VERSION = "1"
STEPS = ("doctor", "build", "validate", "run", "metrics", "report")
DEFAULT_FILTERS = ("highway", "my_lane", "in_our_way", "near", "night", "rain")
FACT_COLUMNS = ("class", "road_place", "lane_rel", "in_ego_path", "camera_visibility", "direction")
GB = 1 << 30


def _dir_bytes(path: Path) -> int:
    return sum(f.stat().st_size for f in path.rglob("*") if f.is_file()) if path.is_dir() else 0


def _load(p: Path) -> dict[str, Any]:
    try:
        return json.loads(p.read_text(encoding="utf-8")) if p.is_file() else {}
    except (OSError, ValueError):
        return {}


def _key(*parts: Any) -> str:
    return hashlib.sha256(json.dumps(parts, sort_keys=True, default=str).encode()).hexdigest()[:16]


class Trial:
    def __init__(self, work: str, **kw: Any) -> None:
        self.kw = kw
        self.work = Path(work).resolve()
        self.work.mkdir(parents=True, exist_ok=True)
        self.store = str(self.work / "store")
        self.state_file = self.work / "state.json"
        self.state: dict[str, Any] = _load(self.state_file)
        self.forbidden = [str(self.work), str(self.work.parent), kw.get("data") or "", kw.get("predictions") or "", os.path.expanduser("~")]
        self.problems: list[dict[str, Any]] = []

    # ------------------------------------------------------------------------------------------------ state
    def save(self) -> None:
        self.state_file.write_text(json.dumps(self.state, sort_keys=True, indent=1), encoding="utf-8")

    def due(self, step: str, key: str, only: str | None) -> bool:
        if only is not None and only != step:
            return False
        s = self.state.get(step)
        return only == step or not (s and s.get("key") == key and s.get("status") in ("done", "problems"))

    def finish(self, step: str, key: str, status: str, data: dict[str, Any], note: str = "") -> None:
        self.state[step] = {"key": key, "status": status, "note": note, "data": data}
        self.save()

    def note(self, res: Result) -> None:
        self.problems += [p.as_dict() for p in res.problems]

    def cfg(self) -> dict[str, Any]:
        k = self.kw
        return {"profile": k.get("profile"), "config_file": k.get("config_file"), "overrides": list(k.get("overrides") or []), "plugins": list(k.get("plugins") or [])}

    # ------------------------------------------------------------------------------------------------ steps
    def doctor(self) -> tuple[str, dict[str, Any], str]:
        k = self.kw
        res = app.doctor(reader=k.get("reader"), data=k.get("data"), **self.cfg())
        checks = {c["check"]: {"ok": c["ok"], "detail": rep.clean(c["detail"], self.forbidden)} for c in res.result.get("checks", [])}
        data = {"checks": checks, "recordings": res.result.get("data", {}).get("recordings"),
                "free_disk_gb": round(shutil.disk_usage(self.work).free / GB, 1)}
        bad = [n for n, c in checks.items() if not c["ok"]]
        if not res.result and res.problems:
            bad.append("doctor")
            data["checks"]["doctor"] = {"ok": False, "detail": rep.clean(res.problems[0].text, self.forbidden)}
        return ("problems" if bad else "done"), data, (f"{len(bad)} check(s) failed: " + ", ".join(bad[:6])) if bad else ""

    def build(self, total: int | None) -> tuple[str, dict[str, Any], str]:
        k = self.kw
        t0 = time.perf_counter()
        cfg = self.cfg()
        if k.get("workers"):
            cfg["overrides"] = [*cfg["overrides"], f"build.workers={k['workers']}"]
        res = app.build(out=self.store, reader=k.get("reader"), data=k.get("data"), limit_recordings=k["n_recordings"], **cfg)
        self.note(res)
        r = res.result
        if not r.get("dataset_version"):
            raise UsageError("the build did not finish: " + "; ".join(rep.clean(p.text, self.forbidden) for p in res.problems[:2]))
        wall = float(r.get("wall_seconds") or 0.0)
        computed = bool(r.get("recomputed"))
        prev = self.state.get("build", {}).get("data", {})
        timing = {"wall_seconds": wall, "frames": r.get("frames"), "seconds": r.get("seconds"), "workers": r.get("workers"),
                  "peak_worker_mb": r.get("peak_worker_mb")} if computed else prev.get("timing") or {"wall_seconds": wall, "frames": r.get("frames"),
                                                                                                  "seconds": r.get("seconds"), "workers": r.get("workers"),
                                                                                                  "peak_worker_mb": r.get("peak_worker_mb")}
        loc = open_existing(self.store)
        manifest = read_unit(loc, "dataset", r["dataset_version"])[1]  # type: ignore[index]
        unknown = {g: {"rows": e["rows"], "columns": {c: round(v, 4) for c, v in (e.get("unknown_share") or {}).items() if v}}
                   for g, e in manifest["files"].items()}
        n = int(r.get("recordings") or 0)
        data = {"dataset_version": r["dataset_version"], "recordings": n, "dataset_recordings": total or n, "timing": timing,
                "store_bytes": _dir_bytes(self.work / "store"), "unknown": unknown, "elapsed_this_call": round(time.perf_counter() - t0, 2),
                "labels": int(manifest["files"].get("object", {}).get("rows", 0)), "frames_total": int(manifest["files"].get("frame", {}).get("rows", 0))}
        return ("problems" if res.problems else "done"), data, f"{len(res.problems)} problem(s) reported" if res.problems else ""

    def validate(self) -> tuple[str, dict[str, Any], str]:
        res = app.validate(store=self.store)
        self.note(res)
        return ("problems" if res.problems else "done"), {"finished": res.result.get("finished"), "problems": len(res.problems)}, ""

    def run(self) -> tuple[str, dict[str, Any], str]:
        k = self.kw
        t0 = time.perf_counter()
        synthetic = k.get("prediction_reader") == "synthetic"
        data = self.store if synthetic and k["predictions"] in ("@store", "") else k["predictions"]  # synthetic: made from the labels of the store
        add = app.add_run(store=self.store, reader=k.get("prediction_reader"), data=data, limits=list(k.get("limits") or []),
                          run_name="trial", plugins=list(k.get("plugins") or []))
        self.note(add)
        if "run_id" not in add.result:
            raise UsageError("the predictions could not be imported: " + "; ".join(rep.clean(p.text, self.forbidden) for p in add.problems[:2]))
        workers = k.get("workers")
        mt = app.match(store=self.store, run=add.result["run_id"], workers=0 if str(workers) == "auto" else int(workers or 1), plugins=list(k.get("plugins") or []))
        self.note(mt)
        r = mt.result
        if "match_set_id" not in r:
            raise UsageError("the match did not finish: " + "; ".join(rep.clean(p.text, self.forbidden) for p in mt.problems[:2]))
        data = {"run_recordings": add.result.get("recordings"), "predictions": add.result.get("predictions"),
                "evaluated_frames": add.result.get("evaluated_frames"), "frames_linked": r.get("frames_linked", 0),
                "frames_not_linked": r.get("frames_not_linked", 0), "wall_seconds": float(r.get("wall_seconds") or 0.0),
                "match_recordings": r.get("recordings"), "elapsed_this_call": round(time.perf_counter() - t0, 2),
                "unknown_limits": r.get("unknown_limits"), "synthetic": synthetic}
        return ("problems" if add.problems or mt.problems else "done"), data, ""

    def metrics(self) -> tuple[str, dict[str, Any], str]:
        from sensor_state.metrics import engine

        names = list(self.kw.get("filters") or DEFAULT_FILTERS)
        rows: list[dict[str, Any]] = []
        relax = None
        for name in [None, *names]:
            try:
                out = engine.compute(self.store, names=[name] if name else [], relax=name is None)
            except SensorStateError as exc:
                rows.append({"filter": name or "all", "error": rep.clean(str(exc).splitlines()[0], self.forbidden)})
                continue
            for a in out["answers"]:
                c = a["counts"]
                rows.append({"filter": name or "all", "label_kind": a.get("label_kind"), "labels": c["labels"], "tp": c["tp"], "fn": c["fn"], "fp": c["fp"],
                             "recall": a["recall"]["value"], "precision": a["precision"]["value"], "f1": a["f1"]["value"],
                             "recall_low": a["recall"]["low"], "recall_high": a["recall"]["high"], "unknown_labels": a["unknown"]["labels"],
                             "empty_reason": rep.clean(a.get("empty_reason") or "", self.forbidden),
                             "ap_mean": a["ap"].get("map") if a["ap"].get("available") else None})
            if name is None and "relax" in out:
                relax = [{"label_kind": t.get("label_kind"), "distance_m": x["distance_m"], "tp": x["tp"], "fp": x["fp"]}
                         for t in out["relax"]["tables"] for x in t["rows"] if x.get("available")]
        return "done", {"rows": rows, "relax": relax}, ""

    def facts(self) -> dict[str, dict[str, int]]:
        """Counts of labels by a few facts (what the facts say without any prediction)."""
        try:
            t = app.read_table(self.store, "object")
            lab = app.read_table(self.store, "object_path")
        except SensorStateError:
            return {}
        out: dict[str, dict[str, int]] = {}
        for table in (t, lab):
            for c in FACT_COLUMNS:
                if c in table.column_names and c not in out:
                    vals = Counter("unknown" if v is None else str(v) for v in table.column(c).to_pylist())
                    out[c] = dict(vals.most_common(12))
        return out


def source_versions() -> dict[str, dict[str, str]]:
    """Version and a short content hash of every ``sensor_state*`` package that is loaded (a copied folder has no git, so the
    hash is what ties a report to a state of the repository: copy again after a change, never edit the copy)."""
    out: dict[str, dict[str, str]] = {}
    for name in sorted(n for n in sys.modules if n.split(".")[0].startswith("sensor_state") and "." not in n):
        mod = sys.modules[name]
        root = Path(getattr(mod, "__file__", "") or "").parent
        if not root.is_dir():
            continue
        h = hashlib.sha256()
        for f in sorted(p for p in root.rglob("*") if p.is_file() and p.suffix in (".py", ".toml", ".json", ".sql") and "__pycache__" not in p.parts):
            h.update(f.relative_to(root).as_posix().encode() + b"\0" + f.read_bytes().replace(b"\r\n", b"\n"))
        out[name] = {"version": str(getattr(mod, "__version__", "")), "content": h.hexdigest()[:10]}
    return out


def _libs() -> dict[str, Any]:
    return {"numpy": numpy.__version__, "pyarrow": pyarrow.__version__, "duckdb": duckdb.__version__}


def trial(*, work: str, reader: str | None = None, data: str | None = None, n_recordings: int = 20, predictions: str | None = None,
          prediction_reader: str | None = None, limits: list[str] | None = None, filters: list[str] | None = None, workers: Any = None,
          skip_doctor_fail: bool = False, only: str | None = None, profile: str | None = None, config_file: str | None = None,
          overrides: list[str] | None = None, plugins: list[str] | None = None) -> Result:
    if n_recordings < 1:
        raise UsageError("-n: at least 1 recording")
    if not data and only != "report":
        raise UsageError("--data: the dataset folder is needed")
    t = Trial(work, reader=reader, data=data, n_recordings=n_recordings, predictions=predictions, prediction_reader=prediction_reader,
              limits=limits, filters=filters, workers=workers, profile=profile, config_file=config_file, overrides=overrides, plugins=plugins)
    base = _key(reader, profile, overrides, plugins, data and hashlib.sha256(data.encode()).hexdigest())
    keys = {"doctor": base, "build": _key(base, n_recordings)}
    keys["validate"] = _key(keys["build"], "v")
    keys["run"] = _key(keys["build"], predictions and hashlib.sha256(predictions.encode()).hexdigest(), prediction_reader, limits)
    keys["metrics"] = _key(keys["run"], filters)
    failed: str | None = None
    for step in ("doctor", "build", "validate", "run", "metrics"):
        if step == "run" and not predictions:
            t.state["run"] = {"key": keys["run"], "status": "skipped", "note": "no predictions given: only facts", "data": {}}
            continue
        if step == "metrics" and not predictions:
            t.state["metrics"] = {"key": keys["metrics"], "status": "skipped", "note": "no predictions given", "data": {}}
            continue
        if failed and not skip_doctor_fail and step != "doctor":
            t.state.setdefault(step, {"status": "not run", "note": f"stopped after {failed}", "data": {}, "key": ""})
            continue
        if not t.due(step, keys[step], only):
            continue
        try:
            if step == "build":
                total = t.state.get("doctor", {}).get("data", {}).get("recordings")
                status, d, note = t.build(total)
            else:
                status, d, note = getattr(t, step)()
        except SensorStateError as exc:
            status, d, note = "failed", {}, rep.clean(str(exc).splitlines()[0], t.forbidden)
            t.problems.append({"code": exc.code, "where": "", "text": str(exc)})
        except Exception as exc:  # a step that crashes must still give a report
            status, d, note = "failed", {}, rep.clean(f"{type(exc).__name__}: {exc}".splitlines()[0], t.forbidden)
            t.problems.append({"code": "FAILED", "where": step, "text": f"{type(exc).__name__}: {exc}"})
        t.finish(step, keys[step], status, d, note)
        if status in ("failed",) or (step == "doctor" and status == "problems" and not skip_doctor_fail):
            failed = step
    return _write_report(t, failed)


def _rounded(v: Any) -> Any:
    if isinstance(v, float):
        return round(v, 4)
    if isinstance(v, dict):
        return {k: _rounded(x) for k, x in v.items()}
    if isinstance(v, list):
        return [_rounded(x) for x in v]
    return v


def _write_report(t: Trial, failed: str | None) -> Result:
    st = t.state
    doc = st.get("doctor", {}).get("data", {})
    mem = resources.free_memory_bytes()
    env = {"python": platform.python_version(), "platform": f"{platform.system()} {platform.machine()}", "cores": resources.cpu_count(),
           "free_memory_gb": None if mem is None else round(mem / GB, 1), "free_disk_gb": doc.get("free_disk_gb", round(shutil.disk_usage(t.work).free / GB, 1)),
           "libraries": _libs(), "sources": source_versions(), "checks": doc.get("checks", {})}
    steps = {s: {"status": st.get(s, {}).get("status", "not run"), "note": st.get(s, {}).get("note", "")} for s in STEPS if s != "report"}
    r: dict[str, Any] = {"report_version": REPORT_VERSION, "tool_version": __version__, "environment": env, "steps": steps}
    b = st.get("build", {}).get("data")
    if b:
        tm = b["timing"]
        n, total = b["recordings"], b["dataset_recordings"]
        wall, frames = tm.get("wall_seconds") or 0.0, tm.get("frames") or 0
        spr = wall / n if n else None
        r["build"] = {"recordings": n, "dataset_recordings": total, "frames": b.get("frames_total"), "labels": b["labels"], "wall_seconds": wall,
                      "seconds_per_frame": wall / frames if frames else None, "seconds_per_recording": spr, "workers": tm.get("workers"),
                      "peak_worker_mb": tm.get("peak_worker_mb"), "store_mb": b["store_bytes"] / (1 << 20),
                      "group_seconds": tm.get("seconds"),
                      "estimate": {"build_seconds": spr * total if spr is not None else None,
                                   "store_gb": b["store_bytes"] / n * total / GB if n else None}}
        r["unknown_share"] = b["unknown"]
        if not st.get("run", {}).get("data"):
            r["facts"] = t.facts()
    m = st.get("run", {}).get("data")
    if m:
        total = (b or {}).get("dataset_recordings") or 0
        n = (b or {}).get("recordings") or 0
        r["match"] = {**{k: m[k] for k in ("run_recordings", "predictions", "evaluated_frames", "frames_linked", "frames_not_linked", "wall_seconds")},
                      "estimate_seconds": m["wall_seconds"] / n * total if n else None}
    mt = st.get("metrics", {}).get("data")
    if mt:
        r["metrics"], r["relax"] = mt["rows"], mt.get("relax")
    bad = [s for s, v in steps.items() if v["status"] in ("failed", "problems")]
    r["blocking"] = [f"{s}: {v['note'] or v['status']}" for s, v in steps.items() if v["status"] == "failed"]
    r["verdict"] = ("everything ran" if all(v["status"] in ("done", "skipped") for v in steps.values())
                    else "stopped or with problems: " + ", ".join(bad or [s for s, v in steps.items() if v["status"] == "not run"]))
    r["problems"] = rep.group_problems(t.problems, t.forbidden)
    r["messages"] = [] if m else ["no predictions were given: the report holds facts only (no precision or recall)"]
    if m and m.get("synthetic"):
        r["messages"].append("SYNTHETIC predictions (made from the labels with noise): the metrics show that the pipeline works, never model quality")
    r = _rounded(r)
    body = rep.text(r)
    found = rep.leaks(body + json.dumps(r), t.forbidden)
    if found:  # never write a report that would give something away
        r = {"report_version": REPORT_VERSION, "tool_version": __version__, "verdict": "report withheld: it would have held " + ", ".join(found)}
        body = r["verdict"]
    (t.work / "report.txt").write_text(body + "\n", encoding="utf-8")
    (t.work / "report.json").write_text(json.dumps(r, sort_keys=True, indent=1), encoding="utf-8")
    problems = [Problem("TRIAL_STEP", s, v["note"] or v["status"]) for s, v in steps.items() if v["status"] in ("failed", "problems")]
    return Result("trial", EXIT_PROBLEMS if problems or found else 0,
                  {"verdict": r["verdict"], "steps": steps, "report_files": ["report.txt", "report.json"], "text": body}, problems)


__all__ = ["REPORT_VERSION", "STEPS", "Trial", "trial"]
