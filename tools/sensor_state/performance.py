"""The performance report of a night, a rehearsal or a Tune as one document, ``report/performance.json`` of the run; the page "Performance" of the workbench draws it.

Schema ``gtwb.performance/1``. Every section can be missing: then it was not measured. Times are ms per batch unless the name says otherwise. No names of
recordings and no folders. Reasons for the rules below: worklog/performance_report.md. Standard library only; no import of the driver."""

from __future__ import annotations

import contextlib
import json
import os
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import part_timing as PT  # pyrefly: ignore[missing-import]
import profile_run as PR  # pyrefly: ignore[missing-import]
import stage_functions as SF  # pyrefly: ignore[missing-import]

SCHEMA, FILE = "gtwb.performance/1", "performance.json"
INSIDE = "inside.json"  # beside the log of the part that was looked into
POINTS = 240  # of a line over time
WAITS = 0.10  # share of a batch: from here on the main process really waits for the loaders
MOSTLY_WAITS = 0.25
LATE = 0.15  # share of the time in which the functions were not seen: above it they are only likely
SMALL = 0.004  # share of a batch: smaller functions are left out of the tree
FUNCTIONS = 25
STARTS = 0.25  # share of a night
PLENTY = 40  # recordings: below, larger parts save nothing


def kind_of(stage: str) -> str:
    """"wait" for the loaders | "copy" to the GPU | "model" | "main": other work of the main process."""
    return "wait" if stage.endswith(PR.NEXT) else "copy" if stage.endswith(PR.COPY) else "model" if stage == PR.MODEL else "main"


DISK_LIMIT = 0.25  # "the disk is the limit" from this gain with the data in memory; a smaller one is worth taking, but something else sets the speed


def pc(share: float) -> str:
    return f"{100 * share:.0f} %"


def binned(rows: Sequence[Sequence[float | None]], points: int = POINTS) -> list[list[float | None]]:
    """At most ``points`` rows, each the mean of its neighbours."""
    size = max(1, -(-len(rows) // points))
    out: list[list[float | None]] = []
    for i in range(0, len(rows), size):
        part = rows[i:i + size]
        means: list[float | None] = []
        for column in zip(*part, strict=True):
            have = [x for x in column if x is not None]
            means.append(round(sum(have) / len(have), 2) if have else None)
        out.append(means)
    return out


# ------------------------------------------------------------------------------------------------ one look inside
def stages_of(doc: dict[str, Any]) -> list[dict[str, Any]]:
    whole = float(doc["batch_ms"])
    rows: dict[str, dict[str, Any]] = {}
    for k, v in doc["stages_ms"].items():
        row = rows.setdefault(PR.stage_name(k), {"name": PR.stage_name(k), "kind": kind_of(k), "ms": 0.0})
        row["ms"] += float(v)
    rows[SF.BETWEEN] = {"name": SF.BETWEEN, "kind": "main", "ms": max(0.0, whole - sum(r["ms"] for r in rows.values()))}
    return [{**r, "ms": round(r["ms"], 2), "share": round(r["ms"] / whole, 4)} for r in sorted(rows.values(), key=lambda r: -r["ms"])]


def functions_of(doc: dict[str, Any], stages: Sequence[dict[str, Any]]) -> dict[str, Any] | None:
    """The tree of the functions in ms per batch: each stage has its exact time, its functions share it as they were seen. ``top``: own time by function."""
    seen = doc.get("functions")
    if not seen or not seen.get("looks"):
        return None
    exact = {s["name"]: s for s in stages}
    merged: dict[str, dict[str, Any]] = {}

    def put(into: dict[str, dict[str, Any]], packed: Sequence[Any]) -> None:
        name, seconds, children = packed
        node = into.setdefault(name, {"self": 0.0, "children": {}})
        node["self"] += seconds
        for c in children:
            put(node["children"], c)

    for name, seconds, children in seen["stages"]:
        put(merged, [PR.stage_name(name), seconds, children])

    def total(n: dict[str, Any]) -> float:
        return float(n["self"] + sum(total(c) for c in n["children"].values()))

    least = SMALL * float(doc["batch_ms"])
    top: dict[tuple[str, str], dict[str, Any]] = {}

    def draw(name: str, n: dict[str, Any], scale: float) -> dict[str, Any]:
        rows = sorted((draw(k, c, scale) for k, c in n["children"].items() if total(c) * scale >= least), key=lambda r: -r["total_ms"])
        return {"name": name.lstrip("~"), "own": not name.startswith("~"), "self_ms": round(n["self"] * scale, 3), "total_ms": round(total(n) * scale, 3), "children": rows}

    def note(stage: str, owner: str, name: str, n: dict[str, Any], scale: float) -> None:
        """Own time goes to the nearest function of the project or of ours; ``calls``: which call inside it costs the most."""
        if name != stage and not name.startswith("~"):
            owner = name
        if n["self"]:
            row = top.setdefault((stage, owner), {"name": owner, "stage": stage, "ms": 0.0, "calls": {}})
            row["ms"] += n["self"] * scale
            if name != owner:
                row["calls"][name.lstrip("~")] = row["calls"].get(name.lstrip("~"), 0.0) + n["self"] * scale
        for k, c in n["children"].items():
            note(stage, owner, k, c, scale)

    tree = []
    for name, node in merged.items():
        if name not in exact or not (t := total(node)):
            continue
        scale = exact[name]["ms"] / t
        tree.append({**draw(name, node, scale), "kind": exact[name]["kind"]})
        note(name, "", name, node, scale)
    rows = []
    for r in sorted(top.values(), key=lambda r: -r["ms"]):
        call = max(r["calls"].items(), key=lambda x: x[1], default=None)
        if exact[r["stage"]]["kind"] == "wait":
            continue  # nothing is worked on there
        rows.append({"name": r["name"] or (call[0] if call else SF.OWN_CODE.lstrip("~")), "stage": r["stage"], "ms": round(r["ms"], 2), "share": round(r["ms"] / float(doc["batch_ms"]), 4),
                     **({"call": call[0], "call_ms": round(call[1], 2)} if call and r["name"] else {})})
    return {"looks": seen["looks"], "seconds": seen["seconds"], "late_share": seen["late_share"], "error": seen.get("error", ""),
            "tree": sorted(tree, key=lambda r: -r["total_ms"]), "top": rows[:FUNCTIONS]}


def rising_wait(rows: Sequence[Sequence[float]]) -> bool:
    """The second half waits clearly longer for data than the first: the stock of loaded batches was still being used up."""
    half = len(rows) // 2
    if half < 4:
        return False
    a, b = (sum(r[2] for r in part) / sum(r[1] for r in part) for part in (rows[:half], rows[half:]))
    return b > a + 0.05


def look_inside(doc: dict[str, Any], batch: int, *, data_from: str, load: dict[str, Any] | None = None, series: Sequence[Sequence[float | None]] = (), rate: float | None = None) -> dict[str, Any]:
    """The sections of one profiled evaluator. ``load``: means of its counted time (``load_meter.Meter.between``); ``rate``: frames/s of the same settings
    without the profiler, None = not measured. {} = too few batches."""
    if not doc.get("counted") or not doc.get("batch_ms"):
        return {}
    whole, stages, rows = float(doc["batch_ms"]), stages_of(doc), doc.get("rows_ms") or []
    load = load or {}
    ms = {k: sum(s["ms"] for s in stages if s["kind"] == k) for k in ("wait", "copy", "model", "main")}
    inside, gpu = 1000 * batch / whole, load.get("gpu_pct")
    waits = ms["wait"] / whole
    stock = rising_wait(rows)
    functions = functions_of(doc, stages)
    out: dict[str, Any] = {
        "speed": {"frames_s": round(rate or inside, 1), "profiled_frames_s": round(inside, 1), "with_profiler": rate is None, "batch_ms": round(whole, 1), "frame_ms": round(whole / batch, 2),
                  "gpu_pct": gpu, "gpu_busy_ms": None if gpu is None else round(whole * gpu / 100, 1),
                  "main_thread_pct": round(100 * doc["thread_s"] / (whole * doc["counted"] / 1000)) if doc.get("thread_s") is not None else None},
        "batch": {"counted": doc["counted"], "size": batch, "data_from": data_from, "ms": ms and {k: round(v, 2) for k, v in ms.items()}, "stages": stages, "wait_rises": stock},
        "capacity": [
            {"who": "loaders", "frames_s": round(inside, 1), "at_least": waits < WAITS or stock},
            {"who": "main", "frames_s": round(1000 * batch / max(whole - ms["wait"], 0.001), 1), "at_least": False},
            *([{"who": "gpu", "frames_s": round(inside / (gpu / 100), 1), "at_least": False}] if gpu else [])],
        "blocks": [{"name": k, "ms": round(v, 2)} for k, v in sorted(((k, v) for k, v in (doc.get("blocks_ms") or {}).items() if v), key=lambda r: -r[1])[:30]],
        "series": {"batches": binned(rows), "load": binned(series)}}
    if doc.get("trainer_s") is not None and doc.get("ready_s") is not None:
        out["start"] = {"build_s": round(doc["trainer_s"], 1), "first_batch_s": round(doc["ready_s"] - doc["trainer_s"], 1)}
    if functions:
        out["functions"] = functions
    return out


# ------------------------------------------------------------------------------------------------ what it means
def answer_of(d: dict[str, Any], said: str = "") -> dict[str, Any]:
    """{limit: loaders | main | model | gpu | unknown, sentence, sure, doubts}. ``said``: what the trials of Tune or the times of the parts say; it stands when nobody looked inside."""
    if "batch" not in d:
        return {"limit": "unknown", "sentence": said or "Not measured yet.", "sure": False, "doubts": ["nobody looked inside the evaluator, so which code it is stays open"] if said else []}
    b, speed, whole = d["batch"], d["speed"], d["speed"]["batch_ms"]
    share = {k: v / whole for k, v in b["ms"].items()}
    gpu = speed["gpu_pct"]
    doubts = []
    if b["wait_rises"]:
        doubts.append("the wait for data was still growing, so the loaders may be the limit in a long run")
    if b["data_from"] != "disk":
        doubts.append("the data may have come from memory, so the disk can be slower than it looks here")
    if gpu is None:
        doubts.append("the use of the GPU could not be read")
    top = next((f for f in (d.get("functions") or {}).get("top", []) if kind_in(d, f["stage"]) == "main"), None)
    if share["wait"] >= MOSTLY_WAITS:
        return {"limit": "loaders", "sentence": f"The data come too slowly: the evaluator waits for them {pc(share['wait'])} of the time.", "sure": not doubts, "doubts": doubts}
    if gpu is not None and gpu >= PT.BUSY:
        return {"limit": "gpu", "sentence": f"The GPU is the limit: it computes {gpu:.0f} % of the time.", "sure": not doubts, "doubts": doubts}
    if share["main"] >= max(share["model"], share["copy"]):
        late = (d.get("functions") or {}).get("late_share")
        if late is not None and late > LATE:
            doubts.append(f"{pc(late)} of the time the functions could not be seen, so their order is only likely")
        name = f" The largest piece: {short(top['name'])}, {pc(top['share'])} of the time." if top else ""
        return {"limit": "main", "sentence": f"The main process is the limit: {pc(share['main'])} of the time it works beside the model, one frame after the other.{name}", "sure": not doubts, "doubts": doubts}
    if share["copy"] > share["model"]:
        return {"limit": "main", "sentence": f"Copying the batches to the GPU takes the most time: {pc(share['copy'])}.", "sure": not doubts, "doubts": doubts}
    works, step = speed["gpu_busy_ms"], b["ms"]["model"]
    idle = "" if works is None else f". The GPU computes about {min(works, step):.0f} of its {step:.0f} ms" + ("; the rest is code of the main process that starts the work in small pieces" if works < 0.8 * step else "")
    return {"limit": "model", "sentence": f"The step through the model takes the most time: {pc(share['model'])}{idle}.", "sure": not doubts, "doubts": doubts}


def kind_in(d: dict[str, Any], stage: str) -> str:
    return next((s["kind"] for s in d["batch"]["stages"] if s["name"] == stage), "main")


def short(name: str) -> str:
    """``package/folder/file.py:Class.function`` as ``Class.function (file.py)``."""
    file, _, function = name.rpartition(":")
    return f"{function} ({file.rsplit('/', 1)[-1]})" if file else name


def next_steps(d: dict[str, Any]) -> list[dict[str, Any]]:
    """What to change, the most useful first: {text, set: {field of the Overnight form: value} | None}. Only what the numbers of this document support."""
    out: list[dict[str, Any]] = []
    s, limit = d["settings"], d["answer"]["limit"]

    def add(text: str, **fields: str) -> None:
        out.append({"text": text, "set": fields or None})

    t = d.get("trials") or {}
    by = {r["id"]: r for r in t.get("rows", []) if r["frames_s"] is not None}
    base, least = t.get("base"), t.get("limit") or 0.05
    gain = {k: r["frames_s"] / base - 1 for k, r in by.items()} if base else {}
    if not s.get("lean", True):
        add("Switch on 'Lighter main process': the boxes stay the same.", NIGHT_LEAN="1")
    p = d.get("parts") or []
    known = [x for x in p if x.get("startup_s") is not None and x.get("total_s")]
    if d["kind"] == "night" and len(known) > 1 and sum(x.get("recordings") or 0 for x in known) >= PLENTY:
        starts, every = sum(x["startup_s"] for x in known), sum(x["total_s"] for x in known)
        if starts / every >= STARTS and (s.get("chunk") or 0) < 100:
            add(f"Starting the evaluator {len(known)} times took {PT.seconds(starts)}, {pc(starts / every)} of all. For the next new night: 100 recordings per evaluator run. A night that goes on must keep its number.", NIGHT_CHUNK="100")
    big = max((r for r in by.values() if r["id"].startswith("batch_") and r["batch"] > (by.get("now") or s)["batch"] and gain.get(r["id"], 0) > least), key=lambda r: r["frames_s"], default=None)
    if big:
        add(f"Batch {big['batch']} was {pc(gain[big['id']])} faster ({big['gpu_mb']} MB of GPU memory). It cuts off the ends of more recordings, which are evaluated again: rehearse with it first. Batch on Automatic takes the best that Tune found.", NIGHT_BATCH="auto")
    disk = t.get("disk_gain")
    now = by.get("now") or {}
    if d["kind"] == "tune" and (now.get("startup_s") or 0) >= 30 and base and (s.get("chunk") or 0) < 100:
        add(f"Every start of the evaluator takes {PT.seconds(now['startup_s'])}: in that time it could predict {now['startup_s'] * base:.0f} frames. For a new night: 100 recordings per evaluator run, so it starts less often. "
            "A night that goes on must keep its number.", NIGHT_MODE="night", NIGHT_CHUNK="100")
    if disk is not None and disk > least:
        add(f"With the data in memory it was {pc(disk)} faster: switch on 'Read ahead into RAM'" + (", or put the test recordings on an SSD." if disk > DISK_LIMIT else ". An SSD would bring no more than that."), NIGHT_READ_AHEAD="1")
    if limit == "loaders" and not (disk is not None and disk > least):
        more = max((r for r in by.values() if r["id"].startswith("loaders_") and gain.get(r["id"], 0) > least), key=lambda r: r["frames_s"], default=None)
        if more:
            add(f"{more['workers']} loader processes were {pc(gain[more['id']])} faster.", NIGHT_WORKERS=str(more["workers"]))
        elif not t:
            add("Start Tune: it finds out if more loader processes or a faster disk would help. What the loader processes do inside is not visible here.", NIGHT_MODE="tune")
        else:
            add("More loader processes and data in memory did not help in Tune, so reading and decoding itself is slow: that needs a change of the loader, not of a setting.")
    top = [f for f in (d.get("functions") or {}).get("top", []) if kind_in(d, f["stage"]) == ("model" if limit == "model" else "main") and f["name"] != SF.GPU_WAIT.lstrip("~")]
    if limit in ("main", "model") and top:
        f = top[0]
        where = f", most of it in {f['call']}" if f.get("call") and f["call_ms"] > f["ms"] / 2 else ""
        add(f"No setting removes this; it is a change in code: {short(f['name'])} costs {f['ms']:.0f} ms of the {d['speed']['batch_ms']:.0f} ms of a batch{where}. Copy the report for an AI assistant and ask for that change.")
    if limit == "gpu":
        add("The GPU does its share. What is left is the model itself: half precision or compiling it, and both can change the boxes.")
    if "batch" not in d and d["kind"] != "tune":
        add("Rehearse with Profiling on Short: then this page shows which code takes the time.", NIGHT_MODE="rehearse", RUN_PROFILER="short")
    if "batch" not in d and d["kind"] == "tune" and d.get("left_out") == "off":
        add("Start Tune with its profiling (NIGHT_TUNE_LOOK=1): then this page shows which code takes the time.", NIGHT_MODE="tune", NIGHT_TUNE_LOOK="1")
    elif "batch" not in d and d["kind"] == "tune":
        add("Give Tune more time: the look inside comes last and was left out." if d.get("left_out") == "time" else "Rehearse with Profiling on Short: the look inside gave nothing here.",
            **({"NIGHT_MODE": "tune", "NIGHT_TUNE_MINUTES": "120"} if d.get("left_out") == "time" else {"NIGHT_MODE": "rehearse", "RUN_PROFILER": "short"}))
    return out


# ------------------------------------------------------------------------------------------------ the document
def parts_of(chunks: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
    """The times of the parts of a night; a part that ran again counts with its last try."""
    keys = ("startup_s", "warmup_s", "predict_s", "write_s", "rest_s", "total_s", "gpu_pct", "main_cores", "cpu_cores")
    return [{"id": k, "status": c.get("status"), "again": "_catch" in k or k.endswith("_retry"), "batch": c.get("batch"), "recordings": c.get("recordings"), "frames": c.get("frames"),
             **{x: c["timing"].get(x) for x in keys}} for k, c in sorted(chunks.items()) if c.get("timing")]


def trials_of(rows: Sequence[dict[str, Any]], verdict: dict[str, Any] | None) -> dict[str, Any]:
    """The table of Tune. ``rows``: as in tuning.json."""
    def one(r: dict[str, Any]) -> dict[str, Any]:
        t, load = r["trial"], r.get("load") or {}
        return {"id": t["id"], "label": t["label"], "batch": t["batch"], "workers": t["workers"], "frames_s": None if r["rate"] is None else round(r["rate"], 2), "note": r["note"],
                "gpu_mb": r["gpu_mb"], "startup_s": r["startup_s"], **{k: load.get(k) for k in ("gpu_pct", "main_cores", "cpu_cores", "disk_mb_s")}}

    v = verdict or {}
    return {"rows": [one(r) for r in rows], "base": v.get("base"), "limit": v.get("limit"), "noise": v.get("noise"), "disk_gain": v.get("disk")}


def speed_of(parts: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """{frames_s, gpu_pct, startup_s, frames} of the finished parts of a night together; {} = no part tells."""
    known = [p for p in parts if p["predict_s"] and p["frames"] and p["status"] == "done"]
    if not known:
        return {}
    total, starts = PT.total_of(known), [p["startup_s"] for p in known if p["startup_s"] is not None]
    frames = sum(p["frames"] for p in known)
    return {"frames_s": round(frames / total["predict_s"], 1), "gpu_pct": total["gpu_pct"], "startup_s": sum(starts) / len(starts) if starts else None, "frames": frames}


def document(kind: str, version: str, settings: dict[str, Any], *, inside: dict[str, Any] | None = None, parts: list[dict[str, Any]] | None = None, trials: dict[str, Any] | None = None,
             said: str = "", left_out: str = "") -> dict[str, Any]:
    """``kind``: night | rehearsal | tune. ``left_out``: why there is no look inside: "time" | "off" | a sentence."""
    d: dict[str, Any] = {"schema": SCHEMA, "made": time.strftime("%Y-%m-%d %H:%M"), "version": version, "kind": kind, "settings": settings, **(inside or {})}
    if parts:
        d["parts"] = parts
        if "speed" not in d and (speed := speed_of(parts)):
            d["speed"] = {k: speed[k] for k in ("frames_s", "gpu_pct")}
    if trials:
        d["trials"] = trials
        if "speed" not in d and trials["base"]:
            now = next((r for r in trials["rows"] if r["id"] == "now"), {})
            d["speed"] = {"frames_s": round(trials["base"], 1), "gpu_pct": now.get("gpu_pct")}
    if not inside:
        d["left_out"] = left_out
    d["answer"] = answer_of(d, said)
    if trials and (trials["disk_gain"] or 0) > max(DISK_LIMIT, trials["limit"] or 0) and d["answer"]["limit"] != "loaders":  # tried out, so it weighs more than the look
        d["answer"] = {"limit": "loaders", "sentence": said, "sure": False, "doubts": ["in the look inside the evaluator hardly waited for data: the disk may be slow only at times"] if inside else []}
    d["next"] = next_steps(d)
    return d


def keep(folder: Path, inside: dict[str, Any]) -> None:
    """The look inside, for the reports that are written later."""
    if inside:
        with contextlib.suppress(OSError):
            (folder / INSIDE).write_text(json.dumps(inside, separators=(",", ":")), encoding="utf-8")


def save(d: dict[str, Any], run_dir: str) -> Path | None:
    """Into the reports of the run in Run Control; None = not started there, or not possible."""
    if not run_dir:
        return None
    path = Path(run_dir) / "report" / FILE
    with contextlib.suppress(OSError):
        path.parent.mkdir(parents=True, exist_ok=True)
        part = path.with_name(FILE + ".tmp")
        part.write_text(json.dumps(d, separators=(",", ":")), encoding="utf-8")
        os.replace(part, path)
        return path
    return None
