"""Check every saved checkpoint of a recorded training on the same unseen validation recordings (design HR-5, part A).

    python -B heldout.py --training <name> --data <dataset folder> --dataset-name <name> --dataset-version 14

A fixed list of validation recordings (drawn once by hash, stored in ``<root>/_heldout/``) goes through the capture tool
with every checkpoint; each capture is an ordinary run ``<training>_step_<n>``. What they find is written to
``<training>/heldout/result.json`` (schema ``gtdebug.train_heldout`` 1) after every step. A finished capture is not repeated.
Only validation data is used: the test part, and recordings the training has seen, are refused. Standard library only.

Exit codes: 0 all steps done; 1 some or all failed (PARTLY); 2 the settings are not usable.
"""
from __future__ import annotations

import argparse
import contextlib
import hashlib
import math
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))   # also when started with -I
import heldout_measure as M  # pyrefly: ignore[missing-import]
import heldout_pick as K  # pyrefly: ignore[missing-import]
import heldout_record as R  # pyrefly: ignore[missing-import]
from heldout_pick import read_json, write_json  # pyrefly: ignore[missing-import]
from heldout_record import Refused  # pyrefly: ignore[missing-import]

SCHEMA, VERSION = "gtdebug.train_heldout", 1
NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.\-]{0,80}$")
STEP = re.compile(r"^step_(\d+)\.ckpt$")
SPLIT = "VALIDATION"         # the only data a check reads (heldout_list.PART is its folder)
LEVEL = "minimal"
FREE_GB = 20
REHEARSE = (2, 5)            # recordings, frames per recording
LIST_TOOL = Path(__file__).resolve().parent / "heldout_list.py"


def parse(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=(__doc__ or "").split("\n")[0])
    p.add_argument("--training", required=True, help="name of a recorded training, or its folder")
    p.add_argument("--root", required=True, type=Path, help="folder that holds all recorded trainings")
    p.add_argument("--runs", required=True, type=Path, help="folder the captures are written to")
    p.add_argument("--python", default=sys.executable)
    p.add_argument("--mode", choices=("all", "rehearse"), default="all")
    p.add_argument("--command-runs", type=Path, help="logs of the started commands (default: beside --root)")
    p.add_argument("--data", default="", help="local dataset folder")
    p.add_argument("--dataset-name", default="")
    p.add_argument("--dataset-version", default="")
    p.add_argument("--split", default="VALIDATION", help="VALIDATION; everything else is refused")
    p.add_argument("--recordings", default="30")
    p.add_argument("--frames", default="40")
    p.add_argument("--steps", default="", help="steps to check, with commas; empty = every saved one")
    p.add_argument("--false-per-frame", default="", help="false boxes per frame to compare at; empty = as the reference")
    p.add_argument("--config", default="", help="used only when the training did not write its config down")
    p.add_argument("--parallel", default="auto", help="recordings side by side in one model forward")
    return p.parse_args(argv)


def number(text: str, what: str, low: int = 1) -> int:
    if not text.strip().isdigit() or int(text) < low:
        raise Refused(f"{what} must be a whole number of at least {low}, got '{text}'")
    return int(text)


# ----------------------------------------------------------------------------------------------- the training
def training_of(a: argparse.Namespace) -> Path:
    named = a.root / a.training
    folder = named if NAME.match(a.training) and named.is_dir() else Path(a.training)
    if not folder.is_dir():
        raise Refused(f"no recorded training '{a.training}' in {a.root} (the names are shown in the tab Head in training)")
    folder = folder.resolve()
    if not NAME.match(folder.name):
        raise Refused(f"'{folder.name}' cannot be the name of a run: letters, digits, '_', '-' and '.' only")
    return folder


def checkpoints(folder: Path, wanted: str, rehearse: bool) -> list[tuple[int, Path]]:
    at = folder / "checkpoints"
    found = {int(m[1]): p for p in (at.iterdir() if at.is_dir() else []) if (m := STEP.match(p.name))}
    if not found:
        raise Refused(f"the training '{folder.name}' has no saved checkpoints (checkpoints/step_*.ckpt)")
    steps = sorted(found)
    if wanted.strip():
        if not re.fullmatch(r"\s*\d+([,; ]+\d+)*\s*", wanted):
            raise Refused(f"Steps to check: numbers with commas, got '{wanted}'")
        asked = sorted({int(x) for x in re.findall(r"\d+", wanted)})
        if missing := [s for s in asked if s not in found]:
            raise Refused(f"no checkpoint at step {', '.join(map(str, missing))}; saved: {', '.join(map(str, steps))}")
        steps = asked
    if rehearse:
        steps = sorted({steps[0], steps[-1]})
    return [(s, found[s]) for s in steps]


def config_of(folder: Path, given: str) -> str:
    start = read_json(folder / "ledger" / "start.json") or {}
    meta = read_json(folder / "head" / "meta.json") or {}
    own = (start.get("settings") or {}).get("config") or meta.get("config")
    if own and given and own != given:
        print(f"[check] the training was made with the config {own}: that one is used, not {given}")
    if not (own or given):
        raise Refused("the training did not write down its config: choose the config")
    return str(own or given)


# ----------------------------------------------------------------------------------------------- the captures
def complete(run: Path) -> dict[str, list[int]] | None:
    """Frames of a capture that holds all it lists and did not fail."""
    man = read_json(run / "manifest.json")
    if not man or (read_json(run / "progress.json") or {}).get("state") == "failed":
        return None
    try:
        frames = M.T.frames_of(man)
        ok = sum(map(len, frames.values())) > 0 and all((run / "frames" / s / f"{i:06d}.json").is_file() for s, idx in frames.items() for i in idx)
    except (KeyError, TypeError, ValueError):
        return None
    return frames if ok else None


def foreign(run: Path, split: str, hashes: list[str]) -> bool:
    """The capture holds other data than was asked for: another split, or a recording that is not on the list."""
    man = read_json(run / "manifest.json") or {}
    got = {str(s.get("split_sha") or "").lower() for s in man.get("sequences") or []} - {""}
    return str((man.get("source") or {}).get("split") or "") != split or not got <= set(hashes)


def capture_options(a: argparse.Namespace, ctx: dict[str, Any]) -> list[str]:
    """The ``run_capture`` options that decide the config, and with it the recordings read: used by the captures and the listing."""
    return ["--config_name", ctx["config"], "--level", LEVEL, "--split", ctx["split"], "--data_root", a.data, "--dataset_name", a.dataset_name,
            "--overrides", *ctx["overrides"], f"loomy_data_config.local_dataset_version={{Usage.{ctx['split']}: {ctx['version']}}}"]


def capture_command(a: argparse.Namespace, ctx: dict[str, Any], ckpt: Path, run_id: str) -> list[str]:
    return [a.python, "-B", "-m", "gtdebug_capture.run_parallel", "--parallel", a.parallel, "--mode", "model", "--",
            "--checkpoint", str(ckpt), "--split_sha", ",".join(ctx["hashes"]),
            "--max_frames", str(ctx["frames"]), "--run_id", run_id, "--live-progress",     # no --sequences: all of the listed hashes
            *capture_options(a, ctx)]          # --overrides takes several values: kept last


def file_sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while block := fh.read(1 << 20):
            h.update(block)
    return h.hexdigest()


def capture(a: argparse.Namespace, ctx: dict[str, Any], out: Path, step: int, ckpt: Path) -> tuple[str, str]:
    """(run id, "" when it is complete, else why not). A finished capture with the same settings is used again."""
    key = {"checkpoint_sha256": file_sha(ckpt), **{k: ctx[k] for k in ("config", "split", "dataset", "version", "hashes", "frames", "overrides")}}
    base = f"{ctx['training']}_{'rehearse_' if a.mode == 'rehearse' else ''}step_{step}"
    n, run_id = 1, base
    while True:
        mark = read_json(out / "keys" / f"{run_id}.json")
        if mark and mark.get("ok") and mark.get("key") == key and complete(a.runs / run_id):
            print(f"[check] step {step}: captured already ({run_id})", flush=True)
            return run_id, ""
        if not (a.runs / run_id).exists():
            break
        n += 1
        run_id = f"{base}_{n}"
    free = shutil.disk_usage(a.runs if a.runs.is_dir() else out).free / 1e9
    if free < FREE_GB:
        return run_id, f"not captured: only {free:.0f} GB free on the disk of the runs, {FREE_GB} GB are needed"
    write_json(out / "keys" / f"{run_id}.json", {"key": key, "ok": False})
    print(f"[check] step {step}: capture starts ({run_id})", flush=True)
    code = subprocess.run(capture_command(a, ctx, ckpt, run_id), check=False).returncode
    if code != 0:
        return run_id, f"the capture failed (exit {code}); its own message is in the log"
    if not complete(a.runs / run_id):
        return run_id, "the capture wrote no complete run; its own message is in the log"
    if foreign(a.runs / run_id, ctx["split"], ctx["hashes"]):
        return run_id, "the capture holds other data than was asked for: not used"
    write_json(out / "keys" / f"{run_id}.json", {"key": key, "ok": True})
    return run_id, ""


# ----------------------------------------------------------------------------------------------- the result
def result_of(a: argparse.Namespace, ctx: dict[str, Any], rows: dict[int, dict[str, str]], cache: dict[str, M.Looks],
              out: Path, ended: bool) -> dict[str, Any]:
    """Measures what is captured and writes result.json. Rows whose frames differ from the others are marked as failed."""
    runs = {s: a.runs / r["run"] for s, r in sorted(rows.items()) if r["state"] == "captured"}
    frames = {s: complete(p) or {} for s, p in runs.items()}
    want = max(frames.values(), key=lambda f: sum(map(len, f.values())), default={})
    for s, f in frames.items():
        if f != want:
            rows[s].update(state="failed", why=f"other frames than the other steps ({sum(map(len, f.values()))} of "
                                               f"{sum(map(len, want.values()))}): it is captured again at the next start")
            (out / "keys" / f"{rows[s]['run']}.json").unlink(missing_ok=True)
    done = []
    for s in sorted(runs):
        if rows[s]["state"] == "captured":
            name = rows[s]["run"]
            if name not in cache:
                cache[name] = M.looks_of(runs[s], want)
            done.append((s, cache[name]))
    manifest = (read_json(runs[done[0][0]] / "manifest.json") or {}) if done else {}
    m = M.measure(done, manifest, ctx["per_frame"])
    ref = m["reference_step"]
    table = []
    for step, row in sorted(rows.items()):
        got = m["steps"].get(step)
        table.append({"step": step, "run": row["run"], "state": got["state"] if got else row["state"], "why": got["why"] if got else row["why"],
                      "limit": got["limit"] if got else None, "false_per_frame": got["false_per_frame"] if got else None,
                      "groups": M.groups_row(m["steps"][ref]["got"], got["got"]) if got and got["got"] else None})
    said = M.sentences(m)
    failed = [r for r in table if r["state"] == "failed"]
    said += [f"Step {r['step']} failed: {r['why']}." for r in failed]
    said += [f"Step {r['step']}: {r['why']}." for r in table if r["state"] != "failed" and r["why"]]
    seen = {str(s.get("split_sha") or "").lower() for s in manifest.get("sequences") or []} - {""}
    if seen and (gone := set(ctx["hashes"]) - seen):       # a list entry can hold several recordings: counted by hash
        said.append(f"{len(gone)} of the {len(ctx['hashes'])} entries of the list gave no frames (the project left them out).")
    status = "running" if not ended else "partly" if failed else "finished"
    doc = {"schema": SCHEMA, "version": VERSION, "status": status, "training": ctx["training"], "config": ctx["config"],
           "dataset": ctx["dataset"], "dataset_version": ctx["version"], "split": ctx["split"], "rehearsal": a.mode == "rehearse",
           "recordings": len(want), "recordings_asked": ctx["asked"], "frames": sum(map(len, want.values())),
           "frames_per_recording": ctx["frames"], "reference_step": ref, "false_per_frame": m["false_per_frame"], "rows": table,
           "sentences": said, "notes": ctx["notes"], "updated": time.strftime("%Y-%m-%d %H:%M:%S")}
    write_json(out / "result.json", doc)
    return doc


def prepare(a: argparse.Namespace) -> tuple[dict[str, Any], list[tuple[int, Path]], Path]:
    """Every check of the settings, and the list of recordings. Nothing of the training is written before all pass."""
    split = {"VAL": SPLIT}.get(a.split.strip().upper(), a.split.strip().upper())
    if split != SPLIT:
        raise Refused(f"only validation data is used (VALIDATION): '{a.split}' is refused, and there is no switch for that")
    folder = training_of(a)
    rehearse = a.mode == "rehearse"
    n, frames = REHEARSE if rehearse else (number(a.recordings, "Recordings"), number(a.frames, "Frames per recording"))
    try:
        per_frame = float(a.false_per_frame) if a.false_per_frame.strip() else None
    except ValueError:
        per_frame = -1.0
    if per_frame is not None and not (math.isfinite(per_frame) and per_frame > 0):
        raise Refused(f"False boxes per frame must be a number above 0, got '{a.false_per_frame}'")
    if a.parallel != "auto" and not (a.parallel.isdigit() and 1 <= int(a.parallel) <= 32):
        raise Refused(f"Recordings side by side: auto or a number 1-32, got '{a.parallel}'")
    config = config_of(folder, a.config)
    started = R.started_with(folder, a.command_runs or a.root.resolve().parent / "command_runs")
    notes, passed, a.dataset_name, a.dataset_version = R.started_as(started, split, config, a.dataset_name, a.dataset_version)
    finetune = any(o.startswith("train_checkpoint=") for o in started or [])
    if not a.data or not Path(a.data).is_dir():
        raise Refused(f"no dataset folder at '{a.data}': give the local folder that holds the validation part")
    if not NAME.match(a.dataset_name):
        raise Refused(f"the dataset name may only hold letters, digits, '_', '-' and '.', got '{a.dataset_name}'")
    version = number(a.dataset_version, "Dataset version")
    steps = checkpoints(folder, a.steps, rehearse)
    ctx = {"training": folder.name, "config": config, "split": split, "dataset": a.dataset_name, "version": version,
           "asked": n, "frames": frames, "per_frame": per_frame, "notes": notes, "overrides": passed}
    have = K.listed(a.python, LIST_TOOL, a.data, a.dataset_name, version, capture_options(a, ctx))
    hashes, how, path = K.recordings_list(a.root, have, a.dataset_name, version, n)
    notes += K.unseen(folder, have, hashes, finetune)
    notes += K.count_notes(have, hashes, n)
    if have.get("test") is None:
        notes.append(f"This data folder has no test part ({have.get('test_why') or 'no reason given'}): nothing to compare the list with.")
    ctx["hashes"] = hashes
    print(f"[check] {folder.name}: steps {', '.join(str(s) for s, _ in steps)}; {len(hashes)} {split} recordings ({how} list {path.name}), "
          f"{frames} frames each")
    for s in notes:
        print(f"[check] note: {s}")
    return ctx, steps, folder / ("heldout_rehearse" if rehearse else "heldout")


def say(doc: dict[str, Any], out: Path) -> int:
    print("")
    for r in doc["rows"]:
        g = (r["groups"] or {}).get("all")
        value = f"finds {g['share']:.1f} %" if g and g["share"] is not None else r["why"] or r["state"]
        print(f"[check]   step {r['step']}: {value}")
    for s in doc["sentences"]:
        print(f"[check] {s}")
    print(f"[check] saved: {out / 'result.json'}")
    bad = sum(r["state"] == "failed" for r in doc["rows"])
    if bad:
        print(f"[check] PARTLY: {bad} of {len(doc['rows'])} steps failed (above). Start again: finished captures are not repeated.")
        return 1
    if doc["rehearsal"]:
        print("[check] REHEARSAL DONE: it runs. Nothing can be concluded from it. Now start with 'All'.")
    elif doc["reference_step"] is None:
        print("[check] DONE, but NO COMPARISON: see above.")
    else:
        print("[check] DONE. The captures can be opened in Compare.")
    return 0


def main(argv: list[str] | None = None) -> int:
    a = parse(argv)
    try:
        ctx, steps, out = prepare(a)
    except Refused as e:
        print(f"[check] NOT STARTED: {e}", file=sys.stderr, flush=True)
        return 2
    rows = {s: {"run": "", "state": "waiting", "why": ""} for s, _ in steps}
    cache: dict[str, M.Looks] = {}
    result_of(a, ctx, rows, cache, out, ended=False)
    for k, (step, ckpt) in enumerate(steps, 1):
        print(f"[check] {k}/{len(steps)}: step {step}", flush=True)
        try:
            run_id, why = capture(a, ctx, out, step, ckpt)
        except OSError as e:
            run_id, why = "", f"{type(e).__name__}: {e.strerror or 'could not be read or written'}"
        rows[step] = {"run": run_id, "state": "failed" if why else "captured", "why": why}
        if why:
            print(f"[check] step {step} FAILED: {why}", flush=True)
        result_of(a, ctx, rows, cache, out, ended=False)
    doc = result_of(a, ctx, rows, cache, out, ended=True)
    with contextlib.suppress(BrokenPipeError):
        return say(doc, out)
    return 1


if __name__ == "__main__":
    sys.exit(main())
