"""Starts a short training of the model project with the recorder on, and says afterwards what it has recorded.

Standard library only; the training itself runs in the model environment as its own process. Everything one training
writes lies in one new folder: ``head/`` (the recorder), ``ledger/`` (every batch, off with ``--no-ledger``),
``checkpoints/`` (weights at chosen steps), ``project/`` (what the project writes itself). Nothing is sent anywhere: the variables of the cloud and of the tracking servers are taken
out of the environment, so the project logs into a local file.

Exit codes: 0 recorded; 1 the training failed or nothing was recorded; 2 the settings are not usable.
"""
from __future__ import annotations

import argparse
import contextlib
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.\-]{0,80}$")
CLOUD = ("MLFLOW_", "AZUREML_", "WANDB_", "DATABRICKS_")
PRESETS = {     # steps, look at a batch every … updates, steps with a checkpoint
    "smoke": (20, 5, "0"),
    "finetune": (1000, 23, "0,100,300,1000"),
    "night": (0, 53, "0,100,300,1000,3000,10000"),
}


def parse(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mode", choices=tuple(PRESETS), default="smoke")
    p.add_argument("--name", default="")
    p.add_argument("--root", required=True, help="folder that holds all recorded trainings")
    p.add_argument("--reference", required=True)
    p.add_argument("--python", required=True)
    p.add_argument("--config", required=True)
    p.add_argument("--checkpoint", default="")
    p.add_argument("--data", default="", help="local dataset folder; empty = where the config reads from")
    p.add_argument("--dataset-name", default="")
    p.add_argument("--versions", default="", help="TRAIN and VAL version, e.g. 13,14; empty = the config's")
    p.add_argument("--steps", default="")
    p.add_argument("--hours", default="")
    p.add_argument("--batch", default="")
    p.add_argument("--workers", default="")
    p.add_argument("--learning-rate", default="")
    p.add_argument("--every", default="")
    p.add_argument("--checkpoint-steps", default=None)
    p.add_argument("--extra", default="", help="more overrides of the config, separated by spaces")
    p.add_argument("--seed", default="", help="fixes the start weights and the order of the data; empty = the config's (data: another order each run)")
    p.add_argument("--no-ledger", action="store_true", help="do not write down every batch")
    p.add_argument("--ledger-parts", default="all",
                   help="which extra parts the ledger records: all (default), none, or some of slices,time,signal,print")
    p.add_argument("--dry-run", action="store_true")
    return p.parse_args(argv)


def number(text: str, what: str, kind: type = int, low: float = 1) -> float | int | None:
    if not str(text).strip():
        return None
    try:
        v = kind(str(text).strip())
    except ValueError:
        raise SystemExit(stop(f"{what} must be a number, got '{text}'")) from None
    if v < low:
        raise SystemExit(stop(f"{what} must be at least {low:g}, got {v:g}"))
    return v


def stop(words: str) -> int:
    print(f"[training] NOT STARTED: {words}", file=sys.stderr, flush=True)
    return 2


MAX_SEED = 2**32 - 1                   # what the data module draws its own seed from
PARTS = {"slices": "slices", "time": "time_check", "signal": "signal", "print": "fingerprint"}   # name -> ledger switch


def parts_off(text: str) -> list[str]:
    """The switches to turn off for ``--ledger-parts``."""
    words = {w for w in re.split(r"[,; ]+", text.strip().lower()) if w}
    if words <= {"all"}:
        return []
    if words == {"none"}:
        words = set()
    elif unknown := words - set(PARTS):
        raise SystemExit(stop(f"Ledger parts: all, none or some of {', '.join(PARTS)}; got '{', '.join(sorted(unknown))}'"))
    return [switch for name, switch in PARTS.items() if name not in words]


def overrides(a: argparse.Namespace, folder: Path) -> list[str]:
    steps, every, saves = PRESETS[a.mode]
    steps = number(a.steps, "Steps") or steps
    every = number(a.every, "Look every") or every
    saves = saves if a.checkpoint_steps is None else a.checkpoint_steps.strip()
    if saves and not re.fullmatch(r"\d+([,; ]+\d+)*", saves):
        raise SystemExit(stop(f"Checkpoints at steps: numbers with commas between them, got '{saves}'"))
    saves = ",".join(re.findall(r"\d+", saves))
    out = ["run_mode=LONG", "runtime_environment=LOCAL", "trainer.devices=1", "trainer.num_sanity_val_steps=0",
           "trainer.limit_val_batches=0",                 # validation reads other data and takes longer than the training here
           "visualization_config.enable_writer=False", "enable_debug_data_logging=false",   # the second one uploads at the end
           f"trainer.callbacks.GtHeadRecorder.out={(folder / 'head').as_posix()}",
           f"trainer.callbacks.GtHeadRecorder.every={every}",
           f"trainer.callbacks.GtHeadRecorder.write={5 if a.mode == 'smoke' else 50}",
           f"trainer.callbacks.GtHeadRecorder.note={a.mode}"]
    if steps:
        out.append(f"trainer.max_steps={steps}")
    if a.mode == "night":
        minutes = round(float(number(a.hours, "Hours", float, 0.1) or 8) * 60)
        out.append(f"trainer.max_time={minutes // 1440:02d}:{minutes // 60 % 24:02d}:{minutes % 60:02d}:00")
    out += [f"trainer.callbacks.GtStepCheckpoints.folder={(folder / 'checkpoints').as_posix()}",
            f"trainer.callbacks.GtStepCheckpoints.steps='{saves}'"]
    if not a.no_ledger:
        out += [f"trainer.callbacks.GtTrainingLedger.out={(folder / 'ledger').as_posix()}",
                f"trainer.callbacks.GtTrainingLedger.config={a.config}",
                f"trainer.callbacks.GtTrainingLedger.note={a.mode}",
                f"trainer.callbacks.GtTrainingLedger.flush={5 if a.mode == 'smoke' else 50}"]
        if a.checkpoint:
            out.append(f"trainer.callbacks.GtTrainingLedger.checkpoint={Path(a.checkpoint).as_posix()}")
        out += [f"trainer.callbacks.GtTrainingLedger.{switch}=False" for switch in parts_off(a.ledger_parts)]
    seed = number(a.seed, "Random seed", low=0)
    if seed is not None:
        if seed > MAX_SEED:
            raise SystemExit(stop(f"Random seed must be at most {MAX_SEED}, got {seed}"))
        # the second one orders the data; without it the data module draws another one in every run
        out += [f"training_config.seed={seed}", f"loomy_data_config.seed={seed}"]
    if a.checkpoint:
        out.append(f"train_checkpoint={Path(a.checkpoint).as_posix()}")
    if a.data:
        out += ["loomy_data_config.use_local_dataset=True", f"loomy_data_config.local_dataset_basepath={Path(a.data).as_posix()}"]
        if a.dataset_name:
            out.append(f"loomy_data_config.local_dataset_name={a.dataset_name}")
        if a.versions:
            v = re.fullmatch(r"\s*(\d+)\s*[,; ]\s*(\d+)\s*", a.versions)
            if not v:
                raise SystemExit(stop(f"Dataset versions: two numbers, for TRAIN and VAL, e.g. 13,14, got '{a.versions}'"))
            out.append(f"loomy_data_config.local_dataset_version={{Usage.TRAINING: {v[1]}, Usage.VALIDATION: {v[2]}}}")
    if b := number(a.batch, "Batch size"):
        out.append(f"loomy_data_config.batch_size_train={b}")
    w = number(a.workers, "Data workers", low=0)
    if w is not None:
        out.append(f"loomy_data_config.num_workers_train={w}")
    if r := number(a.learning_rate, "Learning rate", float, 1e-12):
        out.append(f"training_config.lr_scheduler_config.learning_rate={r}")
    return out + a.extra.split()


def environment(reference: str) -> dict[str, str]:
    env = {k: v for k, v in os.environ.items() if not k.startswith(CLOUD)}
    env.update(PYTHONDONTWRITEBYTECODE="1", PYTHONUNBUFFERED="1", WANDB_MODE="disabled",
               MLFLOW_DISABLE_TELEMETRY="true", DO_NOT_TRACK="true")
    return env


def ledger_words(start: dict) -> list[str]:
    """What the ledger says about the start of the training, in two or three sentences."""
    said = []
    weights = start.get("weights") or {}
    if weights.get("compared"):
        parts = weights.get("parts", {})
        total = sum(p["weights"] for p in parts.values())
        same = sum(p["same"] for p in parts.values())
        other = sorted(k for k, p in parts.items() if p["same"] < p["weights"])
        said.append(f"Weights: {100 * same / max(total, 1):.1f} % are those of the checkpoint"
                    + (f"; not (all of) these parts: {', '.join(other[:6])}" + (" and more" if len(other) > 6 else "") if other else "") + ".")
    else:
        said.append(f"Weights: not compared ({weights.get('why') or 'no reason given'}).")
    s = start.get("settings") or {}
    warmup, planned, steps = s.get("warmup_steps"), s.get("planned_steps"), start.get("steps", 0)
    if warmup and planned and warmup >= planned:
        said.append(f"Learning rate: the warm-up takes {warmup} steps and the run {planned}, so it never reaches the planned rate.")
    if s.get("time_limit") is False and start.get("status") == "finished" and planned and steps < planned:
        said.append(f"The training ended early: {steps} of {planned} steps.")
    empty = sorted(k for k, v in (start.get("kinds") or {}).items() if not v.get("recordings"))
    if empty:
        said.append(f"No recording at all for: {', '.join(empty)}. Each epoch then ends early and repeats the same short data.")
    return said


def result(folder: Path, rc: int, ledger: bool = True) -> int:
    """What the training left, in words. Success means: it ended by itself AND the recorder has looked at the head."""
    meta: dict = {}
    with contextlib.suppress(OSError, ValueError):
        meta = json.loads((folder / "head" / "meta.json").read_text(encoding="utf-8"))
    print("", flush=True)
    if not meta:
        print("[training] NOTHING RECORDED: the training stopped before its first step. The reason stands above, at the last error.")
        return 1
    for s in meta.get("said", []):
        print(f"[training]   {s}")
    for s in meta.get("problems", []):
        print(f"[training]   PROBLEM: {s}")
    problems = list(meta.get("problems", []))
    if ledger:
        start: dict = {}
        with contextlib.suppress(OSError, ValueError):
            start = json.loads((folder / "ledger" / "start.json").read_text(encoding="utf-8"))
        if not start:
            problems.append("no ledger was written: the reason stands above, at the lines with [ledger]")
            print(f"[training]   PROBLEM: {problems[-1]}")
        else:
            for s in ledger_words(start):
                print(f"[training]   {s}")
            for s in start.get("problems", []):
                print(f"[training]   PROBLEM (ledger): {s}")
            if start.get("status") == "ledger stopped":
                problems.append("ledger stopped")
    saved = sorted((folder / "checkpoints").glob("*.ckpt")) if (folder / "checkpoints").is_dir() else []
    print(f"[training]   {len(saved)} checkpoints" + (f", {sum(f.stat().st_size for f in saved) / 1e9:.1f} GB together" if saved else ""))
    ok = rc == 0 and meta.get("looks", 0) > 0 and not problems
    if ok:
        print(f"[training] DONE, {meta.get('step')} steps. Look at it: tab 'Head in training', training '{folder.name}'.")
    elif meta.get("looks", 0) > 0:
        print(f"[training] PARTLY: {meta.get('step')} steps are recorded, but there were problems (above"
              + (f"; the training ended with code {rc}" if rc else "") + "). Tab 'Head in training' shows what there is.")
    else:
        print("[training] NOT USABLE: the head was never looked at (reason above).")
    return 0 if ok else 1


def main(argv: list[str] | None = None) -> int:
    a = parse(argv)
    name = a.name.strip() or f"{time.strftime('%Y_%m_%d_%H%M%S')}_{a.mode}"
    if not NAME.match(name):
        return stop(f"the name may only hold letters, digits, '_', '-' and '.', got '{name}'")
    if not (Path(a.reference) / "xtorch_usecases").is_dir():
        return stop(f"no model project at {a.reference} (Settings > Paths & variables > Model project)")
    if a.mode == "finetune" and not a.checkpoint:
        return stop("a short fine-tune needs a checkpoint to start from")
    if a.checkpoint and not Path(a.checkpoint).is_file():
        return stop(f"no checkpoint file at {a.checkpoint}")
    if a.data and not Path(a.data).is_dir():
        return stop(f"no dataset folder at {a.data}")
    folder = Path(a.root).resolve() / name
    if folder.exists():
        return stop(f"a training called '{name}' exists already; choose another name")
    try:
        more = overrides(a, folder)
    except SystemExit as e:
        return int(e.code or 2)
    cmd = [a.python, "-B", "-m", "gtdebug_capture.train_stats", "--config_name", a.config, "--run_mode", "long",
           "--environment", "AZURE", "--output_folder", str(folder / "project"), "--overrides", *more]
    words = {"smoke": "20 steps, to see whether everything works", "finetune": "a short fine-tune", "night": "one night"}[a.mode]
    print(f"[training] {words}. Folder: {folder}")
    print("[training] starts from " + (f"the checkpoint {Path(a.checkpoint).name}" if a.checkpoint else
                                       "new weights (encoders: whatever the config loads by itself)"))
    print("[training] the learning rate follows the plan of the config, which is made for the full training: a short run stays in its warm-up.")
    print("[training] " + " ".join(cmd), flush=True)
    if a.dry_run:
        print("[training] only shown, nothing was started")
        return 0
    free = shutil.disk_usage(Path(a.root).resolve().anchor).free / 1e9
    if free < 20:
        return stop(f"only {free:.0f} GB free on the disk of {a.root}; 20 GB are needed")
    (folder / "project").mkdir(parents=True)
    started = {"schema": "gtdebug.training_start", "version": 1, "mode": a.mode, "config": a.config, "overrides": more}
    (folder / "started.json").write_text(json.dumps(started, indent=1), encoding="utf-8")      # heldout.py builds the same model from it
    rc = subprocess.call(cmd, env=environment(a.reference), cwd=folder / "project")     # the project writes ./outputs
    return result(folder, rc, ledger=not a.no_ledger)


if __name__ == "__main__":
    sys.exit(main())
