"""The settings the tuning found (``tune.py`` writes them, ``overnight.py`` uses them): one small file per machine and user, beside the settings of the
workbench (``~/.config/gt_workbench/overnight_tuning.json``; ``userfile.py`` knows the place). Never in the repository or the dataset. Standard library only.
Beside it ``overnight_speed.json``: the best and the last speed of every config, from Tune and from whole nights (``note_speed``, ``board``).

    key = key_of("release_config", "/data/loomy")          # this machine, this config, this dataset
    save(Tuning("2026-12-30", workers=14, batch=8), key)
    load("release_config", "/data/loomy")                   # -> (Tuning(...), "") | (None, "") = nothing saved for this key | (None, "why not")"""

from __future__ import annotations

import contextlib
import importlib.util
import json
import os
import shutil
import subprocess
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

SCHEMA = "gtwb.overnight_tuning/1"
FILE = "overnight_tuning.json"
BOARD_SCHEMA, BOARD_FILE = "gtwb.overnight_speed/1", "overnight_speed.json"
USERFILE = Path(__file__).resolve().parents[2] / "backend" / "gtdebug_backend" / "settings" / "userfile.py"
MAX_WORKERS = 512


@dataclass(frozen=True)
class Tuning:
    date: str  # the day it was measured
    workers: int  # loader processes of the evaluator
    batch: int  # recordings at once, measured together with ``workers``
    slow_disk: bool = False  # with the data in the memory it was clearly faster


def path() -> Path:
    spec = importlib.util.spec_from_file_location("gtwb_userfile", USERFILE)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return Path(mod.user_file_path()).with_name(FILE)


def gpu_name() -> str:
    """The name of the first GPU; "" = not known."""
    exe = shutil.which("nvidia-smi")
    if not exe:
        return ""
    try:
        out = subprocess.run([exe, "--query-gpu=name", "--format=csv,noheader"], capture_output=True, text=True, timeout=10, check=False)
    except (OSError, subprocess.SubprocessError, ValueError):
        return ""
    return out.stdout.strip().split("\n")[0].strip() if out.returncode == 0 else ""


def key_of(config: str, data: str) -> dict[str, Any]:
    """What a tuning is valid for."""
    return {"config": config, "data": str(Path(data).resolve()), "threads": os.cpu_count() or 1, "gpu": gpu_name()}


def _entries(file: Path, schema: str = SCHEMA) -> list[dict[str, Any]]:
    """ValueError / OSError = there is a file, but it cannot be used."""
    if not file.exists():
        return []
    doc = json.loads(file.read_text(encoding="utf-8"))
    if not isinstance(doc, dict) or doc.get("schema") != schema or not isinstance(doc.get("entries"), list) or not all(isinstance(e, dict) for e in doc["entries"]):
        raise ValueError("not a tuning of this version")
    return doc["entries"]


def _tuning(entry: dict[str, Any]) -> Tuning:
    v = entry.get("tuning")
    t = Tuning(**v) if isinstance(v, dict) else None
    if t is None or type(t.workers) is not int or not 1 <= t.workers <= MAX_WORKERS or type(t.batch) is not int or not 1 <= t.batch <= MAX_WORKERS or type(t.slow_disk) is not bool or not isinstance(t.date, str):
        raise ValueError("a value is missing or not possible")
    return t


def load(config: str, data: str) -> tuple[Tuning | None, str]:
    """The tuning for this machine, config and dataset and, when there is a file that cannot be used, why."""
    file: Path | str = FILE
    try:
        file = path()
        entries = _entries(file)
        key = key_of(config, data) if entries else {}
        return next((_tuning(e) for e in entries if e.get("key") == key), None), ""
    except (OSError, ValueError, TypeError) as exc:
        return None, f"the saved tuning cannot be read ({type(exc).__name__}), so the usual settings are used. Run Tune again, it writes a new one: {file}"


def save(tuning: Tuning, key: dict[str, Any]) -> Path:
    """Replaces what was saved for this key; the others stay. A damaged file is replaced as a whole."""
    file = path()
    others: list[dict[str, Any]] = []
    with contextlib.suppress(OSError, ValueError):
        others = [e for e in _entries(file) if e.get("key") != key]
    return _write(file, SCHEMA, [*others, {"key": key, "tuning": asdict(tuning)}])


def _write(file: Path, schema: str, entries: list[dict[str, Any]]) -> Path:
    file.parent.mkdir(parents=True, exist_ok=True)
    tmp = file.with_suffix(f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps({"schema": schema, "entries": entries}, indent=1), encoding="utf-8")
    os.replace(tmp, file)
    return file


# ------------------------------------------------------------------------------------------------ the speed of every config
@dataclass(frozen=True)
class Speed:
    kind: str  # tune | night
    date: str
    version: str  # of the workbench
    frames_s: float  # predictions only, without the start-ups
    batch: int
    workers: int
    gpu_pct: float | None = None
    startup_s: float | None = None
    run: str = ""  # its name in Run Control


def _speed(v: Any) -> Speed:
    s = Speed(**v)
    if not isinstance(s.frames_s, int | float) or s.frames_s <= 0 or type(s.batch) is not int or type(s.workers) is not int:
        raise ValueError("a value is missing or not possible")
    return s


def note_speed(speed: Speed, key: dict[str, Any]) -> bool:
    """Keeps it as the last speed of this config, and as the best one when it is. True = the best so far."""
    file = path().with_name(BOARD_FILE)
    entries: list[dict[str, Any]] = []
    with contextlib.suppress(OSError, ValueError):
        entries = _entries(file, BOARD_SCHEMA)
    best = None
    with contextlib.suppress(TypeError, ValueError, KeyError):
        best = next((_speed(e["best"]) for e in entries if e.get("key") == key), None)
    first = best is None or speed.frames_s >= best.frames_s
    _write(file, BOARD_SCHEMA, [*(e for e in entries if e.get("key") != key), {"key": key, "best": asdict(speed if best is None or first else best), "last": asdict(speed)}])
    return first


def board() -> dict[str, Any]:
    """{rows: [{config, data, gpu, threads, best, last}], problem}, the fastest first. ``problem``: why the file could not be read."""
    file: Path | str = BOARD_FILE
    try:
        file = path().with_name(BOARD_FILE)
        rows: list[dict[str, Any]] = [{**{k: str(e["key"][k]) for k in ("config", "data", "gpu", "threads")}, "best": asdict(_speed(e["best"])), "last": asdict(_speed(e["last"]))} for e in _entries(file, BOARD_SCHEMA)]
    except (OSError, ValueError, TypeError, KeyError) as exc:
        return {"rows": [], "problem": f"the saved speeds cannot be read ({type(exc).__name__}); the next Tune writes a new file: {file}"}
    return {"rows": sorted(rows, key=lambda r: -r["best"]["frames_s"]), "problem": ""}
