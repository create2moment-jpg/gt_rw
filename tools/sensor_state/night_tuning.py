"""The settings the tuning found (``tune.py`` writes them, ``overnight.py`` uses them): one small file per machine and user, beside the settings of the
workbench (``~/.config/gt_workbench/overnight_tuning.json``; ``userfile.py`` knows the place). Never in the repository or the dataset. Standard library only.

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
USERFILE = Path(__file__).resolve().parents[2] / "backend" / "gtdebug_backend" / "settings" / "userfile.py"
MAX_WORKERS = 512


@dataclass(frozen=True)
class Tuning:
    date: str  # the day it was measured
    workers: int  # loader processes of the evaluator
    batch: int  # measured with this batch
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


def _entries(file: Path) -> list[dict[str, Any]]:
    """ValueError / OSError = there is a file, but it cannot be used."""
    if not file.exists():
        return []
    doc = json.loads(file.read_text(encoding="utf-8"))
    if not isinstance(doc, dict) or doc.get("schema") != SCHEMA or not isinstance(doc.get("entries"), list) or not all(isinstance(e, dict) for e in doc["entries"]):
        raise ValueError("not a tuning of this version")
    return doc["entries"]


def _tuning(entry: dict[str, Any]) -> Tuning:
    v = entry.get("tuning")
    t = Tuning(**v) if isinstance(v, dict) else None
    if t is None or type(t.workers) is not int or not 1 <= t.workers <= MAX_WORKERS or type(t.batch) is not int or type(t.slow_disk) is not bool or not isinstance(t.date, str):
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
    file.parent.mkdir(parents=True, exist_ok=True)
    tmp = file.with_suffix(f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps({"schema": SCHEMA, "entries": [*others, {"key": key, "tuning": asdict(tuning)}]}, indent=1), encoding="utf-8")
    os.replace(tmp, file)
    return file
