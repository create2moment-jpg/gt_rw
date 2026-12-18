"""Shared helpers of the probe scripts (run with the model environment's python, the reference + adapters on
PYTHONPATH). Every probe writes exactly one JSON file (``--json_out``) and anything else only below its ``--run_dir``
(inside the workspace; the capture adapter's safety layer redirects caches / temp / cwd there before torch or
reference imports)."""
from __future__ import annotations

import json
import os
import sys
import time
import traceback
from pathlib import Path
from typing import Any

sys.dont_write_bytecode = True


def isolate(run_dir: str | os.PathLike) -> tuple[Any, Path]:
    """apply the capture adapter's isolation for ``run_dir``; returns (layout, run_dir). Before torch imports."""
    from gtdebug_capture import safety  # pyrefly: ignore[missing-import]

    layout = safety.resolve_layout()
    rd = Path(run_dir).resolve()
    rd.mkdir(parents=True, exist_ok=True)
    safety.apply_isolation(rd, reference=layout.reference, workspace_root=layout.output_root)
    cwd = rd / "_env" / "cwd"
    cwd.mkdir(parents=True, exist_ok=True)
    os.chdir(cwd)
    return layout, rd


def write_json(path: str | os.PathLike, doc: dict) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + ".tmp")
    tmp.write_text(json.dumps(doc, indent=1, default=str), encoding="utf-8")
    os.replace(tmp, p)


def guarded_main(fn: Any, json_out: str) -> int:
    """Run ``fn() -> dict``; on an exception write {ok: false, error, traceback} so the stage can report it."""
    t0 = time.monotonic()
    doc: dict[str, Any]
    try:
        doc = fn()
        doc.setdefault("ok", True)
    except BaseException as e:  # report everything, including SystemExit from the adapters
        doc = {"ok": False, "error": f"{type(e).__name__}: {e}", "traceback": traceback.format_exc()[-4000:]}
    doc["seconds"] = round(time.monotonic() - t0, 2)
    write_json(json_out, doc)
    print(json.dumps({k: v for k, v in doc.items() if k != "traceback"}, default=str)[:4000], flush=True)
    return 0 if doc.get("ok") else 1


def capture_argv(a: Any, extra: list[str] | None = None) -> list[str]:
    """run_capture argv from the common probe options."""
    argv = ["--config_name", a.config_name, "--split", a.split]
    if getattr(a, "checkpoint", None):
        argv += ["--checkpoint", a.checkpoint]
    else:
        argv += ["--random_weights"]
    if getattr(a, "data_root", None):
        argv += ["--data_root", a.data_root]
    if getattr(a, "dataset_name", None):
        argv += ["--dataset_name", a.dataset_name]
    if getattr(a, "allow_data_read_from_reference", False):
        argv += ["--allow_data_read_from_reference"]
    if getattr(a, "split_sha", None):
        argv += ["--split_sha", a.split_sha]
    if getattr(a, "overrides", None):
        argv += ["--overrides", *a.overrides]
    return argv + list(extra or [])


def add_common(ap: Any) -> None:
    ap.add_argument("--json_out", required=True)
    ap.add_argument("--run_dir", required=True)
    ap.add_argument("--config_name", default="sparse_detection_temporal_1v5r_loomy_trifocal")
    ap.add_argument("--split", default="TINY_VAL")
    ap.add_argument("--data_root", default=None)
    ap.add_argument("--dataset_name", default=None)
    ap.add_argument("--checkpoint", default=None)
    ap.add_argument("--allow_data_read_from_reference", action="store_true")
    ap.add_argument("--overrides", nargs="*", action="extend", default=[])  # repeated flags accumulate
    ap.add_argument("--split_sha", default=None, help="Loomy split SHA(s), comma-separated")
