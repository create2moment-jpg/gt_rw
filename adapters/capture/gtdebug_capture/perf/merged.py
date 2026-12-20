"""The report of a parallel run: the parent builds it after ``merge_parts`` moved every part's ``profile/`` to
``profile/parts/p<i>``. Errors become a printed line and a manifest note, never a failed run."""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

from .profiler import SCHEMA_RAW, SCHEMA_VERSION


def _manifest_note(run_dir: Path, text: str) -> None:
    mf = run_dir / "manifest.json"
    try:
        old = mf.read_text(encoding="utf-8")
        man = json.loads(old)
        man.setdefault("model", {}).setdefault("notes", []).append({"id": "PERF", "level": "info", "text": text})
        pretty = "\n" in old.strip()   # keep the manifest's own style (merge_parts indents, the writer is compact)
        tmp = mf.with_name(mf.name + ".part")
        tmp.write_text(json.dumps(man, indent=1) if pretty else json.dumps(man, separators=(",", ":")), encoding="utf-8")
        os.replace(tmp, mf)
    except (OSError, ValueError):
        pass


def build_merged(run_dir: Path | str, *, run_id: str, mode: str, origin: str, elapsed_s: float,
                 strict: bool = False) -> str:
    """Write the parent's meta, then summary.json / report.md / report.html of the merged profile. Returns the note
    (also added to the merged bundle's manifest)."""
    run = Path(run_dir)
    try:
        pdir = run / "profile"
        pdir.mkdir(exist_ok=True)
        (pdir / "meta.json").write_text(json.dumps({
            "schema": SCHEMA_RAW, "schema_version": SCHEMA_VERSION, "run_id": run_id, "part": None, "mode": mode,
            "origin": origin, "state": "finished", "wall_ms": elapsed_s * 1000.0, "orchestrator": True,
            "t0_wall_ns": time.time_ns()}, indent=1), encoding="utf-8")
        from perfkit import report

        s = report.build(pdir)
        for line in s["console"]:
            print(line, flush=True)
        note = f"performance report of the merged run ({mode}): profile/report.html; verdict {s['verdict']['class']}"
    except Exception as e:
        if strict:
            raise
        note = f"performance report of the merged run failed: {type(e).__name__}: {e}"
        print(f"perf: {note} (the merged bundle is not affected)", file=sys.stderr, flush=True)
    _manifest_note(run, note)
    return note
