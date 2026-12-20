"""One call that turns a profile folder into summary.json + report.md + report.html (used by the capture at the end of
a run and by the parallel parent after the merge)."""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from .actions import actions
from .classify import classify
from .raw import load_raw, profile_dir_of
from .render import console_lines, render_html, render_md
from .summary import summarize


def _write(path: Path, text: str) -> None:
    tmp = path.with_name(path.name + ".part")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def build(run_or_profile_dir: Path | str, warmup: int | None = None) -> dict[str, Any]:
    """Summarise, classify, rank the actions and write the three report files next to the raw records. Returns the
    summary (with ``verdict``, ``actions`` and ``console``)."""
    pdir = profile_dir_of(run_or_profile_dir)
    s = summarize(load_raw(pdir), warmup)
    s["verdict"] = classify(s)
    s["actions"] = actions(s, s["verdict"])
    s["console"] = console_lines(s)
    _write(pdir / "summary.json", json.dumps(s, indent=1))
    _write(pdir / "report.md", render_md(s))
    _write(pdir / "report.html", render_html(s))
    return s
