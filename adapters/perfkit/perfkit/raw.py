"""Loading the raw profile of one run: a single process (``profile/``) or a parallel run (``profile/parts/p<i>/``)."""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass
class RawProfile:
    meta: dict[str, Any]
    records: list[dict[str, Any]] = field(default_factory=list)
    parts: list[RawProfile] = field(default_factory=list)   # parallel run: one per part (empty for a single process)
    bad_lines: int = 0                                       # undecodable record lines (a crashed writer's last line)


def profile_dir_of(path: Path | str) -> Path:
    """``path`` may be a run folder (with ``profile/``) or the profile folder itself."""
    p = Path(path)
    return p / "profile" if (p / "profile").is_dir() else p


def _read_json(p: Path) -> dict[str, Any]:
    try:
        with open(p, encoding="utf-8") as fh:
            obj = json.load(fh)
    except (OSError, ValueError):
        return {}
    return obj if isinstance(obj, dict) else {}


def read_one(pdir: Path) -> RawProfile:
    meta = _read_json(pdir / "meta.json")
    records: list[dict[str, Any]] = []
    bad = 0
    rec = pdir / "records.jsonl"
    if rec.is_file():
        with open(rec, encoding="utf-8", errors="replace") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                except ValueError:
                    bad += 1
                    continue
                if isinstance(obj, dict):
                    records.append(obj)
    return RawProfile(meta=meta, records=records, bad_lines=bad)


def load_raw(path: Path | str) -> RawProfile:
    """Load a run's raw profile. A folder with ``parts/p<i>/`` is a parallel run: one RawProfile per part (a part
    without records, e.g. a failed process, is kept with its meta so the report can name it)."""
    pdir = profile_dir_of(path)
    if not pdir.is_dir():
        raise FileNotFoundError(f"no profile folder at {pdir}")
    parts_dir = pdir / "parts"
    own = read_one(pdir)
    if parts_dir.is_dir():
        subs = sorted((d for d in parts_dir.iterdir() if d.is_dir()),
                      key=lambda d: (len(d.name), d.name))   # p2 before p10
        own.parts = [read_one(d) for d in subs]
        for d, part in zip(subs, own.parts, strict=True):
            part.meta["part"] = d.name   # one label per part: its folder p<shard number>
    if not own.meta and not own.records and not own.parts:
        raise FileNotFoundError(f"{pdir} holds no raw profile (meta.json / records.jsonl)")
    return own
