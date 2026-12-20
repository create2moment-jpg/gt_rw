"""``profile/records.jsonl`` + ``profile/meta.json`` (schemas/profile.md, raw v1.0.0)."""
from __future__ import annotations

import json
import os
from collections.abc import Iterable
from pathlib import Path
from typing import Any


class ProfileSink:
    def __init__(self, profile_dir: Path | str) -> None:
        self.dir = Path(profile_dir)
        self.dir.mkdir(parents=True, exist_ok=True)

    def write_meta(self, meta: dict[str, Any]) -> None:
        tmp = self.dir / "meta.json.part"
        tmp.write_text(json.dumps(meta, indent=1, default=str), encoding="utf-8")
        os.replace(tmp, self.dir / "meta.json")

    def append(self, records: Iterable[dict[str, Any]]) -> None:
        text = "".join(json.dumps(r, separators=(",", ":"), default=str) + "\n" for r in records)
        if text:
            with open(self.dir / "records.jsonl", "a", encoding="utf-8") as fh:
                fh.write(text)
