"""The folder one recorded training writes. Plain JSON, one line per entry, so a stopped training stays readable.

``meta.json``         what was trained and how, problems, and ``said``: the state of the recorder in plain sentences
``head_stats.jsonl``  {"kind": "all", "step", "steps", "values": {name: [mean, std, n]}}     every step, averaged
                      {"kind": "look", "step", "values": {name: [sum, count]}}               one batch looked at closely
``points.jsonl``      {"step", "points": [[x, y, z], ...]}   learned start points in metres
"""
from __future__ import annotations

import json
import os
import time
from typing import Any

SCHEMA = "gtdebug.head_stats"
VERSION = 1


class Folder:
    def __init__(self, path: str) -> None:
        self.path = path
        self.meta: dict[str, Any] = {"schema": SCHEMA, "version": VERSION, "status": "running",
                                     "started": time.strftime("%Y-%m-%d %H:%M:%S"), "problems": [], "said": []}
        os.makedirs(path, exist_ok=False)      # a folder belongs to one training: never mix two

    def add(self, name: str, entry: dict[str, Any]) -> None:
        with open(os.path.join(self.path, name), "a", encoding="utf-8", newline="\n") as fh:
            fh.write(json.dumps(entry, separators=(",", ":"), allow_nan=False) + "\n")

    def save_meta(self) -> None:
        target = os.path.join(self.path, "meta.json")
        with open(target + ".part", "w", encoding="utf-8", newline="\n") as fh:
            json.dump(self.meta, fh, indent=1, allow_nan=False)
        os.replace(target + ".part", target)
