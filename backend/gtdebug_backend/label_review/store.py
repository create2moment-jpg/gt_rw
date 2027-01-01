"""The answers: one file of JSON lines that only grows, beside the settings file of the user. The last line of a case counts.

It is the only file this package writes. Every answer is one append, so an interrupted write damages at most its own line; such a line is skipped and named.
"""
from __future__ import annotations

import json
import os
import threading
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ..api.errors import StoreError
from .core import Answer, newer, read_answer

_lock = threading.Lock()          # one writer at a time in this process, whoever opened the file


class StoreProblem(StoreError):
    """The file of the answers cannot be read or written; the message says what to do."""

    status = 409
    code = "label_review_file"


@dataclass(frozen=True)
class Content:
    answers: Mapping[str, Answer]
    damaged_lines: tuple[int, ...]          # counted from 1


def path_beside(settings_file: str) -> Path:
    return Path(settings_file).parent / "label_review" / "judgements.jsonl"


class Judgements:
    def __init__(self, path: Path) -> None:
        self.path = path

    def read(self) -> Content:
        return self._parse(self._bytes())

    def append(self, record: Mapping[str, Any]) -> Content:
        """Store one answer and give back all of them. Raises :class:`StoreProblem` when it was not stored."""
        with _lock:
            before = self._bytes()
            self._parse(before)          # a file of a newer workbench is left alone
            start = b"" if not before or before.endswith(b"\n") else b"\n"          # end a line that was cut off
            data = start + json.dumps(record, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode("utf-8") + b"\n"
            try:
                self.path.parent.mkdir(parents=True, exist_ok=True)
                with open(self.path, "ab", buffering=0) as f:
                    if f.write(data) != len(data):
                        raise OSError("the disk is full")
                    os.fsync(f.fileno())
            except OSError as e:
                raise StoreProblem(f"The answer was not saved ({e.strerror or e}). Free some space or allow writing to {self.path}, then press Try again.") from e
        return self._parse(before + data)

    def _bytes(self) -> bytes:
        try:
            return self.path.read_bytes()
        except FileNotFoundError:
            return b""
        except OSError as e:
            raise StoreProblem(f"The earlier answers cannot be read ({e.strerror or e}). Allow reading {self.path}, then press Try again.") from e

    def _parse(self, raw: bytes) -> Content:
        answers: dict[str, Answer] = {}
        damaged: list[int] = []
        for n, line in enumerate(raw.split(b"\n"), 1):
            if not line.strip():
                continue
            try:
                doc = json.loads(line)
                if newer(doc):
                    raise StoreProblem(f"The answers in {self.path} were written by a newer workbench. Update this workbench, then judge on; the file was not changed.")
                case_id, answer = read_answer(doc)
            except (ValueError, RecursionError):
                damaged.append(n)
                continue
            answers[case_id] = answer
        return Content(answers, tuple(damaged))
