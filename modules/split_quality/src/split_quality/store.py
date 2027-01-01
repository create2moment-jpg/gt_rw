"""The decision folder: written in one go, and read back only when nothing in it has changed."""

from __future__ import annotations

import json
import os
import shutil
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .decide import CheckInfo, Decision, DecisionError, Reason, SplitVerdict
from .policy import parse_policy
from .records import InputError, Source, check_schema, digest, require, schema


def write_text(path: Path, text: str) -> None:
    """Beside the target first and then renamed, so a stop never leaves half a file."""
    part = path.with_name(path.name + ".part")
    part.write_text(text, encoding="utf-8", newline="\n")
    os.replace(part, path)


def check_target(folder: Path) -> None:
    """An old list must never stand beside a new decision, so every decision gets its own folder."""
    require(folder.resolve() != Path.cwd(), "the result folder is the folder you are in; choose a new folder for this decision")
    require(not folder.exists() or (folder.is_dir() and not any(folder.iterdir())), f"{folder} is not empty; choose a new folder for this decision")


def write_decision(decision: Decision, folder: Path, more: Mapping[str, str]) -> None:
    """Writes all files or none. ``more``: further files by name, e.g. the report. ``selection.txt`` exists only when there is a list."""
    folder = folder.resolve()
    check_target(folder)
    files = {**more, "verdicts.jsonl": "".join(v.line() + "\n" for v in decision.verdicts),
             "decision.json": json.dumps({"schema": schema("decision"), "digest": decision.digest, **decision.header()}, indent=1) + "\n"}
    if decision.has_list:
        files["selection.txt"] = "\n".join(decision.selected("train")) + "\n"
    part = folder.with_name(f".{folder.name}.{os.getpid()}.part")
    part.mkdir(parents=True)
    try:
        for name, text in files.items():
            (part / name).write_text(text, encoding="utf-8", newline="\n")
        if folder.exists():
            folder.rmdir()
        part.rename(folder)
    except OSError:
        shutil.rmtree(part, ignore_errors=True)
        raise


def read_decision(folder: Path) -> Decision:
    """Raises ``DecisionError`` when a file is missing, damaged or changed."""
    try:
        doc: dict[str, Any] = json.loads((folder / "decision.json").read_text(encoding="utf-8"))
        check_schema(doc.pop("schema", None), "decision")
        verdicts = []
        for line in (folder / "verdicts.jsonl").read_text(encoding="utf-8").splitlines():
            row: dict[str, Any] = json.loads(line)
            reasons = tuple(Reason(**r) for r in row.pop("reasons"))
            verdicts.append(SplitVerdict(**row, reasons=reasons))
        found = Decision(parse_policy(doc["policy_text"]), Source(**doc["source"]), {k: CheckInfo(**v) for k, v in doc["checks"].items()}, tuple(verdicts),
                         tuple(doc["blocked"]), doc["sha256"]["records"], doc["sha256"]["population"], doc["tool_version"])
        stored = doc.pop("digest")
        listed = (folder / "selection.txt").read_text(encoding="utf-8").splitlines() if found.has_list else None
    except (OSError, ValueError, TypeError, KeyError, AttributeError) as e:
        raise DecisionError(f"cannot read the decision in {folder.name}: {e if isinstance(e, InputError) else type(e).__name__}") from e
    if found.header() != doc or found.digest != stored or (listed is not None and listed != found.selected("train")):
        raise DecisionError(f"the decision in {folder.name} was changed after it was written; decide again")
    return found


@dataclass(frozen=True, slots=True)
class Comparison:
    """The list of a decision beside the splits that are really in use. ``twice``: such a split would be trained twice."""

    listed: int
    actual: int
    missing: tuple[str, ...]
    extra: tuple[str, ...]
    twice: tuple[str, ...]

    @property
    def same(self) -> bool:
        return not (self.missing or self.extra or self.twice)


def compare(decision: Decision, actual: Sequence[str]) -> Comparison:
    listed, seen = set(decision.selected("train")), Counter(actual)
    return Comparison(len(listed), len(actual), tuple(sorted(listed - set(seen))), tuple(sorted(set(seen) - listed)), tuple(sorted(i for i, n in seen.items() if n > 1)))


def write_comparison(result: Comparison, decision: Decision, actual: Sequence[str], path: Path) -> None:
    doc = {"schema": schema("verify"), "decision": decision.digest, "actual_sha256": digest(sorted(actual)), "same": result.same,
           "listed": result.listed, "actual": result.actual, "missing": result.missing, "extra": result.extra, "twice": result.twice}
    write_text(path, json.dumps(doc, indent=1) + "\n")
