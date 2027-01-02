"""Which recordings a check reads: the fixed list, and the refusals that keep it unseen. Standard library only."""
from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
import time
from pathlib import Path
from typing import Any

from heldout_record import Refused  # pyrefly: ignore[missing-import]

LIST_SCHEMA = "gtdebug.heldout_list"
HASH = re.compile(r"^[0-9a-f]{32,128}$")
COMPLETE = ("finished", "training stopped")     # states of a ledger that has seen the training to its end
FEW = 20


def read_json(path: Path) -> dict[str, Any] | None:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


def write_json(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(data, indent=1, allow_nan=False), encoding="utf-8")
    os.replace(tmp, path)


def listed(python: str, tool: Path, data: str, name: str, version: int, capture_args: list[str]) -> dict[str, Any]:
    """The answer of ``heldout_list.py`` for the captures these ``run_capture`` options describe."""
    cmd = [python, "-B", str(tool), "--data", data, "--name", name, "--version", str(version), "--", *capture_args]
    got = subprocess.run(cmd, check=False, capture_output=True, text=True)
    lines = got.stdout.strip().splitlines()
    try:
        answer = json.loads(lines[-1]) if lines else {}
    except ValueError:
        answer = {}
    if got.returncode != 0 or not isinstance(answer, dict) or not isinstance(answer.get("part"), list):
        print(got.stderr.strip()[-4000:], flush=True)
        why = answer.get("error") if isinstance(answer, dict) else None
        why = why or (got.stderr.strip().splitlines() or ["no answer"])[-1]
        raise Refused(f"the recordings of the validation part could not be listed: {why}. Check the dataset folder, name and version")
    return answer


def recordings_list(root: Path, have: dict[str, Any], name: str, version: int, n: int) -> tuple[list[str], str, Path]:
    """The fixed list: read, or drawn once (order of a sha256 over the split hash) and written. One list per dataset,
    number asked and filter rule. Returns (hashes, "kept" | "drawn", file)."""
    part, test = set(have["part"]), set(have.get("test") or ())
    rule = have.get("rule") or []
    path = root / "_heldout" / f"{name}_{version}_{n}_{hashlib.sha256(json.dumps(rule).encode()).hexdigest()[:8]}.json"
    if path.exists():
        doc = read_json(path) or {}
        got = doc.get("hashes")
        if doc.get("schema") != LIST_SCHEMA or doc.get("rule") != rule or not isinstance(got, list) or not got \
                or not all(isinstance(h, str) and HASH.match(h) for h in got):
            raise Refused(f"the list {path} cannot be read; it is never drawn again by itself: restore it or delete it by hand")
        how = "kept"
    else:
        got = sorted(part, key=lambda h: hashlib.sha256(h.encode()).hexdigest())[:n]
        if not got:
            raise Refused("no recording of the validation part passes the label filter of this config: there is nothing to check on")
        how = "drawn"
    if bad := len(test.intersection(got)):
        raise Refused(f"{bad} of the {len(got)} recordings are in the test part: refused. Test data is never used to compare checkpoints")
    if gone := len(set(got) - part):
        raise Refused(f"{gone} of the {len(got)} listed recordings are not, or no longer pass the label filter, in the validation part of "
                      f"this dataset (list {path}): wrong dataset folder, name or version? The list is not drawn again by itself")
    if how == "drawn":
        write_json(path, {"schema": LIST_SCHEMA, "version": 1, "split": "VALIDATION", "rule": rule, "asked": n,
                          "drawn": time.strftime("%Y-%m-%d %H:%M:%S"), "hashes": got})
    return got, how, path


def count_notes(have: dict[str, Any], got: list[str], asked: int) -> list[str]:
    """What the number of usable recordings allows, said before any GPU time."""
    out, there = [], len(have["part"])
    if len(got) < asked:
        out.append(f"Only {there} recordings of the validation part pass the label filter ({asked} asked).")
    if there < FEW:
        out.append(f"{there} recordings pass the label filter, fewer than {FEW}: no conclusion will be possible.")
    return out


def unseen(folder: Path, have: dict[str, Any], hashes: list[str], finetune: bool) -> list[str]:
    """Refuses recordings the training has seen; returns what could not be known. A ledger that is missing or ended early
    says nothing about the rest: then the whole training part and the whole validation part must not share a recording."""
    rec = read_json(folder / "ledger" / "recordings.json") or {}
    start = read_json(folder / "ledger" / "start.json") or {}
    seen = {str(r["hash"]).lower() for r in rec.values() if isinstance(r, dict) and r.get("hash")}
    if bad := len(seen.intersection(hashes)):
        raise Refused(f"{bad} of the {len(hashes)} recordings of the list were seen by this training (its ledger): refused. "
                      "The list is not drawn again; check that the training reads another part of the data than the check")
    notes = []
    if not seen or start.get("status") not in COMPLETE:
        train = have.get("train")
        what = "The ledger of this training is missing or stopped early"
        if train is None:
            raise Refused(f"{what.lower()}, and the training part of this data folder cannot be listed "
                          f"({have.get('train_why') or 'no reason given'}): it cannot be shown that the recordings are unseen")
        if both := len(set(train) & set(have.get("all") or have["part"])):
            raise Refused(f"{what.lower()}, and {both} recordings are in both the training and the validation part of this data "
                          "folder: it cannot be shown that the recordings are unseen")
        notes.append(f"{what}: by the index of this data folder the training part and the validation part share no recording.")
    if finetune or (start.get("settings") or {}).get("checkpoint"):
        notes.append("Which recordings its starting checkpoint has seen is not known.")
    return notes
