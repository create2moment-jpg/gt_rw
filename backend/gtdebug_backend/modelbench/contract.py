"""The comparability contract: freeze / check / acknowledge.

A contract (``config/modelbench/contracts/<name>.json``, committed, no real data) pins what makes two results
comparable: GT frames and labels, classes, range, metric protocol and the reference files that define them
(``watch.toml``). It is immutable except for appended acknowledgements of reviewed, non-breaking reference file
changes; anything else needs a new contract (``--supersede``). The reference project is only read.
"""
from __future__ import annotations

import datetime as dt
import functools
import importlib.util
import json
import os
import tomllib
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType
from typing import Any

from ..codeversion import git_commit
from ..evidence.domain import canonical_json, sha256_text
from . import CONTRACT_VERSION, BenchError, ConflictError, check_name
from .curves import MetricProtocol
from .gtdata import GtData

WS = Path(__file__).resolve().parents[3]
SCHEMA = "gtbench.contract"
FRAME_CONVENTION = {"frame": "ego_current", "axes": "x forward, y left, z up", "units": "m, rad, m/s",
                    "yaw": "about +z from +x", "box_center": "geometric", "size": "[length, width, height]"}


# ---------------------------------------------------------------- reference (read-only)


@functools.cache
def integrity() -> ModuleType:
    """tools/integrity/integrity.py (a script folder, not a package)."""
    path = WS / "tools" / "integrity" / "integrity.py"
    spec = importlib.util.spec_from_file_location("gtbench_integrity", path)
    if spec is None or spec.loader is None:
        raise BenchError(f"cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def reference_path(override: str | None = None) -> Path:
    """The configured reference checkout. Refuses when unconfigured or missing (never the current directory)."""
    value = override if override is not None else (integrity().load_config().get("reference") or {}).get("path")
    if not value:
        raise BenchError("the reference path is not configured: set [reference] path in "
                         "config/reference_project.local.toml (git-ignored) or $GTDEBUG_REFERENCE_PATH")
    path = Path(value)
    if not path.is_dir():
        raise BenchError(f"the configured reference path does not exist: {path}")
    return path


def guard_write(path: Path, reference: Path) -> Path:
    """`path`, after refusing anything inside the reference project."""
    try:
        integrity().assert_outside_reference(path, reference)
    except SystemExit as e:
        raise BenchError(str(e)) from e
    return path


def write_text(path: Path, text: str, reference: Path) -> None:
    """Atomic write outside the reference."""
    guard_write(path, reference)
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_name(path.name + ".part")
    part.write_text(text, encoding="utf-8", newline="\n")
    os.replace(part, path)


def _watched_hash(reference: Path, rel: str) -> str | None:
    path = reference / rel
    return integrity().sha256(str(path)) if path.is_file() else None


def load_watch_list(config_dir: Path) -> list[str]:
    data = load_toml(config_dir / "watch.toml")
    files = data.get("files")
    if not isinstance(files, list) or not files or not all(isinstance(f, str) and f for f in files):
        raise BenchError("watch.toml: expected a non-empty list `files` of reference-relative paths")
    bad = [f for f in files if "\\" in f or f.startswith("/") or ".." in f.split("/") or ":" in f]
    if bad:
        raise BenchError(f"watch.toml: paths must be relative with '/' separators: {bad}")
    return sorted(set(files))


def load_toml(path: Path) -> dict[str, Any]:
    try:
        with open(path, "rb") as fh:
            return tomllib.load(fh)
    except (OSError, tomllib.TOMLDecodeError) as e:
        raise BenchError(f"cannot read {path}: {e}") from e


def load_protocol(path: Path) -> MetricProtocol:
    return MetricProtocol.from_dict(load_toml(path))


# ---------------------------------------------------------------- contract files


def contract_path(config_dir: Path, name: str) -> Path:
    return config_dir / "contracts" / f"{check_name(name, 'contract name')}.json"


def contract_sha256(contract: Mapping[str, Any]) -> str:
    """Identity of a contract: everything except the acknowledgements appended later."""
    return sha256_text(canonical_json({k: v for k, v in contract.items() if k != "acknowledgements"}))


def load_contract(config_dir: Path, name: str) -> dict[str, Any]:
    path = contract_path(config_dir, name)
    try:
        contract = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError as e:
        raise BenchError(f"no contract named {name!r} ({path})") from e
    except (OSError, ValueError) as e:
        raise BenchError(f"cannot read contract {path}: {e}") from e
    if not isinstance(contract, dict) or contract.get("schema") != SCHEMA or contract.get("name") != name:
        raise BenchError(f"{path}: not a {SCHEMA} named {name!r}")
    if str(contract.get("version", "")).split(".")[0] != CONTRACT_VERSION.split(".")[0]:
        raise BenchError(f"{path}: contract version {contract.get('version')!r} is not supported")
    required = ("gt_source", "classes", "eval_classes", "bev_range", "frames", "gt_sha256", "protocol",
                "protocol_file", "protocol_sha256", "reference", "acknowledgements")
    missing = [k for k in required if k not in contract]
    if missing:
        raise BenchError(f"{path}: missing {', '.join(missing)}")
    return contract


def protocol_of(contract: Mapping[str, Any]) -> MetricProtocol:
    """The frozen protocol (evaluation never reads the protocol file)."""
    protocol = MetricProtocol.from_dict(contract["protocol"])
    if protocol.sha256 != contract["protocol_sha256"]:
        raise ConflictError("the contract's protocol block does not match its protocol_sha256 (edited by hand?)")
    return protocol


def superseded_by(config_dir: Path, name: str) -> list[str]:
    out = []
    for path in sorted((config_dir / "contracts").glob("*.json")):
        try:
            other = json.loads(path.read_text(encoding="utf-8"))
            if (other.get("supersedes") or {}).get("name") == name:
                out.append(path.stem)
        except (OSError, ValueError, AttributeError):
            continue
    return out


def _dump(contract: Mapping[str, Any]) -> str:
    return json.dumps(contract, indent=2, sort_keys=True, allow_nan=False) + "\n"


# ---------------------------------------------------------------- freeze


def freeze(name: str, gt: GtData, config_dir: Path, reference: Path, protocol_file: str = "protocol_v1.toml",
           supersede: str | None = None, today: dt.date | None = None) -> dict[str, Any]:
    """Write a new contract from a GT bundle. An existing name is never overwritten."""
    path = contract_path(config_dir, name)
    if path.exists():
        raise ConflictError(f"contract {name!r} exists and is immutable; freeze a new name with --supersede {name}")
    previous = None
    if supersede is not None:
        previous = {"name": supersede, "sha256": contract_sha256(load_contract(config_dir, supersede))}
    if Path(protocol_file).name != protocol_file:
        raise BenchError("--protocol is a file name inside the config directory")
    protocol = load_protocol(config_dir / protocol_file)
    scored = set(gt.eval_classes) | {name for name, parent in protocol.subclass_parents if parent in gt.eval_classes}
    if not any(not g.ignore and g.cls_name in scored for boxes in gt.frames.values() for g in boxes):
        raise BenchError("the bundle has no ground-truth boxes: nothing to score against")
    watched = {}
    missing = []
    for rel in load_watch_list(config_dir):
        digest = _watched_hash(reference, rel)
        if digest is None:
            missing.append(rel)
        else:
            watched[rel] = digest
    if missing:
        raise BenchError(f"watched reference file(s) not found (fix watch.toml): {', '.join(missing)}")
    contract = {
        "schema": SCHEMA, "version": CONTRACT_VERSION, "name": name,
        "created": (today or dt.date.today()).isoformat(), "supersedes": previous,
        "gt_source": {**gt.source(), "content_sha256": gt.bundle.content_hash()["sha256"]},
        "classes": list(gt.classes), "eval_classes": list(gt.eval_classes), "bev_range": gt.bev_range(),
        "frame_convention": FRAME_CONVENTION,
        "frames": {"count": len(gt.timestamps), "sha256": gt.frames_sha256},
        "gt_sha256": gt.gt_sha256,
        "protocol_file": protocol_file, "protocol": protocol.to_dict(), "protocol_sha256": protocol.sha256,
        "reference": {"commit": git_commit(reference), "watched": watched},
        "acknowledgements": [],
    }
    write_text(path, _dump(contract), reference)
    return contract


# ---------------------------------------------------------------- check


@dataclass(frozen=True)
class Difference:
    item: str
    frozen: Any
    current: Any

    def to_json(self) -> dict[str, Any]:
        return {"item": self.item, "frozen": self.frozen, "current": self.current}


def effective_watched(contract: Mapping[str, Any]) -> dict[str, str]:
    """Frozen file hashes with the latest acknowledgement of each file applied."""
    out = dict(contract["reference"]["watched"])
    for ack in contract["acknowledgements"]:
        out[ack["file"]] = ack["sha256"]
    return out


def _real_classes(classes: list[str], eval_classes: list[str]) -> list[list[Any]]:
    """(label id, name) of the scored classes: placeholder ids are not classes (their labels are in gt_sha256)."""
    return [[i, c] for i, c in enumerate(classes) if c in eval_classes]


def check(contract: Mapping[str, Any], config_dir: Path, reference: Path, gt: GtData | None = None) -> list[Difference]:
    """Every difference between the contract and the current reference / protocol file / bundle. [] = no drift."""
    out: list[Difference] = []
    for rel, digest in sorted(effective_watched(contract).items()):
        current = _watched_hash(reference, rel)
        if current != digest:
            out.append(Difference(f"reference:{rel}", digest, current or "missing"))
    try:
        current_protocol = load_protocol(config_dir / contract["protocol_file"]).sha256
    except BenchError as e:
        current_protocol = f"unreadable: {e}"
    if current_protocol != contract["protocol_sha256"]:
        out.append(Difference(f"protocol:{contract['protocol_file']}", contract["protocol_sha256"], current_protocol))
    if gt is None:
        return out
    frozen = contract["gt_source"]
    current_source = gt.source()
    major = str(frozen.get("schema_version")).split(".")[0]
    # config_name is recorded but not compared: variants under test (e.g. f4d_*) have their own config names and are
    # comparable as long as frames, labels, classes and range are the same.
    pairs = [(k, frozen.get(k), current_source.get(k)) for k in ("task_id", "split", "split_shas")]
    pairs += [
        ("schema_major", major, str(current_source.get("schema_version")).split(".")[0]),
        ("classes", _real_classes(contract["classes"], contract["eval_classes"]),
         _real_classes(list(gt.classes), list(gt.eval_classes))),
        ("bev_range", contract["bev_range"], gt.bev_range()),
        ("frames", contract["frames"], {"count": len(gt.timestamps), "sha256": gt.frames_sha256}),
        ("gt", contract["gt_sha256"], gt.gt_sha256),
    ]
    out += [Difference(item, a, b) for item, a, b in pairs if a != b]
    return out


# ---------------------------------------------------------------- acknowledge


def acknowledge(name: str, file: str, reason: str, config_dir: Path, reference: Path,
                today: dt.date | None = None) -> dict[str, Any]:
    """Accept the current content of one watched reference file as a reviewed, non-breaking change."""
    contract = load_contract(config_dir, name)
    watched = effective_watched(contract)
    if file not in watched:
        raise BenchError(f"{file!r} is not a watched file of contract {name!r}")
    if not reason.strip():
        raise BenchError("--reason must say why the change does not affect comparability")
    current = _watched_hash(reference, file)
    if current is None:
        raise ConflictError(f"{file} is missing from the reference; that needs a new contract")
    if current == watched[file]:
        raise BenchError(f"{file} is unchanged: nothing to acknowledge")
    entry = {"file": file, "sha256": current, "reason": reason.strip(),
             "date": (today or dt.date.today()).isoformat()}
    contract["acknowledgements"].append(entry)
    write_text(contract_path(config_dir, name), _dump(contract), reference)
    return entry
