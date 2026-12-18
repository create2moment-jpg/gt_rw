"""Model registry (``config/modelbench/models.toml``): validation and staleness.

Nothing here uses the network: a person or agent checks upstream and updates ``last_checked``.
"""
from __future__ import annotations

import datetime as dt
import re
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from ..evidence.domain import canonical_json, sha256_text
from . import PLACEHOLDER_CLASS_RE, BenchError, check_name
from .contract import load_toml

KINDS = ("ours", "external", "paper_only")
UNPINNED = "unpinned"
_COMMIT_RE = re.compile(r"^[0-9a-f]{40}$")
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_PUBLISHED_KEYS = ("dataset", "split", "metric", "value", "source", "retrieved", "verified")


@dataclass(frozen=True)
class Model:
    id: str
    kind: str
    source_url: str
    commit: str                     # 40 hex or "unpinned"
    licence: str                    # "unknown" when not known
    licence_checked: str            # ISO date or "" (never)
    weights: dict[str, str]         # url, sha256, licence ("" when unknown)
    sensors: tuple[str, ...]
    causal: bool
    uses_future_frames: bool
    train_data: str
    class_map: dict[str, str]       # upstream class name -> our class name (applied by the plugin)
    plugin: dict[str, str]          # repo, image_digest
    published: tuple[dict[str, Any], ...]
    last_checked: str               # ISO date or ""
    status: str = ""                # free text, e.g. "untrained, unmeasured"; copied into results and reports
    config_name: str = ""           # "ours" only: `eval --run` accepts only captures of this config

    @property
    def sha256(self) -> str:
        return sha256_text(canonical_json(asdict(self)))


def _date(value: Any, where: str) -> str:
    if value in ("", None):
        return ""
    if isinstance(value, dt.date):
        return value.isoformat()
    try:
        return dt.date.fromisoformat(str(value)).isoformat()
    except ValueError as e:
        raise BenchError(f"{where}: expected YYYY-MM-DD, got {value!r}") from e


def _str(entry: Mapping[str, Any], key: str, where: str) -> str:
    value = entry.get(key)
    if not isinstance(value, str):
        raise BenchError(f"{where}.{key}: expected a string")
    return value


def _str_table(value: Any, where: str, keys: tuple[str, ...] | None = None) -> dict[str, str]:
    if not isinstance(value, Mapping) or not all(isinstance(v, str) for v in value.values()):
        raise BenchError(f"{where}: expected a table of strings")
    if keys is None:
        return dict(value)
    if set(value) - set(keys):
        raise BenchError(f"{where}: unknown key(s) {sorted(set(value) - set(keys))}")
    return {k: value.get(k, "") for k in keys}


def _model(entry: Any, number: int) -> Model:
    if not isinstance(entry, Mapping):
        raise BenchError(f"model #{number}: expected a table")
    model_id = check_name(entry.get("id", ""), f"id of model #{number}")
    where = f"model {model_id}"
    unknown = set(entry) - set(Model.__dataclass_fields__)
    if unknown:
        raise BenchError(f"{where}: unknown field(s) {sorted(unknown)}")
    kind = _str(entry, "kind", where)
    if kind not in KINDS:
        raise BenchError(f"{where}.kind: expected one of {', '.join(KINDS)}")
    commit = _str(entry, "commit", where)
    if commit != UNPINNED and not _COMMIT_RE.match(commit):
        raise BenchError(f"{where}.commit: expected 40 hex characters or {UNPINNED!r}")
    sensors = entry.get("sensors")
    if not isinstance(sensors, list) or not sensors or not all(isinstance(s, str) and s for s in sensors):
        raise BenchError(f"{where}.sensors: expected a non-empty list of strings")
    for key in ("causal", "uses_future_frames"):
        if not isinstance(entry.get(key), bool):
            raise BenchError(f"{where}.{key}: expected true or false")
    weights = _str_table(entry.get("weights", {}), f"{where}.weights", ("url", "sha256", "licence"))
    if weights["sha256"] and not _SHA256_RE.match(weights["sha256"]):
        raise BenchError(f"{where}.weights.sha256: expected 64 hex characters or empty")
    class_map = _str_table(entry.get("class_map", {}), f"{where}.class_map")
    if any(PLACEHOLDER_CLASS_RE.match(v) for v in class_map.values()):
        raise BenchError(f"{where}.class_map: id_<k> placeholders are not classes to map to")
    config_name = _str({"config_name": entry.get("config_name", "")}, "config_name", where)
    if config_name and kind != "ours":
        raise BenchError(f"{where}.config_name: only for kind 'ours' (it names one of our capture configs)")
    published = []
    for i, row in enumerate(entry.get("published", [])):
        at = f"{where}.published[{i}]"
        if not isinstance(row, Mapping) or set(row) != set(_PUBLISHED_KEYS):
            raise BenchError(f"{at}: expected exactly {', '.join(_PUBLISHED_KEYS)}")
        if isinstance(row["value"], bool) or not isinstance(row["value"], (int, float)):
            raise BenchError(f"{at}.value: expected a number")
        if not isinstance(row["verified"], bool):
            raise BenchError(f"{at}.verified: expected true or false")
        text = {k: _str(row, k, at) for k in ("dataset", "split", "metric", "source")}
        published.append({**text, "value": float(row["value"]), "verified": row["verified"],
                          "retrieved": _date(row["retrieved"], f"{at}.retrieved")})
    return Model(
        id=model_id, kind=kind, source_url=_str(entry, "source_url", where), commit=commit,
        licence=_str(entry, "licence", where), licence_checked=_date(entry.get("licence_checked"),
                                                                     f"{where}.licence_checked"),
        weights=weights, sensors=tuple(sorted(sensors)), causal=entry["causal"],
        uses_future_frames=entry["uses_future_frames"], train_data=_str(entry, "train_data", where),
        class_map=class_map,
        plugin=_str_table(entry.get("plugin", {}), f"{where}.plugin", ("repo", "image_digest")),
        published=tuple(published), last_checked=_date(entry.get("last_checked"), f"{where}.last_checked"),
        status=_str({"status": entry.get("status", "")}, "status", where), config_name=config_name)


def load_registry(path: Path) -> dict[str, Model]:
    entries = load_toml(path).get("model")
    if not isinstance(entries, list) or not entries:
        raise BenchError(f"{path}: expected at least one [[model]]")
    out: dict[str, Model] = {}
    for number, entry in enumerate(entries, 1):
        model = _model(entry, number)
        if model.id in out:
            raise BenchError(f"{path}: duplicate model id {model.id!r}")
        out[model.id] = model
    return out


def staleness(models: Mapping[str, Model], today: dt.date, max_age_days: int = 90) -> list[str]:
    """Warnings for entries that need a person to look upstream.

    Our own model is tracked by contracts, so it is never stale here. A paper without released code has nothing to
    pin: only its age is reported (check whether code or weights appeared).
    """
    warnings = []
    for model in models.values():
        if model.kind == "ours":
            continue
        if not model.last_checked:
            warnings.append(f"{model.id}: never checked upstream")
        else:
            age = (today - dt.date.fromisoformat(model.last_checked)).days
            if age > max_age_days:
                warnings.append(f"{model.id}: last checked {age} days ago (limit {max_age_days})")
        if model.kind != "external":
            continue
        if model.commit == UNPINNED:
            warnings.append(f"{model.id}: upstream commit is not pinned")
        if model.licence.strip().lower() in ("", "unknown"):
            warnings.append(f"{model.id}: licence unknown")
        if not model.weights["sha256"]:
            warnings.append(f"{model.id}: no weights sha256")
    return warnings
