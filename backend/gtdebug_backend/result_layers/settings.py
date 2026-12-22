"""The look of a model in the player: name, colour, line and role, kept per model (not per run), so that a colour means the same model on every
recording and after every import. One text (JSON) per model in the setting ``result_layers.models``. Stdlib only.

For the import: ``save({model_key: {name, slot, line, role}})`` and ``displays([(model_key, name)])`` (what a model gets by itself)."""
from __future__ import annotations

import json
import re
import threading
from collections.abc import Iterable, Mapping
from typing import Any

from ..api.errors import BadRequest

OWNER = "backend/gtdebug_backend/result_layers (result layers of the Sensor Player)"
KEY = "result_layers.models"
SLOTS = 8
LINES = ("solid", "dashed", "dotted", "dashdot")
ROLES = ("", "online", "offline", "reference")
MAX_NAME = 60
MAX_MODELS = 200
_MODEL = re.compile(r"^[A-Za-z0-9_.:-]{1,160}$")
_lock = threading.Lock()


def checked(d: Mapping[str, Any]) -> dict[str, Any]:
    """name, slot, line and role of a model, or ``BadRequest`` with the reason."""
    name, slot, line, role = d.get("name"), d.get("slot"), d.get("line"), d.get("role", "")
    if not isinstance(name, str) or not name.strip() or len(name) > MAX_NAME or not name.isprintable():
        raise BadRequest(f"name: a text of 1 to {MAX_NAME} characters")
    if isinstance(slot, bool) or not isinstance(slot, int) or not 0 <= slot < SLOTS:
        raise BadRequest(f"slot: a whole number from 0 to {SLOTS - 1}")
    if line not in LINES:
        raise BadRequest(f"line: one of {', '.join(LINES)}")
    if role not in ROLES:
        raise BadRequest("role: online, offline, reference or empty")
    return {"name": name.strip(), "slot": slot, "line": line, "role": role}


def _entry(text: object) -> tuple[str, dict[str, Any]] | None:
    """One stored model, None when it cannot be used."""
    try:
        d = json.loads(text) if isinstance(text, str) else None
        return (d["model_key"], checked(d)) if isinstance(d, dict) and _MODEL.match(d["model_key"]) else None
    except (ValueError, KeyError, TypeError, BadRequest):
        return None


def _models(value: object, get: Any) -> str | None:
    if not isinstance(value, list):
        return "a list of models is expected"
    if len(value) > MAX_MODELS:
        return f"at most {MAX_MODELS} models"
    bad = next((i for i, v in enumerate(value) if _entry(v) is None), None)
    return None if bad is None else f"model {bad + 1} is not readable (the player writes this list)"


SETTINGS: list[dict] = [
    {"key": KEY, "type": "list", "items": "str", "default": [], "label": "Models in the player", "group": "advanced", "owner": OWNER,
     "locked": True, "validate": _models,
     "description": "Name, colour, line and role of every model whose results were shown in the Sensor Player. The player writes it; change a "
                    "model there (Models, the pencil in its row). An empty list gives every model the next free colour again."},
]


def _stored() -> dict[str, dict[str, Any]]:
    from ..settings.registry import get
    return dict(r for v in get(KEY, []) or [] if (r := _entry(v)) is not None)


def guess_role(name: str) -> str:
    """The role a run name says itself; the user can change it."""
    words = set(re.split(r"[^a-z]+", name.lower()))
    return "offline" if "offline" in words else "online" if "online" in words else ""


def displays(models: Iterable[tuple[str, str]]) -> dict[str, dict[str, Any]]:
    """The look of every model ``(model_key, run name)``: what is stored, else the next free colour in the order given. ``saved`` says which."""
    stored = _stored()
    used = [d["slot"] for d in stored.values()]
    out: dict[str, dict[str, Any]] = {}
    for key, name in models:
        if key in out:
            continue
        if key in stored:
            out[key] = {**stored[key], "saved": True}
            continue
        slot = min(range(SLOTS), key=lambda s: (used.count(s), s))
        used.append(slot)
        plain = "".join(c for c in name if c.isprintable())[:MAX_NAME].strip()
        out[key] = {"name": plain or key[:12], "slot": slot, "line": LINES[slot % len(LINES)], "role": guess_role(name), "saved": False}
    return out


def save(models: Mapping[str, Mapping[str, Any]]) -> dict[str, dict[str, Any]]:
    """Keep the look of these models; the others stay as they are."""
    from ..settings.registry import registry
    if not models or len(models) > MAX_MODELS or not all(isinstance(k, str) and _MODEL.match(k) and isinstance(v, Mapping) for k, v in models.items()):
        raise BadRequest("models: name, slot, line and role of each model, by its model key")
    new = {k: checked(v) for k, v in models.items()}
    with _lock:
        rows = {**_stored(), **new}
        if len(rows) > MAX_MODELS:
            raise BadRequest(f"at most {MAX_MODELS} models are kept; clear the setting {KEY} to start again")
        registry().set_values({KEY: [json.dumps({"model_key": k, **v}, ensure_ascii=False, sort_keys=True) for k, v in rows.items()]})
    return new
