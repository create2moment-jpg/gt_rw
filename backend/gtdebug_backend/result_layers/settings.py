"""The look of a model in the player: name, colour, line, role and a few words about it, kept per model (not per run), so that a colour means the same
model on every recording and after every import. One text (JSON) per model in the setting ``result_layers.models``. Stdlib only.

For the import: ``save({model_key: {name, slot, line, role, about}})`` (what is left out stays as it is stored) and ``displays([(model_key, name)])`` (what a model gets by itself)."""
from __future__ import annotations

import hashlib
import json
import re
import threading
from collections.abc import Iterable, Mapping
from typing import Any

from ..api.errors import BadRequest

OWNER = "backend/gtdebug_backend/result_layers (result layers of the Sensor Player)"
KEY = "result_layers.models"
SLOTS = 8
LANE_SLOT = 3  # green, as the ego lane: nobody gets it by itself while another colour is free
LINES = ("solid", "dashed", "dotted", "dashdot")
ROLES = ("", "online", "offline", "reference")
MAX_NAME = 120  # a run is called type_config_addition: a config alone can have 60
MAX_ABOUT = 300
MAX_MODELS = 200
_MODEL = re.compile(r"^[A-Za-z0-9_.:-]{1,160}$")
_lock = threading.Lock()


def checked(d: Mapping[str, Any]) -> dict[str, Any]:
    """name, slot, line, role and about of a model, or ``BadRequest`` with the reason."""
    name, slot, line, role, about = d.get("name"), d.get("slot"), d.get("line"), d.get("role", ""), d.get("about", "")
    if not isinstance(name, str) or not name.strip() or len(name) > MAX_NAME or not name.isprintable():
        raise BadRequest(f"name: a text of 1 to {MAX_NAME} characters")
    if isinstance(slot, bool) or not isinstance(slot, int) or not 0 <= slot < SLOTS:
        raise BadRequest(f"slot: a whole number from 0 to {SLOTS - 1}")
    if line not in LINES:
        raise BadRequest(f"line: one of {', '.join(LINES)}")
    if role not in ROLES:
        raise BadRequest("role: online, offline, reference or empty")
    about = " ".join(about.split()) if isinstance(about, str) else None
    if about is None or len(about) > MAX_ABOUT or not about.isprintable():
        raise BadRequest(f"about: a text of at most {MAX_ABOUT} characters")
    return {"name": name.strip(), "slot": slot, "line": line, "role": role, "about": about}


def _entry(text: object) -> tuple[str, dict[str, Any]] | None:
    """One stored model, None when it cannot be used. ``given``: its name was typed by the user; any other name is the one of the run it was seen with."""
    try:
        d = json.loads(text) if isinstance(text, str) else None
        return (d["model_key"], {**checked(d), "given": d.get("given") is True}) if isinstance(d, dict) and _MODEL.match(d["model_key"]) else None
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
     "description": "Name, colour, line, role and description (about) of every model whose results were shown in the Sensor Player. The player writes it; change a "
                    "model there (Models, the pencil in its row). An empty list gives every model the next free colour again."},
]


def _stored() -> dict[str, dict[str, Any]]:
    from ..settings.registry import get
    return dict(r for v in get(KEY, []) or [] if (r := _entry(v)) is not None)


def guess_role(name: str) -> str:
    """The role a run name says itself; the user can change it."""
    words = set(re.split(r"[^a-z]+", name.lower()))
    return "offline" if "offline" in words else "online" if "online" in words else ""


def _plain(name: str) -> str:
    return "".join(c for c in name if c.isprintable())[:MAX_NAME].strip()


def displays(models: Iterable[tuple[str, str]]) -> dict[str, dict[str, Any]]:
    """The look of every model ``(model_key, run name)``: what is stored, else a colour of its own. ``saved`` says which.
    The colour comes from the model key, so a model has the same one in every results folder; one that is taken goes to the next free colour."""
    stored = _stored()
    used = [d["slot"] for d in stored.values()]
    out: dict[str, dict[str, Any]] = {}
    for key, name in models:
        if key in out:
            continue
        if key in stored:
            look = {**stored[key], "saved": True}
            if not look.pop("given") and (now := _plain(name)):   # a colour that was chosen once must not keep the name of an older run
                look["name"] = now
            out[key] = look
            continue
        own = hashlib.sha256(key.encode()).digest()[0] % SLOTS
        slot = min(range(SLOTS), key=lambda s: (used.count(s), s == LANE_SLOT, (s - own) % SLOTS))
        used.append(slot)
        out[key] = {"name": _plain(name) or key[:12], "slot": slot, "line": LINES[slot % len(LINES)], "role": guess_role(name), "about": "", "saved": False}
    return out


def save(models: Mapping[str, Mapping[str, Any]], proposed: Mapping[str, Mapping[str, Any]] | None = None) -> dict[str, dict[str, Any]]:
    """Keep the look of these models; the others stay as they are. What is left out of a model stays as it is stored (a new colour keeps its "about"),
    or is as ``proposed`` while nothing is stored. Gives the whole look of each."""
    from ..settings.registry import registry
    if not models or len(models) > MAX_MODELS or not all(isinstance(k, str) and _MODEL.match(k) and isinstance(v, Mapping) for k, v in models.items()):
        raise BadRequest("models: name, slot, line, role and about of each model, by its model key")
    with _lock:
        stored = _stored()
        new, rows = {}, dict(stored)
        for k, v in models.items():
            shown, old = (proposed or {}).get(k, {}), stored.get(k, {})
            new[k] = checked({**shown, **old, **({"name": shown["name"]} if shown.get("name") else {}), **v})
            given = bool(old.get("given")) or ("name" in v and new[k]["name"] != (shown or old).get("name"))
            rows[k] = {**new[k], "given": given}
        if len(rows) > MAX_MODELS:
            raise BadRequest(f"at most {MAX_MODELS} models are kept; clear the setting {KEY} to start again")
        registry().set_values({KEY: [json.dumps({"model_key": k, **v}, ensure_ascii=False, sort_keys=True) for k, v in rows.items()]})
    return new
