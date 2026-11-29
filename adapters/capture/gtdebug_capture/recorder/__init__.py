"""Flight recorder (W22, schema 1.4; contract docs/architecture/RECORDER_PATCHES_DESIGN.md §1).

The capture runs every frame at the chosen level; the recorder decides what is *written*:

- a ring buffer keeps the last ``pre`` frames (full payload, bounded by ``max_mb``),
- triggers are evaluated per frame from cheap standard-level values (``triggers.TriggerContext``),
- a firing trigger opens the window ``[index - pre, index + post]``; overlapping or adjacent windows merge,
- frames outside windows are written at ``standard`` level (``background = "standard"``) or dropped (``"none"``),
- frames are written strictly in order and atomically (``BundleWriter`` temp file + rename, frame JSON last) and the
  run root gets ``events.jsonl``, ``progress.json`` and ``frames.jsonl`` so a workbench can follow a running capture.

Off by default: nothing here runs unless ``--recorder`` is given. Pure stdlib (tested in tests/capture).
"""
from __future__ import annotations

import tomllib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

BACKGROUND_LEVELS = ("standard", "none")
DEFAULT_PRE = 20
DEFAULT_POST = 20
DEFAULT_MAX_MB = 1024.0
DEFAULT_BACKGROUND = "standard"


class RecorderConfigError(ValueError):
    pass


@dataclass
class RecorderConfig:
    enabled: bool = False
    pre: int = DEFAULT_PRE
    post: int = DEFAULT_POST
    background: str = DEFAULT_BACKGROUND
    max_mb: float = DEFAULT_MAX_MB
    triggers: list[tuple[str, dict]] = field(default_factory=list)  # empty = all built-in triggers except custom

    def validate(self) -> RecorderConfig:
        if self.pre < 0 or self.post < 0:
            raise RecorderConfigError("--recorder-pre/--recorder-post must be >= 0")
        if self.background not in BACKGROUND_LEVELS:
            raise RecorderConfigError(f"--recorder-background must be one of {BACKGROUND_LEVELS}")
        if self.max_mb <= 0:
            raise RecorderConfigError("--recorder-max-mb must be > 0")
        return self

    def manifest_params(self) -> dict:
        return {"enabled": self.enabled, "pre": self.pre, "post": self.post, "background": self.background,
                "max_mb": self.max_mb}


def _value(text: str) -> Any:
    t = text.strip()
    low = t.lower()
    if low in ("true", "yes", "on"):
        return True
    if low in ("false", "no", "off"):
        return False
    if low in ("none", "null"):
        return None
    for conv in (int, float):
        try:
            return conv(t)
        except ValueError:
            pass
    return t


def parse_trigger_spec(spec: str) -> tuple[str, dict]:
    """``"id[:k=v,...]"`` -> (id, params). Values are int / float / bool / None / str.

    ``custom:path=pkg.module:function,thr=2`` works: only the first ``:`` separates the id.
    """
    if not spec or not spec.strip():
        raise RecorderConfigError("empty --trigger")
    tid, _, rest = spec.strip().partition(":")
    params: dict[str, Any] = {}
    for part in filter(None, (p.strip() for p in rest.split(","))):
        k, eq, v = part.partition("=")
        if not eq or not k.strip():
            raise RecorderConfigError(f"--trigger {spec!r}: expected k=v, got {part!r}")
        params[k.strip()] = _value(v)
    return tid.strip(), params


def load_trigger_config(path: Path | str) -> tuple[dict, list[tuple[str, dict]]]:
    """TOML file -> (recorder overrides, triggers).

    ::

        [recorder]
        pre = 30
        post = 15
        background = "none"
        max_mb = 512

        [[trigger]]
        id = "score_spike"
        delta = 0.4

        [[trigger]]
        id = "custom"
        path = "my_pkg.my_triggers:big_truck_near_ego"
    """
    with open(path, "rb") as fh:
        data = tomllib.load(fh)
    rec = dict(data.get("recorder") or {})
    unknown = set(rec) - {"pre", "post", "background", "max_mb"}
    if unknown:
        raise RecorderConfigError(f"{path}: unknown [recorder] keys {sorted(unknown)}")
    trig = []
    for t in data.get("trigger") or []:
        t = dict(t)
        if "id" not in t:
            raise RecorderConfigError(f"{path}: [[trigger]] without id")
        tid = str(t.pop("id"))
        trig.append((tid, t))
    return rec, trig


def config_from_args(args: Any) -> RecorderConfig:
    """RecorderConfig from parsed CLI args (``--trigger-config`` first, CLI flags override / add)."""
    cfg = RecorderConfig(enabled=bool(getattr(args, "recorder", False)))
    path = getattr(args, "trigger_config", None)
    if path:
        rec, trig = load_trigger_config(path)
        for k, v in rec.items():
            setattr(cfg, k, v)
        cfg.triggers.extend(trig)
    for name in ("pre", "post", "background", "max_mb"):
        v = getattr(args, f"recorder_{name}", None)
        if v is not None:
            setattr(cfg, name, v)
    for spec in getattr(args, "trigger", None) or []:
        cfg.triggers.append(parse_trigger_spec(spec))
    if (cfg.triggers or path) and not cfg.enabled:
        raise RecorderConfigError("--trigger / --trigger-config need --recorder")
    cfg.pre, cfg.post, cfg.max_mb = int(cfg.pre), int(cfg.post), float(cfg.max_mb)
    return cfg.validate()


def add_cli(p: Any) -> None:
    """Register the recorder flags on an argparse parser (all off by default)."""
    g = p.add_argument_group("flight recorder (schema 1.4, docs/architecture/RECORDER_PATCHES_DESIGN.md §1)")
    g.add_argument("--recorder", action="store_true",
                   help="write only frames around trigger events at the capture level (others: --recorder-background)")
    g.add_argument("--recorder-pre", dest="recorder_pre", type=int, default=None,
                   help=f"frames kept before an event (default {DEFAULT_PRE})")
    g.add_argument("--recorder-post", dest="recorder_post", type=int, default=None,
                   help=f"frames written after an event (default {DEFAULT_POST})")
    g.add_argument("--recorder-background", dest="recorder_background", choices=BACKGROUND_LEVELS, default=None,
                   help=f"frames outside windows: standard-level tensors or dropped (default {DEFAULT_BACKGROUND})")
    g.add_argument("--recorder-max-mb", dest="recorder_max_mb", type=float, default=None,
                   help=f"memory cap of the pre-event ring buffer (default {DEFAULT_MAX_MB:g} MB)")
    g.add_argument("--trigger", action="append", default=None, metavar="ID[:K=V,...]",
                   help="trigger with parameters (repeatable; default: all built-in triggers except custom)")
    g.add_argument("--trigger-config", dest="trigger_config", default=None, metavar="FILE.toml",
                   help="[recorder] settings and [[trigger]] tables")
    g.add_argument("--live-progress", dest="live_progress", action="store_true",
                   help="write progress.json / frames.jsonl for live following without the recorder")


__all__ = ["BACKGROUND_LEVELS", "RecorderConfig", "RecorderConfigError", "add_cli", "config_from_args",
           "load_trigger_config", "parse_trigger_spec"]
