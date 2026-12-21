"""Scale profiles for the synthetic generator: config/synth_profiles.toml + `--set key=value` overrides (stdlib).

    cfg = resolve("real", ["lidar.points=400000", "frames=100"])

A profile is [base] deep-merged with the profiles named in `inherits` (in order) and then its own table; overrides are
applied last. Dicts merge key by key, every other value (lists included) replaces. Keys that are not in [base] are
rejected, so a typo in a profile or an override fails loudly.
"""
from __future__ import annotations

import copy
import os
import tomllib
from typing import Any

HERE = os.path.dirname(os.path.abspath(__file__))
WS = os.path.dirname(os.path.dirname(HERE))
DEFAULT_PATH = os.path.join(WS, "config", "synth_profiles.toml")

# keys whose value is a free-form table (per scene kind / generation): any sub-key is allowed
FREE_TABLES = {"scene.lanes", "scene.vehicles_per_km_lane", "scene.parked_per_km_side", "scene.pedestrians_per_km",
               "scene.cyclists_per_km", "scene.building_density", "scene.tree_density", "radar.points", "radar.scans",
               "radar.period"}
CHOICES = {"backend": ("numpy", "stdlib"), "parallel": ("auto", "frames", "sequences"),
           "model": ("gt", "release", "nontemporal", "explain", "online", "online_1v5r", "none"),
           "variant": ("a", "b", "c"), "format": ("bundle", "dataset"), "lidar_dtype": ("f32", "f16"),
           "cameras.set": ("gt5", "fc1", "legacy"), "cameras.png_filter": ("up", "none"),
           "lidar.no_return": ("drop", "origin"), "lidar.delta_t": ("nan", "scan"), "radar.devices": ("full", "5r")}


class ProfileError(ValueError):
    pass


def load(path: str | None = None) -> dict[str, Any]:
    with open(path or DEFAULT_PATH, "rb") as f:
        doc = tomllib.load(f)
    if "base" not in doc or "profiles" not in doc:
        raise ProfileError(f"{path or DEFAULT_PATH}: needs [base] and [profiles.*]")
    return doc


def names(doc: dict[str, Any] | None = None) -> list[str]:
    return sorted((doc or load())["profiles"])


def merge(dst: dict[str, Any], src: dict[str, Any], *, base: dict[str, Any] | None = None, where: str = "") -> dict:
    """Deep-merge ``src`` into ``dst`` in place. With ``base``, keys must exist there (except in FREE_TABLES)."""
    for k, v in src.items():
        key = f"{where}.{k}" if where else k
        if base is not None and k not in base and where not in FREE_TABLES:
            raise ProfileError(f"unknown key {key!r}")
        if isinstance(v, dict) and isinstance(dst.get(k), dict):
            merge(dst[k], v, base=(base or {}).get(k) if base is not None else None, where=key)
        else:
            dst[k] = copy.deepcopy(v)
    return dst


def parse_value(raw: str) -> Any:
    """TOML value (number, bool, string, array, inline table); anything else is taken as a bare string."""
    try:
        return tomllib.loads(f"v = {raw}")["v"]
    except tomllib.TOMLDecodeError:
        return raw


def apply_override(cfg: dict[str, Any], item: str) -> None:
    if "=" not in item:
        raise ProfileError(f"override {item!r}: expected key=value")
    key, raw = item.split("=", 1)
    path = [p for p in key.strip().split(".") if p]
    if not path:
        raise ProfileError(f"override {item!r}: empty key")
    node = cfg
    for i, p in enumerate(path[:-1]):
        if not isinstance(node.get(p), dict):
            raise ProfileError(f"override {item!r}: {'.'.join(path[:i + 1])!r} is not a table")
        node = node[p]
    leaf = path[-1]
    parent = ".".join(path[:-1])
    if leaf not in node and parent not in FREE_TABLES:
        raise ProfileError(f"override {item!r}: unknown key {key.strip()!r}")
    val = parse_value(raw.strip())
    old = node.get(leaf)
    if isinstance(old, float) and isinstance(val, int) and not isinstance(val, bool):
        val = float(val)
    if isinstance(old, dict) and not isinstance(val, dict):
        raise ProfileError(f"override {item!r}: {key.strip()} is a table")
    if old is not None and not isinstance(old, dict) and type(old) is not type(val):
        raise ProfileError(f"override {item!r}: {key.strip()} is {type(old).__name__}, got {type(val).__name__}")
    if isinstance(old, dict) and isinstance(val, dict):
        merge(old, val, where=key.strip())
    else:
        node[leaf] = val


def validate(cfg: dict[str, Any]) -> None:
    for key, allowed in CHOICES.items():
        node: Any = cfg
        for p in key.split("."):
            node = node.get(p) if isinstance(node, dict) else None
        if node is not None and node not in allowed:
            raise ProfileError(f"{key} = {node!r}: choose from {', '.join(allowed)}")
    if not isinstance(cfg["workers"], int) or cfg["workers"] < 0:
        raise ProfileError("workers must be an integer >= 0 (0 = auto)")
    for k in ("sequences", "frames"):
        if not isinstance(cfg[k], int) or cfg[k] < 1:
            raise ProfileError(f"{k} must be a positive integer")
    if cfg["frames"] < 12 and cfg["model"] != "none":
        raise ProfileError("frames must be >= 12 with a model (error modes need room); use model = \"none\" for less")
    if cfg["dt"] <= 0:
        raise ProfileError("dt must be > 0")
    if cfg["legacy"]:
        if cfg["model"] in ("none", "online_1v5r"):
            raise ProfileError(f"legacy profiles do not support model = {cfg['model']!r}")
        if cfg["format"] != "bundle":
            raise ProfileError("legacy profiles write bundles only")
    elif cfg["backend"] != "numpy":
        raise ProfileError("the scale pipeline needs backend = \"numpy\" (numpy is in .venv); the stdlib backend is "
                           "the legacy generator (legacy = true, e.g. --scale tiny)")
    if len(cfg["classes"]) != 4:
        raise ProfileError("classes: 4 names (internal classes car, truck, pedestrian, cyclist)")
    for g in cfg["radar"]["generations"]:
        if g not in ("gen5", "gen7"):
            raise ProfileError(f"radar.generations: unknown {g!r}")


def resolve(name: str, overrides: list[str] | None = None, path: str | None = None) -> dict[str, Any]:
    doc = load(path)
    profiles = doc["profiles"]
    if name not in profiles:
        raise ProfileError(f"unknown scale profile {name!r} (choose from {', '.join(sorted(profiles))})")
    base = doc["base"]
    cfg = copy.deepcopy(base)
    seen: list[str] = []

    def add(pname: str, stack: tuple[str, ...]) -> None:
        if pname in stack:
            raise ProfileError(f"inherits cycle: {' -> '.join((*stack, pname))}")
        if pname not in profiles:
            raise ProfileError(f"profile {stack[-1]!r} inherits unknown {pname!r}")
        prof = dict(profiles[pname])
        for parent in prof.pop("inherits", []):
            add(parent, (*stack, pname))
        merge(cfg, prof, base=base)
        seen.append(pname)

    add(name, ())
    for item in overrides or []:
        apply_override(cfg, item)
    validate(cfg)
    cfg["name"] = name
    cfg["chain"] = seen
    cfg["overrides"] = list(overrides or [])
    return cfg
