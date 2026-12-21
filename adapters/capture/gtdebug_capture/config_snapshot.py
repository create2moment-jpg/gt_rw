"""The effective workbench configuration of a run (PRODUCT_ARCHITECTURE §5.1), recorded as ``manifest.source.config``.

Run Control writes a JSON file ``{schema, solution, plugins, values, hash}`` and names it in ``GTDEBUG_CONFIG``; on the command
line it is ``--config-snapshot PATH``. This is a record only: no value is applied here. The capture never imports the settings
registry of the workbench; the format and the hash rule are those of gtdebug_backend/solutions/snapshot.py. Stdlib only.

A bad file named on the command line stops the start. One from the environment is reported and ignored: a record must not
cost a run.
"""
from __future__ import annotations

import hashlib
import json
import sys
from collections.abc import Mapping
from typing import Any

SCHEMA = "gtwb.config/1"
ENV = "GTDEBUG_CONFIG"
MAX_BYTES = 1024 * 1024


class SnapshotError(ValueError):
    """The file is not a configuration snapshot."""


def digest(doc: Mapping[str, Any]) -> str:
    text = json.dumps({k: doc.get(k) for k in ("solution", "plugins", "values")}, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(text.encode("ascii")).hexdigest()


def load(path: str) -> dict[str, Any]:
    """The record ``{solution, plugins, values, hash}`` of the file, hash checked."""
    try:
        with open(path, "rb") as fh:
            raw = fh.read(MAX_BYTES + 1)
        doc = json.loads(raw.decode("utf-8")) if len(raw) <= MAX_BYTES else None
    except (OSError, ValueError, RecursionError) as e:
        raise SnapshotError(f"{path}: {e}") from e
    if not isinstance(doc, dict) or doc.get("schema") != SCHEMA:
        raise SnapshotError(f"{path}: not a {SCHEMA} file of at most {MAX_BYTES} bytes")
    if not isinstance(doc.get("values"), dict) or not isinstance(doc.get("plugins"), dict) or not isinstance(doc.get("solution"), (str, type(None))):
        raise SnapshotError(f"{path}: solution, plugins or values missing")
    if doc.get("hash") != digest(doc):
        raise SnapshotError(f"{path}: the hash does not match the content")
    return {k: doc[k] for k in ("solution", "plugins", "values", "hash")}


def resolve(cli: str | None, env: Mapping[str, str]) -> dict[str, Any] | None:
    """The record for the manifest, or None when no snapshot was given. Raises only for ``--config-snapshot``."""
    if cli:
        return load(cli)
    path = env.get(ENV)
    if not path:
        return None
    try:
        return load(path)
    except SnapshotError as e:
        print(f"note: workbench configuration not recorded: {e}", file=sys.stderr, flush=True)
        return None


def source_field(args: Any) -> dict[str, Any]:
    """What to add to ``manifest.source``: nothing without a snapshot."""
    rec = getattr(args, "config_record", None)
    return {"config": rec} if rec else {}
