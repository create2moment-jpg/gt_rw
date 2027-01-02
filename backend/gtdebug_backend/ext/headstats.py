"""Head in training: what the detection head did while it was trained (feature page: features/training_recorder.md).

    GET /api/x/headstats/runs            recorded trainings, newest first
    GET /api/x/headstats/runs/<id>       one training: what was recorded, over the steps (``bins`` 10 to 200)

Reads ``artifacts/training_records/<id>/`` only; writes nothing.
"""
from __future__ import annotations

from pathlib import Path

from ..headstats import read as R
from ..store import BadRequest, NotFound

NAME = "headstats"
DESCRIPTION = "What the detection head did while it was trained"


def root_of(app) -> Path:
    return Path(app.workspace_root) / "artifacts" / "training_records"


def handle(app, method: str, parts: list[str], query: dict, body: bytes | None):
    if method not in ("GET", "HEAD"):
        raise BadRequest(f"{method} not allowed on /api/x/headstats")
    if not parts or parts == [""]:
        return {"name": NAME, "description": DESCRIPTION, "routes": ["runs", "runs/<id>"]}
    if parts == ["runs"]:
        return {"runs": R.list_runs(root_of(app))}
    if parts[0] == "runs" and len(parts) == 2:
        raw = (query or {}).get("bins")
        raw = raw[-1] if isinstance(raw, (list, tuple)) else raw
        try:
            bins = min(200, max(10, int(raw or 30)))
        except ValueError:
            raise BadRequest(f"bins must be a whole number, got {raw!r}") from None
        try:
            return R.load(root_of(app), parts[1], bins)
        except FileNotFoundError:
            raise NotFound(f"no recorded training '{parts[1]}'") from None
        except R.Unreadable as e:
            raise BadRequest(str(e)) from None
    raise NotFound(f"unknown route /api/x/headstats/{'/'.join(parts)}")
