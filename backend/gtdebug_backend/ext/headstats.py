"""Head in training: what the detection head did while it was trained (feature page: features/training_recorder.md).

    GET /api/x/headstats/runs            recorded trainings, newest first
    GET /api/x/headstats/runs/<id>       one training: what was recorded, over the steps (``bins`` 10 to 200)
    GET /api/x/headstats/runs/<id>/ledger   its ledger: start check, what it saw, how it learned, jumps (``bins`` 10 to 200)
    GET /api/x/headstats/runs/<id>/heldout  the check of its checkpoints on unseen recordings
    GET /api/x/headstats/runs/<a>/pair/<b>  same start and same data?

Reads ``artifacts/training_records/<id>/`` only; writes nothing.
"""
from __future__ import annotations

from pathlib import Path

from ..headstats import heldout as H
from ..headstats import ledger as L
from ..headstats import pair as P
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
        return {"name": NAME, "description": DESCRIPTION, "routes": ["runs", "runs/<id>", "runs/<id>/ledger", "runs/<id>/heldout", "runs/<a>/pair/<b>"]}
    if parts == ["runs"]:
        return {"runs": R.list_runs(root_of(app))}
    if parts[0] == "runs" and len(parts) == 3 and parts[2] == "heldout":
        if not R.ID.match(parts[1]) or not (root_of(app) / parts[1]).is_dir():
            raise NotFound(f"no recorded training '{parts[1]}'")
        return H.read(root_of(app) / parts[1])
    if parts[0] == "runs" and len(parts) == 4 and parts[2] == "pair":
        try:
            return P.pair(root_of(app), parts[1], parts[3])
        except FileNotFoundError as e:
            raise NotFound(f"no recorded training '{e.args[0]}'") from None
        except R.Unreadable as e:
            raise BadRequest(str(e)) from None
    ledger = len(parts) == 3 and parts[2] == "ledger"
    if parts[0] == "runs" and (len(parts) == 2 or ledger):
        raw = (query or {}).get("bins")
        raw = raw[-1] if isinstance(raw, (list, tuple)) else raw
        try:
            bins = min(200, max(10, int(raw or 30)))
        except ValueError:
            raise BadRequest(f"bins must be a whole number, got {raw!r}") from None
        try:
            return (L.load if ledger else R.load)(root_of(app), parts[1], bins)
        except FileNotFoundError:
            raise NotFound(f"no recorded training '{parts[1]}'") from None
        except R.Unreadable as e:
            raise BadRequest(str(e)) from None
    raise NotFound(f"unknown route /api/x/headstats/{'/'.join(parts)}")
