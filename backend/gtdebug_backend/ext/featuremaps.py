"""Feature-map explorer extension: statistics of the encoder feature-map norms ``fm.<id>`` (u8, per-frame min-max).

Routes (GET, under /api/x/featuremaps/):
  ""                                                    this route list
  runs/{run}/catalog                                    declared + stored maps (id, tensor, sensor, kind, stride, shape, cell_m, frames_with_map)
  runs/{run}/frames/{seq}/{i}/stats                     [maps=a,b] mean, p50, p95, max, zero / saturated fraction, hist16; BEV: in-GT contrast
  runs/{run}/sequence/{seq}/stats                       [maps=a,b  max_frames=200] per-frame mean, p95, zero_frac, contrast
Runs without fm.* tensors answer the catalog with available: false and the reason (never an error).
"""
from __future__ import annotations

from .. import featuremaps as F
from ..store import BadRequest, NotFound

NAME = "featuremaps"
DESCRIPTION = "Encoder feature-map norms (fm.*): catalog, per-frame statistics, in-GT contrast, sequence statistics"
ROUTES = [line.strip() for line in __doc__.split("\n") if line.strip().startswith(("runs/", '""'))]
DEFAULT_MAX_FRAMES = 200


def _flat(q: dict) -> dict:
    return {k: (v[-1] if isinstance(v, list) and v else v) for k, v in (q or {}).items()}


def _nat(s: str, what: str) -> int:
    if not isinstance(s, str) or not s.isdigit() or len(s) > 9:
        raise BadRequest(f"{what} must be a non-negative integer, got {s!r}")
    return int(s)


def handle(app, method: str, parts: list[str], query: dict, body: bytes | None):
    if method not in ("GET", "HEAD"):
        raise BadRequest(f"{method} not allowed on /api/x/featuremaps")
    if not parts:
        return {"name": NAME, "description": DESCRIPTION, "routes": ROUTES}
    q = _flat(query)
    if parts[0] == "runs" and len(parts) >= 3:
        run = app.store.get(parts[1])
        rest = parts[2:]
        if rest == ["catalog"]:
            return F.catalog(run)
        if rest[0] == "frames" and len(rest) == 4 and rest[3] == "stats":
            seq, index = rest[1], _nat(rest[2], "frame index")
            run.check_frame(seq, index)
            return F.frame_stats(run, seq, index, F.select_maps(run, q.get("maps"), seq, [index]))
        if rest[0] == "sequence" and len(rest) == 3 and rest[2] == "stats":
            seq = rest[1]
            if seq not in run.seq_frames:
                raise NotFound(f"run {run.key!r}: unknown sequence {seq!r}")
            n = _nat(q["max_frames"], "max_frames") if q.get("max_frames") else DEFAULT_MAX_FRAMES
            # the frames that are computed are the frames that decide the default list; explicit ids are never rejected
            metas = F.select_maps(run, q.get("maps"), seq, F.evenly(run.seq_frames[seq], n), lenient=True)
            return F.sequence_stats(run, seq, metas, n)
    raise NotFound(f"no featuremaps route /api/x/featuremaps/{'/'.join(parts)}")
