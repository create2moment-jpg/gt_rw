"""Patches extension: what a query saw at each sampling point (W23, schema 1.4 feature patches).

Routes (GET, under /api/x/patches/; docs/architecture/RECORDER_PATCHES_DESIGN.md section 2):
  ""                                                 this route list
  runs/{run}/capabilities                            declared (manifest) + captured (probe) + model.patches metadata
  runs/{run}/frames/{seq}/{i}                        slots with patches in this frame (det id, score)
  runs/{run}/frames/{seq}/{i}/slot/{n}               [layers=0,3  crops=0] per layer: camera crops (PNG data URL,
                                                     sample-point marker), feature-norm patch per map (norm units,
                                                     centre value), lidar BEV window, radar points in the window
  runs/{run}/frames/{seq}/{i}/slot/{n}/crop/{l}/{c}  one camera crop as image/png
Runs or frames without patches answer with available: false and the reason (never an error).
"""
from __future__ import annotations

from .. import patches as P
from ..store import BadRequest, NotFound
from . import ExtResponse

NAME = "patches"
DESCRIPTION = "Feature patches at sampled locations: camera crops, feature-norm patches, lidar BEV and radar windows"
ROUTES = [line.strip() for line in __doc__.split("\n") if line.strip().startswith(("runs/", '""'))]


def _flat(q: dict) -> dict:
    return {k: (v[-1] if isinstance(v, list) and v else v) for k, v in (q or {}).items()}


def _nat(s: str, what: str) -> int:
    if not isinstance(s, str) or not s.isdigit() or len(s) > 9:
        raise BadRequest(f"{what} must be a non-negative integer, got {s!r}")
    return int(s)


def handle(app, method: str, parts: list[str], query: dict, body: bytes | None):
    if method not in ("GET", "HEAD"):
        raise BadRequest(f"{method} not allowed on /api/x/patches")
    if not parts:
        return {"name": NAME, "description": DESCRIPTION, "routes": ROUTES}
    q = _flat(query)
    if parts[0] == "runs" and len(parts) >= 3:
        run = app.store.get(parts[1])
        rest = parts[2:]
        if rest == ["capabilities"]:
            return P.capabilities(run)
        if rest[0] == "frames" and len(rest) >= 3:
            seq, index = rest[1], _nat(rest[2], "frame index")
            run.check_frame(seq, index)
            if len(rest) == 3:
                return {"run": run.key, "seq_id": seq, "index": index, **P.frame_slots(run, seq, index)}
            if len(rest) >= 5 and rest[3] == "slot":
                slot = _nat(rest[4], "slot")
                if slot >= run.num_slots:
                    raise BadRequest(f"slot {slot} out of range [0, {run.num_slots})")
                if len(rest) == 5:
                    layers = None
                    if q.get("layers"):
                        layers = [_nat(x.strip(), "layer") for x in str(q["layers"]).split(",") if x.strip()]
                    return P.slot_patches(run, seq, index, slot, layers, crops=q.get("crops") not in ("0", "false"))
                if len(rest) == 8 and rest[5] == "crop":
                    png = P.crop_png(run, seq, index, slot, _nat(rest[6], "layer"), _nat(rest[7].removesuffix(".png"), "camera"))
                    return ExtResponse(200, png, "image/png")
    raise NotFound(f"no patches route /api/x/patches/{'/'.join(parts)}")
