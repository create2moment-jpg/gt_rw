"""The background job of the reference-point distribution: one unit per chunk of frames of a sequence (``jobs.chunk_frames``), one
merge into the run document. Chunk values are small JSON (sparse bird's-eye counts, histograms, sums) stored under the job's content key
(jobs/core.py), so a cancelled or restarted job continues and a repeat request is a read. The merged document holds every scope (the run
and each sequence); :func:`slice_doc` answers one scope per request so the response stays small.

The key covers the run signature (bundle files and manifest), the grid, the score filter, the parked switch, the frame cap and the code.
:func:`probe` and :func:`status` are the cheap checks the route and the tab make before a job is started.
"""
from __future__ import annotations

import math
from typing import Any

from ..jobs.core import Spec, Unit
from ..resources import persist as PS
from .settings import SETTINGS

RESULT_VERSION = 1
LABEL = "Reference points of the queries in the ego frame (q.ref_point), per slot group; histograms of the captured frames"
RUN_SCOPE = "__run__"
PROBE_SEQUENCES = 5
P_REF = PS.producer("refpoints.distribution", "1", ("gtdebug_backend.refpoints.*",), ram_caches=("jobs.results",),
                    description="reference-point distribution of a run (background job result; one unit per chunk of frames)")


def settings_values() -> dict:
    """Every ``refpoints.*`` setting by its short name (the declared default when the registry is not available)."""
    try:
        from ..settings.registry import get
    except ImportError:
        get = None
    out = {}
    for d in SETTINGS:
        short = d["key"].split(".", 1)[1]
        v = get(d["key"], d["default"]) if get is not None else d["default"]
        out[short] = d["default"] if v is None else v
    return out


def enabled() -> bool:
    return bool(settings_values()["enabled"])


def probe(run: Any) -> bool:
    """Does the run have ``q.ref_point`` tensors? (First frame of up to PROBE_SEQUENCES sequences; a slimmed run has none.)"""
    for seq, idxs in list(run.seq_frames.items())[:PROBE_SEQUENCES]:
        if idxs and run.has_tensors(seq, idxs[0]) and run.tensor(seq, idxs[0], "q.ref_point") is not None:
            return True
    return False


def plan_frames(run: Any, max_frames: int) -> tuple[dict[str, list[int]], int]:
    """({sequence: frames to aggregate}, stride): every ``stride``-th frame of every sequence when the run is above the cap."""
    total = run.num_frames()
    stride = 1 if (not max_frames or total <= max_frames) else math.ceil(total / max_frames)
    return {s: list(v[::stride]) for s, v in run.seq_frames.items()}, stride


def groups_of(run: Any) -> list[dict]:
    from .aggregate import GROUPS, available_groups
    have = available_groups(run)
    return [{"id": g, "label": label, "hint": hint} for g, label, hint in GROUPS if g in have]


def status(run: Any) -> dict:
    """Cheap description of what a request for this run can show (no job)."""
    from .aggregate import make_grid
    s = settings_values()
    frames, stride = plan_frames(run, int(s["max_frames"]))
    tensors = probe(run)
    out: dict[str, Any] = {"run": run.key, "tensors": tensors, "groups": groups_of(run), "has_radar": any(g["id"] == "radar" for g in groups_of(run)),
                           "sequences": list(run.seq_frames), "frames_total": run.num_frames(), "frames_used": sum(len(v) for v in frames.values()),
                           "stride": stride, "sectors": {k: list(v) for k, v in run.fov_sectors.items()},
                           "radar_proposals": bool(run.model.get("radar_proposals")), "label": LABEL}
    try:
        out["grid"] = make_grid(run.profile, run.model, float(s["bin_m"])).to_json()
    except ValueError as e:
        out["grid"] = None
        out["error"] = str(e)
    return out


def scan_chunk(run: Any, seq: str, frames: tuple[int, ...], cfg: dict) -> dict:
    """One chunk: accumulate the frames of one sequence per group. A frame that cannot be read is counted, the others go on."""
    from ..guard import DeadlineExceeded, checkpoint
    from .aggregate import Acc, Grid, frame_groups
    g = cfg["grid"]
    grid = Grid(g["x"][0], g["x"][1], g["y"][0], g["y"][1], g["z"][0], g["z"][1], g["bin_m"])
    sectors = {k: (v[0], v[1]) for k, v in cfg["sectors"].items()}
    accs = {gid: Acc(grid, sectors) for gid in cfg["groups"]}
    cnt = {"frames": len(frames), "with_ref": 0, "no_ref": 0, "no_score": 0, "no_track": 0, "parked_unknown": 0, "bad": 0}
    err = None
    for i in frames:
        checkpoint(frames=cnt["with_ref"] + cnt["no_ref"])
        try:
            pts, miss = frame_groups(run, seq, i, cfg)
        except DeadlineExceeded:
            raise
        except Exception as e:      # a damaged frame must not fail the run
            cnt["bad"] += 1
            err = err or f"frame {i}: {type(e).__name__}: {e}"[:300]
            continue
        cnt["no_ref"] += miss["ref"]
        cnt["no_score"] += miss["score"]
        cnt["no_track"] += miss["track"] and not miss["ref"]
        cnt["parked_unknown"] += miss["parked"]
        if miss["ref"] or miss["score"]:
            continue
        cnt["with_ref"] += 1
        for gid, p in pts.items():
            accs[gid].add_points(p, sectors)
    return {"seq": seq, **cnt, "error": err, "groups": {gid: a.to_chunk() for gid, a in accs.items()}}


class RefPointsSpec(Spec):
    kind = "refpoints"

    def __init__(self, run: Any, score_min: float | None, include_parked: bool, s: dict | None = None) -> None:
        from ..jobs.kinds import chunk_frames, run_signature
        from .aggregate import make_grid
        self.s = s or settings_values()
        grid = make_grid(run.profile, run.model, float(self.s["bin_m"]))
        groups_n = len(groups_of(run))
        est = 2 * groups_n * grid.nx * grid.ny * 8
        if est > MAX_DENSE_BYTES:
            raise ValueError(f"the accumulators would need about {est >> 20} MiB ({groups_n} groups x {grid.nx * grid.ny} cells, twice): raise refpoints.bin_m")
        frames, stride = plan_frames(run, int(self.s["max_frames"]))
        groups = [g["id"] for g in groups_of(run)]
        self.cfg = {"grid": grid.to_json(), "score_min": score_min, "include_parked": bool(include_parked), "stride": stride, "groups": groups,
                    "sectors": {k: list(v) for k, v in run.fov_sectors.items()}, "max_bev_entries": int(self.s["max_bev_entries"])}
        self.frames_total = run.num_frames()
        self.frames_used = sum(len(v) for v in frames.values())
        n = chunk_frames()
        units = []
        for seq, idxs in frames.items():
            for k in range(0, len(idxs), n):
                fr = tuple(int(x) for x in idxs[k:k + n])
                units.append(Unit(f"{seq}#{fr[0]}", seq, fr))
        key = PS.content_key(P_REF, [run_signature(run)], [self.cfg, RESULT_VERSION])
        super().__init__(run, P_REF, key, units, {"score_min": score_min, "include_parked": bool(include_parked)})

    def persist_result(self, value: Any) -> bool:
        """A run without tensors is not kept on disk (the answer would outlive the tensors being restored)."""
        return not (isinstance(value, dict) and value.get("no_tensors"))

    def compute(self, units: list[Unit]) -> list[Any]:
        from ..stages import stage
        with stage("compute", f"ref points {units[0].id}.."):
            return [scan_chunk(self.run, u.seq or "", u.frames or (), self.cfg) for u in units]

    def merge(self, values: dict[str, Any], sources: dict[str, str]) -> Any:
        from ..stages import stage
        with stage("compute", "ref points merge"):
            return merge_chunks(self.run, self.cfg, self.frames_total, self.frames_used, [values[u.id] for u in self.units], int(self.s["max_bev_entries"]))


MAX_DENSE_BYTES = 1 << 30      # dense accumulators of the run and of the sequence being merged (int64 cells x groups x 2)


def merge_chunks(run: Any, cfg: dict, frames_total: int, frames_used: int, chunks: list[dict], max_bev_entries: int | None = None) -> dict:
    """The run document from the chunk values (units in run order, so a sequence's chunks are contiguous). Only the run-level and the
    current sequence's accumulators are dense; a finished sequence becomes its stored detail (sparse heatmap) at once. The stored
    heatmap entries are capped (``max_bev_entries``): later sequences keep histograms and stats, not the heatmap."""
    from .aggregate import Acc, Grid
    g = cfg["grid"]
    grid = Grid(g["x"][0], g["x"][1], g["y"][0], g["y"][1], g["z"][0], g["z"][1], g["bin_m"])
    sectors = {k: (v[0], v[1]) for k, v in cfg["sectors"].items()}
    cap = int(max_bev_entries if max_bev_entries is not None else settings_values()["max_bev_entries"])
    fresh = lambda: {gid: Acc(grid, sectors) for gid in cfg["groups"]}  # noqa: E731
    run_accs = fresh()
    details: dict[str, dict] = {}
    overview: list[dict] = []
    counts: dict[str, dict[str, int]] = {RUN_SCOPE: {}}
    errors: list[str] = []
    stored = {"n": 0, "dropped": 0}
    cur: dict[str, Any] = {"seq": None, "accs": None}

    def finish() -> None:
        seq, accs = cur["seq"], cur["accs"]
        if seq is None:
            return
        keep = stored["n"] < cap
        det = {gid: a.detail(with_bev=keep) for gid, a in accs.items()}
        if keep:
            stored["n"] += sum(len(d["bev"]["i"]) for d in det.values())
        else:
            stored["dropped"] += 1
        details[seq] = det
        overview.append({"seq": seq, "frames": counts[seq]["with_ref"], "heatmap": keep, "groups": {gid: _brief(a) for gid, a in accs.items()}})
        cur["seq"], cur["accs"] = None, None

    for ch in chunks:
        seq = ch["seq"]
        if seq != cur["seq"]:
            finish()
            if seq in details:
                raise ValueError(f"the chunks of sequence {seq!r} are not contiguous")
            cur["seq"], cur["accs"] = seq, fresh()
            counts[seq] = {}
        for k in ("frames", "with_ref", "no_ref", "no_score", "no_track", "parked_unknown", "bad"):
            counts[seq][k] = counts[seq].get(k, 0) + int(ch[k])
            counts[RUN_SCOPE][k] = counts[RUN_SCOPE].get(k, 0) + int(ch[k])
        if ch.get("error") and len(errors) < 5:
            errors.append(f"{seq} {ch['error']}")
        for gid, d in ch["groups"].items():
            a = Acc.from_chunk(d, grid, sectors)
            cur["accs"][gid].add(a)
            run_accs[gid].add(a)
    finish()
    details[RUN_SCOPE] = {gid: a.detail() for gid, a in run_accs.items()}
    c = counts[RUN_SCOPE]
    notes: list[str] = []
    if frames_used < frames_total:
        notes.append(f"The run has {frames_total} frames: every {cfg['stride']}. frame of each sequence is aggregated ({frames_used} frames; "
                     "setting refpoints.max_frames).")
    if stored["dropped"]:
        notes.append(f"{stored['dropped']} sequence(s) have no heatmap in the stored result (limit refpoints.max_bev_entries = {cap} occupied cells); "
                     "their histograms and stats are complete, the whole-run heatmap is complete.")
    if c.get("no_ref"):
        notes.append(f"{c['no_ref']} frame(s) have no q.ref_point tensor and count for nothing.")
    if c.get("no_score"):
        notes.append(f"{c['no_score']} frame(s) have no usable q.layer.score and were skipped by the score filter.")
    if c.get("no_track"):
        notes.append(f"{c['no_track']} frame(s) have no q.track_id: their memory slots are only in 'all queries'.")
    if c.get("parked_unknown"):
        notes.append(f"{c['parked_unknown']} frame(s) have no r.prop.parked: radar slots could not be checked for parking.")
    if c.get("bad"):
        notes.append(f"{c['bad']} frame(s) could not be read ({errors[0] if errors else 'error'}).")
    no_tensors = c.get("with_ref", 0) == 0
    if no_tensors:
        notes.append("No frame of this run has the q.ref_point tensor (a slimmed run, or a capture without tensors).")
    return {"version": RESULT_VERSION, "run": run.key, "label": LABEL, "no_tensors": no_tensors, "notes": notes,
            "params": {"score_min": cfg["score_min"], "include_parked": cfg["include_parked"], "bin_m": g["bin_m"], "stride": cfg["stride"]},
            "grid": grid.to_json(), "sectors": cfg["sectors"], "groups": [x for x in groups_of(run) if x["id"] in cfg["groups"]],
            "frames": {"total": frames_total, "used": frames_used, **{k: v for k, v in c.items() if k != "frames"}},
            "run_overview": {"frames": c.get("with_ref", 0), "groups": {gid: _brief(a) for gid, a in run_accs.items()}},
            "overview": overview, "scopes": details}


def _brief(a: Any) -> dict:
    """The per-sequence overview entry of one group: the count, the stats of x / y / range / z and the FOV shares."""
    d = a.detail(with_bev=False)
    return {"n": d["n"], "stats": d["stats"], "fov": {k: v["share"] for k, v in d["fov"].items()}}


def slice_doc(doc: dict, seq: str | None) -> dict:
    """One answer of the route: the document without the scopes, plus ``detail`` (the run, or one sequence) and, for a sequence, the
    run's histograms and stats as ``reference`` (no bird's-eye counts) to overlay."""
    scope = seq or RUN_SCOPE
    out = {k: v for k, v in doc.items() if k != "scopes"}
    out["scope"] = seq or None
    out["detail"] = doc["scopes"].get(scope, {})
    if seq:
        out["reference"] = {gid: {k: v for k, v in d.items() if k != "bev"} for gid, d in doc["scopes"][RUN_SCOPE].items()}
    return out
