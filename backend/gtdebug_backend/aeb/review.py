"""Ingest of one run report into the review store: clips + rows, failure-isolated per event. Python stdlib only.

``ingest_run`` takes a finished report (report.py) and the run, writes the clip of every event (clip.py) and upserts the event
rows and the recording row into the :class:`ReviewStore`. A clip that cannot be built (no frame in the window, disk full) is
noted on the row and never stops the other events; the event row is stored without clip. The run bundle is only read.
Paths stored in the rows are RELATIVE to the clip root (``<run>/<event dir>/clip.html``), so a moved artifacts folder keeps working.
"""
from __future__ import annotations

import os

from ..store import Run
from . import clip as CP
from . import overlay as OV
from .params import Params
from .review_store import ReviewStore


def _rel(root: str, path: str) -> str:
    return os.path.relpath(path, root).replace(os.sep, "/") if path else ""


def event_row(run_id: str, params: Params, seq_row: dict, ev: dict, clip: dict | None, *, batch: str, night: str,
              recording: str) -> dict:
    """The review-store row of one report event (``clip`` = write_clip's result, or None when it failed)."""
    card = ev.get("card") or {}
    tgt = card.get("target") or {}
    props = (clip or {}).get("props") or {}
    return {
        "batch": batch, "night": night, "run": run_id, "recording": recording or run_id, "seq": ev["seq"], "event_id": ev["event_id"],
        "profile": params.name, "profile_key8": params.key8(), "t_start_s": ev["t_start_s"], "stage": ev["peak_stage"],
        "ego_speed_m_s": props.get("ego_speed_m_s", (card.get("peak_frame") or {}).get("ego_speed_m_s")),
        "ego_ax_m_s2": props.get("ego_ax_m_s2"), "ego_yaw_rate_rad_s": props.get("ego_yaw_rate_rad_s"),
        "target_class": props.get("target_class") or tgt.get("class"), "target_score": props.get("target_score", tgt.get("score")),
        "target_range_m": props.get("target_range_m", tgt.get("range_m")),
        "target_rel_speed_m_s": props.get("target_rel_speed_m_s"), "ttc_s": props.get("ttc_s", ev.get("min_ttc_s")),
        "triage": ev.get("triage"), "suppressor": (card.get("minimal_suppressor") or {}).get("gate"),
        "mi_hint": (card.get("mi_hint") or {}).get("id"), "expectation": (seq_row.get("expectation") or {}).get("kind"),
        "link": (card.get("links") or {}).get("aeb", ""), "t_end_s": ev.get("t_end_s"), "target_track_id": tgt.get("track_id")}


def ingest_run(run: Run, params: Params, report: dict, store: ReviewStore, clip_root: str, *, batch: str = "", night: str = "",
               recording: str = "", opts: CP.ClipOptions | None = None, clips: bool = True) -> dict:
    """Write the clips and rows of ``report`` (one run). Returns {"events", "clips", "clip_errors": [...], "removed_stale", "marked_stale", "carried", "partial"}.
    Events an earlier report of the same run and profile found and this one does not are reconciled only within the sequences THIS report covers:
    deleted when unreviewed, marked stale when they carry a verdict or note (``carried``: an unreviewed new event of the same track and time window
    inherits it). A report of only some sequences (``--sequences``) never touches the others and never shrinks the recording's exposure
    (its recording row is left as it is when one exists). Never raises for a single event's clip."""
    errors: list[dict] = []
    n_clips = n_events = 0
    keys: list[str] = []
    sims: dict[str, OV.Simulated] = {}
    for seq_row in report["sequences"]:
        for ev in seq_row["events"]:
            clip = None
            if clips:
                try:
                    sim = sims.get(seq_row["seq"]) or sims.setdefault(seq_row["seq"], OV.simulate(run, seq_row["seq"], params))
                    clip = CP.write_clip(run, sim, params, ev, clip_root, opts)
                    n_clips += 1
                except Exception as e:          # one event's clip must not stop the others
                    errors.append({"event_id": ev["event_id"], "error": f"{type(e).__name__}: {e}"})
            row = event_row(report["run"]["id"], params, seq_row, ev, clip, batch=batch, night=night, recording=recording)
            row["clip_path"] = _rel(clip_root, clip["clip"]) if clip else ""
            row["thumb_path"] = _rel(clip_root, clip["thumb"]) if clip and clip["thumb"] else ""
            keys.append(store.upsert_event(row))
            n_events += 1
    seqs = report["sequences"]
    run_id, key8 = report["run"]["id"], params.key8()
    pruned = store.prune_run(run_id, key8, keys, [q["seq"] for q in seqs])
    carried = store.carry_over(run_id, key8, keys)
    partial = {q["seq"] for q in seqs} != set(run.seq_frames)
    rec_name = recording or run_id
    if partial and any(r["recording"] == rec_name and r["status"] != "failed" for r in store.recordings(batch or "adhoc")):
        return {"events": n_events, "clips": n_clips, "clip_errors": errors, "removed_stale": pruned["deleted"],
                "marked_stale": pruned["stale"], "carried": carried, "partial": True}
    store.upsert_recording({
        "batch": batch or "adhoc", "night": night, "recording": recording or report["run"]["id"], "run": report["run"]["id"],
        "status": "done", "frames": report["run"]["frames"], "hours": sum(q.get("tested_s", q["duration_s"]) for q in seqs) / 3600.0,     # exposure: only while the function could react
        "km": sum(q.get("tested_m", q["distance_m"]) for q in seqs) / 1000.0, "duration_s": sum(q["duration_s"] for q in seqs),
        "known_negative": int(bool(seqs) and all((q["expectation"] or {}).get("kind") == "none" for q in seqs)),
        "events": n_events, "finished_at": "", "profile_key8": params.key8(),
        "coarse": int(bool(seqs) and all(q.get("coarse") for q in seqs))})
    return {"events": n_events, "clips": n_clips, "clip_errors": errors, "removed_stale": pruned["deleted"],
            "marked_stale": pruned["stale"], "carried": carried, "partial": partial}


def failed_recording(store: ReviewStore, *, batch: str, night: str, recording: str, run: str = "", error: str = "") -> None:
    """Note a recording that could not be captured / reported (the batch report lists it)."""
    store.upsert_recording({"batch": batch, "night": night, "recording": recording, "run": run, "status": "failed",
                            "error": error[:2000]})


__all__ = ["event_row", "failed_recording", "ingest_run"]
