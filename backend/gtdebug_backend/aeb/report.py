"""AEB surrogate report of one run: verdict per sequence, events with evidence card and triage, JSON / Markdown / CSV / HTML.

``run_report`` is a pure function of (Run, Params, expectations): the CLI, the screening job and the tests call the same
code. It reads the bundle and never writes into it; ``write_report`` puts the files under
``artifacts/aeb/<run>/<profile>_<key8>/`` (refused inside a bundle). The result is deterministic (no clock, no random):
the same inputs give the same bytes.

Every output carries the label "surrogate AEB (gtdebug), not the production AEB": the thresholds are provisional and an
activation here is a question about the predictions, not a statement about the vehicle.

Rates (``rate_interval``): events per hour or per km of KNOWN-NEGATIVE exposure with a two-sided exact Poisson (Garwood)
interval; with 0 events the upper bound is the rule of three, 3 / exposure (95 %).
"""
from __future__ import annotations

import csv
import hashlib
import html
import io
import json
import math
import os
from collections.abc import Mapping
from typing import Any

from ..plugins.source_props import source_props
from ..store import Run
from . import classify as CL
from . import expectations as EX
from . import runinput as RI
from . import triage as TR
from .model import SCHEMA, SURROGATE_LABEL, Event, FrameInput, SequenceResult
from .params import Params, from_mapping
from .quality import is_coarse, run_quality
from .simulator import run_sequence

REPORT_SCHEMA = "gtdebug.aeb.report/1"
LIMITATIONS = (
    "The simulator is a SURROGATE with provisional thresholds, not the production AEB (there is none in the reference).",
    "Object velocities are assumed over ground in ego axes and the frame origin the rear axle: to confirm on the A6000.",
    "Vehicle-bus AEB / brake signals are not decoded yet: bus confirmation only works for runs that carry vehicle_signals.",
    "Camera-vs-radar attribution needs head-only re-runs (drop_radar / radar_off): not part of this report.",
    "Hard ego braking is a proxy from the ego speed, not a recorded brake signal.",
)
RANGE_BINS = ((0.0, 20.0), (20.0, 40.0), (40.0, 70.0), (70.0, 1e9))


# ------------------------------------------------------------------------------------------------ statistics
def rate_interval(n: int, exposure: float, conf: float = 0.95) -> dict[str, float | None]:
    """{"rate", "lo", "hi"} events per unit exposure; exact Poisson (Garwood) interval, rule of three for n = 0."""
    if exposure <= 0:
        return {"rate": None, "lo": None, "hi": None}
    a = (1.0 - conf) / 2.0
    if n == 0:
        return {"rate": 0.0, "lo": 0.0, "hi": round(3.0 / exposure, 6)}

    def log_cdf(k: int, mu: float) -> float:      # log P(X <= k), X ~ Poisson(mu), in log space: exp(-mu) underflows for mu > ~745
        lt = -mu
        total = lt
        for i in range(1, k + 1):
            lt += math.log(mu / i)
            hi_t, lo_t = (total, lt) if total >= lt else (lt, total)
            total = hi_t + math.log1p(math.exp(lo_t - hi_t))
        return total

    def solve(target: float, k: int) -> float:    # the mu with P(X <= k | mu) = target (decreasing in mu)
        lt = math.log(target)
        lo_, hi_ = 0.0, k + 10.0 * math.sqrt(k + 1.0) + 20.0
        for _ in range(60):
            mid = 0.5 * (lo_ + hi_)
            if log_cdf(k, mid) > lt:
                lo_ = mid
            else:
                hi_ = mid
        return 0.5 * (lo_ + hi_)

    hi = solve(a, n)                               # P(X <= n | mu) = a
    lo = solve(1.0 - a, n - 1)                     # P(X <= n - 1 | mu) = 1 - a
    return {"rate": round(n / exposure, 6), "lo": round(lo / exposure, 6), "hi": round(hi / exposure, 6)}


def _csv_cell(v: Any) -> Any:
    """Text starting with = + - @ tab or CR gets a leading ' (spreadsheet formula injection; as ext/insights._csv_cell)."""
    if isinstance(v, str) and v[:1] in ("=", "+", "-", "@", "\t", "\r"):
        return "'" + v
    return v


def _digest(obj: Any) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(",", ":"), default=str).encode()).hexdigest()


# ------------------------------------------------------------------------------------------------ context
def seq_context(run: Run, seq: str) -> dict[str, str | None]:
    """Fields the campaign rules match on (expectations.FIELDS)."""
    m = run.manifest
    name = next((s.get("name") for s in m["sequences"] if s["id"] == seq), None)
    data = (m.get("source") or {}).get("data") or {}
    scenes = [s for s in data.get("scenes", []) if isinstance(s, dict)]
    pick = next((s for s in scenes if s.get("id") in (seq, name)), scenes[0] if len(scenes) == 1 else None)
    return {"run": run.key, "seq": seq, "seq_name": name, "scene_id": pick.get("id") if pick else None,
            "scene_file": pick.get("file") if pick else None, "drive": data.get("drive_id")}


def gt_params(p: Params) -> Params:
    """The same profile with every plausibility gate off (the GT side judges geometry only)."""
    return TR.with_gate_modes(p, {g: "off" for g in ("doppler", "motion", "slow_ped_static", "radar_support")})


def _target_pos(frames: list[FrameInput], ev: Event) -> tuple[float, float] | None:
    for f in frames:
        if f.index == ev.start_index:
            for o in f.objects:
                if (ev.target_track_id is not None and ev.target_track_id >= 0 and o.track_id == ev.target_track_id) or \
                        ((ev.target_track_id is None or ev.target_track_id < 0) and o.id == ev.target_id):
                    return o.x_m, o.y_m
    return None


def expectations_for(run: Run, seqs: list[str], run_setting: EX.Expectation | None = None, rules: list[dict] | None = None,
                     sidecar: Mapping[str, EX.Expectation] | None = None) -> dict[str, EX.Expectation]:
    """The expectation of every sequence (manifest only, no frame is read): the input of the job cache key."""
    return {q: EX.resolve(seq_context(run, q), run_setting, rules, dict(sidecar or {})) for q in seqs}


# ------------------------------------------------------------------------------------------------ the report
def run_report(run: Run, params: Params, *, run_setting: EX.Expectation | None = None, rules: list[dict] | None = None,
               sidecar: Mapping[str, EX.Expectation] | None = None, gt: str = "auto", seqs: list[str] | None = None,
               run_signature: dict | None = None, bundle: Any = None, include_coarse: bool = False) -> dict:
    """Simulate the surrogate on every sequence of ``run`` and report (see the module doc). ``gt``: auto | on | off."""
    if gt not in ("auto", "on", "off"):
        raise ValueError(f"gt must be auto, on or off, got {gt!r}")
    use_gt = RI.has_gt(run) if gt == "auto" else gt == "on"
    sel = seqs or list(run.seq_frames)
    gtp = gt_params(params) if use_gt else params
    out_seqs: list[dict] = []
    all_events: list[dict] = []
    expects = expectations_for(run, sel, run_setting, rules, sidecar)
    for seq in sel:
        si = RI.sequence_input(run, seq, params, "pred", bundle)
        res = run_sequence(params, seq, si.frames)
        exp = expects[seq]
        verdict = EX.verdict(exp, res.events, params.classify)
        hard = TR.hard_braking(si.frames, params)
        bus = TR.bus_active_intervals(si.frames)
        gt_res = gt_frames = None
        refs: list[CL.RefEvent] = []
        if use_gt:
            gsi = RI.sequence_input(run, seq, gtp, "gt")
            gt_res, gt_frames = run_sequence(gtp, seq, gsi.frames), gsi.frames
            refs += [CL.RefEvent("gt", e.t_start_s, e.t_end_s, _target_pos(gt_frames, e), e.event_id) for e in gt_res.events]
        refs += [CL.RefEvent("bus", b[0], b[1], None, b[2]) for b in bus]
        if exp.kind == "activation":
            refs.append(CL.RefEvent("expectation", exp.t0_s if exp.t0_s is not None else 0.0,
                                    exp.t1_s if exp.t1_s is not None else si.duration_s, None, "expectation window"))
        cls, missed = CL.match(res.events, {e.event_id: _target_pos(si.frames, e) for e in res.events}, refs, params.classify)
        events = []
        for ev in res.events:
            gtc = None
            if use_gt and gt_res is not None:
                m = CL.match([ev], {ev.event_id: _target_pos(si.frames, ev)},
                             [r for r in refs if r.kind == "gt"], params.classify)[0][ev.event_id]
                gtc = {"confirmed": m["class"] == "true",
                       "detail": "the GT side activates on the same object" if m["class"] == "true"
                       else "the GT side does not activate on this object"}
            tri = TR.triage_event(ev, si.frames, res, params, run_id=run.key, hard=hard, bus=bus, gt_confirm=gtc,
                                  has_gt=use_gt)
            events.append({**ev.to_dict(), "classify": cls[ev.event_id], "triage": tri["category"], "rules": tri["rules"],
                           "card": tri["card"], "signals_note": tri["signals_note"]})
        covered = [h for h in hard if any(e.t_end_s >= h["t_start_s"] - params.reference.ref_window_s
                                          and e.t_start_s <= h["t_end_s"] + params.reference.ref_window_s
                                          for e in res.events)]
        row = {"seq": seq, "name": next((s.get("name") for s in run.manifest["sequences"] if s["id"] == seq), None),
               "n_frames": len(si.frames), "duration_s": round(si.duration_s, 3), "distance_m": round(si.distance_m, 1),
               "expectation": exp.to_dict(), "verdict": verdict, "events": events,
               "max_stage": max((d.stage for d in res.decisions), key=lambda s: ["none", "fcw", "partial", "full"].index(s),
                                default="none"),
               "hard_braking": hard, "hard_braking_without_activation": [h for h in hard if h not in covered],
               "missed_references": [{"kind": r.kind, "t0_s": r.t0_s, "t1_s": r.t1_s, "label": r.label} for r in missed],
               "ego_sources": si.ego_sources, "has_radar": si.has_radar, "median_dt_s": round(si.median_dt_s, 4),
               "coarse": is_coarse(si.median_dt_s), "warnings": si.warnings}
        out_seqs.append(row)
        all_events += [{"seq": seq, "expect": exp.kind, **e} for e in events]
    return assemble(run, params, use_gt, gt, out_seqs, expects, run_signature, include_coarse)


def assemble(run: Run, params: Params, use_gt: bool, gt_mode: str, out_seqs: list[dict], expects: Mapping[str, EX.Expectation],
             run_signature: dict | None, include_coarse: bool = False) -> dict:
    """The report document from finished sequence rows (``run_report`` and :func:`merge_parts` share it)."""
    return {
        "schema": REPORT_SCHEMA, "io_schema": SCHEMA, "label": SURROGATE_LABEL,
        "run": {"id": run.key, "config": run.model.get("config_name"), "has_gt": use_gt, "gt_mode": gt_mode,
                "sequences": len(out_seqs), "frames": sum(r["n_frames"] for r in out_seqs),
                "signature": _digest(run_signature) if run_signature is not None else None},
        "profile": {"name": params.name, "key": params.key(), "key8": params.key8(), "description": params.description,
                    "label": params.label(), "params": params.canonical()},
        "expectation_digest": EX.digest(expects),
        "input_quality": run_quality(run.manifest, out_seqs, source_props().preprocessed_ego_kind),
        "summary": summarize(out_seqs, include_coarse),
        "sequences": out_seqs, "limitations": list(LIMITATIONS),
    }


def merge_parts(run: Run, params: Params, parts: list[dict], seqs: list[str], gt_mode: str,
                run_signature: dict | None, include_coarse: bool = False) -> dict:
    """One run report from per-sequence reports (``run_report(..., seqs=[seq])``, one per element of ``seqs``, in that
    order): equals ``run_report`` over all of ``seqs`` (the screening job computes one sequence per unit)."""
    rows = [q for part in parts for q in part["sequences"]]
    if [q["seq"] for q in rows] != list(seqs):
        raise ValueError("merge_parts: the parts do not cover the sequences in order")
    use_gt = any(part["run"]["has_gt"] for part in parts)
    expects = {q["seq"]: EX.Expectation(**q["expectation"]) for q in rows}
    return assemble(run, params, use_gt, gt_mode, rows, expects, run_signature, include_coarse)


def report_key(report: dict) -> str:
    """Cache / artifact key: run signature, profile, expectations, GT mode."""
    return _digest({"schema": REPORT_SCHEMA, "run": report["run"]["signature"], "profile": report["profile"]["key"],
                    "expect": report["expectation_digest"], "gt": report["run"]["gt_mode"],
                    "seqs": [s["seq"] for s in report["sequences"]],
                    "coarse": report["summary"]["coarse"]["in_headline"]})


def _bin(rng: float | None) -> str:
    if rng is None:
        return "unknown"
    for lo, hi in RANGE_BINS:
        if lo <= rng < hi:
            return f"{lo:g}-{hi:g} m" if hi < 1e8 else f">={lo:g} m"
    return "unknown"


def breakdowns(events: list[dict]) -> dict[str, dict[str, int]]:
    """Counts of events by triage category, stage, class, birth slot, sector, range bin, minimal suppressor, MI hint."""
    out: dict[str, dict[str, int]] = {k: {} for k in ("by_category", "by_stage", "by_class", "by_birth_slot", "by_sector",
                                                      "by_range", "by_minimal_suppressor", "by_mi_hint")}

    def add(k: str, v: Any) -> None:
        key = str(v) if v is not None else "unknown"
        out[k][key] = out[k].get(key, 0) + 1

    for e in events:
        c = e["card"]
        t, o = c.get("target") or {}, c.get("origin") or {}
        add("by_category", e["triage"])
        add("by_stage", e["peak_stage"])
        add("by_class", t.get("class"))
        add("by_birth_slot", o.get("birth_slot_type"))
        add("by_sector", o.get("sector"))
        add("by_range", _bin(t.get("range_m")))
        add("by_minimal_suppressor", (c.get("minimal_suppressor") or {}).get("gate") or "none")
        add("by_mi_hint", (c.get("mi_hint") or {}).get("id"))
    return {k: dict(sorted(v.items())) for k, v in out.items()}


def _false_activations(s: dict) -> int:
    if s["expectation"]["kind"] == "none":
        return len(s["events"])
    return len(s["verdict"]["unexpected"]) if s["expectation"]["kind"] == "activation" else 0


def summarize(seqs: list[dict], include_coarse: bool = False) -> dict:
    """Totals of the sequence rows. The headline ``known_negative`` rate leaves out coarse sequences (median frame spacing >
    ``COARSE_DT_S``: timing approximate) unless ``include_coarse``; they are counted in ``coarse`` instead."""
    hours = sum(s["duration_s"] for s in seqs) / 3600.0
    km = sum(s["distance_m"] for s in seqs) / 1000.0
    coarse = [s for s in seqs if s.get("coarse")]
    head = seqs if include_coarse else [s for s in seqs if not s.get("coarse")]
    neg = [s for s in head if s["expectation"]["kind"] == "none"]
    neg_h = sum(s["duration_s"] for s in neg) / 3600.0
    neg_km = sum(s["distance_m"] for s in neg) / 1000.0
    fa = sum(_false_activations(s) for s in head)
    verdicts: dict[str, int] = {}
    for s in seqs:
        verdicts[s["verdict"]["verdict"]] = verdicts.get(s["verdict"]["verdict"], 0) + 1
    events = [e for s in seqs for e in s["events"]]
    return {"sequences": len(seqs), "hours": round(hours, 4), "km": round(km, 3), "events": len(events),
            "activated_sequences": sum(1 for s in seqs if s["events"]), "verdicts": dict(sorted(verdicts.items())),
            "known_negative": {"sequences": len(neg), "hours": round(neg_h, 4), "km": round(neg_km, 3),
                               "false_activations": fa, "per_hour": rate_interval(fa, neg_h),
                               "per_km": rate_interval(fa, neg_km)},
            "coarse": {"sequences": len(coarse), "hours": round(sum(s["duration_s"] for s in coarse) / 3600.0, 4),
                       "km": round(sum(s["distance_m"] for s in coarse) / 1000.0, 3),
                       "events": sum(len(s["events"]) for s in coarse), "false_activations": sum(_false_activations(s) for s in coarse),
                       "in_headline": include_coarse, "label": "coarse (timing approximate)"},
            "hard_braking_without_activation": sum(len(s["hard_braking_without_activation"]) for s in seqs),
            **breakdowns(events)}


# ------------------------------------------------------------------------------------------------ renderers
def _md(v: Any) -> str:
    return str(v).replace("|", "\\|").replace("\n", " ")


def render_markdown(r: dict) -> str:
    s = r["summary"]
    L = [f"# AEB simulation report: run {r['run']['id']}", "", f"> **{SURROGATE_LABEL}.** Provisional thresholds; an "
         "activation here is a question about the predictions, not a statement about the vehicle.", "",
         f"Profile `{r['profile']['name']}` ({r['profile']['key8']}): {r['profile']['description']}  ",
         f"GT side: {'on' if r['run']['has_gt'] else 'off (no ground truth used)'}", "", "## Verdict per sequence", "",
         "| sequence | expectation (source) | verdict | events | max stage | duration s | distance m |",
         "|---|---|---|---|---|---|---|"]
    for q in r["sequences"]:
        e = q["expectation"]
        ex = e["kind"] + (f" {e['t0_s']}-{e['t1_s']} s" if e["t0_s"] is not None or e["t1_s"] is not None else "")
        v = q["verdict"]
        vt = v["verdict"] + (f" ({v['n_events']})" if v["verdict"] == "FALSE_ACTIVATION" else
                             (f" ({v['offset_s']:+.2f} s)" if v.get("offset_s") is not None else ""))
        L.append(f"| {_md(q['seq'])} | {_md(ex)} ({_md(e['source'])}) | **{vt}** | {len(q['events'])} | {q['max_stage']} | "
                 f"{q['duration_s']} | {q['distance_m']} |")
    kn = s["known_negative"]
    L += ["", "## Summary", "", f"- sequences {s['sequences']}, {s['hours']} h, {s['km']} km, activations {s['events']} in "
          f"{s['activated_sequences']} sequence(s); verdicts {json.dumps(s['verdicts'])}",
          f"- known-negative exposure {kn['sequences']} sequence(s), {kn['hours']} h, {kn['km']} km: "
          f"{kn['false_activations']} false activation(s); per hour {_rate(kn['per_hour'])}; per km {_rate(kn['per_km'])}",
          f"- hard braking without simulated activation: {s['hard_braking_without_activation']}"]
    cs = s.get("coarse") or {"sequences": 0}
    if cs["sequences"]:
        L.append(f"- **{cs['label']}**: {cs['sequences']} sequence(s), {cs['hours']} h, {cs['km']} km, {cs['events']} activation(s), "
                 f"{cs['false_activations']} false; " + ("included in the rates above" if cs["in_headline"] else "NOT in the rates above (--include-coarse)"))
    iq = r.get("input_quality")
    if iq:
        L += ["", "## Input quality", "", f"- data source: {iq['data_source']}; ego sources {json.dumps(iq['ego_sources'])}; median frame spacing "
              f"{iq['median_dt_s']} s; radar points available: {'yes' if iq['radar_points'] else 'no'}"] + [f"- WARNING: {_md(w)}" for w in iq["warnings"]]
    for k in ("by_category", "by_class", "by_birth_slot", "by_sector", "by_range", "by_minimal_suppressor", "by_mi_hint"):
        if s[k]:
            L.append(f"- {k[3:].replace('_', ' ')}: {json.dumps(s[k])}")
    evs = [(q, e) for q in r["sequences"] for e in q["events"]]
    L += ["", "## Activations", ""]
    if not evs:
        L.append("None.")
    else:
        L += ["| event | triage | class | track | range m | min TTC s | peak | minimal suppressor | MI hint | check |",
              "|---|---|---|---|---|---|---|---|---|---|"]
        for _q, e in evs:
            c = e["card"]
            t = c.get("target") or {}
            L.append(f"| {_md(e['event_id'])} | **{e['triage']}** | {_md(t.get('class'))} | {_md(t.get('track_id'))} | "
                     f"{_md(t.get('range_m'))} | {_md(e['min_ttc_s'])} | {e['peak_stage']} | "
                     f"{_md((c['minimal_suppressor'] or {}).get('gate') or '-')} | {_md((c['mi_hint'] or {}).get('id') or '-')} | "
                     f"{_md(e['classify']['class'])} |")
        for _q, e in evs:
            L += ["", f"### {e['event_id']}: {e['triage']}", ""]
            c = e["card"]
            t, o, ss = c.get("target") or {}, c.get("origin") or {}, c.get("sensor_support") or {}
            L.append(f"- t = {e['t_start_s']:.2f}-{e['t_end_s']:.2f} s, peak {e['peak_stage']}, min TTC {e['min_ttc_s']} s; "
                     f"target det {t.get('det_id')} track {t.get('track_id')} {t.get('class')} score {t.get('score')} at "
                     f"{t.get('range_m')} m, speed {t.get('speed_m_s')} m/s, track age {t.get('track_age_frames')}")
            L.append(f"- origin: slot {o.get('slot_type')} (birth {o.get('birth_slot_type')}), sector {o.get('sector')}; "
                     f"radar: {json.dumps(ss)}")
            if c["yaw_flips"]:
                L.append(f"- yaw flips > 30 deg: {json.dumps(c['yaw_flips'])}")
            for g in c["gates"]:
                st = {True: "pass", False: "FAIL", None: "unavailable"}[g["passed"]]
                L.append(f"- gate {g['name']} [{g['mode']}]: {st}, value {g['value']} vs {g['threshold']}: {_md(g['reason'])}")
            if c["counterfactuals"]:
                L.append("- counterfactuals: " + ", ".join(f"{k} {'REMOVES' if v['removed'] else 'keeps'} the event"
                                                           for k, v in c["counterfactuals"].items()))
            ms = c["minimal_suppressor"]
            if ms and ms["per_gate"]:
                L.append(f"- minimal suppressor (one gate enforced alone): {ms['gate'] or 'none'}"
                         + (f" (all four together remove it: {ms['all_gates_remove']})" if ms["gate"] is None else ""))
            h = c["mi_hint"]
            L.append(f"- MI hint (hypothesis): {h.get('id') or 'none'}: {_md(h.get('text'))} [{_md(h.get('rule'))}]")
            L.append("- triage rules: " + "; ".join(f"{x['rule']} {'YES' if x['applies'] else 'no'} ({_md(x['detail'])})"
                                                    for x in e["rules"]))
            if e["signals_note"]:
                L.append(f"- note: {e['signals_note']}")
            if c["links"]:
                L.append("- jump: " + ", ".join(f"[{k}]({v})" for k, v in c["links"].items()))
    hb = [(q["seq"], h) for q in r["sequences"] for h in q["hard_braking_without_activation"]]
    L += ["", "## Hard braking without simulated activation", ""]
    L += ["None."] if not hb else [f"- {sq}: {h['t_start_s']:.2f}-{h['t_end_s']:.2f} s, ax down to {h['min_ax_m_s2']} m/s2"
                                   for sq, h in hb]
    warn = [f"{q['seq']}: {w}" for q in r["sequences"] for w in q["warnings"]]
    if warn:
        L += ["", "## Warnings", ""] + [f"- {_md(w)}" for w in warn]
    L += ["", "## Limitations", ""] + [f"- {x}" for x in r["limitations"]] + [""]
    return "\n".join(L)


def _rate(x: dict) -> str:
    return "n/a" if x["rate"] is None else f"{x['rate']:.3g} (95% {x['lo']:.3g} to {x['hi']:.3g})"


EVENT_COLUMNS = ["run", "seq", "expectation", "sequence_verdict", "event_id", "t_start_s", "t_end_s", "peak_stage", "min_ttc_s",
                 "triage", "class", "track_id", "score", "range_m", "speed_m_s", "slot_type", "birth_slot_type", "sector",
                 "radar_points", "gates_failed", "counterfactual_removes", "minimal_suppressor", "mi_hint", "check",
                 "offset_s"]
SEQ_COLUMNS = ["run", "seq", "expectation", "expectation_source", "verdict", "events", "max_stage", "duration_s", "distance_m",
               "hard_braking_without_activation"]


def _csv(rows: list[list[Any]], header: list[str]) -> bytes:
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\r\n")
    w.writerow(header)
    for row in rows:
        w.writerow([_csv_cell(v) for v in row])
    return buf.getvalue().encode("utf-8")


def render_events_csv(r: dict) -> bytes:
    rows = []
    for q in r["sequences"]:
        for e in q["events"]:
            c = e["card"]
            t, o, ss = c.get("target") or {}, c.get("origin") or {}, c.get("sensor_support") or {}
            rows.append([r["run"]["id"], q["seq"], q["expectation"]["kind"], q["verdict"]["verdict"], e["event_id"],
                         e["t_start_s"], e["t_end_s"], e["peak_stage"], e["min_ttc_s"], e["triage"], t.get("class"),
                         t.get("track_id"), t.get("score"), t.get("range_m"), t.get("speed_m_s"), o.get("slot_type"),
                         o.get("birth_slot_type"), o.get("sector"), ss.get("radar_points"),
                         ";".join(g["name"] for g in c["gates"] if g["passed"] is False),
                         ";".join(k for k, v in c["counterfactuals"].items() if v["removed"]),
                         (c["minimal_suppressor"] or {}).get("gate"), (c["mi_hint"] or {}).get("id"),
                         e["classify"]["class"], e["classify"]["offset_s"]])
    return _csv(rows, EVENT_COLUMNS)


def render_sequences_csv(r: dict) -> bytes:
    return _csv([[r["run"]["id"], q["seq"], q["expectation"]["kind"], q["expectation"]["source"], q["verdict"]["verdict"],
                  len(q["events"]), q["max_stage"], q["duration_s"], q["distance_m"],
                  len(q["hard_braking_without_activation"])] for q in r["sequences"]], SEQ_COLUMNS)


def render_html(r: dict) -> str:
    """One self-contained page: the Markdown report as escaped preformatted text plus the verdict table (no scripts)."""
    e = html.escape
    rows = "".join(
        f"<tr><td>{e(q['seq'])}</td><td>{e(q['expectation']['kind'])} ({e(q['expectation']['source'])})</td>"
        f"<td><b>{e(q['verdict']['verdict'])}</b></td><td>{len(q['events'])}</td><td>{e(q['max_stage'])}</td></tr>"
        for q in r["sequences"])
    return ("<!doctype html><html><head><meta charset=\"utf-8\"><title>AEB report " + e(r["run"]["id"]) + "</title>"
            "<style>body{font-family:sans-serif;margin:1.5em}td,th{border:1px solid #999;padding:2px 8px}"
            "table{border-collapse:collapse}.warn{background:#fff3cd;padding:6px}pre{white-space:pre-wrap}</style></head><body>"
            f"<p class=\"warn\"><b>{e(SURROGATE_LABEL)}</b></p><h1>AEB simulation report: {e(r['run']['id'])}</h1>"
            "<table><tr><th>sequence</th><th>expectation</th><th>verdict</th><th>events</th><th>max stage</th></tr>"
            f"{rows}</table><pre>{e(render_markdown(r))}</pre></body></html>")


# ------------------------------------------------------------------------------------------------ output
def out_dir(root: str, report: dict) -> str:
    return os.path.join(root, report["run"]["id"], f"{report['profile']['name']}_{report_key(report)[:8]}")


def write_report(report: dict, root: str, run_path: str | None = None) -> dict[str, str]:
    """Write report.json / report.md / events.csv / sequences.csv / report.html into ``out_dir``; returns {name: path}.
    Refuses a destination inside the run bundle (a run bundle is never modified)."""
    d = os.path.abspath(out_dir(root, report))
    if run_path:
        rp = os.path.realpath(run_path)
        if os.path.commonpath([os.path.realpath(d), rp]) == rp:
            raise ValueError(f"refusing to write into the run bundle {rp}")
    os.makedirs(d, exist_ok=True)
    files = {"report.json": json.dumps(report, indent=1, ensure_ascii=False).encode("utf-8"),
             "report.md": render_markdown(report).encode("utf-8"), "events.csv": render_events_csv(report),
             "sequences.csv": render_sequences_csv(report), "report.html": render_html(report).encode("utf-8")}
    paths = {}
    for name, data in files.items():
        p = os.path.join(d, name)
        tmp = p + ".tmp"
        with open(tmp, "wb") as f:
            f.write(data)
        os.replace(tmp, p)
        paths[name] = p
    return paths


def params_from_report(report: dict) -> Params:
    p = report["profile"]["params"]
    return from_mapping({**p, "name": report["profile"]["name"], "description": report["profile"]["description"]})


__all__ = ["REPORT_SCHEMA", "SequenceResult", "assemble", "breakdowns", "expectations_for", "merge_parts", "out_dir", "params_from_report", "rate_interval",
           "render_events_csv", "render_html", "render_markdown", "render_sequences_csv", "report_key", "run_report",
           "summarize", "write_report"]
