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

import hashlib
import json
import math
import os
from collections.abc import Mapping
from typing import Any

from ..plugins.source_props import source_props
from ..store import Run
from . import classify as CL
from . import expectations as EX
from . import judge as JD
from . import runinput as RI
from . import triage as TR
from .judge import REPORT_SCHEMA
from .model import SCHEMA, SURROGATE_LABEL, SequenceResult
from .params import Params, from_mapping
from .quality import is_coarse, run_quality
from .render import (
    EVENT_COLUMNS,
    SEQ_COLUMNS,
    _csv,
    _csv_cell,
    _md,
    _rate,
    render_events_csv,
    render_html,
    render_markdown,
    render_sequences_csv,
)
from .simulator import run_sequence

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
    expects = expectations_for(run, sel, run_setting, rules, sidecar)
    for seq in sel:
        si = RI.sequence_input(run, seq, params, "pred", bundle)
        res = run_sequence(params, seq, si.frames)
        exp = expects[seq]
        model = JD.model_side(si.frames, res.decisions, params)
        w = params.classify.match_window_s
        expected_at = (-math.inf, math.inf)
        if exp.kind == "activation":                       # without a time it can be anywhere in the sequence, also in untested time
            expected_at = ((exp.t0_s or 0.0) - w, (exp.t1_s if exp.t1_s is not None else si.duration_s) + w)
        hard = TR.hard_braking(si.frames, params)
        bus = TR.bus_active_intervals(si.frames)
        labels = JD.label_side(RI.sequence_input(run, seq, gtp, "gt"), gtp) if use_gt else None      # None: this sequence has no labels
        refs = [CL.RefEvent("bus", b[0], b[1], b[2]) for b in bus]
        if exp.kind == "activation":
            refs.append(CL.RefEvent("expectation", exp.t0_s if exp.t0_s is not None else 0.0,
                                    exp.t1_s if exp.t1_s is not None else si.duration_s, "window"))
        checks, said = JD.check_events(res.events, model, labels, refs, exp.kind)
        verdict = EX.verdict(exp, res.events, params.classify, model.why_not(*expected_at), {i: c["class"] for i, c in checks.items()})
        blind = verdict["verdict"] == "NOT_TESTABLE"
        events = []
        for ev in res.events:
            tri = TR.triage_event(ev, si.frames, res, params, run_id=run.key, hard=hard, bus=bus, gt_confirm=said[ev.event_id],
                                  has_gt=labels is not None)
            lab = said[ev.event_id]
            if tri["category"] == "real_critical" and lab and lab["confirmed"] is False:      # only a bus signal can say so then; both statements stay
                rw = params.reference.ref_window_s
                names = [b[2] for b in bus if b[1] >= ev.t_start_s - rw and b[0] <= ev.t_end_s + rw]
                checks[ev.event_id]["note"] = f"the bus {'warned' if all('fcw' in n for n in names) else 'braked'}, the labels show no reason"
            events.append({**ev.to_dict(), "classify": checks[ev.event_id], "triage": tri["category"], "rules": tri["rules"],
                           "card": tri["card"], "signals_note": tri["signals_note"]})
        covered = [h for h in hard if any(e.t_end_s >= h["t_start_s"] - params.reference.ref_window_s
                                          and e.t_start_s <= h["t_end_s"] + params.reference.ref_window_s
                                          for e in res.events)]
        lost, open_ = JD.expected(res.events, checks, model, labels, refs)
        row = {"seq": seq, "name": next((s.get("name") for s in run.manifest["sequences"] if s["id"] == seq), None),
               "n_frames": len(si.frames), "duration_s": round(si.duration_s, 3), "distance_m": round(si.distance_m, 1),
               "tested_s": 0.0 if blind else round(model.seconds(), 3), "tested_m": 0.0 if blind else round(model.metres(), 1),      # not testable: no exposure
               "not_tested_frames": model.causes(),
               "expectation": exp.to_dict(), "verdict": verdict, "events": events,
               "max_stage": max((d.stage for d in res.decisions), key=lambda s: ["none", "fcw", "partial", "full"].index(s),
                                default="none"),
               "hard_braking": hard, "hard_braking_without_activation": [h for h in hard if h not in covered],
               "missed_references": lost, "not_judged_references": open_,
               "judged_s": 0.0 if blind else round(JD.judged_seconds(model, labels, refs), 3), "bridged_frames": model.bridged,
               "label_speed_unknown": labels.unknown_speed() if labels else {"objects": 0, "boxes": 0},
               "ego_sources": si.ego_sources, "has_radar": si.has_radar, "median_dt_s": round(si.median_dt_s, 4),
               "coarse": is_coarse(si.median_dt_s), "warnings": si.warnings + JD.warnings(model, labels, use_gt)}
        out_seqs.append(row)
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


def tested_s(row: dict) -> float:
    """Tested time of a sequence row (s); a row of the old rule has none: its whole duration."""
    return float(row.get("tested_s", row["duration_s"]))


def _false_activations(s: dict) -> int:
    """Only of a known-negative sequence: the rates divide by the exposure of exactly these sequences."""
    return len(s["events"]) if s["expectation"]["kind"] == "none" else 0


def summarize(seqs: list[dict], include_coarse: bool = False) -> dict:
    """Totals of the sequence rows. The headline ``known_negative`` rate leaves out coarse sequences (median frame spacing >
    ``COARSE_DT_S``: timing approximate) unless ``include_coarse``; they are counted in ``coarse`` instead. Its exposure is the
    tested time: only while the function could react does "no false activation" mean something."""
    hours = sum(s["duration_s"] for s in seqs) / 3600.0
    km = sum(s["distance_m"] for s in seqs) / 1000.0
    coarse = [s for s in seqs if s.get("coarse")]
    head = seqs if include_coarse else [s for s in seqs if not s.get("coarse")]
    neg = [s for s in head if s["expectation"]["kind"] == "none"]
    neg_h = sum(tested_s(s) for s in neg) / 3600.0
    neg_km = sum(s.get("tested_m", s["distance_m"]) for s in neg) / 1000.0
    fa = sum(_false_activations(s) for s in neg)
    verdicts: dict[str, int] = {}
    for s in seqs:
        verdicts[s["verdict"]["verdict"]] = verdicts.get(s["verdict"]["verdict"], 0) + 1
    events = [e for s in seqs for e in s["events"]]
    return {"sequences": len(seqs), "hours": round(hours, 4), "km": round(km, 3), "events": len(events),
            "activated_sequences": sum(1 for s in seqs if s["events"]), "verdicts": dict(sorted(verdicts.items())),
            "known_negative": {"sequences": len(neg), "hours": round(neg_h, 4), "km": round(neg_km, 3),
                               "all_hours": round(sum(s["duration_s"] for s in neg) / 3600.0, 4), "untested_s": JD.untested_s(neg),
                               "false_activations": fa, "per_hour": rate_interval(fa, neg_h),
                               "per_km": rate_interval(fa, neg_km)},
            "unexpected_activations": sum(len(s["verdict"]["unexpected"]) for s in seqs if s["expectation"]["kind"] == "activation"),
            "coarse": {"sequences": len(coarse), "hours": round(sum(s["duration_s"] for s in coarse) / 3600.0, 4),
                       "km": round(sum(s["distance_m"] for s in coarse) / 1000.0, 3),
                       "events": sum(len(s["events"]) for s in coarse), "false_activations": sum(_false_activations(s) for s in coarse),
                       "in_headline": include_coarse, "label": "coarse (timing approximate)"},
            **JD.summary(seqs),
            "hard_braking_without_activation": sum(len(s["hard_braking_without_activation"]) for s in seqs),
            **breakdowns(events)}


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


__all__ = ["EVENT_COLUMNS", "REPORT_SCHEMA", "SEQ_COLUMNS", "SequenceResult", "_csv", "_csv_cell", "_md", "_rate", "assemble", "breakdowns", "expectations_for", "merge_parts", "out_dir", "params_from_report", "rate_interval",
           "render_events_csv", "render_html", "render_markdown", "render_sequences_csv", "report_key", "run_report",
           "summarize", "tested_s", "write_report"]
