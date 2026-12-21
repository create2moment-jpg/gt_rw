"""Study registry: definitions, findings, requirements, severity ranking.

A study is a deterministic analysis over one run (or two runs) that returns *findings*:

    {"severity": "high|medium|low|info", "title": str, "level": "observation|correlation|hypothesis",
     "metrics": {name: value}, "evidence": {counts, values, tables...}, "examples": [{"label", "link"}]}

`examples[].link` is a workbench deep link (`#/<tab>?run=..&seq=..&frame=..&det=..`).
A study that cannot run raises `Skip(reason)` or is filtered out by its `requires` list.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable

from ..api import capabilities as CAP

SEVERITIES = ("high", "medium", "low", "info")
SEVERITY_RANK = {s: i for i, s in enumerate(SEVERITIES)}
LEVELS = ("observation", "correlation", "hypothesis")

CATEGORIES = [
    {"id": "query_slots", "title": "Query / slot statistics",
     "description": "How slots (learned, memory, radar) are used, coverage of learned reference points, capacity."},
    {"id": "scores", "title": "Scores and calibration",
     "description": "Objectness distributions, calibration (ECE), separability of TP and FP, threshold choice."},
    {"id": "layers", "title": "Decoder-layer dynamics",
     "description": "How score, class, centre, size and yaw evolve over the decoder layers."},
    {"id": "sampling", "title": "Sampling and sensor contributions",
     "description": "Camera validity, out-of-view leak (F-10), per-feature-map norm shares, sample-point geometry."},
    {"id": "attention", "title": "Self-attention",
     "description": "Top-K self-attention partners: locality, self weight, mutual attention of duplicates."},
    {"id": "temporal", "title": "Temporal, memory and tracking",
     "description": "Evictions (F-32), explicit deaths, coasting, births, fragmentation, ID switches, frame rate."},
    {"id": "errors", "title": "Detection errors (needs GT)",
     "description": "FP hypotheses, FN causes, localisation, size, yaw and velocity residuals."},
    {"id": "duplicates", "title": "Duplicates",
     "description": "Same-class pairs within the duplicate distance, by slot kind, score gap and track ids."},
    {"id": "breakdowns", "title": "Distance / azimuth / class breakdowns",
     "description": "Parametrised templates: one metric by one dimension (range, azimuth, class, slot kind, ...)."},
    {"id": "sensors", "title": "Sensor data",
     "description": "Raw sensor tensors s0.<sensor>.points (schema 1.2): counts, non-finite values, points in boxes."},
    {"id": "comparison", "title": "Run comparison",
     "description": "Run A vs run B on the same frames: deltas of totals, classes, hypotheses, tracks."},
    {"id": "data_sanity", "title": "Data and label sanity",
     "description": "Box caps (F-98), ignore boxes, GT outside the BEV, timestamps, poses, schema sanity."},
]
CATEGORY_IDS = [c["id"] for c in CATEGORIES]

# Requirement vocabulary (RunContext.check):
REQUIREMENTS = {
    "gt": "the run has ground truth (some non-ignored GT box)",
    "tensors": "some frames have captured tensors",
    "layer_tensors": "per-layer outputs q.layer.score/center/cls are captured",
    "sampling_tensors": "q.layer.cam_valid and q.layer.sensor_norm are captured (capture level detailed)",
    "self_attention": "q.layer.attn_topk_idx / attn_topk_w are captured",
    "temporal": "the model has temporal memory (memory slot group)",
    "tracks": "track ids are available (temporal model)",
    "xattn": "q.layer.xattn_w is captured (capability cross_attn_weights)",
    "multi_point": "more than one sampling point per query (P > 1)",
    "radar_slots": "the model has a radar slot group",
    "radar_proposals": "the radar heatmap proposals r.prop.score / r.prop.parked are captured (schema 1.5)",
    "fov_sectors": "the manifest declares metric FOV sectors (fov_metric_ranges_deg, schema 1.5)",
    "ego_pose": "frames carry ego poses",
    "multi_frame": "some sequence has at least 2 frames",
    "cameras": "the manifest lists cameras",
    "sensors": "raw sensor tensors s0.<sensor>.points are present (schema 1.2)",
    "run_b": "a second run (run B) was given for comparison",
    "ignore_boxes": "the run has ignore boxes",
}
CAP.declare_many(REQUIREMENTS, owner="studies")


class Skip(Exception):
    """Raised by a study that cannot run on this data; the message is the reason."""


@dataclass
class Study:
    id: str
    title: str
    category: str
    description: str
    fn: Callable[[Any, dict], list]
    requires: tuple = ()
    params: dict = field(default_factory=dict)
    how_to_read: str = ""
    next_steps: str = ""
    refs: tuple = ()
    template: str | None = None
    tags: tuple = ()

    def meta(self) -> dict:
        return {"id": self.id, "title": self.title, "category": self.category, "description": self.description,
                "requires": list(self.requires), "params": dict(self.params), "how_to_read": self.how_to_read,
                "next_steps": self.next_steps, "refs": list(self.refs), "template": self.template,
                "tags": list(self.tags)}


REGISTRY: dict[str, Study] = {}


def register(s: Study) -> Study:
    if s.id in REGISTRY:
        raise ValueError(f"duplicate study id {s.id!r}")
    if s.category not in CATEGORY_IDS:
        raise ValueError(f"study {s.id}: unknown category {s.category!r}")
    for r in s.requires:
        if not CAP.is_declared(r):
            raise ValueError(f"study {s.id}: unknown requirement {r!r}")
    REGISTRY[s.id] = s
    return s


def study(id: str, title: str, category: str, *, requires=(), params=None, how="", next="", refs=(),
          desc: str | None = None, tags=()):
    """Decorator for hand-written studies: fn(ctx, params) -> list[finding]."""
    def deco(fn):
        register(Study(id=id, title=title, category=category, description=desc or (fn.__doc__ or "").strip(),
                       fn=fn, requires=tuple(requires), params=dict(params or {}), how_to_read=how,
                       next_steps=next, refs=tuple(refs), tags=tuple(tags)))
        return fn
    return deco


def finding(severity: str, title: str, level: str = "observation", metrics: dict | None = None,
            evidence: dict | None = None, examples: list | None = None, score: float | None = None) -> dict:
    """One finding. `score` (optional) orders findings of equal severity (larger = more important)."""
    if severity not in SEVERITY_RANK:
        raise ValueError(f"bad severity {severity!r}")
    if level not in LEVELS:
        raise ValueError(f"bad level {level!r}")
    return {"severity": severity, "title": title, "level": level, "metrics": metrics or {},
            "evidence": evidence or {}, "examples": (examples or [])[:8],
            "score": None if score is None else round(float(score), 4)}


def sev_from(value: float | None, high: float, medium: float, low: float | None = None,
             reverse: bool = False) -> str:
    """Severity from a 'badness' value with thresholds (reverse: smaller is worse)."""
    if value is None:
        return "info"
    v = -value if reverse else value
    h, m = (-high, -medium) if reverse else (high, medium)
    lo = None if low is None else (-low if reverse else low)
    if v >= h:
        return "high"
    if v >= m:
        return "medium"
    if lo is not None and v >= lo:
        return "low"
    return "info"


def rank_findings(results: list[dict]) -> list[dict]:
    """All findings of all results, ranked by severity, then score, then evidence level."""
    level_rank = {"hypothesis": 0, "correlation": 1, "observation": 2}
    out = []
    for r in results:
        if r.get("status") != "ok":
            continue
        for i, f in enumerate(r.get("findings") or []):
            out.append(dict(f, study_id=r["study_id"], study_title=r.get("title"), category=r.get("category"),
                            finding_index=i))
    out.sort(key=lambda f: (SEVERITY_RANK.get(f["severity"], 9), -(f.get("score") or 0.0),
                            level_rank.get(f["level"], 3), f["study_id"], f["finding_index"]))
    return out
