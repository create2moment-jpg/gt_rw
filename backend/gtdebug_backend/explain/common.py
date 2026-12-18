"""Shared access to one frame's explain data (schema 1.3, docs/architecture/EXPLAIN_DESIGN.md section 2).

Every reader here tolerates missing tensors: a capability that was not captured gives ``None`` and the callers turn
that into a link of kind ``missing`` naming the capture flag that would provide it.
"""
from __future__ import annotations

import math

from ..analysis import analyze_frame
from ..hypotheses import Params
from ..store import NotFound, Run, SchemaError

# capability flag -> the tensor whose presence proves it in a frame
CAP_TENSORS = {
    "explain_logits": "q.layer.logits",
    "explain_topk": "post.rank",
    "explain_matching": "m.assign",
    "explain_dn": "dn.gt_row",
    "explain_contrib": "q.layer.contrib",
    "explain_attrib": "x.slots",
}
CAP_TEXT = {
    "explain_logits": "raw class logits per layer (q.layer.logits)",
    "explain_topk": "top-k funnel, memory keep and track decisions (post.*, mem.*, trk.decision)",
    "explain_matching": "Hungarian assignment and per-term cost matrices (m.assign, m.cost; needs GT)",
    "explain_dn": "DN replay (dn.*; training-mode head pass, needs GT)",
    "explain_contrib": "exact per-map contribution shares and update deltas (q.layer.contrib, *_delta, sample_oob)",
    "explain_attrib": "ablations and gradient x input for selected detections (x.*; --explain-top K)",
    "detailed": "sample points, camera projections, sensor norms, self-attention top-K (capture level 'detailed')",
    "standard": "per-layer scores, boxes and query state (capture level 'standard')",
    "sensors": "sensor points (schema 1.2: run_capture sensor export, or the synthetic --sensors)",
    "gt": "GT labels for this run",
    "temporal": "a model with temporal memory (capabilities.temporal_memory)",
}
CLI_FLAG = {"explain_logits": "--explain-logits", "explain_topk": "--explain-logits (logits + top-k)",
            "explain_matching": "--explain-matching", "explain_dn": "--explain-dn", "explain_contrib": "--explain-contrib",
            "explain_attrib": "--explain-attrib"}


def needs(flag: str) -> dict:
    """What a missing piece of evidence needs: {flag, provides, how}."""
    how = (f"run_capture --level explain, or {CLI_FLAG.get(flag, '--' + flag.replace('_', '-'))}" if flag.startswith("explain_") else
           "capture level 'detailed' or higher" if flag in ("detailed", "standard") else
           "a run with sensor points" if flag == "sensors" else
           "labelled data" if flag == "gt" else "a temporal model")
    return {"flag": flag, "provides": CAP_TEXT.get(flag, flag), "how": how}


def r(x, d: int = 4):
    if x is None:
        return None
    try:
        f = float(x)
    except (TypeError, ValueError):
        return None
    return round(f, d) if math.isfinite(f) else None


def sigmoid(z: float) -> float:
    if z < -40:
        return 0.0
    if z > 40:
        return 1.0
    return 1.0 / (1.0 + math.exp(-z))


def logit(p: float) -> float:
    p = min(max(float(p), 1e-6), 1 - 1e-6)
    return math.log(p / (1 - p))


def explain_meta(run: Run) -> dict:
    """Manifest metadata of the explain capture (schema 1.3: manifest.model.explain.{matching.cost_terms,
    attrib.ablate_names, tracker, ...}); older draft layouts are accepted too."""
    model = run.model
    blk = model.get("explain") if isinstance(model.get("explain"), dict) else {}
    mblk = blk.get("matching") if isinstance(blk.get("matching"), dict) else {}
    ablk = blk.get("attrib") if isinstance(blk.get("attrib"), dict) else {}
    raw = mblk.get("cost_terms") or blk.get("cost_terms") or model.get("m.cost_terms") or []
    raw = [t if isinstance(t, dict) else {"name": str(t)} for t in raw]
    terms = [t for t in raw if t.get("kind") != "bias"]
    bias = next((t for t in raw if t.get("kind") == "bias"), None) or blk.get("cost_bias") or {}
    abl = ablk.get("ablate_names") or blk.get("ablate_names") or model.get("x.ablate_names") or []
    return {"cost_terms": terms, "cost_bias": bias, "ablate_names": [str(a) for a in abl],
            "memory_boost": blk.get("memory_boost"), "prioritise_tracks": blk.get("prioritise_tracks"),
            "tracker": blk.get("tracker"), "score_threshold": model.get("score_threshold"),
            "max_detections": model.get("max_detections"), "sparse_r": mblk.get("sparse_r"), "block": blk}


NO_GT_LABEL = "no ground truth (recording)"


def declares_no_gt(manifest: dict) -> bool:
    """True when the manifest says the run has no labels at all: a synthetic ``no_gt`` run or a raw-recording run
    (``source.data.gt == false``, the capture's scene source, decision 0005)."""
    if (manifest.get("synthetic") or {}).get("no_gt"):
        return True
    data = (manifest.get("source") or {}).get("data")
    return isinstance(data, dict) and data.get("gt") is False


def run_has_gt(run: Run) -> bool:
    v = getattr(run, "_explain_has_gt", None)
    if v is None:
        v = False
        if not declares_no_gt(run.manifest):
            for seq, idxs in run.seq_frames.items():
                for i in idxs[: min(len(idxs), 12)]:
                    try:
                        if run.frame(seq, i)["gt"]:
                            v = True
                            break
                    except (NotFound, SchemaError):
                        continue
                if v:
                    break
        run._explain_has_gt = v
    return v


def map_groups(run: Run) -> list[str]:
    """Sensor group per feature map: camera | lidar | radar | other (from kind / sensor of manifest.model.feature_maps)."""
    out = []
    cams = set(run.camera_ids)
    for f in run.model.get("feature_maps", []):
        sensor = str(f.get("sensor", "")).lower()
        kind = str(f.get("kind", "")).lower()
        if kind == "camera" or f.get("sensor") in cams:
            out.append("camera")
        elif "radar" in sensor or "radar" in str(f.get("id", "")).lower():
            out.append("radar")
        elif "lidar" in sensor or kind == "bev":
            out.append("lidar")
        else:
            out.append("other")
    return out


class XF:
    """One frame: frame JSON, metric analysis and lazy tensor access."""

    def __init__(self, run: Run, seq: str, index: int, p: Params):
        run.check_frame(seq, index)
        self.run, self.seq, self.index, self.p = run, seq, index, p
        self.fr = run.frame(seq, index)
        self.ana = analyze_frame(run, seq, index, p)
        self.tensor_error = None
        try:
            self.names = set(run.idx(seq, index)["tensors"])
        except NotFound:
            self.names = set()
        except SchemaError as e:
            self.names = set()
            self.tensor_error = e.message
        self.N = run.num_slots
        self.L = run.num_layers
        self.meta = explain_meta(run)
        self.has_gt = run_has_gt(run)
        self.det_by_id = {d["id"]: d for d in self.fr["detections"]}
        self.det_by_slot: dict[int, dict] = {}
        for d in self.fr["detections"]:
            self.det_by_slot.setdefault(d["query"], d)
        self.ana_by_det = {a["id"]: a for a in self.ana["det"]}
        self.gt_by_id = {g["id"]: g for g in self.fr["gt"]}

    def t(self, name: str):
        if name not in self.names:
            return None
        try:
            return self.run.tensor(self.seq, self.index, name)
        except SchemaError:
            return None

    def has(self, *names: str) -> bool:
        return all(n in self.names for n in names)

    def caps(self) -> dict:
        # explain_* flags are not part of the normalised profile, so read them from the raw manifest
        declared = dict(self.run.caps) | dict((self.run.manifest.get("model") or {}).get("capabilities") or {})
        return {k: (v in self.names) for k, v in CAP_TENSORS.items()} | \
            {"declared": {k: bool(declared.get(k)) for k in CAP_TENSORS},
             "detailed": "q.layer.sample_point" in self.names, "standard": "q.layer.score" in self.names}

    # ---- small accessors
    def at(self, name: str, *idx):
        t = self.t(name)
        if t is None:
            return None
        try:
            return t.at(*idx)
        except IndexError:
            return None

    def block(self, name: str, *idx):
        t = self.t(name)
        if t is None:
            return None
        try:
            return t.block(*idx)
        except IndexError:
            return None

    def layer_scores(self, slot: int) -> list | None:
        t = self.t("q.layer.score")
        if t is None or len(t.shape) != 2 or slot >= t.shape[1]:
            return None
        return [t.at(l, slot) for l in range(t.shape[0])]

    def final_scores(self) -> list | None:
        t = self.t("q.layer.score")
        if t is None or len(t.shape) != 2:
            return None
        L, N = t.shape
        return list(t.data[(L - 1) * N: L * N])

    def status_of_slot(self, slot: int) -> str | None:
        d = self.det_by_slot.get(slot)
        if d is None:
            return None
        a = self.ana_by_det.get(d["id"])
        return a["status"] if a else None

    def score_thr(self) -> float:
        return self.p.score_thr

    def slot_kind(self, slot: int) -> str:
        st = self.at("q.slot_type", slot)
        return self.run.slot_kind(slot, int(st) if st is not None else None)


def link(lid: str, title: str, kind: str, summary: str, data: dict | None = None, deep_links: list | None = None,
         needs_flags: list | None = None) -> dict:
    """One evidence-chain link. kind: measured | hypothesis | missing."""
    out = {"id": lid, "title": title, "kind": kind, "summary": summary, "data": data or {},
           "deep_links": deep_links or []}
    if needs_flags:
        out["needs"] = [needs(f) for f in needs_flags]
    return out


def deep(tab: str, label: str, **state) -> dict:
    return {"tab": tab, "label": label, "state": state}
