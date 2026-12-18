"""Contract + predictions (a JSONL file, or our own bundle) -> result JSON."""
from __future__ import annotations

import datetime as dt
import inspect
import json
from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from ..codeversion import git_commit
from ..evidence.dataset import RunBundle
from ..evidence.domain import canonical_json, sha256_text
from ..evidence.evaluation import aligned_iou_3d
from ..geometry import point_in_box_bev, wrap_angle
from ..matching import match_frame
from ..stages import stage
from ..store import Run
from . import (
    EVALUATOR_VERSION,
    PLACEHOLDER_CLASS_RE,
    RESULT_VERSION,
    BenchError,
    ConflictError,
    UsageError,
    check_name,
)
from . import contract as contracts
from .curves import EvalFrame, MetricProtocol, evaluate_frames
from .exchange import Detection, FrameKey, PredictionFrame, check_against, read_predictions
from .gtdata import GtData, bundle_detections, load_gt, open_bundle
from .registry import Model

SCHEMA = "gtbench.result"
_NUMERIC_MODULES = ("__init__.py", "curves.py", "evaluate.py", "exchange.py", "gtdata.py")
# Workbench code outside this package that changes a number. Single functions, so unrelated edits do not count.
_NUMERIC_FUNCTIONS = (match_frame, wrap_angle, point_in_box_bev, aligned_iou_3d, Run._load_frame, RunBundle.frame)


def source_fingerprint() -> str:
    """sha256 of the code that affects numbers (line endings normalised, so Linux and Windows checkouts agree)."""
    package = Path(__file__).resolve().parent
    parts = [(name, (package / name).read_text(encoding="utf-8")) for name in _NUMERIC_MODULES]
    parts += [(f.__qualname__, inspect.getsource(f)) for f in _NUMERIC_FUNCTIONS]
    return sha256_text(canonical_json([[name, text.replace("\r\n", "\n")] for name, text in parts]))


@dataclass(frozen=True)
class EvalRequest:
    contract: str
    model: str
    run: str | None = None              # bundle holding both the GT and our model's detections
    predictions: str | None = None      # gtbench.predictions file ...
    gt_run: str | None = None           # ... scored against this bundle's GT
    allow_drift: bool = False
    allow_partial: bool = False


def pool(detections: tuple[Detection, ...], protocol: MetricProtocol) -> tuple[tuple[Detection, ...], int, int]:
    """(kept, cut by top-K, below the score floor): top-K by score over all classes, then the floor.

    Order of equal scores: by box content ("grouped", independent of input order) or reversed input order
    ("ordered", like the reference's reversed argsort).
    """
    if protocol.tied_scores == "grouped":
        ordered = sorted(detections, key=Detection.sort_key)
    else:
        ordered = sorted(reversed(detections), key=lambda d: -d.score)
    top = ordered[:protocol.top_k]
    kept = tuple(d for d in top if d.score >= protocol.score_floor)
    return kept, len(ordered) - len(top), len(top) - len(kept)


def _to_parent(name: str, parents: Mapping[str, str], classes: set[str]) -> str | None:
    """The scored class of a label: itself, its parent for a subclass placeholder, or None (not scored)."""
    target = parents.get(name, name) if PLACEHOLDER_CLASS_RE.match(name) else name
    return target if target in classes else None


def velocity_unavailable(detections: list[Detection]) -> bool:
    """True when velocity cannot be scored: some boxes have none, or every velocity is exactly (0, 0).

    The capture adapter and the bundle reader write [0, 0] for a model without velocity, so a bundle cannot tell
    "no velocity" from "predicts zero"; a real network does not output exact zeros for every box. The same rule
    applies to predictions files.
    """
    if not detections:
        return False
    return any(d.velocity is None for d in detections) or all(d.velocity == (0.0, 0.0) for d in detections)


def score(gt: GtData, predictions: Mapping[FrameKey, PredictionFrame], contract: Mapping[str, Any],
          missing: list[FrameKey]) -> tuple[dict[str, Any], dict[str, Any]]:
    """(metrics, coverage). Frames listed in `missing` are left out entirely (partial coverage).

    Subclass labels (id_<k>) of GT and predictions are mapped to their parent as in the reference metric; ids without
    a parent in the protocol are not scored. Both are counted in the coverage.
    """
    protocol = contracts.protocol_of(contract)
    classes = list(contract["eval_classes"])
    known = set(classes)
    parents = dict(protocol.subclass_parents)
    frames: list[EvalFrame] = []
    coverage: dict[str, Any] = {
        "frames_contract": contract["frames"]["count"], "frames_gt": len(gt.frames), "frames_scored": 0,
        "detections": 0, "max_detections_per_frame": 0, "top_k": protocol.top_k, "cut_by_top_k": 0,
        "below_score_floor": 0, "not_scored_class": 0, "with_velocity": 0, "tied_score_share": 0.0,
        "subclass_gt_mapped": 0, "subclass_gt_not_scored": 0, "subclass_detections_mapped": 0,
        "subclass_detections_not_scored": 0}
    skipped = set(missing)
    for key in sorted(gt.frames):
        if key in skipped:
            continue
        frame = predictions.get(key)
        detections = []
        for d in frame.detections if frame else ():
            target = _to_parent(d.cls_name, parents, known)
            if PLACEHOLDER_CLASS_RE.match(d.cls_name):
                coverage["subclass_detections_mapped" if target else "subclass_detections_not_scored"] += 1
            detections.append(replace(d, cls_name=target) if target else d)
        kept, cut, low = pool(tuple(detections), protocol)
        scored = tuple(d for d in kept if d.cls_name in known)
        labels = []
        for g in gt.frames[key]:
            if g.ignore:
                labels.append(g)
                continue
            target = _to_parent(g.cls_name, parents, known)
            if PLACEHOLDER_CLASS_RE.match(g.cls_name):
                coverage["subclass_gt_mapped" if target else "subclass_gt_not_scored"] += 1
            if target:
                labels.append(replace(g, cls_name=target))
        coverage["detections"] += len(detections)
        coverage["max_detections_per_frame"] = max(coverage["max_detections_per_frame"], len(detections))
        coverage["cut_by_top_k"] += cut
        coverage["below_score_floor"] += low
        coverage["not_scored_class"] += len(kept) - len(scored)
        coverage["with_velocity"] += sum(1 for d in scored if d.velocity is not None)
        frames.append(EvalFrame(key[0], key[1], tuple(labels), scored))
    coverage["frames_scored"] = len(frames)
    pooled = [d for f in frames for d in f.detections]
    if pooled:
        ties = Counter((d.cls_name, d.score) for d in pooled)
        coverage["tied_score_share"] = sum(n for n in ties.values() if n > 1) / len(pooled)
    with stage("modelbench.score"):
        metrics = evaluate_frames(frames, classes, protocol, contract["bev_range"],
                                  score_velocity=not velocity_unavailable(pooled))
    return metrics, coverage


def run_eval(request: EvalRequest, models: Mapping[str, Model], config_dir: Path, runs_dir: str,
             reference: Path, now: dt.datetime | None = None) -> dict[str, Any]:
    """Check the contract, score, and return the result document (not yet written).

    Raises ConflictError on drift unless `allow_drift`, which marks the result with the flag ``drift``.
    """
    if bool(request.run) == bool(request.predictions):
        raise UsageError("give either --run (our bundle) or --predictions with --gt-run")
    if request.predictions and not request.gt_run:
        raise UsageError("--predictions needs --gt-run (the bundle that holds the ground truth)")
    if request.run and request.gt_run:
        raise UsageError("--run already provides the ground truth; --gt-run goes with --predictions")
    model = models.get(request.model)
    if model is None:
        raise BenchError(f"model {request.model!r} is not in the registry (models.toml)")
    if model.kind == "paper_only":
        raise BenchError(f"model {model.id!r} is paper_only (no released code or weights): nothing to score")
    if request.run and model.kind != "ours":
        raise BenchError(f"--run reads our own captures; model {model.id!r} is {model.kind}: use --predictions")
    contract = contracts.load_contract(config_dir, request.contract)
    bundle = open_bundle(request.run or request.gt_run or "", runs_dir)
    captured = bundle.run.profile.get("config_name")
    if request.run and model.config_name and captured != model.config_name:
        raise BenchError(f"model {model.id!r} is registered for config {model.config_name!r}, but {request.run!r} "
                         f"was captured with {captured!r}")
    with stage("modelbench.load"):
        gt = load_gt(bundle)
    differences = contracts.check(contract, config_dir, reference, gt)
    if differences and not request.allow_drift:
        raise ConflictError("drift from contract " + request.contract + ": "
                            + ", ".join(d.item for d in differences)
                            + " (see `contract check`; --allow-drift scores anyway and flags the result)")
    missing: list[FrameKey] = []
    producer: dict[str, Any] = {}
    if request.predictions:
        path = Path(request.predictions)
        loaded = read_predictions(path)
        for key, want in (("model_id", request.model), ("contract", request.contract)):
            if loaded.header[key] != want:
                raise BenchError(f"predictions header {key} is {loaded.header[key]!r}, expected {want!r}")
        # id_<k> placeholders are not classes an outside model may map to
        missing = check_against(loaded, gt.timestamps, contract["eval_classes"], request.allow_partial)
        predictions = loaded.frames
        producer = loaded.header["producer"]
        source: dict[str, Any] = {"kind": "predictions", "sha256": contracts.integrity().sha256(str(path))}
    else:
        predictions = bundle_detections(bundle)
        src = bundle.manifest().get("source") or {}
        source = {"kind": "bundle", "sha256": bundle.content_hash()["sha256"],
                  "config_name": bundle.run.profile.get("config_name"),
                  **{k: src.get(k) for k in ("checkpoint_sha256", "reference_baseline_manifest_sha256",
                                             "capture_code_version")}}
    metrics, coverage = score(gt, predictions, contract, missing)
    flags = [name for name, on in (
        ("drift", bool(differences)),
        ("partial_coverage", bool(missing)),
        ("velocity_unavailable", metrics["all"]["nds_ws"] is None),
        ("pool_below_top_k", coverage["max_detections_per_frame"] < coverage["top_k"]),
        ("subclass_labels", any(v for k, v in coverage.items() if k.startswith("subclass_"))),
        # scored as AP 0 / errors 1 (reference behaviour): mAP is lower than the labelled classes alone would give
        ("classes_without_gt", any(c["num_gt"] == 0 for c in metrics["all"]["classes"].values())),
    ) if on]
    sha = contracts.contract_sha256(contract)
    fingerprint = source_fingerprint()
    identity = [sha, request.model, source, EVALUATOR_VERSION, fingerprint, flags]
    return {
        "schema": SCHEMA, "version": RESULT_VERSION,
        "id": sha256_text(canonical_json(identity))[:16],
        "created": (now or dt.datetime.now(dt.UTC)).isoformat(timespec="microseconds"),   # orders runs of one second
        "contract": {"name": request.contract, "sha256": sha},
        "protocol_sha256": contract["protocol_sha256"],
        "evaluator_version": EVALUATOR_VERSION,
        "source_sha256": fingerprint,
        "reference": {"path": str(reference), "commit": git_commit(reference)},   # used for the drift check
        "model": {"id": model.id, "kind": model.kind, "registry_sha256": model.sha256, "status": model.status,
                  "sensors": list(model.sensors), "causal": model.causal,
                  "uses_future_frames": model.uses_future_frames, "train_data": model.train_data},
        "input": source, "producer": producer,
        "workspace_commit": git_commit(),
        "coverage": coverage, "flags": flags,
        "drift": [d.to_json() for d in differences],
        "metrics": metrics,
    }


def write_result(result: Mapping[str, Any], results_dir: Path, reference: Path) -> Path:
    """<results_dir>/<contract>/<model>/<id>.json (git-ignored under artifacts/ by default)."""
    path = (results_dir / check_name(result["contract"]["name"], "contract name")
            / check_name(result["model"]["id"], "model id") / f"{result['id']}.json")
    contracts.write_text(path, json.dumps(result, indent=1, sort_keys=True, allow_nan=False) + "\n", reference)
    return path
