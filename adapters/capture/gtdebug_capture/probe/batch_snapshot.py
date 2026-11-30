"""Training-batch snapshot: what the loss saw for one TRAINING batch (design §W27 item 2). No extra model forward.

At a sampled step the probe registers a read-only forward hook (``with_kwargs``) on every ``FusionHeadLoss`` of the
training module (``SD/fusion_head_loss.py:162``; found by class name, so no import of the reference is needed) for
exactly one training batch. Inside the hook, under ``torch.no_grad()`` and on detached copies of the loss inputs, the
loss module's *own* methods recompute the assignment it just used, with the identical calls of
``FusionHeadLoss.forward`` (``:1049-1078``): ``preds.*.float()`` -> ``_prepare_gt_matching_context`` (``:282-336``)
-> ``_project_and_match_decoder_layers`` (``:390-447``: memory-query cost bias + one batched
``HungarianDetectionMatcher.forward_parallel_dense`` over all decoder layers). The Hungarian solver is deterministic
and consumes no RNG, so the recomputed assignment is the one the loss used (equivalence check E-T2 on the GPU
machine: compare with ``explain.matching.loss_forward_assignment`` on the same inputs). The matcher result is
``pred`` / ``target`` of shape ``(1, L, sum(box_sizes))``, concatenated per batch element in ``box_sizes`` order
(``hungarian_matcher.py:201-210``).

DN queries: ``preds.denoising`` / ``targets.denoising`` (``SD/denoising.py:21-46``) are summarised: number of DN
queries, positives / background (label == num_classes), and for the first ``max_dn`` queries their label, target box
centre and last-layer predicted max-sigmoid score.

The hook never returns a value (outputs untouched), all tensors it creates are detached, and it is removed in
``on_train_batch_end`` (or on any exception). It runs on global rank 0 only, for one batch.
"""
from __future__ import annotations

from typing import Any

SNAPSHOT_SCHEMA = "gtdebug.trainprobe_batch"
SNAPSHOT_VERSION = "1.0.0"


def split_assignment(pred: list[list[int]], target: list[list[int]], box_sizes: list[int],
                     max_elems: int) -> list[dict]:
    """Per batch element: ``assign[l] = [[slot, gt_row], ...]`` from the concatenated matcher result.

    ``pred`` / ``target``: ``[L][sum(box_sizes)]`` (matcher result for subtask 0).
    """
    out = []
    off = 0
    for b, g in enumerate(box_sizes):
        if b >= max_elems:
            break
        layers = []
        for lp, lt in zip(pred, target, strict=True):
            layers.append([[int(p), int(t)] for p, t in zip(lp[off:off + g], lt[off:off + g], strict=True)])
        out.append({"b": b, "num_gt": int(g), "assign": layers})
        off += g
    return out


def assignment_stability(assign_layers: list[list[list[int]]]) -> dict:
    """How much the assignment changes across decoder layers: share of GT rows whose slot equals the last layer's."""
    if not assign_layers:
        return {"layers": 0, "same_as_last": []}
    last = {t: p for p, t in assign_layers[-1]}
    shares: list[float | None] = []
    for lay in assign_layers:
        m = {t: p for p, t in lay}
        n = len(last)
        shares.append(round(sum(1 for t, p in last.items() if m.get(t) == p) / n, 4) if n else None)
    return {"layers": len(assign_layers), "same_as_last": shares}


def _first_attr(obj: Any, *names: str) -> Any:
    """First attribute that is not None (no truth test: tensors are ambiguous as booleans)."""
    for n in names:
        v = getattr(obj, n, None)
        if v is not None:
            return v
    return None


def snapshot_record(*, step: int, epoch: int | None, frames: list[dict], losses: list[dict]) -> dict:
    return {"schema": SNAPSHOT_SCHEMA, "version": SNAPSHOT_VERSION, "step": int(step),
            "epoch": None if epoch is None else int(epoch), "frames": frames, "losses": losses}


def batch_frames(batch: Any, max_elems: int) -> list[dict]:
    """(sequence, frame) of the batch elements, if the batch carries FRAME_META (else [])."""
    try:
        from xcontract.data.definitions.inputs import InputDataId
        from xcontract.data.definitions.usage import ValueKey

        meta = batch[InputDataId.FRAME_META][ValueKey.DATA]
        names = list(meta.sequence_name)
        idx = [int(x) for x in meta.frame_idx]
    except Exception:
        return []
    return [{"b": b, "sequence": str(n), "frame": i} for b, (n, i) in enumerate(zip(names, idx, strict=False))
            if b < max_elems]


class BatchSnapshot:
    def __init__(self, module: Any, batch: Any, *, step: int, epoch: int | None, max_elems: int = 2,
                 max_dn: int = 64) -> None:
        self.module = module
        self.step, self.epoch = int(step), epoch
        self.max_elems, self.max_dn = max(1, int(max_elems)), max(0, int(max_dn))
        self.frames = batch_frames(batch, self.max_elems)
        self.losses: list[dict] = []
        self._handles: list[Any] = []

    def register(self) -> int:
        for name, m in self.module.named_modules():
            if type(m).__name__ == "FusionHeadLoss":
                self._handles.append(m.register_forward_hook(self._make_hook(name), with_kwargs=True))
        return len(self._handles)

    def remove(self) -> None:
        for h in self._handles:
            h.remove()
        self._handles.clear()

    def record(self) -> dict | None:
        if not self.losses and not self._handles:
            return None
        return snapshot_record(step=self.step, epoch=self.epoch, frames=self.frames, losses=self.losses)

    def _make_hook(self, path: str):
        def hook(module: Any, args: tuple, kwargs: dict, output: Any) -> None:
            if any(r["module"] == path for r in self.losses):
                return None  # one batch only (gradient accumulation: the first micro-batch)
            try:
                self.losses.append(self._capture(path, module, args, kwargs))
            except Exception as e:
                self.losses.append({"module": path, "error": f"{type(e).__name__}: {e}"})
            return None

        return hook

    def _capture(self, path: str, fl: Any, args: tuple, kwargs: dict) -> dict:
        import torch

        preds = kwargs.get("preds", args[0] if args else None)
        targets = kwargs.get("targets", args[1] if len(args) > 1 else None)
        is_first = kwargs.get("is_first_frame", args[4] if len(args) > 4 else None)
        with torch.no_grad():
            logits = [t.detach().float() for t in preds.logits_per_decoder_layer]
            boxes = [t.detach().float() for t in preds.bboxes_per_decoder_layer]
            cams = targets.camera_models
            ctx = fl._prepare_gt_matching_context(targets.label_ids.detach(), targets.bboxes.detach(),
                                                  targets.valid_mask.detach(), cams)
            matches, _ = fl._project_and_match_decoder_layers(
                logits, boxes, ctx, cams, is_first.detach() if is_first is not None else None)
            box_sizes = [int(x) for x in ctx.box_sizes]
            pred = matches["pred"][0].tolist()
            tgt = matches["target"][0].tolist()
            elems = split_assignment(pred, tgt, box_sizes, self.max_elems)
            last_scores = logits[-1].sigmoid().amax(-1)  # [B, Q]
            for e in elems:
                b = e["b"]
                lay_last = e["assign"][-1] if e["assign"] else []
                e["matched_scores_last"] = [round(float(last_scores[b, p]), 4) for p, _ in lay_last]
                e["gt_centers"] = [[round(float(v), 3) for v in targets.bboxes[b, t, :3].tolist()] for _, t in lay_last]
                e["gt_labels"] = [int(targets.label_ids[b, t]) for _, t in lay_last]
                e["stability"] = assignment_stability(e["assign"])
            rec: dict[str, Any] = {"module": path, "num_layers": len(logits), "num_queries": int(logits[0].shape[1]),
                                   "batch_size": int(logits[0].shape[0]), "box_sizes": box_sizes, "elements": elems,
                                   "dn": self._dn(preds, targets, logits[0].shape[-1])}
        return rec

    def _dn(self, preds: Any, targets: Any, num_classes: int) -> dict | None:
        dp, dt = getattr(preds, "denoising", None), getattr(targets, "denoising", None)
        if dp is None or dt is None:
            return None
        out: dict[str, Any] = {}
        labels = getattr(dt, "labels", None)
        if labels is not None:
            lab = labels.detach().long()
            out["num_dn_queries"] = int(lab.shape[-1])
            out["background_id"] = int(num_classes)
            per = []
            for b in range(min(int(lab.shape[0]), self.max_elems)):
                row = lab[b]
                per.append({"b": b, "positives": int((row < num_classes).sum()), "background": int((row >= num_classes).sum()),
                            "labels": [int(v) for v in row[: self.max_dn].tolist()]})
            out["elements"] = per
        boxes = _first_attr(dt, "boxes", "bboxes")
        if boxes is not None and out.get("elements"):
            for e in out["elements"]:
                e["target_centers"] = [[round(float(v), 3) for v in r[:3]] for r in boxes[e["b"], : self.max_dn].tolist()]
        lg = _first_attr(dp, "logits_per_decoder_layer", "logits")
        if lg is not None and out.get("elements"):
            last = (lg[-1] if isinstance(lg, (list, tuple)) else lg).detach().float()
            if last.dim() == 4:  # [L, B, Q, K]
                last = last[-1]
            sc = last.sigmoid().amax(-1)
            for e in out["elements"]:
                e["pred_scores_last"] = [round(float(v), 4) for v in sc[e["b"], : self.max_dn].tolist()]
        return out
