"""Reads an ordinary training step with hooks that never change it: no second forward, no random numbers, no graph.

Two rhythms:
- every step: losses, learned loss weights, gradients per part, clipping. Added up on the device, written as an average.
- every Nth optimizer step: matching, memory, denoising, sampling points and sensors of ONE batch, read while the
  head and its loss run. Decoder layers under activation checkpointing run again during the backward pass; the look is
  over when the loss has run, so the second run is not counted.

Parts of the head are found by class name; a missing part is a sentence in ``problems``, never an exception in the
training. ``torch`` is imported lazily: the workbench tests import this file without it.
"""
from __future__ import annotations

import re
from collections.abc import Callable
from typing import Any

from . import stats as S

CLIP_EPS = 1e-6
LAYER = re.compile(r"_layers\.(\d+)\.(_hybrid_attn|_cross_attn|_ffnn)")
IN_LAYER = {"_hybrid_attn": "self attention", "_cross_attn": "cross attention", "_ffnn": "feed forward"}


def by_class(root: Any, name: str) -> tuple[str, Any] | tuple[None, None]:
    for path, m in root.named_modules():
        if type(m).__name__ == name:
            return path, m
    return None, None


def part_of(name: str, head: str | None) -> str:
    """Parameter name -> the part of the model a reader knows."""
    if "log_sigma" in name:
        return "loss weights"
    if head is not None and name.startswith(head + "."):
        m = LAYER.search(name)
        if m:
            return f"{IN_LAYER[m.group(2)]} {m.group(1)}"
        if "_reference_points" in name:
            return "start points"
        return "boxes and classes" if "_prediction_head" in name else "other parts of the head"
    low = name.lower()
    for key in ("camera", "lidar", "radar"):
        if key in low:
            return f"{key} encoder"
    return "rest of the model"


class Averages:
    """Mean, spread and count of values that exist every step, without waiting for the device."""

    def __init__(self) -> None:
        self.sums: dict[tuple[str, ...], Any] = {}

    def add(self, values: dict[str, Any]) -> None:
        import torch
        if not values:
            return
        keys = tuple(values)
        x = torch.stack([v.detach().double().reshape(()) for v in values.values()])
        ok = x.isfinite()
        x = x.masked_fill(~ok, 0.0)
        row = torch.stack([x, x * x, ok.double()])
        old = self.sums.get(keys)
        self.sums[keys] = row if old is None else old + row

    def take(self) -> dict[str, list[float]]:
        out: dict[str, list[float]] = {}
        for keys, t in self.sums.items():
            total, square, n = t.cpu().tolist()
            for k, a, b, c in zip(keys, total, square, n, strict=True):
                if c > 0:
                    m = a / c
                    out[k] = [m, max(0.0, b / c - m * m) ** 0.5, int(c)]
        self.sums.clear()
        return out


class Collector:
    def __init__(self, module: Any, *, limit: float = 0.3) -> None:
        self.module, self.limit = module, float(limit)
        self.head: Any
        self.loss: Any
        self._gradients: dict[str, Any] = {}
        self.head_path, self.head = by_class(module, "FusionHead")
        self.loss_path, self.loss = by_class(module, "FusionHeadLoss")
        _, self.weighting = by_class(module, "UncertaintyWeightedTaskLoss")
        self.every, self.problems = Averages(), {}
        self.off: set[str] = set()
        self.look: dict[str, Any] | None = None        # what the running look has read so far
        self.values: dict[str, S.Pair] = {}            # result of the last look
        self.filled: set[str] = set()
        self._always: list[Any] = []
        self._hooks: list[Any] = []
        self._before: dict[str, Any] | None = None
        self._parts: tuple[list[str], list[Any], list[int]] | None = None
        self.start_points = self._points_now()

    # ------------------------------------------------------------------ safety
    def guard(self, group: str, work: Callable[[], None]) -> None:
        """One broken group is switched off; the training and the other groups go on."""
        import torch
        if group in self.off:
            return
        try:
            with torch.no_grad():
                work()
        except Exception as e:
            self.off.add(group)
            self.problems[group] = f"{type(e).__name__}: {e}"[:400]

    def _hook(self, store: list[Any], group: str, module: Any, fn: Callable[..., None], pre: bool = False) -> None:
        def after(m: Any, args: tuple, kwargs: dict, out: Any) -> None:
            self.guard(group, lambda: fn(m, args, kwargs, out))

        def before(m: Any, args: tuple, kwargs: dict) -> None:
            self.guard(group, lambda: fn(m, args, kwargs, None))

        store.append(module.register_forward_pre_hook(before, with_kwargs=True) if pre
                     else module.register_forward_hook(after, with_kwargs=True))

    def _points_now(self) -> Any:
        p = getattr(self.head, "_reference_points", None)
        return None if p is None else p.detach().clone()

    def range_of(self) -> tuple[Any, Any]:
        return self.head._det_range_min.float(), self.head._det_range_max.float()

    # ------------------------------------------------------------------ every step
    def open(self) -> None:
        if self.weighting is not None:
            self._hook(self._always, "losses", self.weighting, self._weighted_losses)
        elif self.loss is not None:
            self._hook(self._always, "losses", self.loss, self._plain_losses)

    def close(self) -> None:
        self.end_look()
        for h in self._always:
            h.remove()
        self._always.clear()

    def _plain_losses(self, _m: Any, _a: tuple, _k: dict, out: Any) -> None:
        if self.module.training:
            self.every.add({f"loss/{k}": v for k, v in out.items()})

    def _weighted_losses(self, m: Any, _a: tuple, _k: dict, out: Any) -> None:
        """loss/…: before any weight. balance/…: weighted loss over its value at the best weight; 1 = settled."""
        import torch
        if not m.training:
            return
        vals: dict[str, Any] = {}
        extra, end = out.additional_loss_metrics, "/unweighted_loss"
        for k, v in extra.items():
            if not k.endswith(end):
                continue
            name = k[:-len(end)]
            vals[f"loss/{name}"] = v
            s = extra.get(f"{name}/uncertainty_weight_log_sigma")
            if s is not None:
                kind = 2.0 if "REGRESSION" in str(m._subloss_id_to_config[name].loss_type) else 1.0
                w = 1.0 / (kind * torch.exp(2.0 * s.detach().float()))
                vals[f"weight/{name}"] = w
                vals[f"balance/{name}"] = 2.0 * w * v.detach().float()
        self.every.add(vals)

    def _trainable(self) -> tuple[list[str], list[Any], list[int]]:
        if self._parts is None:
            names, params, index = [], [], []
            for n, p in self.module.named_parameters():
                if p.requires_grad:
                    part = part_of(n, self.head_path)
                    if part not in names:
                        names.append(part)
                    params.append((n, p))
                    index.append(names.index(part))
            self._parts = names, params, index
        return self._parts

    def gradients(self, clip: float | None, scaled: bool) -> None:
        """After a backward pass, before clipping. Kept until the update comes: with several batches per update only the last,
        complete sum counts."""
        def work() -> None:
            import torch
            if scaled:
                raise RuntimeError("16-mixed precision multiplies the gradients by a changing factor; use bf16-mixed")
            names, params, index = self._trainable()
            have = [(i, p.grad) for (_, p), i in zip(params, index, strict=True) if p.grad is not None]
            if not have:
                return
            norms = torch.stack(torch._foreach_norm([g for _, g in have])).double()
            idx = torch.tensor([i for i, _ in have], device=norms.device)
            bad = ~norms.isfinite()
            square = norms.masked_fill(bad, 0.0) ** 2
            per = square.new_zeros(len(names)).index_add_(0, idx, square)
            broken = square.new_zeros(len(names)).index_add_(0, idx, bad.double())
            total = per.sum().sqrt()
            vals = {f"grad/{n}": per[i].sqrt() for i, n in enumerate(names)}
            vals |= {f"broken/{n}": broken[i] for i, n in enumerate(names)}
            vals["grad_all"] = total
            if clip:
                vals["clipped"] = (total > clip).double()
                vals["clip_factor"] = (clip / (total + CLIP_EPS)).clamp(max=1.0)
            self._gradients = vals
        self.guard("gradients", work)

    # ------------------------------------------------------------------ one optimizer step: how far do weights move
    def commit_gradients(self) -> None:
        if self._gradients:
            self.every.add(self._gradients)
        self._gradients = {}

    def before_update(self) -> None:
        def work() -> None:
            self._before = {n: p.detach().clone() for n, p in self._trainable()[1]
                            if p.grad is not None and ("log_sigma" in n or (self.head_path and n.startswith(self.head_path + ".")))}
        self.guard("updates", work)

    def after_update(self, optimizer: Any) -> None:
        def work() -> None:
            before, self._before = self._before, None
            if before is None:
                return
            decay = {id(p): g.get("lr", 0.0) * g.get("weight_decay", 0.0) for g in optimizer.param_groups for p in g["params"]}
            sums: dict[str, list[Any]] = {}
            for n, p in self._trainable()[1]:
                old = before.get(n)
                if old is None:
                    continue
                move = p.detach().float() - old.float() * (1.0 - decay.get(id(p), 0.0))
                a = sums.setdefault(part_of(n, self.head_path), [0.0, 0.0])
                a[0] = a[0] + move.double().pow(2).sum()
                a[1] = a[1] + old.double().pow(2).sum()
            self.values |= {f"move2/{k}": (a, b) for k, (a, b) in sums.items()}
        self.guard("updates", work)

    # ------------------------------------------------------------------ one batch looked at closely
    def begin_look(self) -> None:
        self.end_look()
        self.values, self.look = {}, {"layers": {}}
        h = self.head
        if h is None or self.loss is None:
            self.problems.setdefault("head", "no FusionHead / FusionHeadLoss in this model")
            return
        self._hook(self._hooks, "matching", h, self._head_in, pre=True)
        self._hook(self._hooks, "matching", h._prediction_head, self._starts, pre=True)
        self._hook(self._hooks, "broken values", h._transformer_decoder, self._decoder_out)
        if getattr(h, "_query_denoiser", None) is not None:
            self._hook(self._hooks, "denoising", h._query_denoiser, self._noise)
        for i, layer in enumerate(h._transformer_decoder._layers):
            c, at = layer._cross_attn, {}
            self.look["layers"][i] = at
            self._hook(self._hooks, "sensors", c, lambda _m, a, k, _o, at=at: self._cross_in(at, a, k), pre=True)
            self._hook(self._hooks, "sensors", c._position_predictor, lambda m, _a, _k, o, at=at: self._put(at, pts=o.detach(), p=m._num_pts))
            self._hook(self._hooks, "sensors", c._position_projector, lambda _m, _a, _k, o, at=at: self._put(at, uv=[u.detach() for u in o]))
            self._hook(self._hooks, "sensors", c._output_proj, lambda m, _a, _k, o, at=at: self._cross_done(at, m, o))
            if c._compute_weights:
                self._hook(self._hooks, "sensors", c._attention_predictor, lambda _m, _a, _k, o, at=at: self._put(at, w=o.detach()))
            else:
                self._hook(self._hooks, "sensors", c._reducer, lambda m, a, _k, _o, at=at: self._cross_maps(at, m, a[0]), pre=True)
        self._hook(self._hooks, "matching", self.loss, self._loss_done)

    def end_look(self) -> None:
        for h in self._hooks:
            h.remove()
        self._hooks.clear()
        self.look = None

    def _put(self, at: dict[str, Any], **kw: Any) -> None:
        if self.look is not None:
            at.update(kw)
            at["calls"] = at.get("calls", 0) + ("pts" in kw)

    def _head_in(self, _m: Any, a: tuple, k: dict, _o: Any) -> None:
        if self.look is not None:
            state = k.get("memory_state", a[1] if len(a) > 1 else None)
            self.look["state"] = None if state is None else (state.track_indices.detach() >= 0, state.num_misses.detach())

    def _starts(self, _m: Any, a: tuple, k: dict, _o: Any) -> None:
        if self.look is not None:
            self.look["start"] = k.get("reference_points", a[1] if len(a) > 1 else None).detach().float()

    def _decoder_out(self, _m: Any, _a: tuple, _k: dict, out: Any) -> None:
        """Counted before the head replaces them by 0, which would hide a broken layer."""
        if self.look is not None:
            for i, q in enumerate(out[0]):
                self.values[f"broken_query/layer{i}"] = S.share(~q.detach().isfinite().all(-1))

    def _noise(self, _m: Any, _a: tuple, _k: dict, out: Any) -> None:
        if self.look is not None:
            self.look["noise"] = (int(out[2]), out[3].batch_indices.detach(), out[3].box_indices.detach())

    def _cross_in(self, at: dict[str, Any], a: tuple, k: dict) -> None:
        if self.look is None:
            return
        inputs = k.get("inputs", a[3] if len(a) > 3 else None)
        names, of = [], []
        groups = [("camera", c.features) for c in inputs.camera_inputs or []]
        groups += [(n, i.features) for n, i in (("radar", inputs.radar_input), ("lidar", inputs.lidar_input)) if i is not None]
        for s, (n, feats) in enumerate(groups):
            names += [n] * len(feats)
            of += [s] * len(feats)
        at.update(names=names, sensor_of=of, query=k.get("query", a[0] if a else None).detach())

    def _cross_maps(self, at: dict[str, Any], m: Any, x: Any) -> None:
        """Input of the sum over all samples, [B, P*M*C, 1, Q] -> what each map gives, [B, Q, M, C]."""
        if self.look is None:
            return
        import torch
        x, w, n = x.detach(), m.conv.weight.detach(), len(at["names"])
        c, p = w.shape[0], at["p"]
        maps = []
        for i in range(n):
            part = 0
            for j in range(p):
                at0 = (j * n + i) * c
                part = part + torch.einsum("bxq,cx->bqc", x[:, at0:at0 + c, 0].float(), w[:, at0:at0 + c, 0, 0].float())
            maps.append(part)
        at["maps"] = torch.stack(maps, 2)

    def _cross_done(self, at: dict[str, Any], proj: Any, out: Any) -> None:
        if self.look is None:
            return
        import torch
        query, maps = at.pop("query"), at.pop("maps", None)
        b, q = query.shape[:2]
        inside = torch.stack([(u.reshape(b, q, -1, 2).abs() <= 1).all(-1).any(-1) for u in at.pop("uv")], -1)
        at["covered"] = inside[..., torch.tensor(at["sensor_of"], device=inside.device)]
        at["pts"] = at["pts"].reshape(b, q, -1, 3)
        if maps is not None:
            at |= S.sensor_parts(maps, proj.weight.detach(), out.detach(), query)
        else:
            w = at.pop("w").float().mean(-1).reshape(b, q, -1, len(at["names"])).sum(2)
            at["share"] = w / w.sum(-1, keepdim=True).clamp(min=1e-9)
            at["size"] = out.detach().float().norm(dim=-1) / query.float().norm(dim=-1).clamp(min=1e-6)

    # ------------------------------------------------------------------ the loss has run: now the winners are known
    def _loss_done(self, fl: Any, a: tuple, k: dict, _out: Any) -> None:
        look, self.look = self.look, None             # from here on the layers may run again
        if look is None:
            return
        import torch
        preds = k.get("preds", a[0] if a else None)
        gt = k.get("targets", a[1] if len(a) > 1 else None)
        first = k.get("is_first_frame", a[4] if len(a) > 4 else None)
        scores = [t.detach().float() for t in preds.logits_per_decoder_layer]
        outs = [t.detach().float() for t in preds.bboxes_per_decoder_layer]
        b, q = scores[0].shape[:2]
        first = torch.ones(b, dtype=torch.bool, device=scores[0].device) if first is None else first.detach().bool()
        used_frames = k.get("batch_mask")              # frames the loss leaves out: no labels for us either
        valid = gt.valid_mask.detach() if used_frames is None else gt.valid_mask.detach() & used_frames.detach().bool()[:, None]
        ctx = fl._prepare_gt_matching_context(gt.label_ids.detach(), gt.bboxes.detach(), valid, gt.camera_models)
        sizes = torch.as_tensor([int(x) for x in ctx.box_sizes], device=scores[0].device)
        self.values["labels"] = (sizes.sum().double(), sizes.new_tensor(b).double())
        self.values["frames_without_labels"] = S.share(sizes == 0)
        if int(sizes.sum()) == 0:
            return
        match, _ = fl._project_and_match_decoder_layers(scores, outs, ctx, gt.camera_models, first)
        pred, target = match["pred"][0].long(), match["target"][0].long()
        frame = torch.arange(b, device=pred.device).repeat_interleave(sizes)
        boxes = gt.bboxes.detach()[frame, target[-1]].float()
        labels = self._parents(fl, gt.label_ids.detach()[frame, target[-1]].long())
        # every layer lists its labels in its own order: bring all to the order of the last layer
        order = torch.stack([self._reorder(frame, target[i], target[-1]) for i in range(len(target))])
        pred = pred.gather(1, order)
        free = None
        n_mem = int(getattr(self.head, "_num_memory_tokens", 0) or 0)
        if n_mem and float(getattr(fl, "_memory_query_cost_bias", 0.0) or 0.0) != 0.0:
            m2, _ = fl._project_and_match_decoder_layers(scores[-1:], outs[-1:], ctx, gt.camera_models, None)
            free = m2["pred"][0, 0].long().gather(0, self._reorder(frame, m2["target"][0, 0].long(), target[-1]))
        n_learned = int(self.head._reference_points.shape[0])
        kind = torch.full((b, q), S.LEARNED, device=pred.device)
        kind[:, :q - n_mem - n_learned] = S.PROPOSAL
        if n_mem:                                      # the memory also keeps strong queries that no track has started from
            running = look["state"][0][:, :n_mem] if look.get("state") is not None else torch.ones_like(kind[:, :n_mem], dtype=torch.bool)
            kind[:, q - n_mem:] = torch.where(running, S.TRACKED, S.CANDIDATE)
        start = look["start"][:, -q:]
        got, rest = S.winners(pred=pred, pred_free=free, frame=frame, labels=labels, boxes=boxes,
                              scores=[s[..., :self._n_classes(s)].sigmoid() for s in scores], outs=outs, start=start, kind=kind, first=first,
                              limit=self.limit)
        self.values |= got
        self.filled.add("matching")
        last = rest["last"]
        if look.get("state") is not None and n_mem:
            used, misses = look["state"]
            self.guard("memory", lambda: self._fill("memory", S.memory(
                used=used[:, :n_mem], misses=misses[:, :n_mem], pred_last=last, frame=frame, first=first, n_queries=q)))
        if look.get("noise") is not None and preds.denoising is not None and gt.denoising is not None:
            self.guard("denoising", lambda: self._denoise(look, preds.denoising, gt.denoising, scores[0].shape[-1], rest))
        for i, at in look["layers"].items():
            if "share" in at:
                self.guard("sensors", lambda i=i, at=at: self._fill("sensors", S.cross_attention(
                    layer=i, points=at["pts"][:, -q:][frame, last], boxes=boxes, names=at["names"],
                    covered=at["covered"][:, -q:][frame, last], share_of_map=at["share"][:, -q:][frame, last],
                    size=at["size"][:, -q:][frame, last], weights=bool(self.head._transformer_decoder._layers[i]._cross_attn._compute_weights))))
        self.calls = {i: at.get("calls", 0) for i, at in look["layers"].items()}

    def _n_classes(self, logits: Any) -> int:
        """Main classes only: the head itself decides on these, and the scores of sub classes are not trained for background."""
        return min(int(getattr(self.head, "_num_parent_classes", 0) or logits.shape[-1]), logits.shape[-1])

    @staticmethod
    def _parents(fl: Any, labels: Any) -> Any:
        if not getattr(fl, "_predict_subclasses", False):
            return labels
        import sys
        return sys.modules[type(fl).__module__].DyoLabelClasses.map_subclass_tensor_to_parent_offset_removed(labels)

    @staticmethod
    def _reorder(frame: Any, mine: Any, wanted: Any) -> Any:
        """Positions p with mine[p] == wanted, inside each frame."""
        big = int(max(mine.max(), wanted.max())) + 1
        a, b = (frame * big + mine).argsort(), (frame * big + wanted).argsort()
        out = a.new_empty(a.shape)
        out[b] = a
        return out

    def _fill(self, group: str, values: dict[str, S.Pair]) -> None:
        self.values |= values
        self.filled.add(group)

    def _denoise(self, look: dict[str, Any], dp: Any, dt: Any, background: int, rest: dict[str, Any]) -> None:
        n, batch, box = look["noise"]
        if n == 0:
            return
        label = dt.labels.detach().long()
        real = label != background
        label = label.masked_scatter(real, self._parents(self.loss, label[real]))
        self._fill("denoising", S.denoising(
            start=look["start"][batch, box], target=dt.bboxes.detach().float(), label=label,
            background=background, preds=dp.bboxes.detach().float(), logits=dp.class_logits.detach()[..., :self._n_classes(dp.class_logits)], normal=rest))

    def finish_look(self) -> dict[str, list[float]]:
        """All values of the look in one transfer."""
        import torch
        self.end_look()
        if self.start_points is not None:
            low, high = self.range_of()
            self.guard("start points", lambda: self._fill("start points", S.points(self.head._reference_points, self.start_points, low, high)))
        if not self.values:
            return {}
        dev = self.start_points.device if self.start_points is not None else None
        flat = torch.stack([torch.as_tensor(v, device=dev, dtype=torch.float64).reshape(()) for pair in self.values.values() for v in pair])
        host = flat.cpu().tolist()
        return {k: [host[2 * i], host[2 * i + 1]] for i, k in enumerate(self.values)}

    def points_m(self) -> list[list[float]] | None:
        p = self._points_now()
        if p is None:
            return None
        low, high = self.range_of()
        return [[round(v, 2) for v in row] for row in (p.float() * (high - low) + low).cpu().tolist()]
