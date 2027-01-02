"""``GtTrainingLedger``: every batch of a training, written down (design HR-4). Own folder, own errors: a broken ledger
never stops the training or the recorder, and the training is not changed.

``start.json``       the settings, the checkpoint comparison, what the sampler draws from, how far the training got
``recordings.json``  {short id: {hash, kind}}
``steps.jsonl``      one line per batch; ``f`` holds one entry per frame (see ``FRAME_VALUES``) and, as an 18th value,
                     what the parts below add (left out when they add nothing)

Parts (design HR-5), each with its own switch and its own failure: ``slices`` (``ledger_slices``, writes
``slices.jsonl``), ``time`` (``ledger_time``), ``signal`` (``ledger_signal``) and ``print``, the fingerprint of the start
weights (``start.json``, ``fingerprint``). ``settings.data_seed`` is the seed the data module orders the data with, null
when not readable; ``settings.seed`` is the training's seed. ``start.json`` ``extras`` names the parts
that were on and working.

Seconds of a batch line: ``time`` is batch start to batch end and does NOT contain ``wait``; ``wait`` is the time from
the end of the batch before (after every callback and the module's own hook, so a checkpoint saved there counts as
neither) to this start. Share of waiting = wait / (wait + time). ``wait`` is null for the first batch, for the first
batch of an epoch and after a validation, where the gap holds other work.

The loss of each frame is read through a wrapper around ``_compute_losses`` of the detection loss: it calls the original
and hands its result on untouched. Values stay on the device and are brought over once every ``flush`` batches.
"""
from __future__ import annotations

import contextlib
import inspect
import json
import math
import os
import time
from collections.abc import Callable
from typing import Any

from . import ledger_math as M
from . import start_check
from .collect import by_class
from .ledger_data import Sampler, clean, data_seed, frame_meta, recording_of
from .ledger_part import Batch, Detection, Part

SCHEMA, VERSION = "gtdebug.train_ledger", 1
PACKED = ("cls", "box", "grad", "bad", "bad_out", "zero", "loss")     # per batch, before the frames
COLUMNS = (*M.FRAME_VALUES, "frame_idx", "place")
SAMPLER_BATCHES = 20      # so long the running sampler is looked for before the kinds are given up


def _lightning() -> Any:
    import importlib

    try:
        return importlib.import_module("pytorch_lightning")
    except ImportError:
        return importlib.import_module("lightning.pytorch")


_pl = _lightning()


def _number(v: float, digits: int = 9) -> float | None:
    return float(f"{v:.{digits}g}") if math.isfinite(v) else None


def _whole(v: float) -> int | None:
    return int(v) if math.isfinite(v) else None


class GtTrainingLedger(_pl.Callback):
    """out: a new folder. checkpoint: the weights the training starts from, to compare them with the model. config: the
    config's name, only written down. flush: bring the values over and write them every so many batches."""

    def __init__(self, out: str, checkpoint: str = "", config: str = "", note: str = "", flush: int = 50,
                 slices: bool = True, time_check: bool = True, signal: bool = True, fingerprint: bool = True) -> None:
        super().__init__()
        self.wanted = {"slices": bool(slices), "time": bool(time_check), "signal": bool(signal), "print": bool(fingerprint)}
        self.parts: list[Part] = []
        self._delivered: set[str] = set()
        self.out, self.checkpoint, self.config, self.note = str(out), str(checkpoint), str(config), str(note)
        self.flush_every = max(1, int(flush))
        self.alive = self.mine = False                            # mine: the folder was made by this ledger
        self.start: dict[str, Any] = {}
        self.recordings: dict[str, dict[str, str]] = {}
        self.sampler: Sampler | None = None
        self.unsorted: set[str] = set()                          # recordings whose kind is not looked up yet
        self.names: set[str] = set()                             # recording names seen, to keep them out of messages
        self._no_kinds = False
        self.batches = self.epoch_first = 0
        self.seconds = self.started = 0.0
        self.pending: list[tuple[dict[str, Any], Any]] = []      # per batch: what is known here, and the device values
        self.now: dict[str, Any] | None = None                    # the running batch
        self._unhook: list[Callable[[], None]] = []
        self._last_end: float | None = None
        self._loss_seen = False

    # ------------------------------------------------------------------ safety
    def _safe(self, work: Callable[[], None]) -> None:
        """Any error ends the ledger, is written into ``problems`` and goes no further."""
        if not self.alive:
            return
        import torch
        t = time.perf_counter()
        try:
            with torch.no_grad():
                work()
        except Exception as e:
            self.alive = False
            print(f"[ledger] stopped, the training goes on: {clean(f'{type(e).__name__}: {e}', self.names)}", flush=True)
            self._remove()
            self.pending, self.now = [], None
            self._problem(f"ledger stopped: {type(e).__name__}: {e}")
            self.start["status"] = "ledger stopped"
            with contextlib.suppress(OSError, ValueError, TypeError):
                self._save()
        self.seconds += time.perf_counter() - t

    def _part(self, part: Part, work: Callable[[], Any]) -> Any:
        """One part's work. An error switches that part off, and only it."""
        try:
            return work()
        except Exception as e:
            if part in self.parts:
                self.parts.remove(part)
            self._drop(part.name, e)
            return None

    def _drop(self, name: str, error: Exception) -> None:
        self._problem(f"{name} switched off: {type(error).__name__}: {error}")
        print(f"[ledger] {clean(self.start['problems'][-1], self.names)}", flush=True)
        if name not in self._delivered and name in self.start.get("extras", []):
            self.start["extras"].remove(name)

    def _problem(self, words: str) -> None:
        words = clean(words, self.names)
        problems = self.start.setdefault("problems", [])
        if words[:400] not in problems:
            problems.append(words[:400])

    def _remove(self) -> None:
        for undo in self._unhook:
            undo()
        self._unhook.clear()

    # ------------------------------------------------------------------ start
    def on_train_start(self, trainer: Any, pl_module: Any) -> None:
        if not getattr(trainer, "is_global_zero", True):
            return
        self.alive, self.started = True, time.perf_counter()

        def work() -> None:
            os.makedirs(self.out, exist_ok=False)          # a folder belongs to one training
            self.mine = True
            self.start = {"schema": SCHEMA, "version": VERSION, "status": "running", "started": time.strftime("%Y-%m-%d %H:%M:%S"),
                          "updated": None, "problems": [], "note": self.note, "kinds": None, "batches": 0, "steps": 0,
                          "epochs": [], "seconds": 0.0, "ledger_seconds": 0.0, "ranks": int(getattr(trainer, "world_size", 1) or 1)}
            head_path, head = by_class(pl_module, "FusionHead")
            self.start["settings"] = start_check.settings(trainer, pl_module, head_path=head_path,
                                                          checkpoint=self.checkpoint, config=self.config)
            self.start["weights"] = start_check.weights(pl_module, self.checkpoint, head_path=head_path)
            self.start["settings"]["data_seed"] = data_seed(trainer)
            self._make_parts(pl_module, head_path)
            self._watch(pl_module, head)
            self._after_batch(pl_module)
            self._save()
            print(f"[ledger] writes to {self.out}", flush=True)
        self._safe(work)

    def _make_parts(self, module: Any, head_path: str | None) -> None:
        """The wanted parts. One that cannot start is named in ``problems`` and left out."""
        import importlib
        import sys

        def slices() -> Part:
            loss = by_class(module, "FusionHeadLoss")[1]
            enum = getattr(sys.modules.get(type(loss).__module__), "DyoLabelClasses", None) if loss is not None else None
            return importlib.import_module(".ledger_slices", __package__).Slices(enum)

        makers = {"slices": slices,
                  "time": lambda: importlib.import_module(".ledger_time", __package__).TimeCheck(),
                  "signal": lambda: importlib.import_module(".ledger_signal", __package__).Signal()}
        self.start["extras"] = []
        for name, make in makers.items():
            if not self.wanted[name]:
                continue
            try:
                self.parts.append(make())
                self.start["extras"].append(name)
            except Exception as e:
                self._drop(name, e)
        if self.wanted["print"]:
            try:
                prints: dict[str, Any] = start_check.fingerprint(module, head_path=head_path)
                self.start["fingerprint"] = prints
                self.start["extras"].append("print")
            except Exception as e:
                self._drop("print", e)

    def _after_batch(self, module: Any) -> None:
        """Waiting starts after the module's own ``on_train_batch_end``, which Lightning calls after every callback:
        what another callback does at the end of a batch (a checkpoint) is not waiting for data."""
        original = module.on_train_batch_end
        had = module.__dict__.get("on_train_batch_end")

        def ended(*args: Any, **kwargs: Any) -> Any:
            result = original(*args, **kwargs)
            if self._last_end is not None:
                self._last_end = time.perf_counter()
            return result

        def undo() -> None:
            if had is None:
                module.__dict__.pop("on_train_batch_end", None)
            else:
                module.on_train_batch_end = had

        module.on_train_batch_end = ended
        self._unhook.append(undo)

    def _watch(self, module: Any, head: Any) -> None:
        _, loss = by_class(module, "FusionHeadLoss")
        if loss is None or not callable(getattr(loss, "_compute_losses", None)):
            self._problem("no detection loss found: only batches, gradients and times are written")
            return
        original = loss._compute_losses
        signature = inspect.signature(original)
        had = loss.__dict__.get("_compute_losses")

        def wrapped(*args: Any, **kwargs: Any) -> Any:
            result = original(*args, **kwargs)
            if module.training and self.now is not None:
                self._safe(lambda: self._loss(loss, head, original, signature.bind(*args, **kwargs).arguments, result))
            return result

        def undo() -> None:
            if had is None:
                loss.__dict__.pop("_compute_losses", None)
            else:
                loss._compute_losses = had

        loss._compute_losses = wrapped
        self._unhook.append(undo)
        _, dropout = by_class(module, "ModalityDropout")
        if dropout is not None:
            def switched_off(_m: Any, _a: tuple, masks: Any) -> None:
                def work() -> None:
                    if self.now is not None and module.training:
                        for part in list(self.parts):
                            self._part(part, lambda p=part: p.switched_off(masks))
                self._safe(work)
            self._unhook.append(dropout.register_forward_hook(switched_off).remove)
        if head is None:
            return

        def head_inputs(_m: Any, args: tuple, kwargs: dict) -> None:
            def work() -> None:
                inputs = kwargs.get("inputs", args[0] if args else None)
                motion = getattr(inputs, "rel_odometry", None)
                if self.now is None or not module.training:
                    return
                pose, dt = (getattr(motion, k, None) for k in ("relative_ego_poses", "relative_ego_pose_timestamps_s"))
                if pose is not None and dt is not None:
                    self.now["ego"] = (pose.detach(), dt.detach())
                for part in list(self.parts):
                    self._part(part, lambda p=part: p.head_inputs(inputs))
            self._safe(work)

        def decoder(_m: Any, _a: tuple, out: Any) -> None:
            def work() -> None:                  # before the head turns broken queries into 0
                if self.now is not None and module.training:
                    self.now["bad_queries"] = M.broken(out[0][-1].detach())
            self._safe(work)

        self._unhook.append(head.register_forward_pre_hook(head_inputs, with_kwargs=True).remove)
        if getattr(head, "_transformer_decoder", None) is not None:
            self._unhook.append(head._transformer_decoder.register_forward_hook(decoder).remove)

    # ------------------------------------------------------------------ one batch
    def _loss(self, loss: Any, head: Any, original: Any, args: dict[str, Any], result: Any) -> None:
        """Right after the loss of the detection call (the denoising call has no ignore mask)."""
        import sys

        import torch
        ignore, now = args.get("ignore_mask"), self.now
        if ignore is None or now is None:
            return
        self._loss_seen = True
        logits, boxes = args["class_preds"][-1].detach(), args["bbox_preds"][-1].detach()
        targets, labels = args["class_targets"][-1].detach(), args["bbox_targets"][-1].detach()
        motion, ignore = args["motion_masks"][-1].detach(), ignore[-1].detach()
        b, mask = logits.shape[0], args.get("batch_mask")
        class_mask = None
        if getattr(loss, "_predict_subclasses", False):
            class_mask = sys.modules[type(loss).__module__].DyoLabelClasses.targets_to_mask
        sums = M.class_sums(logits, targets, ignore, loss._sigmoid_focal_loss_alpha, loss._sigmoid_focal_loss_gamma, class_mask)
        used = torch.ones(b, dtype=torch.bool, device=logits.device) if mask is None else mask.detach().bool()
        parents = min(int(getattr(head, "_num_parent_classes", 0) or logits.shape[-1]), logits.shape[-1])
        found_each, dist_each = M.found_per_query(logits, boxes, targets, labels, sums["is_matched"], parents)
        found, dist = found_each.sum(1), dist_each.sum(1)
        call = Detection(logits, boxes, targets, labels, parents, sums["per_query"], sums["is_matched"], sums["is_counted"],
                         found_each, dist_each, used)
        for part in list(self.parts):
            self._part(part, lambda p=part: p.detection(call))
        meta = now.get("meta")
        first = getattr(meta, "first_frame_in_sequence", None)
        if first is not None:
            first = first.reshape(-1).to(logits.device) == 1
        lag = M.lag_sums(boxes, labels, sums["is_matched"], motion, now.get("ego"), first if first is not None and first.numel() == b else None)
        # Box loss of each frame alone, in one call of the original: it keeps its leading axis (decoder layers) apart and
        # normalizes within it, so the frames go there, each as a batch of one. The tests compare with one call per frame.
        names = ("class_preds", "bbox_preds", "class_targets", "bbox_targets", "motion_masks", "ignore_mask")
        alone = {k: args[k][-1].unsqueeze(1) for k in names}
        box = original(**alone, class_average_factor=args.get("class_average_factor", 1), camera_models=None)[1].double()
        values = {**sums, "used": used, "box": torch.where(used & (sums["n"] > 0), box, float("nan")), "found": found, "dist": dist,
                  **{k: lag[:, j] for j, k in enumerate(M.FRAME_VALUES[8:])}}
        now["frames"] = torch.stack([values[k].double() for k in M.FRAME_VALUES], 1)
        now["cls"], now["box"] = result[0][-1].detach(), result[1][-1].detach()
        now["bad_raw"] = M.broken(logits, boxes)

    def on_train_batch_start(self, trainer: Any, pl_module: Any, batch: Any, batch_idx: int) -> None:
        def work() -> None:
            t = time.perf_counter()
            self.batches += 1
            opt = getattr(trainer.optimizers[0], "optimizer", trainer.optimizers[0])
            self.now = {"b": self.batches, "t": t, "wait": None if self._last_end is None else t - self._last_end,
                        "e": int(trainer.current_epoch), "lr": float(opt.param_groups[0]["lr"]), "meta": frame_meta(batch),
                        "nan_count": getattr(pl_module, "_num_nan_gradients", None), "stepped": False}
        self._safe(work)

    def on_after_backward(self, trainer: Any, pl_module: Any) -> None:
        """Lightning calls this before the module's own hook, which may set broken gradients to None."""
        def work() -> None:
            import torch
            if self.now is None:
                return
            grads = [p.grad for p in pl_module.parameters() if p.grad is not None]
            if not grads:
                return
            if getattr(getattr(trainer, "precision_plugin", None), "scaler", None) is not None:
                self.now["scaled"] = True
                self._problem("16-mixed precision multiplies the gradients by a changing factor: no gradient norm")
                return
            norms = torch.stack(torch._foreach_norm(grads)).double()
            ok = norms.isfinite()
            self.now["grad_now"] = norms.masked_fill(~ok, 0.0).norm()
            self.now["bad"] = (~ok).sum()
        self._safe(work)

    def on_before_optimizer_step(self, trainer: Any, pl_module: Any, optimizer: Any) -> None:
        def work() -> None:
            if self.now is not None:
                self.now["stepped"] = True
        self._safe(work)

    def on_train_batch_end(self, trainer: Any, pl_module: Any, outputs: Any, batch: Any, batch_idx: int) -> None:
        def work() -> None:
            if self.now is None:
                return
            self.now["s"] = int(trainer.global_step)
            self.now["loss"] = outputs.get("loss") if isinstance(outputs, dict) else outputs
            self._close_batch(pl_module)
            if self.start["kinds"] is None and self.batches <= SAMPLER_BATCHES:
                self._sampled(trainer)
            if not self._loss_seen and self.batches == 5 and self._unhook:
                self._problem("the detection loss was not seen in the first batches: no values per frame")
            if len(self.pending) >= self.flush_every or self.batches == 1:
                self._write(trainer)
            self._last_end = time.perf_counter()
        self._safe(work)

    def _close_batch(self, module: Any) -> None:
        """Pack the device values of the running batch into one tensor."""
        import torch
        now, self.now = self.now, None
        assert now is not None
        device = module.device
        nan = torch.full((), float("nan"), dtype=torch.float64, device=device)
        frames = now.get("frames")
        b = 0 if frames is None else frames.shape[0]
        meta = now.get("meta")
        names = getattr(meta, "sequence_name", None)
        names = [names] if isinstance(names, str) else [str(n) for n in names] if isinstance(names, (list, tuple)) else []
        ids = ["unknown"] * b
        if len(names) == b:
            for i, name in enumerate(names):
                if "dummy" in name:
                    continue
                ids[i], full = recording_of(name)
                self.names |= {p for p in ([name.partition("_")[2]] if full else [name]) if len(p) > 3}
                if full is not None and ids[i] not in self.recordings:
                    self.recordings[ids[i]] = {"hash": full, "kind": "unknown"}
                    self.unsorted.add(ids[i])
        index = torch.as_tensor(getattr(meta, "frame_idx", []) if meta is not None else []).reshape(-1)
        place = getattr(module, "_sequence_index", None)
        column = []
        for t in (index, place):
            column.append(t.to(device, non_blocking=True).double().reshape(b, 1) if t is not None and t.numel() == b else nan.expand(b, 1))
        bad = now.get("bad")
        if bad is None and "grad_now" not in now:
            bad = nan.new_zeros(())
        if now.get("nan_count") is not None and getattr(module, "_num_nan_gradients", 0) > now["nan_count"]:
            bad = torch.as_tensor(bad, dtype=torch.float64, device=device).clamp(min=1.0)       # seen by the training itself
        if now.get("scaled"):
            bad = None                                  # scaled gradients overflow by design: not known, not zero
        cls = now.get("cls")
        scalars = {"cls": cls, "box": now.get("box"), "grad": now.get("grad_now") if now["stepped"] else None, "bad": bad,
                   "bad_out": None if "bad_queries" not in now and "bad_raw" not in now else now.get("bad_queries", 0) + now.get("bad_raw", 0),
                   "zero": None if cls is None else cls == 0, "loss": now.get("loss")}
        pack = torch.stack([nan if v is None else torch.as_tensor(v, dtype=torch.float64, device=device).detach().reshape(()) for v in scalars.values()])
        if b:
            pack = torch.cat([pack, torch.cat([frames, *column], 1).reshape(-1)])
        # The parts: one row per frame each, sent over with the values above.
        batch = Batch(meta, names if len(names) == b else ids, ids, now.get("ego"), device)
        added, packs = [], [pack]
        for part in list(self.parts) if b else []:
            got = self._part(part, lambda p=part: p.close(batch))
            if got is not None:
                rows, host = got
                added.append((part, rows.shape[1], host))
                packs.append(rows.double().reshape(-1).to(device))
        known = {"b": now["b"], "s": now.get("s"), "e": now["e"], "lr": now["lr"], "wait": now["wait"],
                 "time": time.perf_counter() - now["t"], "ids": ids, "parts": added,
                 "dummy": [len(names) == b and "dummy" in n for n in (names if len(names) == b else ids)]}
        self.pending.append((known, torch.cat(packs)))

    # ------------------------------------------------------------------ writing
    def _write(self, trainer: Any) -> None:
        """One transfer for all waiting batches."""
        import torch
        self._sampled(trainer)                              # first: the kinds of the recordings are needed below
        if self.pending:
            host = torch.cat([p for _, p in self.pending]).cpu()
            clip = self.start["settings"].get("clip")
            if str(getattr(trainer, "gradient_clip_algorithm", "")).lower().endswith("value"):
                clip = None
            lines, at = [], 0
            for known, pack in self.pending:
                row, at = host[at:at + pack.numel()], at + pack.numel()
                base = len(PACKED) + len(known["ids"]) * len(COLUMNS)
                line = self._line(known, row[:base].tolist(), clip)
                self._add_parts(known, row[base:], line["f"])
                lines.append(json.dumps(line, separators=(",", ":"), allow_nan=False) + "\n")
            with open(os.path.join(self.out, "steps.jsonl"), "a", encoding="utf-8", newline="\n") as fh:
                fh.writelines(lines)
            first, last = self.pending[0][0]["b"], self.pending[-1][0]["b"]
            for part in list(self.parts):
                self._part(part, lambda p=part: p.flush(first, last, self._kind_of, self.out))
            self.start["steps"] = int(trainer.global_step)
            self.pending = []
        self._save()

    def _kind_of(self, recording: str) -> str:
        return self.recordings.get(recording, {}).get("kind", "unknown")

    def _add_parts(self, known: dict[str, Any], values: Any, frames: list[list[Any]]) -> None:
        """Hand each part its rows back and append what it says to the frame entries (not to padding frames)."""
        at, extra = 0, [{} for _ in frames]
        for part, width, host in known["parts"]:
            rows, at = values[at:at + width * len(frames)].reshape(len(frames), width), at + width * len(frames)
            if part not in self.parts:
                continue
            said = self._part(part, lambda p=part, r=rows, h=host: p.decode(r, h, known["ids"]))
            if said is not None:
                self._delivered.add(part.name)
                for entry, more in zip(extra, said, strict=True):
                    entry.update(more)
        for frame, more, dummy in zip(frames, extra, known["dummy"], strict=True):
            if more and not dummy:
                frame.append(more)

    @staticmethod
    def _line(known: dict[str, Any], row: list[float], clip: float | None) -> dict[str, Any]:
        s = dict(zip(PACKED, row, strict=False))
        frames = []
        for i, name in enumerate(known["ids"]):
            v = dict(zip(COLUMNS, row[len(PACKED) + i * len(COLUMNS):], strict=False))
            frames.append([name, _whole(v["frame_idx"]), _whole(v["place"]), _whole(v["used"]), _whole(v["n"]),
                           _number(v["matched"]), _number(v["background"]), _whole(v["background_queries"]), _number(v["box"]),
                           _whole(v["found"]), _number(v["dist"]), _whole(v["lag_n"]),
                           *(_number(v[k]) for k in ("lag_uu", "lag_ur", "lag_rr", "lag_du", "lag_dr"))])
        grad = _number(s["grad"])
        return {"b": known["b"], "s": known["s"], "e": known["e"], "loss": _number(s["loss"]), "cls": _number(s["cls"]),
                "box": _number(s["box"]), "grad": grad, "clip": None if grad is None or not clip else _number(min(1.0, clip / (grad + 1e-6))),
                "bad": _whole(s["bad"]), "bad_out": _whole(s["bad_out"]), "zero": _whole(s["zero"]),
                "wait": None if known["wait"] is None else round(known["wait"], 4), "time": round(known["time"], 4),
                "lr": _number(known["lr"]), "f": frames}

    def _sampled(self, trainer: Any) -> None:
        """What the sampler draws from, and the kinds of the recordings seen since the last time. Without a running
        sampler they wait; a sampler that cannot be read leaves them 'unknown'."""
        if self._no_kinds or not self.batches:
            return
        try:
            self.sampler = self.sampler or Sampler(trainer)
            generator = self.sampler.running()
            if generator is None:
                return
            if self.start["kinds"] is None:
                self.start["kinds"] = self.sampler.planned(generator)
            if self.unsorted:
                rows = [self.recordings[k] for k in self.unsorted]
                kinds = self.sampler.kinds(generator, [r["hash"] for r in rows])
                for r in rows:
                    r["kind"] = kinds[r["hash"]]
                self.unsorted.clear()
        except Exception as e:
            self._no_kinds = True
            self._problem(f"kinds of the recordings not readable: {type(e).__name__}: {e}")

    def _no_sampler(self) -> None:
        if self.start["kinds"] is None and self.batches and not self._no_kinds:
            self._problem("kinds of the recordings not readable: no running sampler of the training was found")

    def _save(self) -> None:
        if not self.mine or not self.start:
            return
        if self.batches >= SAMPLER_BATCHES:
            self._no_sampler()
        for part in list(self.parts):
            self._part(part, lambda p=part: self.start.update(p.header()))
        self.start |= {"updated": time.strftime("%Y-%m-%d %H:%M:%S"), "batches": self.batches,
                       "seconds": round(time.perf_counter() - self.started, 2), "ledger_seconds": round(self.seconds, 3)}
        for name, value in (("recordings.json", self.recordings),
                            ("start.json", self.start)):
            target = os.path.join(self.out, name)
            with open(target + ".part", "w", encoding="utf-8", newline="\n") as fh:
                json.dump(value, fh, indent=1, allow_nan=False)
            os.replace(target + ".part", target)

    # ------------------------------------------------------------------ end
    def on_train_epoch_end(self, trainer: Any, pl_module: Any) -> None:
        def work() -> None:
            self.start["epochs"].append(self.batches - self.epoch_first)
            self.epoch_first = self.batches
            self._last_end = None
        self._safe(work)

    def on_validation_start(self, trainer: Any, pl_module: Any) -> None:
        self._last_end = None

    def on_train_end(self, trainer: Any, pl_module: Any) -> None:
        def work() -> None:
            self.start["status"] = "training stopped" if getattr(trainer, "interrupted", False) else "finished"
            self._write(trainer)
            self._no_sampler()
            self._save()
        self._safe(work)
        self._close()

    def on_exception(self, trainer: Any, pl_module: Any, exception: BaseException) -> None:
        def work() -> None:
            if self.now is not None:                      # the batch that stopped the training is written too
                self.now["s"] = int(trainer.global_step)
                self._close_batch(pl_module)
            self.start["status"] = "training stopped"
            self._problem(f"the training stopped with {type(exception).__name__}")
            self._write(trainer)
        self._safe(work)
        self._close()

    def teardown(self, trainer: Any, pl_module: Any, stage: str) -> None:
        self._close()

    def _close(self) -> None:
        self._remove()
        self.alive, self.now = False, None
