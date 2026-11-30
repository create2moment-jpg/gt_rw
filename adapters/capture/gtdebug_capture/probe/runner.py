"""Probe runner: one eval-mode capture of the probe set on the TRAINING module (GPU machine; torch lazily).

Numerics safety (design §W27; the argument in full is in features/training_timeline.md):

1. The probe runs on global rank 0, between two optimizer steps, on the *unwrapped* LightningModule (Lightning hands
   callbacks ``trainer.lightning_module``), never through the DDP wrapper: no reducer hook, no buffer broadcast, no
   collective is issued. SyncBatchNorm in eval mode does not synchronise.
2. Everything it could disturb is saved and restored by :class:`~.state.TrainingStateGuard` (RNG streams, per-module
   train/eval and ``_inference`` flags, buffers, the training temporal state attributes, cuDNN flags), and the
   parameters / gradients are verified unchanged afterwards.
3. The forward is ``module._model(batch, probe_state)`` with the probe's *own* temporal state, started from
   ``module._get_initial_temporal_state(1)`` at the first frame of each probe window and threaded through the
   warm-up frames, exactly like the inference backend threads its state (``MultiModalTorchTemporalBackend``). The
   training state ``module._previous_state`` / ``_sequence_index`` is never read or written (that would happen in
   ``forward_with_state_setup``, which is deliberately not used). Non-temporal training: ``state = None``, like the
   training ``forward``.
4. ``torch.no_grad()`` (not ``inference_mode``: an inference tensor cached by a module during the probe would break
   the next backward), autocast as the trainer's precision plugin (``bf16-mixed`` -> bfloat16), batch size 1.
5. Capture = the same read-only hooks, frame records and writer as ``run_capture`` (standard level; the explain
   hooks are registered only for windows that contain explain frames). Hooks are removed after every window.
"""
from __future__ import annotations

import argparse
import contextlib
import logging
import shutil
import time
from pathlib import Path
from typing import Any, cast

from .config import ProbeConfig
from .controller import ProbeResult
from .index import bundle_name, index_dir, parse_bundle_name, tree_bytes
from .writer import TrainingBundleWriter, training_block

LOG = logging.getLogger("gtdebug_capture.probe")


def head_output(preds: Any, task_id: str) -> Any:
    """The task's head output from the training model's predictions (keyed by task id, or nested per backend)."""
    if isinstance(preds, dict):
        if task_id in preds:
            return preds[task_id]
        for v in preds.values():
            if isinstance(v, dict) and task_id in v:
                return v[task_id]
    raise KeyError(f"no prediction for task {task_id!r} (keys {list(preds)[:10] if isinstance(preds, dict) else type(preds)})")


def autocast_for(precision: str | None, device: str) -> Any:
    import torch

    p = str(precision or "32")
    if not device.startswith("cuda"):
        return contextlib.nullcontext()
    if "bf16" in p:
        return torch.autocast("cuda", dtype=torch.bfloat16)
    if p.startswith("16"):
        return torch.autocast("cuda", dtype=torch.float16)
    return contextlib.nullcontext()


def initial_state(module: Any) -> Any:
    cfg = getattr(module, "_config", None)
    if cfg is not None and getattr(cfg, "enable_temporal_training", False):
        return module._get_initial_temporal_state(batch_size=1)
    return None


def training_model(module: Any) -> Any:
    """The multi-task model inside the training module (explicit None check: containers are falsy when empty)."""
    model = getattr(module, "_model", None)
    return model if model is not None else module.model


def trainer_precision(module: Any) -> str:
    try:
        return str(getattr(module.trainer, "precision", "32"))
    except Exception:
        return "32"


def model_forward(module: Any, batch: Any, state: Any) -> tuple[Any, Any]:
    model = training_model(module)
    out = model(batch, state)
    if isinstance(out, tuple) and len(out) == 2:
        return out[0], (out[1] if state is not None else None)
    return out, state


class ProbeRunner:
    def __init__(self, cfg: ProbeConfig, source: Any = None) -> None:
        self.cfg = cfg
        self._source = source
        self._snap: Any = None
        self._reference: Path | None = None
        self._layout_checked = False

    # ------------------------------------------------------------------------------------------------ plumbing
    def reference(self) -> Path | None:
        if not self._layout_checked:
            self._layout_checked = True
            try:
                from ..safety import resolve_layout

                self._reference = resolve_layout().reference
            except Exception:
                self._reference = None
        return self._reference

    def source(self, root: Path, training_run_id: str) -> Any:
        if self._source is None:
            from .source import LoomyProbeSource

            self._source = LoomyProbeSource(self.cfg, index_dir(root, training_run_id), self.reference())
        return self._source

    def _explain_flags(self) -> Any:
        from ..explain import ExplainFlags

        f = ExplainFlags(**{k: True for k in self.cfg.explain_flags})
        if f.logits:
            f.topk = True
        return f

    # ------------------------------------------------------------------------------------------------ probe
    def run(self, module: Any, *, training_run_id: str, step: int, epoch: int | None, trigger: str,
            checkpoint_path: str | None, root: Path) -> ProbeResult:
        import torch

        from .. import CAPTURE_CODE_VERSION, safety
        from ..convert import EgoPoseTracker
        from ..egomotion import FrameEgo
        from ..explain import SCHEMA_VERSION_EXPLAIN
        from ..hooks import CaptureHooks, all_task_heads, find_sparse_heads
        from ..profiles import load_profiles, match_profile, select_tasks, unsupported_tasks
        from ..run_capture import (
            extract_gt,
            frame_record,
            model_fields,
            sanitize_seq_id,
            task_config,
            transfer,
            wall_cap_reached,
        )
        from .state import TrainingStateGuard

        cfg = self.cfg
        t_start = time.perf_counter()
        src = self.source(root, training_run_id)
        model = training_model(module)
        heads = {tid: (path, head) for tid, path, head in find_sparse_heads(model)}
        selected = select_tasks(list(heads), cfg.tasks or None)
        sd_tasks = {t.identifier(): t for t in getattr(module, "tasks", []) if type(t).__name__ == "SparseDetectionTask"}
        unsupported = unsupported_tasks(all_task_heads(model), heads)
        multi = len(selected) > 1
        profile_name, profile_notes = match_profile(cfg.config_name, load_profiles(None))
        device = cfg.device or str(getattr(module, "device", "cuda"))
        precision = trainer_precision(module)
        reference = self.reference()
        has_explain = cfg.explain_frames > 0 and bool(cfg.explain_flags)
        args_ns = argparse.Namespace(config_name=cfg.config_name)
        writers: dict[str, TrainingBundleWriter] = {}
        names: dict[str, str] = {}
        for tid in selected:
            name = bundle_name(training_run_id, step, tid if multi else None)
            out = root / name
            if reference is not None:
                safety.assert_output_allowed(out, reference=reference, require_inside_workspace=False)
            if out.exists() and parse_bundle_name(name) is not None:
                shutil.rmtree(out)  # our own bundle of the same step (resumed run): replaced
            writers[tid] = TrainingBundleWriter(
                out, run_id=name, forbidden_roots=[reference] if reference else [], overwrite=False,
                schema_version=SCHEMA_VERSION_EXPLAIN if has_explain else None,
                source={"kind": "training_probe", "config_name": cfg.config_name, "task_id": tid,
                        "profile": profile_name, "unsupported_tasks": unsupported, "checkpoint": checkpoint_path,
                        "checkpoint_sha256": None, "reference_baseline_manifest_sha256": None,
                        "capture_level": cfg.level + (f"+explain[{cfg.explain_frames}]" if has_explain else ""),
                        "capture_code_version": CAPTURE_CODE_VERSION, "notes": ""},
                training=training_block(training_run_id, step, epoch, checkpoint_path=checkpoint_path,
                                        trigger=trigger, probe_set=cfg.as_dict().get("frames"),
                                        index=f"_trainprobe/{training_run_id}/index.json"))
            names[tid] = name
            for n in getattr(src, "notes", []):
                writers[tid].add_note(n)
            writers[tid].add_note(f"training probe at step {step} (epoch {epoch}, {trigger}); precision {precision}; "
                                  "eval mode, no_grad, own temporal state; RNG / modes / buffers restored")
        res = ProbeResult(bundles=dict(names))
        t_fwd = t_write = 0.0
        caps: dict[str, dict] = {}
        n_frames = n_explain = n_forward = 0
        failed = True
        try:
            guard = TrainingStateGuard(module, restore_buffers=cfg.restore_buffers,
                                       max_buffer_bytes=int(cfg.max_buffer_snapshot_mb * 1024 * 1024),
                                       verify_params=cfg.verify_params)
            with guard, torch.no_grad(), autocast_for(precision, device):
                from xtorch.nn.module import ModuleState

                last_seq: str | None = None
                state: Any = None
                taken: set[str] = set()
                sid = ""
                from xcontract.data.definitions.inputs import InputDataId

                ego = FrameEgo(fallback=EgoPoseTracker(), preferred_keys=[getattr(InputDataId, "ODOM", None)])
                em_key = getattr(getattr(heads[selected[0]][1], "_data_hook", None), "_em_key", None)
                if em_key is not None:
                    ego.preferred.insert(0, em_key)
                windows = getattr(src, "windows", {})
                for seq, frame_idx, role, batch in src.stream():
                    if wall_cap_reached(t_start, cfg.max_wall_s, time.perf_counter()):   # W31 hang guard
                        res.notes.append(f"stopped by the wall-clock cap max_wall_s = {cfg.max_wall_s:g} s after "
                                         f"{n_frames} probe frames ({n_forward} forwards); later frames not written")
                        break
                    if seq != last_seq:
                        for c in caps.values():
                            c["hooks"].remove()
                        caps = {}
                        w = windows.get(seq)
                        explain_here = has_explain and (w is None or bool(w.explain))
                        for tid in selected:
                            path, head = heads[tid]
                            hooks = CaptureHooks(model, level=cfg.level, head=head, head_path=path)
                            hooks.register()
                            head_mod = hooks.head
                            if head_mod is None or head_mod.module_state != ModuleState.EVALUATION:
                                raise RuntimeError(f"head {tid} is not in EVALUATION state after eval()")
                            ex = None
                            if explain_here:
                                from ..explain.runtime import ExplainCapture

                                ex = ExplainCapture(hooks, self._explain_flags(), task=sd_tasks.get(tid),
                                                    task_config=task_config(src.config, tid), device=torch.device(device))
                                ex.register()
                            caps[tid] = {"hooks": hooks, "explain": ex}
                        state = initial_state(module)
                        ego.reset()
                        sid = sanitize_seq_id(seq, taken)
                        for tid in selected:
                            writers[tid].begin_sequence(sid, name=seq)
                        last_seq = seq
                    t0 = time.perf_counter()
                    bd = transfer(module, batch, torch.device(device))
                    for c in caps.values():
                        c["hooks"].reset_frame()
                        if c["explain"] is not None:
                            c["explain"].reset_frame()
                    preds, state = model_forward(module, bd, state)
                    n_forward += 1
                    if role == "warmup":
                        for c in caps.values():
                            c["hooks"].pop_frame()
                        t_fwd += time.perf_counter() - t0
                        del preds, bd
                        continue
                    gt, ts = extract_gt(bd)
                    raws = {}
                    for tid, c in caps.items():
                        ho = head_output(preds, tid)
                        c["hooks"].head.decoder(ho.fusion_head_output)  # same call as head.py:636
                        raws[tid] = c["hooks"].pop_frame()
                    t1 = time.perf_counter()
                    t_fwd += t1 - t0
                    ego_fields: dict | None = None
                    for tid, c in caps.items():
                        raw, wr = raws[tid], writers[tid]
                        if ego_fields is None:
                            ego_fields, _ = ego.frame_fields(bd, ts, model_rel=raw.get("rel_ego_pose"),
                                                             model_dt_s=raw.get("rel_dt_s"))
                        if "num_layers" not in wr.model:
                            c["temporal"] = int(raw.get("num_memory", 0)) > 0
                            wr.update_model(**model_fields(src.config, args_ns, tid, sd_tasks.get(tid), c["hooks"],
                                                           raw, profile_notes))
                            thr = getattr(task_config(src.config, tid), "eval_objectness_threshold", None)
                            if thr is not None:
                                wr.update_model(score_threshold=float(thr))
                        frame, tensors = frame_record(raw, gt, cast(list, ego_fields.get("ego_pose")), cfg.level, frame_idx,
                                                      temporal=bool(c.get("temporal", True)))
                        frame["capture_checks"]["probe_role"] = role
                        if role == "explain" and c["explain"] is not None:
                            try:  # explain is optional: a failure is recorded, the standard frame is still written
                                x_t, x_c = c["explain"].finish_frame(raw, frame)
                                tensors.update(x_t)
                                frame["capture_checks"]["explain"] = x_c
                                c["last_explain"] = c["explain"]
                            except Exception as e:
                                frame["capture_checks"]["explain"] = {"error": f"{type(e).__name__}: {e}"[:300]}
                        wr.write_frame(sid, frame_idx, timestamp_ns=ts, frame=frame, tensors=tensors)
                    n_frames += 1
                    n_explain += role == "explain"
                    t_write += time.perf_counter() - t1
                    del preds, bd, raws
            res.notes += guard.report.get("problems", [])
            failed = False
        finally:
            for c in caps.values():
                c["hooks"].remove()
            for tid, wr in writers.items():
                ex = (caps.get(tid) or {}).get("last_explain")
                if ex is not None:
                    with contextlib.suppress(Exception):
                        wr.update_model(**ex.manifest_fields(wr.model.get("capabilities", {})))
                wr.add_note(f"probe frames: {n_frames} written ({n_explain} explain), {n_forward} forwards")
                with contextlib.suppress(Exception):
                    wr.finalize("failed" if failed else "finished")
                if failed:  # partial bundles are not kept (bounded disk); the index records the failure
                    shutil.rmtree(wr.run_dir, ignore_errors=True)
        res.frames, res.explain_frames, res.forwards = n_frames, n_explain, n_forward
        res.seconds = time.perf_counter() - t_start
        res.seconds_forward, res.seconds_write = t_fwd, t_write
        res.seconds_load = max(0.0, res.seconds - t_fwd - t_write)
        res.bytes = sum(tree_bytes(root / n) for n in names.values())
        return res

    # ------------------------------------------------------------------------------------------------ snapshot
    def begin_batch_snapshot(self, module: Any, batch: Any, *, step: int, epoch: int | None) -> None:
        from .batch_snapshot import BatchSnapshot

        self.end_batch_snapshot()
        snap = BatchSnapshot(module, batch, step=step, epoch=epoch, max_elems=self.cfg.batch_snapshot_max_elems,
                             max_dn=self.cfg.batch_snapshot_max_dn)
        if snap.register() == 0:
            LOG.warning("training probe: no FusionHeadLoss in the training module; batch snapshot skipped")
            return
        self._snap = snap

    def end_batch_snapshot(self) -> dict | None:
        snap, self._snap = self._snap, None
        if snap is None:
            return None
        snap.remove()
        return snap.record()
