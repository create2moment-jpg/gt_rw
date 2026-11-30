"""Probe frames: where the probe batches come from (GPU machine; torch and the reference imported lazily).

``LoomyProbeSource`` builds the *evaluation* config of the probe set exactly like ``run_capture.build_config``
(``PipelineStep.EVALUATE_TORCH``, environment -> run mode -> dotlist, ``batch_size_val = 1``, ``num_workers_val = 0``,
the requested ``Usage`` split) and iterates its predict loader in order. ``num_workers = 0`` is enforced: no data
worker processes are forked inside a training process that already holds CUDA contexts.

The stream yields ``(sequence_name, frame_idx, role, batch)`` with role ``warmup | probe | explain``; frames that are
not in any window are skipped and the iteration stops as soon as every window is complete. With ``cache_batches``
the CPU batches of the first pass are kept (bounded by ``max_cached_mb``), so later probes do no data I/O at all;
over the budget the cache is dropped and every probe re-reads (logged once).
"""
from __future__ import annotations

import argparse
import contextlib
import logging
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from .config import ProbeConfig, ProbeConfigError, SequenceWindow

LOG = logging.getLogger("gtdebug_capture.probe")


def nbytes_of(obj: Any, depth: int = 0) -> int:
    """Bytes of all tensors / arrays in a nested batch (dicts, sequences, NamedTuples, simple objects)."""
    if depth > 12 or obj is None:
        return 0
    numel = getattr(obj, "numel", None)
    if callable(numel) and hasattr(obj, "element_size"):
        try:
            return int(numel()) * int(obj.element_size())
        except Exception:
            return 0
    if hasattr(obj, "__array_interface__") and hasattr(obj, "nbytes"):
        return int(obj.nbytes)
    if isinstance(obj, dict):
        return sum(nbytes_of(v, depth + 1) for v in obj.values())
    if isinstance(obj, (list, tuple)):
        return sum(nbytes_of(v, depth + 1) for v in obj)
    if isinstance(obj, (str, bytes, int, float, bool)):
        return 0
    d = getattr(obj, "__dict__", None)
    return sum(nbytes_of(v, depth + 1) for v in d.values()) if isinstance(d, dict) else 0


class WindowPlanner:
    """Turns the config into per-sequence windows while the loader reveals sequences (pure; unit-tested)."""

    def __init__(self, cfg: ProbeConfig) -> None:
        self.cfg = cfg
        self.fixed = bool(cfg.frames)
        self.windows: dict[str, SequenceWindow] = {w.sequence: w for w in cfg.windows()} if self.fixed else {}
        self.seen: list[str] = []
        self.done: set[str] = set()
        self._explain_left = cfg.explain_frames
        names, count = None, None
        if cfg.sequences:
            s = str(cfg.sequences).strip()
            if s.isdigit():
                count = int(s)
            else:
                names = [x.strip() for x in s.split(",") if x.strip()]
        self.names, self.count = names, count

    def window_for(self, seq: str) -> SequenceWindow | None:
        if seq not in self.seen:
            self.seen.append(seq)
            if not self.fixed and self._wanted(seq):
                w = self.cfg.split_window(seq, self._explain_left)
                self._explain_left = max(0, self._explain_left - len(w.explain))
                self.windows[seq] = w
        return self.windows.get(seq)

    def _wanted(self, seq: str) -> bool:
        if self.names is not None:
            return seq in self.names
        if self.count is not None:
            return len([s for s in self.seen if s in self.windows]) < self.count
        return True

    def mark(self, seq: str, frame: int) -> None:
        w = self.windows.get(seq)
        if w is not None and frame >= w.end:
            self.done.add(seq)

    def complete(self) -> bool:
        if self.fixed or self.names is not None:
            want = set(self.windows) if self.fixed else set(self.names or [])
            return bool(want) and want <= self.done
        if self.count is not None:
            return len(self.done) >= self.count
        return False  # every sequence of the split: read to the end


class LoomyProbeSource:
    def __init__(self, cfg: ProbeConfig, env_dir: Path, reference: Path | None) -> None:
        from ..run_capture import build_config

        self.cfg = cfg
        args = argparse.Namespace(
            config_name=cfg.config_name, environment=cfg.environment, run_mode=cfg.run_mode, data_root=cfg.data_root,
            dataset_name=cfg.dataset_name, overrides=list(cfg.overrides), split=cfg.split, num_workers=0,
            allow_local_geometry=cfg.allow_local_geometry,
            allow_data_read_from_reference=cfg.allow_data_read_from_reference)
        self.args = args
        (env_dir / "_env").mkdir(parents=True, exist_ok=True)
        self.config, self.notes = build_config(args, env_dir, reference or Path(env_dir.anchor) / "__no_reference__")
        self.config.loomy_data_config.num_workers_val = 0
        ds = self.config.loomy_data_config.get_effective_dataset_name()
        self.dataset_name = str(ds) if ds is not None else None
        wrong = sorted({f.dataset for f in cfg.frames if f.dataset and f.dataset != self.dataset_name})
        if wrong:
            raise ProbeConfigError(f"probe frames name datasets {wrong}, the probe data config reads "
                                   f"{self.dataset_name!r}")
        self._cache: list[tuple[str, int, str, Any]] | None = None
        self._cache_bytes = 0
        self._cache_refused = not cfg.cache_batches
        self.windows: dict[str, SequenceWindow] = {}

    def _read(self) -> Iterator[tuple[str, int, str, Any]]:
        from xcontract.data.definitions.inputs import InputDataId
        from xcontract.data.definitions.usage import ValueKey
        from xtorch_usecases.multimodal.modules.data import get_data_module

        dm = get_data_module(self.config)
        dm.setup("predict")
        planner = WindowPlanner(self.cfg)
        self.windows = planner.windows  # live: the runner looks a window up when its first frame arrives
        try:
            from ..run_capture import prepare_batches  # REL_ODOM etc.: datamodule batch hook, once per batch

            for batch in prepare_batches(dm, dm.predict_dataloader()):
                meta = batch[InputDataId.FRAME_META][ValueKey.DATA]
                seq, frame = str(meta.sequence_name[0]), int(meta.frame_idx[0])
                w = planner.window_for(seq)
                if w is not None:
                    role = w.role(frame)
                    if role is not None:
                        yield seq, frame, role, batch
                    planner.mark(seq, frame)
                if planner.complete():
                    break
        finally:
            with contextlib.suppress(Exception):
                dm.teardown("predict")

    def stream(self) -> Iterator[tuple[str, int, str, Any]]:
        if self._cache is not None:
            yield from self._cache
            return
        budget = int(self.cfg.max_cached_mb * 1024 * 1024)
        keep: list[tuple[str, int, str, Any]] | None = None if self._cache_refused else []
        for item in self._read():
            if keep is not None:
                self._cache_bytes += nbytes_of(item[3])
                if self._cache_bytes > budget:
                    LOG.warning("training probe: probe batches exceed max_cached_mb=%.0f; re-reading them at every "
                                "probe", self.cfg.max_cached_mb)
                    keep, self._cache_refused = None, True
                else:
                    keep.append(item)
            yield item
        if keep is not None:
            self._cache = keep
