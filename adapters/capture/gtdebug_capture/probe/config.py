"""Training-probe configuration (W27): which frames, when, at which level, where to, how many kept.

Pure stdlib. Loaded from a TOML file (``[training_probe]`` table or top level) and/or keyword arguments; the
Lightning callback accepts both (``GtWorkbenchProbe(config_file=..., **overrides)``), so the training config can
enable it with one dotlist override (``trainer.callbacks.GtWorkbenchProbe.config_file=...``).

Frame selection (one of):

- ``frames``: a fixed list ``[{dataset?, sequence, frame}]``. ``dataset`` is documentation / a guard (it must equal
  the probe data config's dataset name when given). Each probe sequence is run from ``min(frame) - warmup_frames``
  (clamped at 0; ``warmup_frames = -1`` = from the sequence start) to ``max(frame)``; warm-up frames go through the
  model (temporal memory) but are not written.
- a Loomy split / filter: ``split`` (xtorch ``Usage`` member), ``sequences`` (comma-separated names or a count) and
  ``frames_per_sequence``: frames ``[warmup, warmup + frames_per_sequence)`` of every selected sequence are probe
  frames, the ``warmup`` frames before them are warm-up.
"""
from __future__ import annotations

import re
import tomllib
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any

PROBE_SCHEMA = "gtdebug.trainprobe_index"
PROBE_INDEX_VERSION = "1.0.0"
LEVELS = ("minimal", "standard", "detailed")  # full is refused: feature maps per probe are far too large
EXPLAIN_FLAG_NAMES = ("logits", "topk", "matching", "contrib", "dn")  # attrib needs autograd replays: refused
DEFAULT_EXPLAIN_FLAGS = ("logits", "topk", "contrib")
TRIGGERS = ("every_n_steps", "checkpoint", "train_start", "train_end", "manual")
_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.\-]{0,95}$")


class ProbeConfigError(ValueError):
    pass


@dataclass(frozen=True)
class ProbeFrame:
    sequence: str
    frame: int
    dataset: str | None = None

    def key(self) -> tuple[str, int]:
        return (self.sequence, self.frame)


@dataclass(frozen=True)
class SequenceWindow:
    """Frames ``[start, end]`` of one sequence go through the model in order; ``probe`` are written, ``explain``
    (a subset of ``probe``) additionally get the explain tensors."""
    sequence: str
    start: int
    end: int
    probe: tuple[int, ...]
    explain: tuple[int, ...] = ()

    def role(self, frame: int) -> str | None:
        if frame < self.start or frame > self.end:
            return None
        if frame in self.explain:
            return "explain"
        return "probe" if frame in self.probe else "warmup"

    @property
    def n_forward(self) -> int:
        return self.end - self.start + 1


@dataclass
class ProbeConfig:
    enabled: bool = False
    training_run_id: str | None = None
    output_root: str | None = None          # None: cache resolver (W24), else the capture layout's artifacts/runs
    training_log: str | None = None         # name of the Lightning log folder under artifacts/training (link only)
    # --- when
    every_n_steps: int = 0                  # 0 = off
    on_checkpoint: bool = True
    at_train_start: bool = False            # a step-0 / resume baseline
    at_train_end: bool = True
    # --- what
    frames: list[ProbeFrame] = field(default_factory=list)
    split: str = "TINY_VAL"
    sequences: str | None = None
    frames_per_sequence: int = 8
    warmup_frames: int = 8                  # -1 = run every probe sequence from its first frame
    level: str = "standard"
    explain_frames: int = 5                 # the first k probe frames (probe order) also get explain tensors
    explain_flags: tuple[str, ...] = DEFAULT_EXPLAIN_FLAGS
    tasks: list[str] = field(default_factory=list)  # empty = every sparse-detection task
    # --- model / data build (eval data module of the probe set)
    config_name: str = "sparse_detection_temporal_ground_truth_loomy"
    data_root: str | None = None
    dataset_name: str | None = None
    environment: str = "none"
    run_mode: str = "long"
    overrides: list[str] = field(default_factory=list)
    allow_data_read_from_reference: bool = False
    allow_local_geometry: bool = False
    device: str | None = None               # None = the LightningModule's device
    # --- bounds
    max_probes: int = 50                    # bundles kept per training run (thinned uniformly, first/last kept)
    keep_checkpoint_probes: bool = True
    max_seconds: float = 600.0              # a probe slower than this is logged as a warning (NCCL timeout margin)
    max_wall_s: float = 0.0                 # hard wall-clock cap: stop before the next frame once exceeded (0 = off)
    disable_after_failures: int = 3
    cache_batches: bool = True              # keep the probe batches on CPU after the first load
    max_cached_mb: float = 4096.0
    restore_buffers: bool = True            # snapshot + restore every module buffer around the probe
    max_buffer_snapshot_mb: float = 2048.0
    verify_params: bool = True              # parameter fingerprint before == after (else the probe disables itself)
    # --- training-batch snapshot (what the loss saw)
    batch_snapshot_every_n_steps: int = 0   # 0 = off
    batch_snapshot_max_elems: int = 2
    batch_snapshot_max_dn: int = 64

    # ------------------------------------------------------------------------------------------------ validation
    def validate(self) -> ProbeConfig:
        if self.training_run_id is not None and not _ID_RE.match(self.training_run_id):
            raise ProbeConfigError(f"training_run_id {self.training_run_id!r}: use [A-Za-z0-9_.-], max 96 chars")
        for name in ("every_n_steps", "frames_per_sequence", "explain_frames", "batch_snapshot_every_n_steps",
                     "batch_snapshot_max_elems", "batch_snapshot_max_dn"):
            if int(getattr(self, name)) < 0:
                raise ProbeConfigError(f"{name} must be >= 0")
        if self.warmup_frames < -1:
            raise ProbeConfigError("warmup_frames must be >= 0, or -1 for 'from the sequence start'")
        if self.level not in LEVELS:
            raise ProbeConfigError(f"level must be one of {LEVELS} (explain runs on the explain_frames subset)")
        bad = [f for f in self.explain_flags if f not in EXPLAIN_FLAG_NAMES]
        if bad:
            raise ProbeConfigError(f"explain_flags {bad} not allowed; choose from {EXPLAIN_FLAG_NAMES}")
        if self.max_probes < 2:
            raise ProbeConfigError("max_probes must be >= 2 (the first and the last probe are always kept)")
        if self.disable_after_failures < 1:
            raise ProbeConfigError("disable_after_failures must be >= 1")
        if self.max_wall_s < 0:
            raise ProbeConfigError("max_wall_s must be >= 0 (0 = no wall-clock cap)")
        if self.max_seconds <= 0 or self.max_cached_mb < 0 or self.max_buffer_snapshot_mb < 0:
            raise ProbeConfigError("max_seconds must be > 0, max_cached_mb / max_buffer_snapshot_mb >= 0")
        if not self.frames and not self.sequences and self.frames_per_sequence == 0:
            raise ProbeConfigError("no probe frames: give frames=[...] or frames_per_sequence > 0")
        if self.enabled and not (self.every_n_steps or self.on_checkpoint or self.at_train_start
                                 or self.at_train_end):
            raise ProbeConfigError("enabled, but no trigger (every_n_steps, on_checkpoint, at_train_start/end)")
        seen: set[tuple[str, int]] = set()
        for f in self.frames:
            if f.frame < 0:
                raise ProbeConfigError(f"frame index must be >= 0: {f}")
            if f.key() in seen:
                raise ProbeConfigError(f"duplicate probe frame {f.sequence}/{f.frame}")
            seen.add(f.key())
        return self

    def as_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["frames"] = [asdict(f) for f in self.frames]
        d["explain_flags"] = list(self.explain_flags)
        return d

    # ------------------------------------------------------------------------------------------------ windows
    def windows(self, sequence_lengths: dict[str, int] | None = None) -> list[SequenceWindow]:
        """Fixed-list mode: one window per probe sequence (in first-mention order). ``sequence_lengths`` clips
        probe frames that do not exist (they are dropped, not an error: the index records the frames written)."""
        if not self.frames:
            raise ProbeConfigError("windows() needs fixed frames; split mode builds windows from the loader")
        by_seq: dict[str, list[int]] = {}
        for f in self.frames:
            by_seq.setdefault(f.sequence, []).append(f.frame)
        out = []
        order = [(f.sequence, f.frame) for f in self.frames]
        explain_keys = set(order[: self.explain_frames])
        for seq, idx in by_seq.items():
            n = (sequence_lengths or {}).get(seq)
            probe = sorted(i for i in idx if n is None or i < n)
            if not probe:
                continue
            start = 0 if self.warmup_frames < 0 else max(0, probe[0] - self.warmup_frames)
            ex = tuple(i for i in probe if (seq, i) in explain_keys)
            out.append(SequenceWindow(seq, start, probe[-1], tuple(probe), ex))
        return out

    def split_window(self, sequence: str, explain_budget: int) -> SequenceWindow:
        """Split mode: frames ``[w, w + frames_per_sequence)`` are probe frames, ``[0, w)`` warm-up."""
        w = max(0, self.warmup_frames)
        probe = tuple(range(w, w + self.frames_per_sequence))
        ex = probe[: max(0, explain_budget)]
        return SequenceWindow(sequence, 0, probe[-1] if probe else 0, probe, ex)


def _frames(raw: Any) -> list[ProbeFrame]:
    out = []
    for i, f in enumerate(raw or []):
        if isinstance(f, ProbeFrame):
            out.append(f)
            continue
        if isinstance(f, (list, tuple)) and len(f) in (2, 3):  # (sequence, frame) or (dataset, sequence, frame)
            ds, seq, fr = (None, *f) if len(f) == 2 else f
        elif isinstance(f, dict):
            ds, seq, fr = f.get("dataset"), f.get("sequence"), f.get("frame")
        else:
            raise ProbeConfigError(f"frames[{i}]: expected {{dataset?, sequence, frame}} or a (sequence, frame) pair")
        if not isinstance(seq, str) or not seq:
            raise ProbeConfigError(f"frames[{i}].sequence: expected a non-empty string")
        if fr is None:
            raise ProbeConfigError(f"frames[{i}].frame: missing")
        try:
            fi = int(fr)
        except (TypeError, ValueError):
            raise ProbeConfigError(f"frames[{i}].frame: expected an integer, got {fr!r}") from None
        out.append(ProbeFrame(seq, fi, None if ds is None else str(ds)))
    return out


_FIELDS = {f.name for f in fields(ProbeConfig)}


def config_from_mapping(values: dict[str, Any]) -> ProbeConfig:
    unknown = sorted(set(values) - _FIELDS)
    if unknown:
        raise ProbeConfigError(f"unknown training-probe settings {unknown}; known: {sorted(_FIELDS)}")
    kw = dict(values)
    if "frames" in kw:
        kw["frames"] = _frames(kw["frames"])
    if "explain_flags" in kw:
        v = kw["explain_flags"]
        kw["explain_flags"] = tuple(v.split(",") if isinstance(v, str) else v)
    for k in ("overrides", "tasks"):
        if k in kw and isinstance(kw[k], str):
            kw[k] = [s for s in kw[k].split(",") if s]
        elif k in kw:
            kw[k] = list(kw[k] or [])
    try:
        cfg = ProbeConfig(**kw)
    except TypeError as e:
        raise ProbeConfigError(str(e)) from e
    return cfg.validate()


def load_probe_config(config_file: str | Path | None = None, **overrides: Any) -> ProbeConfig:
    """TOML file (``[training_probe]`` table or top-level keys) merged with keyword overrides (later wins)."""
    values: dict[str, Any] = {}
    if config_file:
        p = Path(config_file).expanduser()
        try:
            with open(p, "rb") as fh:
                data = tomllib.load(fh)
        except (OSError, tomllib.TOMLDecodeError) as e:
            raise ProbeConfigError(f"cannot read training-probe config {p}: {e}") from e
        values.update(data.get("training_probe", data))
    values.update({k: v for k, v in overrides.items() if v is not None})
    return config_from_mapping(values)
