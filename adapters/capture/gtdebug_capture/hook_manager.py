"""Read-only forward hooks on any torch module: registration, suspension, per-slot buffers (model-independent).

Which modules get a hook, and what a hook reads, is the binding's job (``integ_ref/binding.py`` for the reference model).
Every hook returns ``None``, so it never replaces an input or output.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

LEVELS = ("minimal", "standard", "detailed", "full")


def level_rank(level: str) -> int:
    if level not in LEVELS:
        raise ValueError(f"unknown capture level {level!r}; choose from {LEVELS}")
    return LEVELS.index(level)


@dataclass
class HookPoint:
    path: str
    cls: str
    source: str
    level: str
    with_kwargs: bool = False


class HookManager:
    """Registers guarded read-only hooks and keeps what they collect per frame (and per batch slot)."""

    def __init__(self, level: str = "standard", *, batch_index: int = 0) -> None:
        self.level = level
        self.rank = level_rank(level)
        self.b = batch_index
        # batched capture (run_capture --batch B): the hooks run once per active batch slot, each into its own
        # buffer (self.b / self._buf switched per slot); None = one element (self.b) as before
        self._slots: list[int] | None = None
        self._bufs: dict[int, dict[str, Any]] = {}
        self._handles: list[Any] = []
        self.hook_points: list[HookPoint] = []
        self._buf: dict[str, Any] = {}
        self._suspended = False
        self.head_path = ""   # prefix of the recorded hook paths, set by the binding

    def _add(
        self, module: Any, path: str, hook: Any, source: str, level: str, *, with_kwargs: bool = False,
        pre: bool = False,
    ) -> None:
        if level_rank(level) > self.rank:
            return
        self._register(module, path, hook, source, level, with_kwargs=with_kwargs, pre=pre)

    def _register(self, module: Any, path: str, hook: Any, source: str, level: str, *, with_kwargs: bool,
                  pre: bool) -> None:
        guarded = self._guard(hook)
        if pre:  # read-only forward PRE-hook: returns None, so the input is not replaced
            handle = module.register_forward_pre_hook(guarded, with_kwargs=with_kwargs)
        elif with_kwargs:
            handle = module.register_forward_hook(guarded, with_kwargs=True)
        else:
            handle = module.register_forward_hook(guarded)
        self._handles.append(handle)
        self.hook_points.append(HookPoint(f"{self.head_path}.{path}", type(module).__name__, source, level, with_kwargs))

    def add_explain_hook(self, module: Any, path: str, hook: Any, source: str, *, with_kwargs: bool = False,
                         pre: bool = False) -> None:
        """Register a read-only explain hook (schema 1.3) independent of the capture level; suspension-aware."""
        self._register(module, path, hook, source, "explain", with_kwargs=with_kwargs, pre=pre)

    def _guard(self, hook: Any):
        """Wrap a hook so that it is a no-op while :meth:`suspended` is active (explain replays / recomputation)."""

        def guarded(*a: Any) -> None:
            if self._suspended:
                return None
            if self._slots is None:
                hook(*a)
                return None  # capture hooks never replace inputs or outputs
            keep_b, keep_buf = self.b, self._buf
            try:
                for b in self._slots:   # one pass per batch slot, each into the slot's own buffer
                    self.b, self._buf = b, self._bufs.setdefault(b, {})
                    hook(*a)
            finally:
                self.b, self._buf = keep_b, keep_buf
            return None

        return guarded

    @property
    def is_suspended(self) -> bool:
        return self._suspended

    def suspended(self):
        """Context manager: all hooks of this object are no-ops inside (used when explain code re-runs reference
        submodules or the fusion head, so the capture buffers are not overwritten)."""
        import contextlib

        @contextlib.contextmanager
        def _ctx():
            prev, self._suspended = self._suspended, True
            try:
                yield self
            finally:
                self._suspended = prev

        return _ctx()

    def remove(self) -> None:
        for h in self._handles:
            h.remove()
        self._handles.clear()

    def __exit__(self, *exc: Any) -> None:
        self.remove()

    def set_slots(self, slots: list[int] | None) -> None:
        """Batched capture: capture the batch elements ``slots`` (each popped with ``pop_frame(b)``); None = the
        single element ``self.b`` (batch size 1)."""
        self._slots = list(slots) if slots is not None else None
        self._bufs = {}

    def reset_frame(self) -> None:
        self._buf = {}
        self._bufs = {}

    def pop_frame(self, b: int | None = None) -> dict[str, Any]:
        """Return everything captured since :meth:`reset_frame` as CPU numpy / python values, and clear. With
        :meth:`set_slots`, ``b`` names the batch slot."""
        if self._slots is not None:
            if b is None:
                raise ValueError("batched capture: pop_frame(b) needs the batch slot")
            if b not in self._bufs:
                raise RuntimeError(f"batched capture: no hook output for batch slot {b} (slots {self._slots})")
            buf = self._bufs.pop(b)
        else:
            buf, self._buf = self._buf, {}
        n = buf.get("num_slots")
        out: dict[str, Any] = {}
        for key, value in buf.items():
            if isinstance(value, dict) and value and all(isinstance(k, int) for k in value):
                layers = [value[k] for k in sorted(value)]
                out[key] = [self._np(v, n) for v in layers]
            else:
                out[key] = self._np(value, None)
        return out

    @staticmethod
    def _np(v: Any, n: int | None) -> Any:
        try:
            import torch
        except ImportError:  # pragma: no cover
            return v
        if isinstance(v, torch.Tensor):
            if n is not None and v.dim() >= 1 and v.shape[0] > n:
                v = v[-n:]  # drop prepended DN queries (layout [DN | Q | TR], fusion_head.py:975-976)
            return v.numpy()
        if isinstance(v, dict):
            return {k: HookManager._np(x, None) for k, x in v.items()}
        return v

    def _cpu(self, t: Any, dtype: Any = None) -> Any:
        t = t.detach()
        if dtype is not None:
            t = t.to(dtype)
        return t.to("cpu")
