"""Save / restore everything the probe could disturb in a training process (numerics safety, design §W27).

``TrainingStateGuard(module)`` is a context manager around one probe:

on enter (save, then switch to eval):
  - RNG streams: Python ``random``, NumPy global, torch CPU, torch CUDA (every device, only if CUDA is initialised)
  - per-module ``training`` flag and ``StatefulModule._inference`` of every submodule (restored *by assignment*,
    not by ``train()``: a module that overrides ``train()`` - e.g. to keep a frozen encoder in eval - comes back
    exactly as it was)
  - every module buffer (BatchNorm statistics, counters, temporal caches registered as buffers): cloned (bounded by
    ``max_buffer_bytes``; above it only a fingerprint is kept and a change is reported), restored by name, so a
    buffer *re-assigned* during the probe is put back too and buffers *added* are removed
  - attributes of the training module that carry the training temporal state (``_previous_state``,
    ``_sequence_index``, ``_initial_state``, ``_new_sequence_check``) and the NaN-gradient counter: references kept
    and re-assigned (the probe threads its own temporal state and never touches them; this is a backstop)
  - grad mode, autocast state, cuDNN ``benchmark`` / ``deterministic``, deterministic-algorithms flag
  - gradient identity: ``id(p.grad)`` per parameter (a no-grad forward never writes ``.grad``) and ``requires_grad``
  - a parameter fingerprint (float64 sum and abs-sum of all parameters, one device sync)
on exit (always, also after an exception): restore all of the above; then verify grad mode / autocast / gradients /
parameters. A parameter or gradient change raises :class:`ProbeIntegrityError` (the controller disables the probe:
it cannot be undone, and it would mean the probe is not read-only).

``torch`` / ``numpy`` are imported lazily and can be injected (unit tests use fakes).
"""
from __future__ import annotations

import random
from typing import Any

PROTECTED_ATTRS = ("_previous_state", "_sequence_index", "_initial_state", "_new_sequence_check",
                   "_num_nan_gradients")
_MISSING = object()


class ProbeIntegrityError(RuntimeError):
    """The probe changed parameters or gradients (must never happen)."""


def _import(name: str) -> Any:
    import importlib

    try:
        return importlib.import_module(name)
    except ImportError:
        return None


def _autocast_enabled(torch: Any) -> Any:
    out: dict[str, bool | None] = {}
    for dev in ("cuda", "cpu"):
        try:
            out[dev] = bool(torch.is_autocast_enabled(dev))
        except TypeError:  # older torch: no device argument (cuda), separate cpu query
            out[dev] = bool(torch.is_autocast_enabled() if dev == "cuda" else torch.is_autocast_cpu_enabled())
        except Exception:
            out[dev] = None
    return out


class TrainingStateGuard:
    def __init__(self, module: Any, *, torch: Any = None, numpy: Any = None, restore_buffers: bool = True,
                 max_buffer_bytes: int = 2 << 30, verify_params: bool = True,
                 protected_attrs: tuple[str, ...] = PROTECTED_ATTRS) -> None:
        self.module = module
        self.torch = torch if torch is not None else _import("torch")
        self.np = numpy if numpy is not None else _import("numpy")
        self.restore_buffers = restore_buffers
        self.max_buffer_bytes = int(max_buffer_bytes)
        self.verify_params = verify_params
        self.protected_attrs = protected_attrs
        self.report: dict[str, Any] = {}
        self._saved: dict[str, Any] = {}

    # ------------------------------------------------------------------------------------------------ context
    def __enter__(self) -> TrainingStateGuard:
        self.save()
        self.module.eval()
        return self

    def __exit__(self, *exc: Any) -> bool:
        self.restore()
        return False

    # ------------------------------------------------------------------------------------------------ save
    def save(self) -> None:
        t, s = self.torch, self._saved
        s["py_random"] = random.getstate()
        s["np_random"] = self.np.random.get_state() if self.np is not None else None
        s["torch_cpu"] = t.get_rng_state()
        s["torch_cuda"] = None
        cuda = getattr(t, "cuda", None)
        if cuda is not None and cuda.is_available() and cuda.is_initialized():
            s["torch_cuda"] = cuda.get_rng_state_all()
        s["modes"] = [(m, m.training, m.__dict__.get("_inference", _MISSING)) for m in self.module.modules()]
        s["grad"] = bool(t.is_grad_enabled())
        s["autocast"] = _autocast_enabled(t)
        cudnn = getattr(getattr(t, "backends", None), "cudnn", None)
        s["cudnn"] = (cudnn.benchmark, cudnn.deterministic) if cudnn is not None else None
        det = getattr(t, "are_deterministic_algorithms_enabled", None)
        s["det_algos"] = det() if det is not None else None
        s["attrs"] = {a: self.module.__dict__.get(a, _MISSING) for a in self.protected_attrs}
        params = list(self.module.parameters())
        s["grads"] = [(id(p.grad) if p.grad is not None else None, bool(p.requires_grad)) for p in params]
        s["param_fp"] = self._fingerprint(params) if self.verify_params else None
        s["buffers"] = self._save_buffers()

    def _fingerprint(self, params: list) -> tuple | None:
        if not params:
            return None
        t = self.torch
        with t.no_grad():
            total = t.stack([p.detach().double().sum() for p in params]).sum()
            absum = t.stack([p.detach().double().abs().sum() for p in params]).sum()
        return (len(params), float(total.item()), float(absum.item()))

    def _save_buffers(self) -> dict:
        entries = []
        nbytes = 0
        for sub in self.module.modules():
            bufs = getattr(sub, "_buffers", None) or {}
            for name, b in list(bufs.items()):
                entries.append((sub, name, b))
                if b is not None:
                    nbytes += int(b.numel()) * int(b.element_size())
        out: dict[str, Any] = {"names": {(id(sub), name) for sub, name, _ in entries},
                               "subs": {id(sub): sub for sub, _, _ in entries}, "bytes": nbytes,
                               "mode": "off", "entries": []}
        if not self.restore_buffers or not entries:
            return out
        t = self.torch
        if nbytes <= self.max_buffer_bytes:
            out["mode"] = "clone"
            with t.no_grad():
                out["entries"] = [(sub, name, b, b.detach().clone() if b is not None else None)
                                  for sub, name, b in entries]
        else:
            out["mode"] = "fingerprint"
            out["entries"] = [(sub, name, b, self._fingerprint([b]) if b is not None else None)
                              for sub, name, b in entries]
        return out

    # ------------------------------------------------------------------------------------------------ restore
    def restore(self) -> None:
        s, t = self._saved, self.torch
        if not s:
            return
        problems: list[str] = []
        # modes, by assignment (exact previous state of every submodule)
        for m, training, inf in s["modes"]:
            m.training = training
            if inf is not _MISSING:
                m._inference = inf
        # buffers
        bs = s["buffers"]
        if bs["mode"] == "clone":
            with t.no_grad():
                for sub, name, orig, clone in bs["entries"]:
                    if sub._buffers.get(name) is not orig:
                        problems.append(f"buffer {type(sub).__name__}.{name} re-assigned during the probe (restored)")
                        sub._buffers[name] = orig
                    if orig is not None and clone is not None:
                        orig.copy_(clone)
        elif bs["mode"] == "fingerprint":
            changed = [f"{type(sub).__name__}.{name}" for sub, name, orig, fp in bs["entries"]
                       if orig is not None and self._fingerprint([orig]) != fp]
            if changed:
                problems.append(f"buffers changed (above the snapshot budget, not restored): {changed[:10]}")
        for sid, sub in bs["subs"].items():  # buffers added during the probe
            for name in [n for n in (getattr(sub, "_buffers", None) or {}) if (sid, n) not in bs["names"]]:
                del sub._buffers[name]
                problems.append(f"buffer {type(sub).__name__}.{name} added during the probe (removed)")
        # protected training-module attributes
        for a, v in s["attrs"].items():
            cur = self.module.__dict__.get(a, _MISSING)
            if cur is not v:
                problems.append(f"attribute {a} changed during the probe (restored)")
                if v is _MISSING:
                    self.module.__dict__.pop(a, None)
                else:
                    self.module.__dict__[a] = v
        # RNG
        random.setstate(s["py_random"])
        if s["np_random"] is not None:
            self.np.random.set_state(s["np_random"])
        t.set_rng_state(s["torch_cpu"])
        if s["torch_cuda"] is not None:
            t.cuda.set_rng_state_all(s["torch_cuda"])
        # backend flags
        if s["cudnn"] is not None:
            t.backends.cudnn.benchmark, t.backends.cudnn.deterministic = s["cudnn"]
        # contexts (the probe uses with-blocks; a mismatch means someone leaked a global switch)
        if bool(t.is_grad_enabled()) != s["grad"]:
            t.set_grad_enabled(s["grad"])
            problems.append("grad mode differed after the probe (restored)")
        if _autocast_enabled(t) != s["autocast"]:
            problems.append(f"autocast state differs after the probe: {s['autocast']} -> {_autocast_enabled(t)}")
        det = getattr(t, "are_deterministic_algorithms_enabled", None)
        if det is not None and det() != s["det_algos"]:
            problems.append("deterministic-algorithms flag changed during the probe")
        self.report = {"buffers": bs["mode"], "buffer_bytes": bs["bytes"], "problems": problems}
        self._saved = {}
        # integrity (cannot be undone): raise after everything else is restored
        params = list(self.module.parameters())
        grads = [(id(p.grad) if p.grad is not None else None, bool(p.requires_grad)) for p in params]
        if grads != s["grads"]:
            raise ProbeIntegrityError("parameter gradients or requires_grad changed during the probe")
        if s["param_fp"] is not None and self._fingerprint(params) != s["param_fp"]:
            raise ProbeIntegrityError("parameters changed during the probe")
