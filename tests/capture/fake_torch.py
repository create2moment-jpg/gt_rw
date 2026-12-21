"""A small numpy-backed stand-in for ``torch`` (only what run_capture.main and hooks.py use).

``Tensor`` is an ndarray subclass with the torch methods the capture calls (``detach``, ``cpu``, ``to``, ``topk``,
``max(dim=)``, ``norm(dim=)`` ...). ``nn.Module`` has forward / pre hooks (with kwargs), a call recorder and a trace
of hook registrations and attribute sets. ``install()`` puts the modules into ``sys.modules``.
"""

from __future__ import annotations

import pickle
import sys
import types
from collections import namedtuple
from typing import Any

import fake_trace as T
import numpy as np

_TopK = namedtuple("_TopK", "values indices")


type _int = int  # the Tensor methods int() and bool() shadow the builtins inside the class
type _bool = bool


class Tensor(np.ndarray):
    """ndarray with the torch tensor methods used by the capture."""

    def detach(self) -> Tensor:
        return self

    def cpu(self) -> Tensor:
        return self

    def contiguous(self) -> Tensor:
        return self

    def clone(self) -> Tensor:
        return _t(np.array(self))

    def numpy(self) -> np.ndarray:
        return np.asarray(self)

    def to(self, *a: Any, **k: Any) -> Tensor:
        for x in (*a, *k.values()):
            if isinstance(x, np.dtype):
                return _t(np.asarray(self).astype(x))
        return self

    def float(self) -> Tensor:
        return self.to(np.dtype("float32"))

    def double(self) -> Tensor:
        return self.to(np.dtype("float64"))

    def half(self) -> Tensor:
        return self.to(np.dtype("float16"))

    def long(self) -> Tensor:
        return self.to(np.dtype("int64"))

    def int(self) -> Tensor:
        return self.to(np.dtype("int32"))

    def bool(self) -> Tensor:
        return self.to(np.dtype("bool"))

    def dim(self) -> _int:
        return self.ndim

    def numel(self) -> _int:
        return int(self.size)

    def is_floating_point(self) -> _bool:
        return bool(np.issubdtype(self.dtype, np.floating))

    def new_tensor(self, data: Any) -> Tensor:
        return _t(np.asarray(data, dtype=self.dtype))

    def sigmoid(self) -> Tensor:
        a = np.asarray(self)
        dt = a.dtype if a.dtype.kind == "f" else np.float32
        return _t((1.0 / (1.0 + np.exp(-a.astype(np.float64)))).astype(dt))

    def exp(self) -> Tensor:
        return _t(np.exp(np.asarray(self)))

    def clamp(self, min: Any = None, max: Any = None) -> Tensor:
        return _t(np.clip(np.asarray(self), min, max))

    def permute(self, *dims: _int) -> Tensor:
        return _t(np.transpose(np.asarray(self), dims))

    def unsqueeze(self, dim: _int) -> Tensor:
        return _t(np.expand_dims(np.asarray(self), dim))

    def expand(self, *shape: _int) -> Tensor:
        shp = [s if s != -1 else self.shape[i - (len(shape) - self.ndim)] for i, s in enumerate(shape)]
        return _t(np.broadcast_to(np.asarray(self), shp))

    def repeat(self, *reps: _int) -> Tensor:  # pyrefly: ignore[bad-override]  (torch signature, not numpy)
        return _t(np.tile(np.asarray(self), reps))

    def view(self, *shape: Any) -> Tensor:  # pyrefly: ignore[bad-override]
        if shape and isinstance(shape[0], np.dtype):
            return _t(np.asarray(self).view(shape[0]))
        return _t(np.asarray(self).reshape(shape))

    def flatten(self, start_dim: _int = 0, end_dim: _int = -1) -> Tensor:  # pyrefly: ignore[bad-override]
        a = np.asarray(self)
        end = end_dim % a.ndim if a.ndim else 0
        return _t(a.reshape(*a.shape[:start_dim], -1, *a.shape[end + 1 :]))

    def max(self, dim: _int | None = None, keepdim: _bool = False) -> Any:  # type: ignore[override]
        a = np.asarray(self)
        if dim is None:
            return _t(a.max())
        return _TopK(_t(a.max(axis=dim, keepdims=keepdim)), _t(a.argmax(axis=dim)))

    def min(self, dim: _int | None = None, keepdim: _bool = False) -> Any:  # type: ignore[override]
        a = np.asarray(self)
        if dim is None:
            return _t(a.min())
        return _TopK(_t(a.min(axis=dim, keepdims=keepdim)), _t(a.argmin(axis=dim)))

    def argmax(self, dim: _int | None = None, keepdim: _bool = False) -> Tensor:  # type: ignore[override]
        return _t(np.asarray(self).argmax(axis=dim))

    def mean(self, dim: _int | None = None, keepdim: _bool = False) -> Tensor:  # type: ignore[override]
        return _t(np.asarray(self).mean(axis=dim, keepdims=keepdim))

    def norm(self, dim: _int | None = None) -> Tensor:
        a = np.asarray(self, dtype=np.float64)
        return _t(np.sqrt((a * a).sum(axis=dim)).astype(self.dtype))

    def topk(self, k: _int, dim: _int = -1) -> _TopK:
        a = np.asarray(self)
        idx = np.argsort(-a, axis=dim, kind="stable")
        idx = np.take(idx, np.arange(k), axis=dim)
        return _TopK(_t(np.take_along_axis(a, idx, axis=dim)), _t(idx.astype(np.int64)))


def _t(a: Any, dtype: Any = None) -> Tensor:
    return np.asarray(a, dtype=dtype).view(Tensor)


# ---- functions ---------------------------------------------------------------------------------------------------
def tensor(data: Any, dtype: Any = None, device: Any = None) -> Tensor:
    return _t(data, dtype)


def stack(items: Any, dim: int = 0) -> Tensor:
    return _t(np.stack([np.asarray(x) for x in items], axis=dim))


def cat(items: Any, dim: int = 0) -> Tensor:
    return _t(np.concatenate([np.asarray(x) for x in items], axis=dim))


def topk(x: Any, k: int, dim: int = -1) -> _TopK:
    return _t(x).topk(k, dim)


def atan2(y: Any, x: Any) -> Tensor:
    return _t(np.arctan2(np.asarray(y), np.asarray(x)))


def where(cond: Any, a: Any, b: Any) -> Tensor:
    return _t(np.where(np.asarray(cond), np.asarray(a), np.asarray(b)))


def gather(x: Any, dim: int, index: Any) -> Tensor:
    return _t(np.take_along_axis(np.asarray(x), np.asarray(index), axis=dim))


def equal(a: Any, b: Any) -> bool:
    return bool(np.array_equal(np.asarray(a), np.asarray(b)))


def arange(n: int, device: Any = None, dtype: Any = None) -> Tensor:
    return _t(np.arange(n), dtype or np.int64)


def ones(*shape: int, dtype: Any = None, device: Any = None) -> Tensor:
    return _t(np.ones(shape), dtype or np.float32)


def zeros(*shape: int, dtype: Any = None, device: Any = None) -> Tensor:
    return _t(np.zeros(shape), dtype or np.float32)


def isfinite(x: Any) -> Tensor:
    return _t(np.isfinite(np.asarray(x)))


def isnan(x: Any) -> Tensor:
    return _t(np.isnan(np.asarray(x)))


def as_tensor(x: Any, dtype: Any = None) -> Tensor:
    return _t(x, dtype)


def save(obj: Any, path: Any) -> None:
    with open(path, "wb") as fh:
        pickle.dump(obj, fh)


def load(path: Any, map_location: Any = None) -> Any:
    with open(path, "rb") as fh:
        return pickle.load(fh)


class Device(str):
    """``torch.device``: the text is the device name."""

    @property
    def type(self) -> str:
        return str(self).split(":")[0]


class _Ctx:
    """A context manager that only records its enter / exit."""

    name = "ctx"

    def __init__(self, *a: Any, **k: Any) -> None:
        self.args = [str(x) for x in a]

    def __enter__(self) -> _Ctx:
        T.record("torch.ctx", name=self.name, enter=True, args=self.args)
        return self

    def __exit__(self, *exc: Any) -> None:
        T.record("torch.ctx", name=self.name, enter=False)


class inference_mode(_Ctx):
    name = "inference_mode"


class no_grad(_Ctx):
    name = "no_grad"


class autocast(_Ctx):
    name = "autocast"


class _Flags:
    """An attribute bag that records every set (cudnn flags)."""

    _prefix: str

    def __init__(self, prefix: str) -> None:
        object.__setattr__(self, "_prefix", prefix)

    def __setattr__(self, name: str, value: Any) -> None:
        T.record("torch.flag", name=f"{self._prefix}.{name}", value=value)
        object.__setattr__(self, name, value)


def set_float32_matmul_precision(value: str) -> None:
    T.record("torch.set_float32_matmul_precision", value=value)


def use_deterministic_algorithms(mode: bool, warn_only: bool = False) -> None:
    T.record("torch.use_deterministic_algorithms", mode=mode, warn_only=warn_only)


# ---- nn ----------------------------------------------------------------------------------------------------------
class _Handle:
    def __init__(self, store: list, item: Any) -> None:
        self._store, self._item = store, item

    def remove(self) -> None:
        if self._item in self._store:
            self._store.remove(self._item)


class Module:
    """nn.Module: children registry, forward / pre hooks (with kwargs), call recorder, set recorder."""

    CALLS: list[str] | None = None  # when a list: the paths of the modules called (fake_model fills it)
    _modules: dict[str, Module]
    _fwd: list
    _pre: list
    _frozen: bool
    _path: str
    training: bool

    def __init__(self) -> None:
        d = self.__dict__
        d["_modules"], d["_fwd"], d["_pre"] = {}, [], []
        d["_frozen"], d["_path"], d["training"] = False, "", True

    def __setattr__(self, name: str, value: Any) -> None:
        if isinstance(value, Module):
            self._modules[name] = value
        elif self._frozen and not name.startswith("_trace"):
            T.record("setattr", path=self._path, cls=type(self).__name__, attr=name, value=value)
        object.__setattr__(self, name, value)

    def named_modules(self, prefix: str = "", _seen: set | None = None) -> Any:
        seen = _seen if _seen is not None else set()
        if id(self) in seen:
            return
        seen.add(id(self))
        yield prefix, self
        for n, m in self._modules.items():
            yield from m.named_modules(f"{prefix}.{n}" if prefix else n, seen)

    def modules(self) -> Any:
        for _, m in self.named_modules():
            yield m

    def freeze(self) -> None:
        """Name every module by its path and start recording attribute sets."""
        for n, m in self.named_modules():
            m.__dict__["_path"], m.__dict__["_frozen"] = n, True

    def register_forward_hook(self, hook: Any, *, with_kwargs: bool = False) -> _Handle:
        item = (hook, with_kwargs)
        self._fwd.append(item)
        T.record("register_hook", path=self._path, cls=type(self).__name__, kind="forward", with_kwargs=with_kwargs)
        return _Handle(self._fwd, item)

    def register_forward_pre_hook(self, hook: Any, *, with_kwargs: bool = False) -> _Handle:
        item = (hook, with_kwargs)
        self._pre.append(item)
        T.record("register_hook", path=self._path, cls=type(self).__name__, kind="pre", with_kwargs=with_kwargs)
        return _Handle(self._pre, item)

    def __call__(self, *a: Any, **k: Any) -> Any:
        if Module.CALLS is not None:
            Module.CALLS.append(self._path or type(self).__name__)
        for hook, kw in list(self._pre):
            res = hook(self, a, k) if kw else hook(self, a)
            assert res is None, "a capture pre-hook must not replace the input"
        out = self.forward(*a, **k)
        for hook, kw in list(self._fwd):
            res = hook(self, a, k, out) if kw else hook(self, a, out)
            assert res is None, "a capture hook must not replace the output"
        return out

    def forward(self, *a: Any, **k: Any) -> Any:
        raise NotImplementedError

    def train(self, mode: bool = True) -> Module:
        for m in self.modules():
            m.__dict__["training"] = mode
        return self

    def eval(self) -> Module:
        T.record("eval", cls=type(self).__name__)
        return self.train(False)


class ModuleList(Module):
    def __init__(self, items: Any = ()) -> None:
        super().__init__()
        for i, m in enumerate(items):
            self._modules[str(i)] = m

    def __len__(self) -> int:
        return len(self._modules)

    def __getitem__(self, i: int) -> Module:
        return list(self._modules.values())[i]

    def __iter__(self) -> Any:
        return iter(self._modules.values())


class ModuleDict(Module):
    def __init__(self, items: dict[str, Module]) -> None:
        super().__init__()
        self._modules.update(items)

    def items(self) -> Any:
        return self._modules.items()

    def __getitem__(self, k: str) -> Module:
        return self._modules[k]


def avg_pool2d(x: Any, kernel_size: int, stride: int, ceil_mode: bool = False) -> Tensor:
    """[N, C, H, W] average pool (ceil mode: partial windows average what they cover)."""
    a = np.asarray(x, dtype=np.float64)
    k = kernel_size
    h, w = a.shape[-2:]
    oh, ow = -(-h // k), -(-w // k)
    out = np.zeros((*a.shape[:-2], oh, ow))
    for i in range(oh):
        for j in range(ow):
            out[..., i, j] = a[..., i * k : (i + 1) * k, j * k : (j + 1) * k].mean(axis=(-2, -1))
    return _t(out.astype(np.float32))


def install() -> types.ModuleType:
    """Put ``torch``, ``torch.nn``, ``torch.nn.functional`` and ``torch.cuda`` into ``sys.modules``."""
    torch = types.ModuleType("torch")
    me = sys.modules[__name__]
    for name in (
        "Tensor",
        "tensor",
        "stack",
        "cat",
        "atan2",
        "where",
        "gather",
        "equal",
        "arange",
        "ones",
        "zeros",
        "isfinite",
        "isnan",
        "as_tensor",
        "save",
        "load",
        "inference_mode",
        "no_grad",
        "autocast",
        "set_float32_matmul_precision",
        "use_deterministic_algorithms",
        "topk",
    ):
        setattr(torch, name, getattr(me, name))
    torch.device = Device  # type: ignore[attr-defined]
    for n in ("float16", "float32", "float64", "int8", "int32", "int64", "uint8"):
        setattr(torch, n, np.dtype(n))
    torch.bool = np.dtype("bool")  # type: ignore[attr-defined]
    torch.bfloat16 = np.dtype("float16")  # type: ignore[attr-defined]
    cuda = types.ModuleType("torch.cuda")
    cuda.is_available = lambda: False  # type: ignore[attr-defined]
    cuda.is_initialized = lambda: False  # type: ignore[attr-defined]
    cuda.synchronize = lambda *a: None  # type: ignore[attr-defined]
    torch.cuda = cuda  # type: ignore[attr-defined]
    backends = types.ModuleType("torch.backends")
    backends.cudnn = _Flags("cudnn")  # type: ignore[attr-defined]
    torch.backends = backends  # type: ignore[attr-defined]
    nn = types.ModuleType("torch.nn")
    nn.Module, nn.ModuleList, nn.ModuleDict = Module, ModuleList, ModuleDict  # type: ignore[attr-defined]
    fn = types.ModuleType("torch.nn.functional")
    fn.avg_pool2d = avg_pool2d  # type: ignore[attr-defined]
    nn.functional = fn  # type: ignore[attr-defined]
    torch.nn = nn  # type: ignore[attr-defined]
    for mod in (torch, cuda, backends, nn, fn):
        sys.modules[mod.__name__] = mod
    sys.modules["torch.backends.cudnn"] = backends.cudnn  # type: ignore[assignment]
    return torch
