"""Tiered cache of the model server's cached head inputs (W29): GPU -> pinned host RAM -> disk, plus the GPU guards
(CUDA OOM retry with batch halving, stuck-replay detection).

``TieredHeadCache`` is a mapping ``(seq, frame) -> entry`` (``{"inp", "mem", "gt", "ts", ...}``) used as
``FrameCache.frames``. Only the tensor fields (``inp``, ``mem``) move between tiers; the entry dict object stays the
same, so callers may keep references and add fields (``base_scores``).

- GPU tier: bounded by ``vram_budget_bytes`` AND by the device's real free memory (``mem_get_info``) minus
  ``min_free_vram_bytes`` kept for activations, checked *before* every promotion. LRU entries are demoted to the host
  tier to make room; the entry being read is never evicted for itself.
- Pinned host tier: page-locked CPU memory (fast, asynchronous host->device copies with ``non_blocking=True``, so a
  copy overlaps the Python work of the replay), bounded by ``host_budget_bytes``; overflow goes to disk.
- Disk tier: ``torch.save`` files under ``disk_dir`` (the cache root), loaded back on access. Without a disk dir
  the LRU host entry is dropped (``FrameCache.ensure`` recomputes it from the model when needed again).

Torch is imported lazily (``TorchOps``); tests pass fake ops.
"""
from __future__ import annotations

import collections
import contextlib
import os
import threading
import time
from collections.abc import Callable, Iterator, MutableMapping
from typing import Any

MB = 1024 ** 2
TENSOR_KEYS = ("inp", "mem")


class TorchOps:
    """The torch side of the tier (GPU machine only)."""

    def __init__(self, device: Any) -> None:
        import torch

        self.torch = torch
        self.device = torch.device(device)
        self.cuda = self.device.type == "cuda" and torch.cuda.is_available()

    def _map(self, x: Any, fn: Callable[[Any], Any]) -> Any:
        import dataclasses

        t = self.torch
        if x is None:
            return None
        if isinstance(x, t.Tensor):
            return fn(x)
        if isinstance(x, tuple) and hasattr(x, "_fields"):
            return type(x)(*(self._map(v, fn) for v in x))
        if isinstance(x, (list, tuple)):
            return type(x)(self._map(v, fn) for v in x)
        if isinstance(x, dict):
            return {k: self._map(v, fn) for k, v in x.items()}
        if dataclasses.is_dataclass(x) and not isinstance(x, type):
            return dataclasses.replace(x, **{f.name: self._map(getattr(x, f.name), fn)
                                             for f in dataclasses.fields(x) if f.init})
        return x

    def nbytes(self, x: Any) -> int:
        n = [0]

        def acc(t: Any) -> Any:
            n[0] += int(t.numel()) * int(t.element_size())
            return t
        self._map(x, acc)
        return n[0]

    def to_device(self, x: Any) -> Any:
        return self._map(x, lambda t: t.to(self.device, non_blocking=True))

    def to_host(self, x: Any, pinned: bool) -> Any:
        def f(t: Any) -> Any:
            c = t.to("cpu")
            return c.pin_memory() if pinned and self.cuda and not c.is_pinned() else c
        return self._map(x, f)

    def mem_get_info(self) -> tuple[int, int] | None:
        if not self.cuda:
            return None
        free, total = self.torch.cuda.mem_get_info(self.device)
        return int(free), int(total)

    def empty_cache(self) -> None:
        if self.cuda:
            self.torch.cuda.empty_cache()

    def synchronize(self) -> None:
        if self.cuda:
            self.torch.cuda.synchronize(self.device)

    def save(self, x: Any, path: str) -> None:
        self.torch.save(x, path)

    def load(self, path: str) -> Any:
        return self.torch.load(path, map_location="cpu", weights_only=False)


class TieredHeadCache(MutableMapping):
    def __init__(self, ops: Any, *, vram_budget_bytes: int, host_budget_bytes: int, min_free_vram_bytes: int = 0,
                 disk_dir: str | None = None, pinned: bool = True) -> None:
        self.ops = ops
        self.vram_budget = max(0, int(vram_budget_bytes))
        self.host_budget = max(0, int(host_budget_bytes))
        self.min_free_vram = max(0, int(min_free_vram_bytes))
        self.disk_dir = disk_dir
        self.pinned = pinned
        self.lock = threading.RLock()
        self.entries: collections.OrderedDict[Any, dict] = collections.OrderedDict()   # LRU order
        self.tier: dict[Any, str] = {}
        self.size: dict[Any, int] = {}
        self.stats = {"gpu_hits": 0, "host_hits": 0, "disk_hits": 0, "promotions": 0, "demotions_gpu": 0,
                      "demotions_host": 0, "dropped": 0, "vram_refusals": 0, "releases": 0}

    # ---- accounting
    def bytes_in(self, tier: str) -> int:
        return sum(self.size[k] for k, t in self.tier.items() if t == tier)

    def _vram_room(self, need: int) -> bool:
        if self.bytes_in("gpu") + need > self.vram_budget:
            return False
        info = self.ops.mem_get_info()
        return info is None or info[0] - need >= self.min_free_vram

    # ---- moves
    def _move(self, k: Any, fn: Callable[[Any], Any]) -> None:
        e = self.entries[k]
        for f in TENSOR_KEYS:
            if f in e:
                e[f] = fn(e[f])

    def _to_gpu(self, k: Any, protect: Any = None) -> bool:
        need = self.size[k]
        if need > self.vram_budget:
            self.stats["vram_refusals"] += 1
            return False
        for victim in [v for v in self.entries if self.tier.get(v) == "gpu" and v not in (k, protect)]:
            if self._vram_room(need):
                break
            self._demote_gpu(victim)
        if not self._vram_room(need):
            self.stats["vram_refusals"] += 1
            return False
        if self.tier[k] == "disk":
            self._load(k)
        self._move(k, self.ops.to_device)
        self.tier[k] = "gpu"
        self.stats["promotions"] += 1
        return True

    def _demote_gpu(self, k: Any) -> None:
        self._move(k, lambda x: self.ops.to_host(x, self.pinned))
        self.tier[k] = "host"
        self.stats["demotions_gpu"] += 1
        self._fit_host(protect=k)

    def _fit_host(self, protect: Any = None) -> None:
        for victim in [v for v in self.entries if self.tier.get(v) == "host" and v != protect]:
            if self.bytes_in("host") <= self.host_budget:
                return
            self._demote_host(victim)

    def _path(self, k: Any) -> str:
        assert self.disk_dir
        name = "_".join(str(p) for p in (k if isinstance(k, tuple) else (k,)))
        safe = "".join(c if c.isalnum() or c in "-_" else "_" for c in name)
        return os.path.join(self.disk_dir, f"head_{safe}.pt")

    def _demote_host(self, k: Any) -> None:
        if self.disk_dir:
            os.makedirs(self.disk_dir, exist_ok=True)
            e = self.entries[k]
            self.ops.save({f: e.get(f) for f in TENSOR_KEYS}, self._path(k))
            for f in TENSOR_KEYS:
                e[f] = None
            self.tier[k] = "disk"
            self.stats["demotions_host"] += 1
        else:
            self._drop(k)
            self.stats["dropped"] += 1

    def _load(self, k: Any) -> None:
        d = self.ops.load(self._path(k))
        e = self.entries[k]
        for f in TENSOR_KEYS:
            e[f] = d.get(f)
        self.tier[k] = "host"
        with contextlib.suppress(OSError):
            os.remove(self._path(k))

    def _drop(self, k: Any) -> None:
        if self.tier.get(k) == "disk" and self.disk_dir:
            with contextlib.suppress(OSError):
                os.remove(self._path(k))
        self.entries.pop(k, None)
        self.tier.pop(k, None)
        self.size.pop(k, None)

    # ---- mapping
    def __setitem__(self, k: Any, entry: dict) -> None:
        with self.lock:
            if k in self.entries:
                self._drop(k)
            e = dict(entry)
            self.entries[k] = e
            self.size[k] = int(self.ops.nbytes({f: e.get(f) for f in TENSOR_KEYS}))
            self.tier[k] = "host"
            self._move(k, lambda x: self.ops.to_host(x, self.pinned))
            if not self._to_gpu(k):
                self._fit_host(protect=k)

    def __getitem__(self, k: Any) -> dict:
        with self.lock:
            if k not in self.entries:
                raise KeyError(k)
            self.entries.move_to_end(k)
            t = self.tier[k]
            self.stats[f"{t}_hits"] += 1
            if t != "gpu" and not self._to_gpu(k) and t == "disk":
                self._load(k)        # no VRAM room: serve from host memory
                self._fit_host(protect=k)
            return self.entries[k]

    def prefetch(self, k: Any, protect: Any = None) -> bool:
        """Promote an upcoming frame (asynchronous copy from pinned memory) without changing its LRU rank;
        ``protect`` (the frame being replayed) is never demoted to make room."""
        with self.lock:
            if k not in self.entries or self.tier[k] == "gpu":
                return False
            return self._to_gpu(k, protect=protect)

    def __delitem__(self, k: Any) -> None:
        with self.lock:
            if k not in self.entries:
                raise KeyError(k)
            self._drop(k)

    def __iter__(self) -> Iterator[Any]:
        with self.lock:
            return iter(list(self.entries))

    def __len__(self) -> int:
        return len(self.entries)

    def __contains__(self, k: object) -> bool:
        return k in self.entries

    def release_gpu(self) -> int:
        """Demote every GPU entry to the host tier (``release_live_vram`` / CUDA OOM). Returns bytes released."""
        with self.lock:
            n = 0
            for k in [k for k, t in self.tier.items() if t == "gpu"]:
                n += self.size[k]
                self._demote_gpu(k)
            self.ops.empty_cache()
            self.stats["releases"] += 1
            return n

    def set_vram_budget(self, nbytes: int) -> None:
        with self.lock:
            self.vram_budget = max(0, int(nbytes))
            for k in [k for k, t in self.tier.items() if t == "gpu"]:
                if self.bytes_in("gpu") <= self.vram_budget:
                    break
                self._demote_gpu(k)

    def status(self) -> dict:
        with self.lock:
            info = self.ops.mem_get_info()
            return {"entries": len(self.entries), "gpu_mb": round(self.bytes_in("gpu") / MB, 1),
                    "host_mb": round(self.bytes_in("host") / MB, 1), "disk_mb": round(self.bytes_in("disk") / MB, 1),
                    "vram_budget_mb": round(self.vram_budget / MB, 1), "host_budget_mb": round(self.host_budget / MB, 1),
                    "min_free_vram_mb": round(self.min_free_vram / MB, 1),
                    "device_free_mb": None if info is None else round(info[0] / MB, 1),
                    "device_total_mb": None if info is None else round(info[1] / MB, 1), **self.stats}


# ---------------------------------------------------------------------------------------------------- GPU guards


class ReplayOOM(RuntimeError):
    pass


class ReplayStuck(RuntimeError):
    pass


def is_oom(e: BaseException) -> bool:
    return type(e).__name__ in ("OutOfMemoryError", "CudaOutOfMemoryError") or "out of memory" in str(e).lower()


def oom_retry(fn: Callable[[int], Any], batch: int, *, on_oom: Callable[[], Any], stats: dict | None = None) -> Any:
    """Run ``fn(batch)``; on CUDA OOM free memory (``on_oom``), halve the batch and retry down to 1 (one retry at 1
    after the release); then raise :class:`ReplayOOM`. Any other error propagates unchanged."""
    b = max(1, int(batch))
    retried_at_one = False
    while True:
        try:
            return fn(b)
        except Exception as e:
            if not is_oom(e):
                raise
            if stats is not None:
                stats["oom_retries"] = stats.get("oom_retries", 0) + 1
            on_oom()
            if b > 1:
                b = max(1, b // 2)
                continue
            if retried_at_one:
                raise ReplayOOM(f"CUDA out of memory even at batch 1 after releasing cached head inputs: {e}") from e
            retried_at_one = True


def sync_with_timeout(sync: Callable[[], Any], timeout_s: float) -> float:
    """``torch.cuda.synchronize()`` with a wall-clock limit (a helper thread; the CUDA call itself cannot be
    interrupted). Returns seconds waited; raises :class:`ReplayStuck` when it does not return in time."""
    done = threading.Event()
    err: list[BaseException] = []

    def run() -> None:
        try:
            sync()
        except BaseException as e:  # reported to the caller
            err.append(e)
        finally:
            done.set()

    t0 = time.monotonic()
    threading.Thread(target=run, name="gtwb-cuda-sync", daemon=True).start()
    if not done.wait(timeout_s):
        raise ReplayStuck(f"GPU work did not finish within {timeout_s:g} s (torch.cuda.synchronize)")
    if err:
        raise err[0]
    return time.monotonic() - t0
