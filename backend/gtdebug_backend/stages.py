"""Request-scoped stage timing (W31): where the time of one request goes, emitted as ``Server-Timing``.

Stdlib only and import-free of the rest of gtdebug_backend at import time, so the model server (adapters/live, which
cannot import this package) loads it by file path like the hardware layer (``gtdebug_live.timing``).

Vocabulary (fixed; the frontend's core/stages.js maps each name to a family):

    storage  ram_hit nvme_read ssd_read hdd_read net_read mmap
    cpu      decode compute derive db_query encode queue_wait
    gpu      gpu_h2d gpu_compute gpu_d2h

API (cheap; every call is a no-op costing one ContextVar lookup when no recorder is active)::

    from gtdebug_backend.stages import stage, add_stage, storage_stage, current_stages
    with stage("derive", desc="lidar 380k") as st:     # st.desc may be set inside the block
        ...
    add_stage("gpu_compute", 12.5, desc="replay B=8")  # a duration measured elsewhere (CUDA events, a sub-process)
    with storage_stage(path, desc="frame json"):       # nvme_read / ssd_read / hdd_read / net_read by disk class
        data = open(path, "rb").read()
    current_stages() -> [{"name", "dur", "desc"}]       # merged per name, exclusive durations (see below)

Recording scope: ``with recording() as rec:`` installs a :class:`Recorder` for the current context (server.py does it
for every request; tests and CLIs may do it too). Without one, ``stage`` / ``add_stage`` record nothing.

Nesting (documented choice): durations are **exclusive** ("self time"). A stage nested in another is subtracted
from the outer one, so the stages of one request add up to (at most) the request's server time and the browser can
take ``network = time to headers - sum(stages)`` (core/stages.js ``requestStages``). An outer stage that had nested
children carries ``incl=<ms>`` (its inclusive time) in its desc, so both views are visible. ``add_stage`` inside an
open stage counts as a child of it (subtracted from it); exclusive time is clamped at 0.

Threads: ``wrap(fn)`` / ``submit(executor, fn, ...)`` run ``fn`` in a copy of the caller's context with a fresh
nesting stack, so stages recorded on a worker thread land in the request's recorder (the recorder is thread-safe).
A worker thread's stages are not subtracted from the caller's open stage (they may overlap with it); a caller that
waits for parallel workers should use :func:`merge` with the wall time instead.

Processes: ``capture(fn, *a, **kw)`` runs ``fn`` under a fresh recorder and returns ``(result, stages)`` (picklable:
lists of [name, dur_ms, desc]); the parent merges the per-unit stage lists with :func:`merge`. Parallel units overlap
in time, so ``merge(units, wall_ms=...)`` scales their summed durations down to the wall time of the parallel section
(desc ``"N units / W workers, busy X ms"``); sequential units are merged unscaled.

Header: :func:`server_timing` -> ``ssd_read;dur=12.4;desc="3 files 41 MB", derive;dur=38.0``; names in first-seen
order, one entry per name (durations summed, descs joined, <= 96 chars each), ASCII-only quoted strings with ``\\``
and ``"`` escaped. ``fill`` = the request's unattributed server time as ``compute;desc="other"``.
"""
from __future__ import annotations

import contextvars
import os
import threading
import time
from collections.abc import Callable, Iterable, Sequence
from typing import Any

VOCAB = ("ram_hit", "nvme_read", "ssd_read", "hdd_read", "net_read", "mmap", "decode", "compute", "derive",
         "db_query", "queue_wait", "gpu_h2d", "gpu_compute", "gpu_d2h", "encode")
STORAGE_STAGE = {"nvme": "nvme_read", "ssd": "ssd_read", "hdd": "hdd_read", "network": "net_read",
                 "unknown": "ssd_read"}   # unknown (Windows, no block-device probe): counted as a local SSD read
DESC_MAX = 96
HEADER_MAX = 4000

_perf = time.perf_counter


class Recorder:
    """Thread-safe list of (name, exclusive ms, desc) entries of one request / job."""

    __slots__ = ("_lock", "entries", "started")

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.entries: list[tuple[str, float, str | None]] = []
        self.started = _perf()

    def add(self, name: str, dur_ms: float, desc: str | None = None) -> None:
        with self._lock:
            self.entries.append((name, max(0.0, float(dur_ms)), desc))

    def extend(self, items: Iterable[Sequence[Any]]) -> None:
        with self._lock:
            for it in items:
                self.entries.append((str(it[0]), max(0.0, float(it[1])), it[2] if len(it) > 2 else None))

    def total_ms(self) -> float:
        with self._lock:
            return sum(e[1] for e in self.entries)

    def merged(self) -> list[dict]:
        """One row per name in first-seen order: {"name", "dur", "desc", "n"}."""
        with self._lock:
            items = list(self.entries)
        durs: dict[str, float] = {}
        counts: dict[str, int] = {}
        descs: dict[str, list[str]] = {}
        for name, dur, desc in items:
            durs[name] = durs.get(name, 0.0) + dur
            counts[name] = counts.get(name, 0) + 1
            ds = descs.setdefault(name, [])
            if desc and desc not in ds and len(ds) < 4:
                ds.append(desc)
        out = []
        for name, dur in durs.items():
            d = "; ".join(descs[name])
            if counts[name] > 1:
                d = (f"{counts[name]}x " + d) if d else f"{counts[name]}x"
            out.append({"name": name, "dur": dur, "desc": d, "n": counts[name]})
        return out

    def as_list(self) -> list[list[Any]]:
        with self._lock:
            return [[n, d, s] for n, d, s in self.entries]


class _Frame:
    __slots__ = ("child_ms", "desc", "name")

    def __init__(self, name: str, desc: str | None) -> None:
        self.name, self.desc, self.child_ms = name, desc, 0.0


_rec: contextvars.ContextVar[Recorder | None] = contextvars.ContextVar("gtwb_stage_recorder", default=None)
_cur: contextvars.ContextVar[_Frame | None] = contextvars.ContextVar("gtwb_stage_frame", default=None)


class _NullStage:
    """Returned when nothing records: zero work in __enter__ / __exit__."""

    __slots__ = ()
    desc = None

    def __enter__(self) -> _NullStage:
        return self

    def __exit__(self, *exc: Any) -> None:
        return None

    def __setattr__(self, k: str, v: Any) -> None:   # ``st.desc = ...`` inside a non-recording block is fine
        return None


_NULL = _NullStage()


class _Stage:
    __slots__ = ("_frame", "_rec", "_t0", "_tok")

    def __init__(self, rec: Recorder, name: str, desc: str | None) -> None:
        self._rec = rec
        self._frame = _Frame(name, desc)
        self._t0 = 0.0
        self._tok: Any = None

    @property
    def desc(self) -> str | None:
        return self._frame.desc

    @desc.setter
    def desc(self, v: str | None) -> None:
        self._frame.desc = v

    def __enter__(self) -> _Stage:
        self._tok = _cur.set(self._frame)
        self._t0 = _perf()
        return self

    def __exit__(self, *exc: Any) -> None:
        incl = (_perf() - self._t0) * 1000.0
        fr = self._frame
        try:
            _cur.reset(self._tok)
        except ValueError:            # exited in another context (generator moved between threads): best effort
            _cur.set(None)
        parent = _cur.get()
        if parent is not None:
            parent.child_ms += incl
        desc = fr.desc
        if fr.child_ms > 0.05:
            desc = f"{desc}; incl={incl:.1f}" if desc else f"incl={incl:.1f}"
        self._rec.add(fr.name, incl - fr.child_ms, desc)


def stage(name: str, desc: str | None = None) -> Any:
    """Time a block as stage ``name`` (exclusive of nested stages). Yields an object whose ``desc`` can be set."""
    rec = _rec.get()
    if rec is None:
        return _NULL
    return _Stage(rec, name, desc)


def add_stage(name: str, dur_ms: float, desc: str | None = None) -> None:
    """Record a duration measured elsewhere (GPU events, a model-server header, a pool worker). Inside an open
    stage it counts as that stage's child (subtracted from it)."""
    rec = _rec.get()
    if rec is None:
        return
    parent = _cur.get()
    if parent is not None:
        parent.child_ms += max(0.0, float(dur_ms))
    rec.add(name, dur_ms, desc)


def active() -> bool:
    return _rec.get() is not None


def current_stages() -> list[dict]:
    """The current recorder's stages merged per name ([] without a recorder)."""
    rec = _rec.get()
    return [] if rec is None else rec.merged()


def current_recorder() -> Recorder | None:
    return _rec.get()


class recording:
    """``with recording() as rec:`` install a fresh recorder (or ``rec``) for this context; restores on exit."""

    def __init__(self, rec: Recorder | None = None) -> None:
        self.rec = rec or Recorder()
        self._t1: Any = None
        self._t2: Any = None

    def __enter__(self) -> Recorder:
        self._t1 = _rec.set(self.rec)
        self._t2 = _cur.set(None)
        return self.rec

    def __exit__(self, *exc: Any) -> None:
        for var, tok in ((_cur, self._t2), (_rec, self._t1)):
            try:
                var.reset(tok)
            except ValueError:
                var.set(None)


# ------------------------------------------------------------------------------------------------ storage


_classifier: Callable[[str], str] | None = None
_volume_classes: dict[str, str] = {}
_class_lock = threading.Lock()


def set_disk_classifier(fn: Callable[[str], str] | None) -> None:
    """Install ``fn(path) -> nvme|ssd|hdd|network|unknown`` (the model server passes its file-path hardware module;
    tests pass fakes). Clears the per-volume cache."""
    global _classifier
    _classifier = fn
    with _class_lock:
        _volume_classes.clear()


def _volume(path: str) -> str:
    p = os.path.abspath(path)
    drive, _ = os.path.splitdrive(p)
    if drive:
        return drive.upper()
    best = "/"
    # cheap: the first two components identify the mount in practice (/mnt/c, /data/x, /home)
    parts = p.split("/")
    if len(parts) > 2:
        best = "/".join(parts[:3])
    return best


def disk_class(path: str) -> str:
    """nvme / ssd / hdd / network / unknown for ``path`` (cached per volume; never raises)."""
    try:
        vol = _volume(path)
    except (OSError, ValueError, TypeError):
        return "unknown"
    hit = _volume_classes.get(vol)
    if hit is not None:
        return hit
    cls = "unknown"
    try:
        fn = _classifier
        if fn is None:   # the package's hardware layer (absent when loaded by file path: model server)
            from .hardware import disk_class as hw_disk_class
            fn = hw_disk_class
        cls = str(fn(path) or "unknown").lower()
    except Exception:
        cls = "unknown"
    if cls not in STORAGE_STAGE:
        cls = "unknown"
    with _class_lock:
        if len(_volume_classes) < 256:
            _volume_classes[vol] = cls
    return cls


def storage_stage_name(path: str) -> str:
    return STORAGE_STAGE[disk_class(path)]


def storage_stage(path: str, desc: str | None = None, *, mmap: bool = False) -> Any:
    """``with storage_stage(path, desc):`` a read from ``path`` timed as nvme_read / ssd_read / hdd_read / net_read
    (``mmap=True``: as ``mmap``). The disk class lookup is skipped when nothing records."""
    rec = _rec.get()
    if rec is None:
        return _NULL
    return _Stage(rec, "mmap" if mmap else storage_stage_name(path), desc)


# ------------------------------------------------------------------------------------------------ threads / processes


def wrap(fn: Callable[..., Any]) -> Callable[..., Any]:
    """``fn`` bound to a copy of the caller's context (recorder included, fresh nesting stack): for thread pools."""
    ctx = contextvars.copy_context()

    def run(*a: Any, **kw: Any) -> Any:
        def inner() -> Any:
            _cur.set(None)
            return fn(*a, **kw)
        return ctx.copy().run(inner)

    return run


def submit(executor: Any, fn: Callable[..., Any], *a: Any, **kw: Any) -> Any:
    """``executor.submit`` with the caller's recorder propagated (thread pools only)."""
    return executor.submit(wrap(fn), *a, **kw)


def capture(fn: Callable[..., Any], *a: Any, **kw: Any) -> tuple[Any, list[list[Any]]]:
    """Run ``fn`` under a fresh recorder: ``(result, [[name, dur_ms, desc], ...])`` (process-pool work units)."""
    with recording() as rec:
        res = fn(*a, **kw)
    return res, rec.as_list()


def merge(units: Iterable[Sequence[Sequence[Any]]], *, wall_ms: float | None = None, workers: int = 1,
          label: str = "") -> list[list[Any]]:
    """Merge per-unit stage lists into the current recorder (and return the merged rows).

    ``wall_ms`` given and the summed unit time larger: durations are scaled to the wall time (parallel units
    overlap); descs say how many units / workers and the busy time. Rows count as children of an open stage."""
    per: dict[str, float] = {}
    descs: dict[str, list[str]] = {}
    n = 0
    for unit in units:
        n += 1
        for it in unit:
            name, dur = str(it[0]), max(0.0, float(it[1]))
            per[name] = per.get(name, 0.0) + dur
            d = it[2] if len(it) > 2 else None
            if d and len(descs.setdefault(name, [])) < 2 and d not in descs[name]:
                descs[name].append(d)
    busy = sum(per.values())
    scale = 1.0
    if wall_ms is not None and busy > wall_ms > 0:
        scale = wall_ms / busy
    rows: list[list[Any]] = []
    for name, dur in per.items():
        bits = []
        if label:
            bits.append(label)
        if workers > 1 or scale < 1.0:
            bits.append(f"{n} units / {workers} workers, busy {dur:.0f} ms")
        bits.extend(descs.get(name, []))
        desc = "; ".join(bits) or None
        add_stage(name, dur * scale, desc)
        rows.append([name, dur * scale, desc])
    return rows


# ------------------------------------------------------------------------------------------------ header


def _clean(desc: str) -> str:
    s = "".join(ch if 32 <= ord(ch) < 127 else "?" for ch in str(desc))
    if len(s) > DESC_MAX:
        s = s[: DESC_MAX - 3] + "..."
    return s.replace("\\", "\\\\").replace('"', '\\"')


def _name(n: str) -> str:
    s = "".join(ch for ch in str(n) if ch.isalnum() or ch in "_.-")
    return s or "other"


def format_header(rows: Iterable[dict]) -> str:
    parts: list[str] = []
    size = 0
    for r in rows:
        p = f"{_name(r['name'])};dur={float(r.get('dur') or 0.0):.1f}"
        if r.get("desc"):
            p += f';desc="{_clean(r["desc"])}"'
        if size + len(p) + 2 > HEADER_MAX:
            break
        parts.append(p)
        size += len(p) + 2
    return ", ".join(parts)


def server_timing(rec: Recorder | None = None, *, elapsed_ms: float | None = None, fill: str | None = "compute"
                  ) -> str:
    """The ``Server-Timing`` value of ``rec`` (default: the current recorder). ``elapsed_ms``: the request's server
    time so far; the part not covered by any stage is added as ``fill`` (desc "other") so the stages add up."""
    rec = rec if rec is not None else _rec.get()
    rows = rec.merged() if rec is not None else []
    if elapsed_ms is not None and fill:
        rest = float(elapsed_ms) - sum(r["dur"] for r in rows)
        if rest >= 0.05:
            hit = next((r for r in rows if r["name"] == fill), None)
            if hit is None:
                rows.append({"name": fill, "dur": rest, "desc": "other"})
            else:
                hit["dur"] += rest
                hit["desc"] = (hit["desc"] + "; " if hit["desc"] else "") + f"other {rest:.1f}"
    return format_header(rows)


def parse_header(value: str | None) -> list[list[Any]]:
    """``Server-Timing`` -> [[name, dur_ms, desc]] (to forward a model server's stages into this request)."""
    out: list[list[Any]] = []
    if not value:
        return out
    for part in _split(value, ","):
        segs = _split(part, ";")
        name = segs[0].strip()
        if not name:
            continue
        dur, desc = 0.0, None
        for kv in segs[1:]:
            k, _, v = kv.partition("=")
            k, v = k.strip().lower(), v.strip()
            if len(v) >= 2 and v[0] == '"' and v[-1] == '"':
                v = _unescape(v[1:-1])
            if k == "dur":
                try:
                    dur = float(v)
                except ValueError:
                    dur = 0.0
            elif k == "desc":
                desc = v
        out.append([name, dur, desc])
    return out


def _split(s: str, sep: str) -> list[str]:
    out, cur, q, i = [], [], False, 0
    while i < len(s):
        ch = s[i]
        if ch == "\\" and q and i + 1 < len(s):
            cur.append(s[i:i + 2])
            i += 2
            continue
        if ch == '"':
            q = not q
        if ch == sep and not q:
            out.append("".join(cur))
            cur = []
        else:
            cur.append(ch)
        i += 1
    out.append("".join(cur))
    return out


def _unescape(s: str) -> str:
    out, i = [], 0
    while i < len(s):
        if s[i] == "\\" and i + 1 < len(s):
            out.append(s[i + 1])
            i += 2
        else:
            out.append(s[i])
            i += 1
    return "".join(out)


__all__ = ["STORAGE_STAGE", "VOCAB", "Recorder", "active", "add_stage", "capture", "current_recorder",
           "current_stages", "disk_class", "format_header", "merge", "parse_header", "recording", "server_timing",
           "set_disk_classifier", "stage", "storage_stage", "storage_stage_name", "submit", "wrap"]
