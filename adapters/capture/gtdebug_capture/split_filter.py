"""Evaluate only chosen Loomy splits: ``--split_sha <sha>[,<sha>...]`` (like the Loomy browser's split selection),
and/or one shard of the recordings: ``--shard i/N`` (W33: N parallel captures, each reads only its own recordings).

In a Loomy dataset index every recording has a ``split_hash`` (the "split SHA" of exports and CLIFF). The model's
data pipeline already lets each task iterator name a *recording filter* (``TaskIteratorConfig.recording_filter_*``,
called by ``xtorch_common.datasets.loomy.multimodal_dataset`` with the iterator's recordings table). ``install()``
points every iterator of the built config at a filter of this module, which

1. runs the iterator's own filter first (e.g. the GT config's manual / auto label rules stay in force), then
2. keeps only the recordings whose ``split_hash`` is one of the requested SHAs (full SHA or a unique prefix of at
   least 7 characters, like git).

The SHAs and the original filters travel in environment variables, so DataLoader worker processes (fork or spawn)
apply the same filter. Nothing in the reference is changed; the composed config written to ``_env`` shows the swap.
"""
from __future__ import annotations

import dataclasses
import importlib
import inspect
import json
import os
import re
from typing import Any

ENV_SHAS = "GTDEBUG_SPLIT_SHAS"
ENV_CHAIN = "GTDEBUG_SPLIT_FILTER_CHAIN"
ENV_SHARD = "GTDEBUG_SHARD"
ENV_MAP_DIR = "GTDEBUG_SPLIT_MAP_DIR"         # where the filter notes name / recording_id -> split_hash of the recordings it keeps
MAP_MAX_ROWS = 50_000
FUNC_PREFIX = "keep_split_shas_"
MODULE = __name__
SHA_RE = re.compile(r"^[0-9A-Za-z_-]{7,128}$")


def parse_shas(value: str | list[str] | None) -> list[str]:
    """``"a1b2c3d,e4f5..."`` or repeated values -> unique SHAs (order kept); raises ValueError on bad input."""
    items: list[str] = []
    for v in ([value] if isinstance(value, str) else (value or [])):
        items += [s.strip() for s in str(v).replace(";", ",").replace(" ", ",").split(",") if s.strip()]
    out: list[str] = []
    for s in items:
        if not SHA_RE.match(s):
            raise ValueError(f"not a split SHA: {s!r} (7-128 letters, digits, - or _)")
        if s not in out:
            out.append(s)
    return out


def parse_shard(value: str | None) -> tuple[int, int] | None:
    """``"i/N"`` (0 <= i < N) -> (i, N); None / "" -> None; raises ValueError on bad input."""
    if not value:
        return None
    a, sep, b = str(value).partition("/")
    if not sep or not a.strip().isdigit() or not b.strip().isdigit():
        raise ValueError(f"--shard: expected i/N, got {value!r}")
    i, n = int(a), int(b)
    if n < 1 or not 0 <= i < n:
        raise ValueError(f"--shard: need 0 <= i < N, got {value!r}")
    return (i, n) if n > 1 else None


def shard_of(name: Any, n: int) -> int:
    """Stable shard of a recording (CRC32 of its name): the same recording always lands in the same shard."""
    import zlib

    return zlib.crc32(str(name or "").encode("utf-8")) % n


def keep_shard(recordings: Any, shard: tuple[int, int]) -> Any:
    if len(recordings) == 0:
        return recordings
    col = "name" if "name" in recordings.columns else ("recording_id" if "recording_id" in recordings.columns else None)
    if col is None:
        raise RuntimeError("--shard: the Loomy recordings table has no name / recording_id column")
    i, n = shard
    return recordings[recordings[col].map(lambda v: shard_of(v, n) == i).astype(bool)]


def matches(split_hash: Any, shas: list[str]) -> bool:
    """A recording's split_hash matches a requested SHA exactly or by prefix (>= 7 characters)."""
    h = str(split_hash or "")
    return bool(h) and any(h == s or h.startswith(s) for s in shas)


def keep(recordings: Any, shas: list[str]) -> Any:
    """Rows of a pandas recordings table whose ``split_hash`` matches (the table is returned unchanged if empty)."""
    if len(recordings) == 0:
        return recordings
    if "split_hash" not in recordings.columns:
        raise RuntimeError("--split_sha: the Loomy recordings table has no split_hash column")
    mask = recordings["split_hash"].map(lambda h: matches(h, shas))
    return recordings[mask.astype(bool)]


def _call_original(spec: list[str] | None, recordings: Any, kwargs: dict[str, Any]) -> Any:
    if not spec or not spec[1]:
        return recordings
    mod = importlib.import_module(spec[0])
    fn = getattr(mod, spec[1])
    params = inspect.signature(fn).parameters
    return fn(recordings, **{k: v for k, v in kwargs.items() if k in params})


def _make_filter(key: str):
    def keep_split_shas(recordings_subset: Any, *, task_name: Any = None, usage: Any = None) -> Any:
        chain = json.loads(os.environ.get(ENV_CHAIN) or "{}")
        shas = parse_shas(os.environ.get(ENV_SHAS) or "")
        shard = parse_shard(os.environ.get(ENV_SHARD) or "")
        before = len(recordings_subset)
        out = _call_original(chain.get(key), recordings_subset, {"task_name": task_name, "usage": usage})
        mid = len(out)
        steps = [f"{before} recordings", f"{mid} after the config's own filter"]
        if shas:
            out = keep(out, shas)
            steps.append(f"{len(out)} in split SHA(s) {','.join(shas)}")
        if shard:
            out = keep_shard(out, shard)
            steps.append(f"{len(out)} in shard {shard[0]}/{shard[1]}")
        print(f"[capture split-filter] iterator {key}: " + " -> ".join(steps), flush=True)
        record(out, key)
        return out
    keep_split_shas.__name__ = FUNC_PREFIX + key
    return keep_split_shas


def record(recordings: Any, key: str) -> None:
    """Note name / recording_id -> split_hash of the kept recordings in ``$GTDEBUG_SPLIT_MAP_DIR`` (one file per process and
    iterator), so the bundle can say which split SHA each sequence came from. Best effort: never changes or fails the filter."""
    d = os.environ.get(ENV_MAP_DIR) or ""
    if not d:
        return
    try:
        cols = [c for c in ("name", "recording_id", "split_hash") if c in getattr(recordings, "columns", ())]
        if "split_hash" not in cols or len(cols) < 2:
            return
        vals = {c: list(recordings[c])[:MAP_MAX_ROWS] for c in cols}
        rows = [{c: str(vals[c][i]) for c in cols} for i in range(len(vals["split_hash"]))]
        os.makedirs(d, exist_ok=True)
        tmp = os.path.join(d, f"map_{os.getpid()}_{key}.json.tmp")
        with open(tmp, "w", encoding="utf-8") as fh:
            json.dump(rows, fh)
        os.replace(tmp, tmp[:-4])
    except Exception as e:      # a note only: the data pipeline must never fail because of it
        print(f"[capture split-filter] could not note the split SHAs: {type(e).__name__}: {e}", flush=True)


def load_map(d: str | os.PathLike) -> dict[str, str]:
    """name / recording_id -> split_hash from the files :func:`record` wrote ({} when there are none)."""
    out: dict[str, str] = {}
    try:
        names = sorted(os.listdir(d))
    except OSError:
        return out
    for n in names:
        if not (n.startswith("map_") and n.endswith(".json")):
            continue
        try:
            with open(os.path.join(d, n), encoding="utf-8") as fh:
                rows = json.load(fh)
        except (OSError, ValueError):
            continue
        for r in rows if isinstance(rows, list) else []:
            h = str(r.get("split_hash") or "") if isinstance(r, dict) else ""
            if not SHA_RE.match(h):
                continue
            for k in ("name", "recording_id"):
                if r.get(k):
                    out.setdefault(str(r[k]), h)
    return out


def split_of(seq_name: str, mapping: dict[str, str]) -> str:
    """The split SHA of a sequence: its name is a recording name / id, or starts with one (``<recording>_<suffix>``); '' if unknown."""
    if not seq_name or not mapping:
        return ""
    if seq_name in mapping:
        return mapping[seq_name]
    best = ""
    for k in mapping:
        if len(k) >= 7 and seq_name.startswith(k) and len(k) > len(best):
            best = k
    return mapping[best] if best else ""


def __getattr__(name: str) -> Any:
    """``keep_split_shas_<n>``: the filter for iterator number n (looked up by name by the Loomy dataset)."""
    if name.startswith(FUNC_PREFIX) and name[len(FUNC_PREFIX):].isdigit():
        return _make_filter(name[len(FUNC_PREFIX):])
    raise AttributeError(name)


def install(config: Any, shas: list[str], shard: tuple[int, int] | None = None, map_dir: str = "") -> str:
    """Point every task iterator of ``config.loomy_data_config`` at the split / shard filter; returns a note. ``map_dir``: also note
    the split SHA of every kept recording there (:func:`record`). With no SHA and no shard the filter only notes (keeps everything);
    a config without iterators then gets no filter and '' is returned."""
    ldc = getattr(config, "loomy_data_config", None)
    iters = getattr(ldc, "iterator_configs", None) if ldc is not None else None
    if not iters:
        if not shas and not shard:
            return ""
        raise SystemExit("--split_sha: this config has no loomy_data_config.iterator_configs to filter")
    chain: dict[str, list[str]] = {}
    for i, name in enumerate(list(iters)):
        cfg = iters[name]
        orig_mod = cfg.get("recording_filter_module_name", "") if isinstance(cfg, dict) else \
            getattr(cfg, "recording_filter_module_name", "")
        orig_fn = cfg.get("recording_filter_function_name", "") if isinstance(cfg, dict) else \
            getattr(cfg, "recording_filter_function_name", "")
        chain[str(i)] = [orig_mod or "", orig_fn or ""]
        new = {"recording_filter_module_name": MODULE, "recording_filter_function_name": f"{FUNC_PREFIX}{i}"}
        if isinstance(cfg, dict):
            cfg.update(new)
        elif dataclasses.is_dataclass(cfg) and not isinstance(cfg, type):
            try:
                for k, v in new.items():
                    setattr(cfg, k, v)
            except dataclasses.FrozenInstanceError:
                iters[name] = dataclasses.replace(cfg, **new)
        else:
            for k, v in new.items():
                setattr(cfg, k, v)
    os.environ[ENV_SHAS] = ",".join(shas)
    os.environ[ENV_SHARD] = f"{shard[0]}/{shard[1]}" if shard else ""
    os.environ[ENV_CHAIN] = json.dumps(chain)
    os.environ[ENV_MAP_DIR] = str(map_dir or "")
    kept = ", ".join(f"{n}: {c[1] or 'no filter'}" for n, c in zip(iters, chain.values(), strict=True))
    what = " and ".join(x for x in (f"split SHA {','.join(shas)}" if shas else "",
                                     f"shard {shard[0]}/{shard[1]}" if shard else "") if x) or "notes the split SHA of each recording only"
    return f"recording filter ({what}) on {len(chain)} iterator(s) (own filters kept: {kept})"
