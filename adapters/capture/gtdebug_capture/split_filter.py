"""Evaluate only chosen Loomy splits: ``--split_sha <sha>[,<sha>...]`` (like the Loomy browser's split selection).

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
        before = len(recordings_subset)
        out = _call_original(chain.get(key), recordings_subset, {"task_name": task_name, "usage": usage})
        mid = len(out)
        out = keep(out, shas) if shas else out
        print(f"[capture split-filter] iterator {key}: {before} recordings -> {mid} after the config's own filter -> "
              f"{len(out)} in split SHA(s) {','.join(shas)}", flush=True)
        return out
    keep_split_shas.__name__ = FUNC_PREFIX + key
    return keep_split_shas


def __getattr__(name: str) -> Any:
    """``keep_split_shas_<n>``: the filter for iterator number n (looked up by name by the Loomy dataset)."""
    if name.startswith(FUNC_PREFIX) and name[len(FUNC_PREFIX):].isdigit():
        return _make_filter(name[len(FUNC_PREFIX):])
    raise AttributeError(name)


def install(config: Any, shas: list[str]) -> str:
    """Point every task iterator of ``config.loomy_data_config`` at the split filter; returns a note for the bundle."""
    ldc = getattr(config, "loomy_data_config", None)
    iters = getattr(ldc, "iterator_configs", None) if ldc is not None else None
    if not iters:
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
    os.environ[ENV_CHAIN] = json.dumps(chain)
    kept = ", ".join(f"{n}: {c[1] or 'no filter'}" for n, c in zip(iters, chain.values(), strict=True))
    return f"split SHA filter {','.join(shas)} on {len(chain)} iterator(s) (own filters kept: {kept})"
