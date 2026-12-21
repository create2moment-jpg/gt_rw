"""How many captures run at once on one GPU (``--parallel auto``, owner request 2026-12-04) and merging their parts.

The reference evaluates a temporal model with ``batch_size_val`` sequences side by side (GT configs: 8). The capture
and its hooks are written for one frame per forward (one temporal memory slot), so the same parallelism comes from
``batch_size_val`` capture processes, each on its own shard of the recordings (``run_parallel``). ``auto`` takes the
config's eval batch as the target and lowers it to what the machine holds:

* free GPU memory (``nvidia-smi``) / VRAM per capture (default 3 GB; ~1-2 GB measured for 1v5r on the A6000),
* available RAM (``/proc/meminfo`` MemAvailable) / RAM per capture (default 6 GB: model + Loomy data pipeline),
* the number of sequences asked for (``--sequences K``: no more processes than sequences),
* 16.

After the processes finish, ``merge_parts`` joins the part bundles ``<run>_p0 .. _pN-1`` into one bundle ``<run>``
(frames / tensors / images / head_inputs per sequence are moved, not copied; manifests are combined), so a parallel
run looks like one run in the workbench. Stdlib only (tests run without torch).
"""
from __future__ import annotations

import contextlib
import json
import os
import shutil
import subprocess
from pathlib import Path
from typing import Any

from . import radar_frames, radar_point_filter

MAX_PARALLEL = 16
MIN_SEQ_PER_CAPTURE = 4   # fewer sequences per process: sharding gains little and a shard may hold none
VRAM_PER_CAPTURE_MB = 3000
RAM_PER_CAPTURE_MB = 6000
SEQ_DIRS = ("frames", "tensors", "images", "head_inputs")


def auto_parallel(config_batch: int | None, *, sequences: int | None = None, free_vram_mb: float | None = None,
                  vram_per_mb: float = VRAM_PER_CAPTURE_MB, avail_ram_mb: float | None = None,
                  ram_per_mb: float = RAM_PER_CAPTURE_MB, max_n: int = MAX_PARALLEL) -> tuple[int, list[str]]:
    """(number of captures, reasons). Unknown machine values do not limit; at least 1."""
    why: list[str] = []
    n = int(config_batch) if config_batch and config_batch > 0 else 1
    why.append(f"config eval batch_size_val = {config_batch}" if config_batch else "config eval batch unknown: 1")
    if n > max_n:
        n = max_n
        why.append(f"capped at {max_n}")
    if free_vram_mb is not None and vram_per_mb > 0:
        fit = max(1, int(free_vram_mb // vram_per_mb))
        if fit < n:
            n = fit
            why.append(f"free GPU memory {free_vram_mb:.0f} MB / {vram_per_mb:.0f} MB per capture -> {fit}")
    if avail_ram_mb is not None and ram_per_mb > 0:
        fit = max(1, int(avail_ram_mb // ram_per_mb))
        if fit < n:
            n = fit
            why.append(f"available RAM {avail_ram_mb:.0f} MB / {ram_per_mb:.0f} MB per capture -> {fit}")
    if sequences is not None and sequences > 0:
        fit = max(1, sequences // MIN_SEQ_PER_CAPTURE)
        if fit < n:
            n = fit
            why.append(f"{sequences} sequence(s) asked for: at least {MIN_SEQ_PER_CAPTURE} per capture"
                       + (" (one capture, no split)" if fit == 1 else ""))
    return max(1, n), why


def parse_nvidia_free(text: str) -> float | None:
    """Free MB of the first GPU from ``nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits``."""
    for line in text.splitlines():
        line = line.strip()
        if line:
            try:
                return float(line.split(",")[0])
            except ValueError:
                return None
    return None


def parse_meminfo(text: str) -> float | None:
    """MemAvailable in MB from /proc/meminfo."""
    for line in text.splitlines():
        if line.startswith("MemAvailable:"):
            parts = line.split()
            with contextlib.suppress(IndexError, ValueError):
                return float(parts[1]) / 1024.0
    return None


def machine_free() -> tuple[float | None, float | None]:
    """(free VRAM MB of the first visible GPU, available RAM MB); None when unknown."""
    vram = None
    exe = shutil.which("nvidia-smi")
    if exe:
        dev = (os.environ.get("CUDA_VISIBLE_DEVICES") or "").split(",")[0].strip()
        cmd = [exe, "--query-gpu=memory.free", "--format=csv,noheader,nounits"]
        if dev.isdigit():
            cmd.insert(1, f"--id={dev}")
        with contextlib.suppress(OSError, subprocess.SubprocessError):
            vram = parse_nvidia_free(subprocess.run(cmd, capture_output=True, text=True, timeout=10).stdout)
    ram = None
    with contextlib.suppress(OSError), open("/proc/meminfo", encoding="ascii") as fh:
        ram = parse_meminfo(fh.read())
    return vram, ram


# ------------------------------------------------------------------------------------------------ merging
def _read_json(p: Path) -> Any:
    with open(p, encoding="utf-8") as fh:
        return json.load(fh)


def _write_json(p: Path, obj: Any) -> None:
    tmp = p.with_name(p.name + ".part")
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(obj, fh, indent=1)
    os.replace(tmp, p)


def _rename_in_frames(frames_dir: Path, old: str, new: str) -> None:
    """A sequence id changed while merging: its frame JSONs name it (seq_id) and point into its folders."""
    if not frames_dir.is_dir():
        return
    for f in frames_dir.glob("*.json"):
        rec = _read_json(f)
        rec["seq_id"] = new
        if isinstance(rec.get("tensors"), str):
            rec["tensors"] = rec["tensors"].replace(f"tensors/{old}/", f"tensors/{new}/", 1)
        for cam in rec.get("cameras") or []:
            if isinstance(cam, dict) and isinstance(cam.get("image"), str):
                cam["image"] = cam["image"].replace(f"images/{old}/", f"images/{new}/", 1)
        _write_json(f, rec)


def take_profile(part: Path, dest: Path, label: int, state: str | None = None) -> None:
    """Move a part's ``profile/`` (raw perf records, if the part profiled) to ``dest/profile/parts/p<label>``. With
    ``state`` (a failed part) and no ``profile/``, a stub ``meta.json`` records that the part is missing."""
    src = part / "profile"
    if not src.is_dir() and state is None:
        return
    target = dest / "profile" / "parts" / f"p{label}"
    target.parent.mkdir(parents=True, exist_ok=True)
    if src.is_dir():
        os.replace(src, target)
    elif state is not None:
        target.mkdir(exist_ok=True)
        _write_json(target / "meta.json", {"schema": "gtdebug.perf.raw", "schema_version": "1.0.0", "part": f"p{label}",
                                           "state": state, "notes": [f"part {part.name} left no profile"]})


def merge_parts(parts: list[Path], dest: Path, run_id: str, *, remove_parts: bool = True,
                labels: list[int] | None = None) -> dict:
    """Join part bundles into ``dest`` (one manifest, sequences of all parts). Returns a summary.

    Sequence ids are unique per part (shards split by recording); a clash gets the suffix ``_p<i>``. Notes are
    prefixed ``[p<i>]``. A part without manifest.json (a process that failed before writing) is skipped and named
    in the summary. ``dest`` must not exist yet. A part's ``profile/`` (perf raw records) moves to
    ``dest/profile/parts/p<label>``; ``labels`` (default the positions in ``parts``) are the parts' shard numbers."""
    if dest.exists():
        raise FileExistsError(f"{dest} exists; not merging into it")
    found = [(i, p) for i, p in enumerate(parts) if (p / "manifest.json").is_file()]
    missing = [str(p) for p in parts if not (p / "manifest.json").is_file()]
    if not found:
        raise FileNotFoundError("no part has a manifest.json")
    why = radar_frames.meta_problem([(_read_json(p / "manifest.json").get("source") or {}).get("radar_accumulation")
                                     for _i, p in found])
    if why:   # parts of one run must have run the same model setting; a mixed run would be labelled wrongly
        raise ValueError(f"not merging: {why}")
    try:   # the radar point filter (decision 0012): same rules in every part, counts summed
        pfilter = radar_point_filter.merge([(_read_json(p / "manifest.json").get("source") or {}).get("radar_point_filter")
                                            for _i, p in found])
    except ValueError as e:
        raise ValueError(f"not merging: {e}") from e
    dest.mkdir(parents=True)
    base = _read_json(found[0][1] / "manifest.json")
    seqs: list[dict] = []
    notes: list[dict] = []          # model.notes: schema objects {id, level, text}, kept once
    seen_notes: set[tuple] = set()
    free: list[str] = []            # source.notes: the parts' free text, prefixed [p<i>]
    taken: set[str] = set()
    states = []
    shards = []
    for pos, p in found:
        i = labels[pos] if labels else pos   # one label per part everywhere: its shard number (p<i>)
        m = _read_json(p / "manifest.json")
        src = m.get("source") or {}
        shards.append({"part": i, "run_id": m.get("run_id"), "shard": src.get("shard"),
                       "sequences": len(m.get("sequences") or [])})
        for n in (m.get("model") or {}).get("notes") or []:
            obj = n if isinstance(n, dict) else {"id": f"p{i}", "level": "info", "text": str(n)}
            key = (obj.get("id"), obj.get("text"))
            if key not in seen_notes:
                seen_notes.add(key)
                notes.append(obj)
        for line in str(src.get("notes") or "").splitlines():
            if line.strip():
                free.append(f"[p{i}] {line}")
        with contextlib.suppress(OSError, ValueError):
            states.append((_read_json(p / "progress.json") or {}).get("state"))
        for s in m.get("sequences") or []:
            old = s["id"]
            new = old if old not in taken else f"{old}_p{i}"
            taken.add(new)
            for sub in SEQ_DIRS:
                d = p / sub / old
                if d.is_dir():
                    (dest / sub).mkdir(exist_ok=True)
                    os.replace(d, dest / sub / new)
            if new != old:
                _rename_in_frames(dest / "frames" / new, old, new)
            seqs.append(dict(s, id=new))
        hi = p / "head_inputs" / "head_inputs.json"
        if hi.is_file():
            (dest / "head_inputs").mkdir(exist_ok=True)
            hm = _read_json(hi)
            dst = dest / "head_inputs" / "head_inputs.json"
            if dst.is_file():
                prev = _read_json(dst)
                prev["frames"] = int(prev.get("frames", 0)) + int(hm.get("frames", 0))
                prev["bytes"] = int(prev.get("bytes", 0)) + int(hm.get("bytes", 0))
                hm = prev
            _write_json(dst, hm)
        env = p / "_env"
        if env.is_dir():
            (dest / "_env").mkdir(exist_ok=True)
            os.replace(env, dest / "_env" / f"p{i}")
        take_profile(p, dest, i)
        ev = p / "events.jsonl"
        if ev.is_file():
            with open(ev, "rb") as fi, open(dest / "events.jsonl", "ab") as fo:
                shutil.copyfileobj(fi, fo)
    model = dict(base.get("model") or {})
    classes = max(((_read_json(p / "manifest.json").get("model") or {}).get("classes") or [] for _i, p in found),
                  key=len)
    model["classes"] = classes
    model["notes"] = [{"id": "PARALLEL", "level": "info",
                       "text": f"Merged from {len(found)} parallel captures (one share of the recordings each)."}, *notes]
    source = dict(base.get("source") or {}, shard=None, parallel={"parts": shards, "missing": missing},
                  notes="\n".join([f"merged from {len(found)} parallel captures", *free]))
    if pfilter is not None:
        source["radar_point_filter"] = pfilter
    manifest = dict(base, run_id=run_id, model=model, source=source, sequences=seqs)
    if manifest.pop("reference_metrics", None) is not None:   # one part's numbers are not the run's (25_eval_capture.sh runs it alone)
        model["notes"].append({"id": "REFERENCE-METRICS", "level": "warning",
                               "text": "reference metrics of the parts were dropped: they cover one share of the sequences"})
    _write_json(dest / "manifest.json", manifest)
    state = "failed" if missing or any(s == "failed" for s in states) else "finished"
    frames = sum(len(s.get("frames") or []) for s in seqs)
    _write_json(dest / "progress.json", {"state": state, "frames_written": frames, "merged_parts": len(found)})
    if remove_parts:
        for _i, p in found:
            shutil.rmtree(p, ignore_errors=True)
    return {"run_dir": str(dest), "parts": len(found), "missing": missing, "sequences": len(seqs), "frames": frames,
            "state": state}
