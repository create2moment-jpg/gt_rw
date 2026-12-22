"""Bounded folder sizes and the split of a bundle into parts. Never follows a symlink; stops at a deadline (``complete`` False)."""
from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass

PARTS = ("tensors", "sensor_points", "patches", "images", "frames", "manifest", "recorder", "other")
HEAVY = ("tensors", "sensor_points", "patches", "images")          # what slim removes (all of them live in tensors/ and images/)
RECORDER_FILES = {"events.jsonl", "frames.jsonl", "progress.json"}
CKPT_EXT = (".ckpt", ".pt", ".pth", ".safetensors")
IDX_SAMPLE = 6


REPARSE_POINT = 0x400


def is_link_stat(st: os.stat_result) -> bool:
    """A symlink or a Windows junction / other reparse point (never followed)."""
    import stat
    return stat.S_ISLNK(st.st_mode) or bool(getattr(st, "st_file_attributes", 0) & REPARSE_POINT)


def is_link_entry(e: os.DirEntry) -> bool:
    try:
        return e.is_symlink() or e.is_junction() or is_link_stat(e.stat(follow_symlinks=False))
    except OSError:
        return True


def same_folder(a: str, b: str) -> bool:
    return os.path.basename(a).lower() == os.path.basename(b).lower() and os.path.normcase(os.path.realpath(a)) == os.path.normcase(os.path.realpath(b))


@dataclass
class Walk:
    bytes: int = 0
    files: int = 0
    complete: bool = True


def walk_size(path: str, deadline: float | None = None, max_depth: int = 64, skip: str = "") -> Walk:
    """Sum of the file sizes below ``path`` (links counted as links, not followed). ``skip``: a folder below it that is measured elsewhere
    (its real path)."""
    w = Walk()
    stack = [(path, 0)]
    while stack:
        cur, depth = stack.pop()
        if deadline is not None and time.monotonic() > deadline:
            w.complete = False
            return w
        try:
            it = os.scandir(cur)
        except OSError:
            continue
        with it:
            for e in it:
                try:
                    if is_link_entry(e):
                        w.bytes += e.stat(follow_symlinks=False).st_size
                        w.files += 1
                    elif e.is_dir(follow_symlinks=False):
                        if depth < max_depth and not (skip and same_folder(e.path, skip)):
                            stack.append((e.path, depth + 1))
                    else:
                        w.bytes += e.stat(follow_symlinks=False).st_size
                        w.files += 1
                except OSError:
                    continue
    return w


def _tensor_split(tdir: str, deadline: float | None) -> tuple[dict[str, int], bool, int]:
    """Bytes of the tensors folder split into tensors / sensor_points / patches. The .bin bytes are split by the share of a few sampled
    index files (an estimate: the index lists every tensor with its byte count)."""
    bins = idx_bytes = nfiles = 0
    idx_paths: list[str] = []
    complete = True
    stack = [tdir]
    while stack:
        cur = stack.pop()
        if deadline is not None and time.monotonic() > deadline:
            complete = False
            break
        try:
            it = os.scandir(cur)
        except OSError:
            continue
        with it:
            for e in it:
                nfiles += 1
                try:
                    if is_link_entry(e):
                        bins += e.stat(follow_symlinks=False).st_size
                    elif e.is_dir(follow_symlinks=False):
                        stack.append(e.path)
                    elif e.name.endswith(".idx.json"):
                        idx_bytes += e.stat(follow_symlinks=False).st_size
                        idx_paths.append(e.path)
                    else:
                        bins += e.stat(follow_symlinks=False).st_size
                except OSError:
                    continue
    names: dict[str, int] = {}
    if idx_paths:
        idx_paths.sort()
        step = max(1, len(idx_paths) // IDX_SAMPLE)
        for p in idx_paths[::step][:IDX_SAMPLE]:
            try:
                with open(p, encoding="utf-8") as fh:
                    doc = json.load(fh)
                for n, t in (doc.get("tensors") or {}).items():
                    names[n] = names.get(n, 0) + int(t.get("nbytes") or 0)
            except (OSError, ValueError, AttributeError, TypeError):
                continue
    total = sum(names.values())
    pts = sum(v for n, v in names.items() if ".points" in n)
    pat = sum(v for n, v in names.items() if n.startswith("p."))
    if total <= 0:
        return {"tensors": bins + idx_bytes, "sensor_points": 0, "patches": 0}, complete, nfiles
    sp, pa = int(bins * pts / total), int(bins * pat / total)
    return {"tensors": bins - sp - pa + idx_bytes, "sensor_points": sp, "patches": pa}, complete, nfiles


def run_parts(path: str, deadline: float | None = None) -> tuple[dict[str, int], int, bool]:
    """(bytes per part, file count, complete) of one run folder."""
    parts = dict.fromkeys(PARTS, 0)
    files = 0
    complete = True
    try:
        entries = list(os.scandir(path))
    except OSError:
        return parts, 0, False
    for e in entries:
        try:
            if is_link_entry(e) or not e.is_dir(follow_symlinks=False):
                size = e.stat(follow_symlinks=False).st_size
                files += 1
                key = "manifest" if e.name == "manifest.json" else "recorder" if e.name in RECORDER_FILES else "other"
                parts[key] += size
            elif e.name == "tensors" or e.name.startswith("tensors.__slim_"):
                split, ok, n = _tensor_split(e.path, deadline)
                for k, v in split.items():
                    parts[k] += v
                complete = complete and ok
                files += n
            else:
                w = walk_size(e.path, deadline)
                files += w.files
                complete = complete and w.complete
                key = "images" if e.name.startswith("images.__slim_") else {"images": "images", "frames": "frames", "recorder": "recorder"}.get(e.name, "other")
                parts[key] += w.bytes
        except OSError:
            continue
    return parts, files, complete


def checkpoint_files(root: str, deadline: float | None = None, max_depth: int = 4, max_files: int = 20000) -> dict:
    """Read-only: weight files below a checkpoint folder (extension list, bounded depth, entries and time)."""
    out = {"path": root, "exists": os.path.isdir(root), "bytes": 0, "files": 0, "complete": True}
    if not out["exists"]:
        return out
    seen = 0
    stack = [(root, 0)]
    while stack:
        cur, depth = stack.pop()
        if (deadline is not None and time.monotonic() > deadline) or seen > max_files:
            out["complete"] = False
            break
        try:
            it = os.scandir(cur)
        except OSError:
            continue
        with it:
            for e in it:
                seen += 1
                try:
                    if is_link_entry(e):
                        continue
                    if e.is_dir(follow_symlinks=False):
                        if depth < max_depth:
                            stack.append((e.path, depth + 1))
                    elif e.name.lower().endswith(CKPT_EXT):
                        out["bytes"] += e.stat(follow_symlinks=False).st_size
                        out["files"] += 1
                except OSError:
                    continue
    return out
