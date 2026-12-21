"""Exact diff of two gtdebug bundles: the bit-identity gate for capture changes (roadmap card P0.4).

    python tools/dev/bundle_diff.py A B [--max N] [--json PATH] [--ignore-field [FILEGLOB:]DOTTED]...

Two captures of the same synthetic CPU run must be identical except for the fields in ``VOLATILE``. Compared:
the file set, ``manifest.json``, every frame JSON (deep structural compare, floats by their IEEE-754 bits), every
tensor blob byte for byte and its ``.idx.json`` (dtype, shape, offsets), images and every other file by sha256
(other ``.json`` / ``.jsonl`` files are compared structurally). This is NOT ``gtdebug_capture.compare_bundles``
(detections within tolerances, for the GPU comparison): nothing here is tolerant.

Exit codes: 0 identical, 1 different, 2 usage or I/O error (missing directory, unreadable JSON).
Stdlib only.
"""
from __future__ import annotations

import argparse
import fnmatch
import hashlib
import json
import math
import os
import re
import struct
import sys
from collections.abc import Iterable, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

KINDS = ("files", "manifest", "frame", "tensor", "image", "other")
_CHUNK = 1 << 20


@dataclass(frozen=True)
class Volatile:
    """A field (or whole file) that legitimately differs between two identical captures.

    ``file``: glob on the bundle-relative posix path. ``field``: dotted path inside the JSON (``*`` = one segment,
    a trailing ``**`` = any subtree); ``None`` means the whole file is ignored.
    """

    file: str
    field: str | None
    reason: str


# Determined empirically: the same synthetic capture written twice (BundleWriter, plain and live) and diffed with
# an empty list. Keep it as small as possible; every entry needs a reason.
VOLATILE: tuple[Volatile, ...] = (
    Volatile("manifest.json", "created", "wall-clock creation time of the writer (BundleWriter.created)"),
    Volatile("progress.json", "updated", "wall-clock time of the last progress write (live captures)"),
    Volatile("head_inputs/head_inputs.json", "updated", "wall-clock time of the last write (--save-head-inputs)"),
    Volatile("frames.jsonl", "*.t", "wall-clock time of each frame line (live captures); lines are keyed by index"),
    Volatile("profile/**", None, "perf profiler output (timings, host, pid, absolute paths) of --profile captures"),
    Volatile("_env/**", None, "isolation scratch of run_capture (caches, tmp, cwd, timing.json with wall seconds): "
                              "not capture content"),
)

# Only with --ignore-run-id: the default run id of run_capture is a start timestamp (pin --run-id to avoid this).
RUN_ID_FIELDS: tuple[Volatile, ...] = (
    Volatile("manifest.json", "run_id", "default run id is a start timestamp"),
    Volatile("progress.json", "run_id", "same default run id as the manifest"),
    Volatile("head_inputs/head_inputs.json", "run_id", "same default run id as the manifest"),
)

# Free-text fields compared line by line after dropping the lines that only carry wall-clock timing
# (run_capture appends them to manifest.source.notes). Every other note line must match exactly.
VOLATILE_LINES: tuple[tuple[str, str, re.Pattern[str], str], ...] = (
    ("manifest.json", "source.notes", re.compile(r"^frames captured: \d+ in [\d.]+s$"),
     "run_capture: frame count and wall seconds of the run"),
    ("manifest.json", "source.notes", re.compile(r"^timing summary: .*"),
     "TimingSummary.summary_text(): wall seconds, frames/s and per-stage seconds"),
)


@dataclass(frozen=True)
class Difference:
    kind: str       # one of KINDS
    path: str       # bundle-relative file, plus ``:$.json.path`` for JSON content differences
    detail: str


class BundleDiffError(Exception):
    """Usage or I/O problem (missing directory, unreadable JSON): the CLI maps it to exit code 2."""


# -- volatile matching ----------------------------------------------------------------------------------------------
def _split_pattern(dotted: str) -> list[str]:
    return [s for s in dotted.split(".") if s != ""]


def _segments_match(pattern: Sequence[str], segs: Sequence[str]) -> bool:
    for i, p in enumerate(pattern):
        if p == "**":
            return True
        if i >= len(segs) or not fnmatch.fnmatchcase(segs[i], p):
            return False
    return len(pattern) == len(segs)


def _parse_ignore(spec: str) -> tuple[str, list[str]]:
    """``[FILEGLOB:]DOTTED`` -> (file glob, segments); without a glob the field applies to every file."""
    if ":" in spec:
        file_glob, dotted = spec.rsplit(":", 1)
        return file_glob or "*", _split_pattern(dotted)
    return "*", _split_pattern(spec)


class _Rules:
    def __init__(self, extra: Iterable[str], ignore_run_id: bool = False) -> None:
        vol = (*VOLATILE, *(RUN_ID_FIELDS if ignore_run_id else ()))
        self.files: list[str] = [v.file for v in vol if v.field is None]
        self.fields: list[tuple[str, list[str]]] = [(v.file, _split_pattern(v.field)) for v in vol if v.field]
        self.fields += [_parse_ignore(s) for s in extra]

    def file_ignored(self, rel: str) -> bool:
        return any(fnmatch.fnmatchcase(rel, g) for g in self.files)

    def field_ignored(self, rel: str, segs: Sequence[str | int]) -> bool:
        keys = [str(x) for x in segs]
        return any(fnmatch.fnmatchcase(rel, g) and _segments_match(p, keys) for g, p in self.fields)

    def line_rules(self, rel: str, segs: Sequence[str | int]) -> list[re.Pattern[str]]:
        dotted = ".".join(str(x) for x in segs)
        return [rx for f, d, rx, _why in VOLATILE_LINES if f == rel and d == dotted]


# -- helpers --------------------------------------------------------------------------------------------------------
def _jpath(segs: Sequence[str | int]) -> str:
    """Path segments (``int`` = list index, ``str`` = object key) as ``$.a[3].b``."""
    return "$" + "".join(f"[{s}]" if isinstance(s, int) else f".{s}" for s in segs)


def _fmt(v: Any) -> str:
    text = repr(v)
    return text if len(text) <= 80 else text[:77] + "..."


def _bits(x: float) -> int:
    return struct.unpack("<Q", struct.pack("<d", x))[0]


def _kind_of(rel: str) -> str:
    if rel == "manifest.json":
        return "manifest"
    if rel.startswith("frames/") and rel.endswith(".json"):
        return "frame"
    if rel.startswith("tensors/"):
        return "tensor"
    if rel.startswith("images/"):
        return "image"
    return "other"


def _list_files(root: Path, rules: _Rules) -> dict[str, Path]:
    out: dict[str, Path] = {}

    def fail(err: OSError) -> None:
        raise BundleDiffError(f"cannot list {err.filename}: {err.strerror or err}")

    for dirpath, dirs, names in os.walk(root, onerror=fail, followlinks=False):
        for n in (*dirs, *names):
            p = Path(dirpath) / n
            if p.is_symlink():   # never followed: its target may be outside the bundle
                raise BundleDiffError(f"symbolic link inside a bundle: {p}")
        for n in names:
            p = Path(dirpath) / n
            rel = p.relative_to(root).as_posix()
            if not rules.file_ignored(rel):
                out[rel] = p
    return out


def _sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for chunk in iter(lambda: fh.read(_CHUNK), b""):
            h.update(chunk)
    return h.hexdigest()


def _no_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    d: dict[str, Any] = {}
    for k, v in pairs:
        if k in d:
            raise ValueError(f"duplicate key {k!r}")   # json.loads would silently keep the last one
        d[k] = v
    return d


def _load_json(p: Path, text: str | None = None) -> Any:
    try:
        return json.loads(p.read_text(encoding="utf-8") if text is None else text, object_pairs_hook=_no_duplicate_keys)
    except (OSError, ValueError) as exc:   # UnicodeDecodeError and JSONDecodeError are ValueErrors
        raise BundleDiffError(f"cannot read JSON {p}: {exc}") from exc


def _drop_lines(text: str, patterns: Sequence[re.Pattern[str]]) -> list[str]:
    return [ln for ln in text.splitlines() if not any(p.match(ln) for p in patterns)]


# -- deep structural compare ----------------------------------------------------------------------------------------
def _deep(a: Any, b: Any, segs: list[str | int], rel: str, kind: str, rules: _Rules, out: list[Difference]) -> None:
    if rules.field_ignored(rel, segs):
        return
    here = f"{rel}:{_jpath(segs)}"
    if isinstance(a, dict) and isinstance(b, dict):
        for k in a.keys() - b.keys():
            if not rules.field_ignored(rel, [*segs, k]):
                out.append(Difference(kind, f"{rel}:{_jpath([*segs, k])}", f"only in A: {_fmt(a[k])}"))
        for k in b.keys() - a.keys():
            if not rules.field_ignored(rel, [*segs, k]):
                out.append(Difference(kind, f"{rel}:{_jpath([*segs, k])}", f"only in B: {_fmt(b[k])}"))
        for k in a.keys() & b.keys():
            _deep(a[k], b[k], [*segs, k], rel, kind, rules, out)
    elif isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            out.append(Difference(kind, here, f"list length {len(a)} vs {len(b)}"))
        for i in range(min(len(a), len(b))):
            _deep(a[i], b[i], [*segs, i], rel, kind, rules, out)
    elif type(a) is not type(b):
        out.append(Difference(kind, here, f"type {type(a).__name__} vs {type(b).__name__}: {_fmt(a)} vs {_fmt(b)}"))
    elif isinstance(a, float):
        assert isinstance(b, float)
        if _bits(a) != _bits(b):   # exact: -0.0 != 0.0; NaN == NaN only with the same bit pattern
            nan = math.isnan(a) and math.isnan(b)
            out.append(Difference(kind, here, f"float {a!r} vs {b!r}" + (" (different NaN bits)" if nan else "")))
    elif a != b:
        rx = rules.line_rules(rel, segs) if isinstance(a, str) else []
        if rx and _drop_lines(a, rx) == _drop_lines(b, rx):
            return
        if rx:
            a, b = _drop_lines(a, rx), _drop_lines(b, rx)
        out.append(Difference(kind, here, f"{_fmt(a)} vs {_fmt(b)}"))


def _diff_json(rel: str, pa: Path, pb: Path, kind: str, rules: _Rules, out: list[Difference]) -> None:
    _deep(_load_json(pa), _load_json(pb), [], rel, kind, rules, out)


def _diff_jsonl(rel: str, pa: Path, pb: Path, kind: str, rules: _Rules, out: list[Difference]) -> None:
    try:
        la = pa.read_text(encoding="utf-8").splitlines()
        lb = pb.read_text(encoding="utf-8").splitlines()
    except (OSError, ValueError) as exc:
        raise BundleDiffError(f"cannot read {rel}: {exc}") from exc
    if len(la) != len(lb):
        out.append(Difference(kind, rel, f"line count {len(la)} vs {len(lb)}"))
    for i in range(min(len(la), len(lb))):
        _deep(_load_json(pa, la[i]), _load_json(pb, lb[i]), [i], rel, kind, rules, out)


# -- tensor blobs ---------------------------------------------------------------------------------------------------
def _first_mismatch(pa: Path, pb: Path) -> int | None:
    off = 0
    with open(pa, "rb") as fa, open(pb, "rb") as fb:
        while True:
            ca, cb = fa.read(_CHUNK), fb.read(_CHUNK)
            if ca != cb:
                n = min(len(ca), len(cb))
                for i in range(n):
                    if ca[i] != cb[i]:
                        return off + i
                return off + n   # one is a prefix of the other
            if not ca:
                return None
            off += len(ca)


def _tensor_at(idx_path: Path, offset: int) -> str:
    try:
        tensors = json.loads(idx_path.read_text(encoding="utf-8")).get("tensors", {})
        for name, e in tensors.items():
            if int(e["offset"]) <= offset < int(e["offset"]) + int(e["nbytes"]):
                return f" in tensor {name!r} (+{offset - int(e['offset'])})"
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        pass
    return ""


def _diff_blob(rel: str, pa: Path, pb: Path, out: list[Difference]) -> None:
    sa, sb = pa.stat().st_size, pb.stat().st_size
    off = _first_mismatch(pa, pb)
    if off is None:
        return
    where = _tensor_at(pa.with_name(pa.name[:-4] + ".idx.json"), off)
    if sa != sb:
        out.append(Difference("tensor", rel, f"size {sa} vs {sb} bytes; first difference at byte {off}{where}"))
        return
    with open(pa, "rb") as fa, open(pb, "rb") as fb:
        fa.seek(off)
        fb.seek(off)
        va, vb = fa.read(1)[0], fb.read(1)[0]
    out.append(Difference("tensor", rel, f"first differing byte at offset {off}{where}: 0x{va:02x} vs 0x{vb:02x}"))


# -- public API -----------------------------------------------------------------------------------------------------
def diff_bundles(a: Path | str, b: Path | str, ignore: Iterable[str] = (),
                 ignore_run_id: bool = False) -> list[Difference]:
    """Compare two bundle directories exactly.

    Args:
        a, b: bundle directories.
        ignore: extra ignored JSON fields, ``[FILEGLOB:]dotted.path`` (``*`` = one segment, trailing ``**`` = subtree),
            on top of ``VOLATILE``.
        ignore_run_id: also ignore ``run_id`` in the manifest and ``progress.json`` (pin ``--run-id`` instead if you can).

    Returns:
        The differences, ordered by file then path; empty when the bundles are identical.

    Raises:
        BundleDiffError: a directory is missing or a JSON file is unreadable.
    """
    ra, rb = Path(a), Path(b)
    for r in (ra, rb):
        if not r.is_dir():
            raise BundleDiffError(f"not a directory: {r}")
    rules = _Rules(ignore, ignore_run_id)
    fa, fb = _list_files(ra, rules), _list_files(rb, rules)
    out: list[Difference] = []
    for rel in sorted(fa.keys() - fb.keys()):
        out.append(Difference("files", rel, "only in A"))
    for rel in sorted(fb.keys() - fa.keys()):
        out.append(Difference("files", rel, "only in B"))
    for rel in sorted(fa.keys() & fb.keys()):
        pa, pb = fa[rel], fb[rel]
        kind = _kind_of(rel)
        try:
            if rel.endswith(".bin") and kind == "tensor":
                _diff_blob(rel, pa, pb, out)
            elif rel.endswith(".json"):
                _diff_json(rel, pa, pb, kind, rules, out)
            elif rel.endswith(".jsonl"):
                _diff_jsonl(rel, pa, pb, kind, rules, out)
            elif _sha256(pa) != _sha256(pb):
                out.append(Difference(kind if kind in ("image", "tensor") else "other", rel, "sha256 differs"))
        except OSError as exc:
            raise BundleDiffError(f"cannot read {rel}: {exc}") from exc
    return out


# -- CLI ------------------------------------------------------------------------------------------------------------
def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Exact (bit-identity) diff of two gtdebug bundles.")
    ap.add_argument("a", help="bundle directory A (before)")
    ap.add_argument("b", help="bundle directory B (after)")
    ap.add_argument("--max", type=int, default=20, metavar="N", help="differences printed per kind (default 20)")
    ap.add_argument("--json", metavar="PATH", help="write every difference as JSON to PATH")
    ap.add_argument("--ignore-field", action="append", default=[], metavar="[FILEGLOB:]DOTTED",
                    help="also ignore this JSON field (e.g. 'model.camera_export' or 'frames/*:perf.**'); repeatable")
    ap.add_argument("--ignore-run-id", action="store_true",
                    help="ignore run_id in manifest.json and progress.json (default run ids are timestamps)")
    try:
        args = ap.parse_args(argv)
    except SystemExit as exc:   # argparse exits 2 itself on usage errors; -h exits 0
        return int(exc.code) if isinstance(exc.code, int) else 2
    if args.max < 0:
        print("bundle_diff: --max must be >= 0", file=sys.stderr)
        return 2
    try:
        diffs = diff_bundles(args.a, args.b, args.ignore_field, args.ignore_run_id)
    except (BundleDiffError, OSError) as exc:
        print(f"bundle_diff: {exc}", file=sys.stderr)
        return 2
    if args.json:
        try:
            Path(args.json).write_text(json.dumps({"a": str(args.a), "b": str(args.b), "identical": not diffs,
                                                   "differences": [asdict(d) for d in diffs]}, indent=1) + "\n",
                                       encoding="utf-8")
        except OSError as exc:
            print(f"bundle_diff: cannot write {args.json}: {exc}", file=sys.stderr)
            return 2
    if not diffs:
        print("bundles are identical (volatile fields ignored)")
        return 0
    print(f"bundles DIFFER: {len(diffs)} difference(s)")
    for kind in KINDS:
        of_kind = [d for d in diffs if d.kind == kind]
        if not of_kind:
            continue
        print(f"[{kind}] {len(of_kind)}")
        for d in of_kind[: args.max]:
            print(f"  {d.path}  {d.detail}")
        if len(of_kind) > args.max:
            print(f"  ... {len(of_kind) - args.max} more (use --max or --json)")
    return 1


if __name__ == "__main__":
    sys.exit(main())
