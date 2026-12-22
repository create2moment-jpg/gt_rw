"""Boundary check of the product folders (card P7.2): copy them to a temp folder, scan, run the product suites there. Stdlib only.

    python tools/dev/product_export.py DEST [--allow-dirty] [--set player]

Copies the git-tracked files of the paths listed in ``product_export.toml`` (next to this file) into DEST, writes
``PRODUCT_EXPORT.json`` (source commit, every file with its sha256), then runs the supplier scan over the copy.
Exit code: 0 = exported and clean, 1 = exported but the scan found hits (all are listed), 2 = nothing exported (refused).

Rules: DEST must be missing or an empty folder, and outside every git checkout; no history, no ``git init``, no network;
nothing is ever deleted or overwritten. The export refuses when an included tracked file differs from HEAD, unless
``--allow-dirty`` (the working copy is then exported and the manifest lists the differing files).

``--set NAME`` copies another, smaller list (``[sets.NAME]`` in the same file). The set ``player`` is what the standalone Sensor Player
needs, with the integration that reads its dataset: ``supplier_names = true`` says that supplier names belong there, so the scan is
left out and the copy is for the supplier's own use.

This is a boundary check, not a release step (the product stays in this repository, separated by folders): a clean export
proves that the product folders contain no supplier names and, with the product suites run inside the copy, that they work
without the integration.
"""
from __future__ import annotations

import argparse
import fnmatch
import hashlib
import json
import shutil
import subprocess
import sys
import tomllib
from datetime import UTC, datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
WS = HERE.parents[1]
LIST_FILE = HERE / "product_export.toml"
MANIFEST = "PRODUCT_EXPORT.json"
NOTICE = ("Boundary check, not a release: a clean scan shows the product folders hold no supplier names; run the product "
          "suites inside the copy to show they work without the integration.")

sys.path.insert(0, str(HERE))
import supplier_scan  # noqa: E402


class Refused(Exception):
    """The export cannot start; nothing was written."""


def _git(root: Path, *args: str) -> bytes:
    r = subprocess.run(["git", "-c", "core.fsmonitor=false", "-C", str(root), *args], capture_output=True, check=False)
    if r.returncode:
        raise Refused(f"git {args[0]} failed: {r.stderr.decode('utf-8', 'replace').strip()[:300]}")
    return r.stdout


def _names(raw: bytes) -> list[str]:
    return [p.decode("utf-8", "replace") for p in raw.split(b"\0") if p]


def read_set(path: Path, name: str) -> dict:
    """The table of a named set, ``{}`` for the product itself (no name)."""
    if not name:
        return {}
    with open(path, "rb") as fh:
        sets = tomllib.load(fh).get("sets") or {}
    if name not in sets:
        raise Refused(f"no set {name!r} in {path.name} (there are: {', '.join(sorted(sets)) or 'none'})")
    return sets[name]


def read_list(path: Path = LIST_FILE, name: str = "") -> tuple[list[str], list[str]]:
    with open(path, "rb") as fh:
        doc = tomllib.load(fh)
    if name:
        doc = read_set(path, name)
    inc, exc = doc.get("include"), doc.get("exclude", [])
    for name, val in (("include", inc), ("exclude", exc)):
        if not isinstance(val, list) or not all(isinstance(x, str) and x for x in val):
            raise Refused(f"{path.name}: {name!r} must be a list of non-empty strings")
    return [x.strip("/") for x in inc or []], list(exc)


def select(tracked: list[str], include: list[str], exclude: list[str]) -> list[str]:
    """The tracked files that are under an included path and match no exclude pattern (sorted)."""
    def under(p: str) -> bool:
        return any(p == i or p.startswith(i + "/") for i in include)
    return sorted(p for p in tracked if under(p) and not any(fnmatch.fnmatchcase(p, e) for e in exclude))


def check_dest(dest: Path) -> Path:
    """The resolved destination, or Refused: it must be missing or an empty folder, and not inside a git checkout."""
    d = dest.resolve()
    if d.exists() and (not d.is_dir() or any(d.iterdir())):
        raise Refused(f"destination {d} exists and is not an empty folder")
    for parent in (d, *d.parents):
        if (parent / ".git").exists():
            raise Refused(f"destination {d} is inside the git checkout {parent}; choose a folder outside every checkout")
    return d


def dirty_files(root: Path, selected: list[str]) -> list[str]:
    """Selected files that differ from HEAD (staged, unstaged or intent-to-add)."""
    changed = set(_names(_git(root, "diff", "--name-only", "-z", "HEAD", "--")))
    return sorted(changed.intersection(selected))


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def export(root: Path, dest: Path, allow_dirty: bool = False, list_file: Path = LIST_FILE, name: str = "") -> tuple[Path, dict]:
    """Copy the product files of the checkout ``root`` into ``dest``; returns the folder and the manifest."""
    include, exclude = read_list(list_file, name)
    d = check_dest(dest)
    commit = _git(root, "rev-parse", "HEAD").decode().strip()
    selected = select(_names(_git(root, "ls-files", "-z")), include, exclude)
    if not selected:
        raise Refused("the include list selects no tracked file")
    missing = [i for i in include if not any(p == i or p.startswith(i + "/") for p in selected)]
    if missing:
        raise Refused(f"include entries without any tracked file: {', '.join(missing)}")
    dirty = dirty_files(root, selected)
    if dirty and not allow_dirty:
        raise Refused("included files differ from HEAD (commit them, or use --allow-dirty): " + ", ".join(dirty[:20])
                      + (f" and {len(dirty) - 20} more" if len(dirty) > 20 else ""))
    for rel in selected:
        src = root / rel
        if src.is_symlink() or not src.is_file():
            raise Refused(f"{rel}: not a regular file (links are not exported)")
    files: dict[str, str] = {}
    for rel in selected:
        target = d / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        with open(target, "xb") as out, open(root / rel, "rb") as src_fh:      # "x": never overwrite
            shutil.copyfileobj(src_fh, out)
        files[rel] = sha256(target)
    manifest = {"version": 1, "source_commit": commit, "dirty_source_files": dirty,
                "created_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"), "notice": NOTICE, "files": files}
    with open(d / MANIFEST, "x", encoding="utf-8") as fh:
        json.dump(manifest, fh, indent=1)
        fh.write("\n")
    return d, manifest


def main(argv: list[str] | None = None, root: Path = WS, list_file: Path = LIST_FILE) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dest", type=Path, help="a missing or empty folder outside every git checkout")
    ap.add_argument("--allow-dirty", action="store_true", help="export the working copy although included files differ from HEAD")
    ap.add_argument("--set", dest="name", default="", help="a named set of product_export.toml instead of the product (player: the standalone Sensor Player)")
    args = ap.parse_args(argv)
    try:
        d, manifest = export(root, args.dest, args.allow_dirty, list_file, args.name)
        supplier = bool(read_set(list_file, args.name).get("supplier_names"))
    except Refused as err:
        print(f"product export refused: {err}", file=sys.stderr)
        return 2
    print(f"exported {len(manifest['files'])} files of commit {manifest['source_commit'][:12]} to {d}")
    if manifest["dirty_source_files"]:
        print(f"  {len(manifest['dirty_source_files'])} exported file(s) differ from HEAD (see {MANIFEST})")
    if supplier:
        print(f"set {args.name!r} holds the integration of a supplier's dataset on purpose: not scanned, not for release")
        return 0
    hits, skipped = supplier_scan.scan_with_stats(d, plain=True, terms_root=root)
    local = supplier_scan.read_local_terms(root)
    print(supplier_scan.format_table(hits, skipped, local))
    if hits:
        print(f"supplier scan of the export: {len(hits)} hit(s):", file=sys.stderr)
        for h in hits:
            print(f"  {supplier_scan.mask_path(str(h['path']), local)}:{h['line']}  {h['term']} ({h['kind']})", file=sys.stderr)
    else:
        print("supplier scan of the export: clean")
    print(NOTICE, file=sys.stderr if hits else sys.stdout)
    return 1 if hits else 0


if __name__ == "__main__":
    sys.exit(main())
