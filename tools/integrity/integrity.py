"""Read-only integrity manifest and verification for the reference project.

Stdlib only. Run from the workspace root with isolated mode:

    py -I -B tools/integrity/integrity.py manifest          # create a baseline
    py -I -B tools/integrity/integrity.py verify            # full compare (hashes)
    py -I -B tools/integrity/integrity.py verify --quick    # size + mtime only

The reference project is only ever opened for reading. Every output path is
checked to lie outside the reference before anything is written.
"""
from __future__ import annotations

import argparse
import datetime as dt
import fnmatch
import gzip
import hashlib
import json
import os
import stat
import sys
import tomllib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

WORKSPACE = Path(__file__).resolve().parents[2]
CONFIG = WORKSPACE / "config" / "reference_project.toml"
CHUNK = 4 * 1024 * 1024


def load_config() -> dict:
    """config/reference_project.toml, with per-machine overrides: config/reference_project.local.toml (git-ignored)
    replaces [reference] path; if that path does not exist here, $GTDEBUG_REFERENCE_PATH names the local checkout
    (same rule as adapters/capture safety.py)."""
    with open(CONFIG, "rb") as f:
        cfg = tomllib.load(f)
    local = CONFIG.with_name("reference_project.local.toml")
    if local.is_file():
        with open(local, "rb") as f:
            cfg.setdefault("reference", {}).update(tomllib.load(f).get("reference") or {})
    configured = (cfg.get("reference") or {}).get("path") or ""
    override = os.environ.get("GTDEBUG_REFERENCE_PATH")
    if override and (not configured or not Path(configured).exists()) and Path(override).exists():
        cfg["reference"]["path"] = override
    return cfg


def long_path(p: str) -> str:
    p = os.path.abspath(p)
    if os.name == "nt" and not p.startswith("\\\\?\\"):
        return "\\\\?\\" + p
    return p


def assert_outside_reference(out: Path, ref: Path) -> None:
    out_r, ref_r = out.resolve(), ref.resolve()
    if out_r == ref_r or ref_r in out_r.parents:
        sys.exit(f"REFUSING to write inside the reference project: {out_r}")


def walk(ref: str):
    """Yield (kind, relpath, size, mtime_ns, abspath). kind: d=dir, f=file, l=link/reparse."""
    root = long_path(ref)
    stack = [("", root)]
    while stack:
        rel, absdir = stack.pop()
        try:
            entries = list(os.scandir(absdir))
        except OSError as e:
            yield ("E", rel or ".", 0, 0, str(e))
            continue
        for e in entries:
            r = f"{rel}/{e.name}" if rel else e.name
            st = e.stat(follow_symlinks=False)
            reparse = getattr(st, "st_file_attributes", 0) & getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0)
            if e.is_symlink() or reparse:
                yield ("l", r, 0, st.st_mtime_ns, e.path)
            elif e.is_dir(follow_symlinks=False):
                yield ("d", r, 0, 0, e.path)
                stack.append((r, e.path))
            else:
                yield ("f", r, st.st_size, st.st_mtime_ns, e.path)


def sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:  # read-only
        while chunk := f.read(CHUNK):
            h.update(chunk)
    return h.hexdigest()


def scan(ref: str, do_hash: bool, workers: int = 8) -> dict[str, tuple]:
    entries = list(walk(ref))
    files = [e for e in entries if e[0] == "f"]
    hashes: dict[str, str] = {}
    if do_hash:
        def job(e):
            try:
                return e[1], sha256(e[4])
            except OSError as ex:
                return e[1], f"ERROR:{ex}"
        with ThreadPoolExecutor(workers) as ex:
            for i, (r, h) in enumerate(ex.map(job, files), 1):
                hashes[r] = h
                if i % 5000 == 0:
                    print(f"  hashed {i}/{len(files)}", flush=True)
    return {e[1]: (e[0], e[2], e[3], hashes.get(e[1], "")) for e in entries}


def resolve_paths(args) -> tuple[Path, Path, Path]:
    """Return (reference, baseline_dir, reports_dir), honoring CLI overrides (used by tests)."""
    cfg = load_config()
    if not (args.reference or cfg["reference"].get("path")):
        raise SystemExit("the reference path is not configured: set [reference] path in config/reference_project.local.toml (git-ignored; see the .example) or $GTDEBUG_REFERENCE_PATH")
    ref = Path(args.reference or cfg["reference"]["path"])
    root = Path(args.out_root) if args.out_root else WORKSPACE
    base_dir = root / cfg["integrity"]["baseline_dir"]
    rep_dir = root / cfg["integrity"]["reports_dir"]
    for d in (base_dir, rep_dir):
        assert_outside_reference(d, ref)
    return ref, base_dir, rep_dir


def cmd_manifest(args) -> int:
    ref, out_dir, _ = resolve_paths(args)
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = dt.datetime.now().strftime("%Y%m%dT%H%M%S")
    print(f"Scanning {ref} (hash={not args.no_hash}) ...", flush=True)
    t0 = dt.datetime.now()
    data = scan(str(ref), do_hash=not args.no_hash)
    out = out_dir / f"baseline_{stamp}.tsv.gz"
    with gzip.open(out, "wt", encoding="utf-8", newline="\n") as f:
        f.write("kind\tpath\tsize\tmtime_ns\tsha256\n")
        for r in sorted(data):
            k, s, m, h = data[r]
            f.write(f"{k}\t{r}\t{s}\t{m}\t{h}\n")
    files = [v for v in data.values() if v[0] == "f"]
    meta = {
        "reference_path": str(ref),
        "created": stamp,
        "duration_s": round((dt.datetime.now() - t0).total_seconds(), 1),
        "hashed": not args.no_hash,
        "algorithm": "sha256",
        "counts": {k: sum(1 for v in data.values() if v[0] == k) for k in "dflE"},
        "total_bytes": sum(v[1] for v in files),
        "manifest": out.name,
        "manifest_sha256": sha256(str(out)),
    }
    (out_dir / f"baseline_{stamp}.meta.json").write_text(json.dumps(meta, indent=2))
    print(json.dumps(meta, indent=2))
    return 0


def latest_baseline(d: Path) -> Path:
    c = sorted(d.glob("baseline_*.tsv.gz"))
    if not c:
        sys.exit("No baseline found. Run `manifest` first.")
    return c[-1]


def cmd_verify(args) -> int:
    ref, base_dir, rep_dir = resolve_paths(args)
    if not list(base_dir.glob("baseline_*.tsv.gz")) and args.allow_missing:
        print("No baseline yet; skipping integrity check (--allow-missing).")
        return 0
    base_path = Path(args.baseline) if args.baseline else latest_baseline(base_dir)
    base: dict[str, tuple] = {}
    with gzip.open(base_path, "rt", encoding="utf-8") as f:
        next(f)
        for line in f:
            k, r, s, m, h = line.rstrip("\n").split("\t")
            base[r] = (k, int(s), int(m), h)
    print(f"Comparing against {base_path.name} (quick={args.quick}) ...", flush=True)
    cur = scan(str(ref), do_hash=False)
    if not args.quick:
        # hash only files present in both, to detect content changes
        need = [r for r, v in cur.items() if v[0] == "f" and r in base]
        cur_h = {}
        root = long_path(str(ref))
        def job(r):
            try:
                return r, sha256(os.path.join(root, *r.split("/")))  # platform separator (was "\\"-only)
            except OSError as ex:
                return r, f"ERROR:{ex}"
        with ThreadPoolExecutor(8) as ex:
            for r, h in ex.map(job, need):
                cur_h[r] = h
        cur = {r: (v[0], v[1], v[2], cur_h.get(r, "")) for r, v in cur.items()}
    added = sorted(set(cur) - set(base))
    removed = sorted(set(base) - set(cur))
    modified, touched = [], []
    for r in sorted(set(cur) & set(base)):
        bk, bs, bm, bh = base[r]
        ck, cs, cm, ch = cur[r]
        if bk != ck or bs != cs:
            modified.append(r)
        elif ck == "f" and not args.quick and bh and ch != bh:
            modified.append(r)
        elif ck == "f" and bm != cm:
            touched.append(r)  # mtime changed, content identical (or not hashed)
    # Owner-approved ignore globs (config [integrity].ignore_globs): reported, never blocking.
    globs = list(load_config().get("integrity", {}).get("ignore_globs", []))
    if args.ignore_glob:
        globs += args.ignore_glob
    ignored: dict[str, list[str]] = {}
    def keep(label: str, items: list[str]) -> list[str]:
        out = []
        for r in items:
            if any(fnmatch.fnmatchcase(r, g) for g in globs):
                ignored.setdefault(label, []).append(r)
            else:
                out.append(r)
        return out
    added, removed = keep("added", added), keep("removed", removed)
    modified, touched = keep("modified", modified), keep("mtime_only", touched)
    ok = not (added or removed or modified or (args.quick and touched))
    report = {
        "baseline": base_path.name,
        "checked": dt.datetime.now().isoformat(timespec="seconds"),
        "quick": args.quick,
        "status": "UNCHANGED" if ok else "CHANGED",
        "added": added, "removed": removed, "modified": modified, "mtime_only": touched,
        "ignored_globs": globs,
        "ignored": ignored,
    }
    rep_dir.mkdir(parents=True, exist_ok=True)
    out = rep_dir / f"verify_{dt.datetime.now().strftime('%Y%m%dT%H%M%S')}.json"
    out.write_text(json.dumps(report, indent=2))
    print(f"status={report['status']} added={len(added)} removed={len(removed)} "
          f"modified={len(modified)} mtime_only={len(touched)}  report={out.name}")
    for label, items in (("ADDED", added), ("REMOVED", removed), ("MODIFIED", modified)):
        for r in items[:20]:
            print(f"  {label}: {r}")
    n_ign = sum(len(v) for v in ignored.values())
    if n_ign:
        print(f"  note: {n_ign} change(s) under ignore_globs (not blocking; listed in the report)")
    return 0 if ok else 1


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--reference", help="override the reference path (tests only)")
    ap.add_argument("--out-root", help="override where integrity/ dirs live (tests only)")
    sub = ap.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("manifest", help="create a baseline manifest")
    m.add_argument("--no-hash", action="store_true", help="skip SHA-256 (structure, size, mtime only)")
    v = sub.add_parser("verify", help="compare the reference with a baseline")
    v.add_argument("--quick", action="store_true", help="size + mtime only, no hashing")
    v.add_argument("--baseline", help="baseline .tsv.gz (default: latest)")
    v.add_argument("--allow-missing", action="store_true", help="exit 0 if no baseline exists yet")
    v.add_argument("--ignore-glob", action="append", default=[],
                   help="extra non-blocking glob (tests); permanent ones belong in config ignore_globs")
    a = ap.parse_args()
    return cmd_manifest(a) if a.cmd == "manifest" else cmd_verify(a)


if __name__ == "__main__":
    sys.exit(main())
