"""Supplier denylist scan (roadmap card P0.2): where do supplier names still appear in tracked files?

    python tools/dev/supplier_scan.py                       # table of hits per top-level folder, exit 0
    python tools/dev/supplier_scan.py --json report.json    # also write the JSON report (``--json -`` = stdout)
    python tools/dev/supplier_scan.py --enforce backend/gtdebug_backend/kernel   # exit 1 on any hit under that dir

Scans git-tracked files (``git ls-files -z``; ``--root`` must be a trusted checkout) as text, plus every tracked path
as a pseudo-line. Binary files, files over 2 MB, the ``integrity/`` tree and this scanner with its test are skipped
(the skipped counts are reported). Terms:

* ``xtorch``, ``xcontract``, ``loomy``, ``xusecases``, ``azure_tools``: distinctive, so matched as case-insensitive
  substrings anywhere (``MyXtorchModel``, ``run_loomy_cache``, ``gtdebug_loomy_direct``).
* ``evil`` is an ordinary English word, so it only counts as an imported top-level module or as path-like usage
  (``evil.module``, ``evil/``). Prose such as "this is evil." is ignored.
* ``sparse_detection_temporal_`` (config-name prefix): case-sensitive substring.
* Optional git-ignored ``config/supplier_terms.local.txt``: one fragment per line (``#`` comments and blank lines
  ignored), case-insensitive substrings. Their text is never printed: they are reported as ``local#<n>`` (n = 1-based
  position in the term list) and any path segment containing one is shown as ``<local#n>`` in all output.

Kinds: ``import`` = a Python import statement (``import a, b``, ``from a import b``, statements joined by ``;`` or by
backslash continuation) or a string-literal import (``import_module("x")``, ``__import__("x")``) whose module path
contains the term; ``path`` = the term is in the file path (line 0); ``mention`` = anything else. A line counts at most
once per term and kind. Exit code: 0 unless ``--enforce`` finds a hit (1) or a ``--enforce`` DIR is not a directory
inside the root (2).
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
from pathlib import Path

WS = Path(__file__).resolve().parents[2]
MAX_BYTES = 2 * 1024 * 1024
SKIP_PREFIXES = ("integrity/",)
SKIP_FILES = ("tools/dev/supplier_scan.py", "tests/backend/test_supplier_scan.py")
LOCAL_TERMS = "config/supplier_terms.local.txt"
REPORT_VERSION = 1

DISTINCTIVE = ("xtorch", "xcontract", "loomy", "xusecases", "azure_tools")
# term -> regex for a bare hit (kind ``mention``/``path``). ``evil`` is deliberately narrower (see module doc).
MENTION_PATTERNS: dict[str, re.Pattern[str]] = {
    **{t: re.compile(re.escape(t), re.I) for t in DISTINCTIVE},
    "evil": re.compile(r"(?<![A-Za-z0-9_])evil(?=[./][A-Za-z_]|/)"),
    "sparse_detection_temporal_": re.compile(r"sparse_detection_temporal_"),
}
_FROM = re.compile(r"^\s*from\s+([A-Za-z_][\w.]*)\s+import\b")
_IMPORT = re.compile(r"^\s*import\s+(.+)")
_DOTTED = re.compile(r"([A-Za-z_][\w.]*)")
_STRING_IMPORT = re.compile(r"""(?:import_module|__import__)\s*\(\s*["']([A-Za-z_][\w.]*)""")


def read_local_terms(root: Path) -> list[str]:
    """Fragments from the git-ignored local list; missing file means no local terms."""
    try:
        text = (root / LOCAL_TERMS).read_text("utf-8", "replace")
    except OSError:
        return []
    terms = [ln.strip() for ln in text.splitlines()]
    return [t for t in terms if t and not t.startswith("#")]


def tracked_files(root: Path) -> list[str]:
    r = subprocess.run(["git", "-c", "core.fsmonitor=false", "-C", str(root), "ls-files", "-z"], capture_output=True, check=True)
    return [p.decode("utf-8", "replace") for p in r.stdout.split(b"\0") if p]


def plain_files(root: Path) -> list[str]:
    """Every file under ``root`` (no git; links are not followed), as posix paths relative to it: for an exported tree."""
    out: list[str] = []
    for base, dirs, files in os.walk(root, followlinks=False):
        dirs[:] = [d for d in dirs if d != ".git"]
        out += [(Path(base) / f).relative_to(root).as_posix() for f in files]
    return out


def _module_terms(mod: str) -> set[str]:
    """Terms named by an imported dotted module path (distinctive: any component; evil: the top-level module)."""
    low = mod.lower()
    found = {t for t in DISTINCTIVE if t in low}
    if mod.split(".", 1)[0] == "evil":
        found.add("evil")
    if "sparse_detection_temporal_" in mod:
        found.add("sparse_detection_temporal_")
    return found


def imported_terms(stmt: str) -> set[str]:
    """Terms imported by a logical line: ``import a.b, c``, ``from a.b import c``, ``;``-joined statements and
    string-literal imports (``import_module("x")``, ``__import__("x")``)."""
    found: set[str] = set()
    for seg in stmt.split(";"):
        modules: list[str] = []
        m = _FROM.match(seg)
        if m:
            modules.append(m.group(1))
        else:
            m = _IMPORT.match(seg)
            if m:
                for part in m.group(1).split(","):
                    d = _DOTTED.match(part.strip())
                    if d:
                        modules.append(d.group(1))
        modules.extend(_STRING_IMPORT.findall(seg))
        for mod in modules:
            found |= _module_terms(mod)
    return found


def _bare_hits(line: str, lowered_local: list[str], skip: set[str]) -> list[str]:
    hits = [t for t, pat in MENTION_PATTERNS.items() if t not in skip and pat.search(line)]
    if lowered_local:
        low = line.lower()
        hits.extend(f"local#{i}" for i, t in enumerate(lowered_local, 1) if t in low)
    return hits


def scan_text(text: str, local_terms: list[str]) -> list[tuple[str, str, int]]:
    """``(term, kind, line)`` hits of one file's text; ``term`` is ``local#<n>`` for local fragments."""
    hits: list[tuple[str, str, int]] = []
    lowered = [t.lower() for t in local_terms]
    lines = text.splitlines()
    i = 0
    while i < len(lines):
        start, stmt = i, lines[i]
        while stmt.rstrip().endswith("\\") and i + 1 < len(lines):   # backslash continuation: one logical line
            i += 1
            stmt = stmt.rstrip()[:-1] + " " + lines[i]
        imports = imported_terms(stmt) if ("import" in stmt or "__import__" in stmt) else set()
        hits.extend((t, "import", start + 1) for t in sorted(imports))
        for no in range(start, i + 1):
            hits.extend((t, "mention", no + 1) for t in _bare_hits(lines[no], lowered, imports))
        i += 1
    return hits


def scan_path(path: str, local_terms: list[str]) -> list[tuple[str, str, int]]:
    """Hits of the file path itself (kind ``path``, line 0)."""
    return [(t, "path", 0) for t in _bare_hits(path, [t.lower() for t in local_terms], set())]


def mask_path(path: str, local_terms: list[str]) -> str:
    """Replace every path segment that contains a local term by ``<local#n>`` (n of the first matching term)."""
    if not local_terms:
        return path
    low = [t.lower() for t in local_terms]
    out = []
    for seg in path.split("/"):
        n = next((i for i, t in enumerate(low, 1) if t in seg.lower()), 0)
        out.append(f"<local#{n}>" if n else seg)
    return "/".join(out)


def _read_text(path: Path) -> tuple[str | None, str]:
    """``(text, "")``, or ``(None, reason)`` with reason ``large`` / ``binary`` / ``unreadable``."""
    try:
        if path.stat().st_size > MAX_BYTES:
            return None, "large"
        data = path.read_bytes()
    except OSError:
        return None, "unreadable"
    if b"\0" in data[:8192]:
        return None, "binary"
    return data.decode("utf-8", "replace"), ""


def scan_with_stats(root: Path, plain: bool = False, terms_root: Path | None = None) -> tuple[list[dict[str, object]], dict[str, int]]:
    """``(hits, skipped)``: hits are ``{path, term, kind, line}`` dicts in path order (real, unmasked paths);
    skipped counts files whose content was not scanned by reason. ``plain``: scan every file of a folder that is not a
    git checkout (an exported tree). ``terms_root``: where the local term list is read (default ``root``)."""
    local = read_local_terms(terms_root or root)
    out: list[dict[str, object]] = []
    skipped = {"binary": 0, "large": 0, "unreadable": 0}
    for rel in sorted(plain_files(root) if plain else tracked_files(root)):
        if rel.startswith(SKIP_PREFIXES) or rel in SKIP_FILES:
            continue
        found = scan_path(rel, local)
        text, reason = _read_text(root / rel)
        if text is None:
            skipped[reason] += 1
        else:
            found += scan_text(text, local)
        out.extend({"path": rel, "term": t, "kind": k, "line": n} for t, k, n in found)
    return out, skipped


def scan(root: Path) -> list[dict[str, object]]:
    return scan_with_stats(root)[0]


def folder_of(path: str) -> str:
    return path.split("/", 1)[0] if "/" in path else "(root)"


def build_report(hits: list[dict[str, object]], max_files: int = 500, skipped: dict[str, int] | None = None,
                 local_terms: list[str] | None = None) -> dict[str, object]:
    """JSON report; paths are masked when ``local_terms`` is given."""
    lt = local_terms or []
    by_folder: dict[str, dict[str, int]] = {}
    by_kind: dict[str, int] = {}
    by_term: dict[str, int] = {}
    for h in hits:
        term, kind = str(h["term"]), str(h["kind"])
        f = by_folder.setdefault(mask_path(folder_of(str(h["path"])), lt), {})
        f[term] = f.get(term, 0) + 1
        by_kind[kind] = by_kind.get(kind, 0) + 1
        by_term[term] = by_term.get(term, 0) + 1
    totals: dict[str, object] = {"hits": len(hits), "files": len({h["path"] for h in hits}), "by_kind": by_kind,
                                 "by_term": by_term, "skipped": skipped or {}}
    files = [{**h, "path": mask_path(str(h["path"]), lt)} for h in hits[:max(0, max_files)]]
    return {"version": REPORT_VERSION, "totals": totals, "by_folder": by_folder, "files": files}


def format_table(hits: list[dict[str, object]], skipped: dict[str, int] | None = None,
                 local_terms: list[str] | None = None) -> str:
    """Human summary: hits per top-level folder split by kind, plus the skipped-file counts."""
    lt = local_terms or []
    kinds = ("import", "mention", "path")
    rows: dict[str, dict[str, int]] = {}
    for h in hits:
        rows.setdefault(mask_path(folder_of(str(h["path"])), lt), dict.fromkeys(kinds, 0))[str(h["kind"])] += 1
    width = max([len(f) for f in rows] + [6])
    head = f"{'folder':<{width}}" + "".join(f"  {k:>7}" for k in (*kinds, "total"))
    lines = [head]
    for folder in sorted(rows, key=lambda f: (-sum(rows[f].values()), f)):
        r = rows[folder]
        lines.append(f"{folder:<{width}}" + "".join(f"  {r[k]:>7}" for k in kinds) + f"  {sum(r.values()):>7}")
    tot = {k: sum(r[k] for r in rows.values()) for k in kinds}
    lines.append(f"{'TOTAL':<{width}}" + "".join(f"  {tot[k]:>7}" for k in kinds) + f"  {sum(tot.values()):>7}")
    if skipped is not None:
        lines.append("content not scanned: " + ", ".join(f"{n} {k}" for k, n in skipped.items()))
    return "\n".join(lines)


def normalise_enforce(root: Path, dirs: list[str]) -> list[str]:
    """Resolve each DIR against ``root`` and return posix relative prefixes (``""`` = the whole repo).

    Raises ValueError if a DIR does not exist, is not a directory, or lies outside ``root``. On Windows the
    prefixes are case-folded (compare with ``_fold``)."""
    base = root.resolve()
    out = []
    for d in dirs:
        p = Path(d)
        full = (p if p.is_absolute() else base / p).resolve()
        if not full.is_dir():
            raise ValueError(f"--enforce {d!r}: not an existing directory")
        try:
            rel = full.relative_to(base)
        except ValueError:
            raise ValueError(f"--enforce {d!r}: outside the repository root") from None
        out.append("" if str(rel) == "." else rel.as_posix())
    return out


def _fold(s: str) -> str:
    return s.casefold() if os.name == "nt" else s


def enforced_hits(hits: list[dict[str, object]], prefixes: list[str]) -> list[dict[str, object]]:
    """Hits under any normalised prefix (see ``normalise_enforce``); the match is by path component."""
    pf = [_fold(p) for p in prefixes]
    return [h for h in hits if any(not p or _fold(str(h["path"])) == p or _fold(str(h["path"])).startswith(p + "/")
                                   for p in pf)]


def run_scan(root: Path, json_path: str | None = None, enforce: list[str] | None = None, max_files: int = 500,
             quiet_table: bool = False, plain: bool = False) -> int:
    """Scan, print the summary (to stderr when the JSON goes to stdout), return the exit code (0, 1 or 2)."""
    try:
        prefixes = normalise_enforce(root, enforce or [])
    except ValueError as err:
        print(f"supplier scan: {err}", file=sys.stderr)
        return 2
    hits, skipped = scan_with_stats(root, plain)
    lt = read_local_terms(root)
    to_stdout = json_path == "-"
    if json_path:
        payload = json.dumps(build_report(hits, max_files, skipped, lt), indent=2)
        if to_stdout:
            print(payload)
        else:
            Path(json_path).write_text(payload + "\n", "utf-8")
    if not quiet_table:
        print(format_table(hits, skipped, lt), file=sys.stderr if to_stdout else sys.stdout)
    bad = enforced_hits(hits, prefixes)
    if bad:
        print(f"supplier scan: {len(bad)} hit(s) under enforced directories:", file=sys.stderr)
        for h in bad:
            print(f"  {mask_path(str(h['path']), lt)}:{h['line']}  {h['term']} ({h['kind']})", file=sys.stderr)
        return 1
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--json", metavar="PATH", help="write the JSON report to PATH ('-' for stdout)")
    ap.add_argument("--enforce", metavar="DIR", action="append", default=[],
                    help="directory (relative to the root, or absolute inside it) that must have no hits; "
                         "repeatable; exit 1 on a hit, 2 if DIR is not a directory inside the root")
    ap.add_argument("--max-files", type=int, default=500, help="cap on the JSON 'files' list (default 500)")
    ap.add_argument("--root", type=Path, default=WS, help="trusted git checkout to scan (default: this workspace)")
    ap.add_argument("--plain", action="store_true", help="--root is a plain folder (an exported tree), not a git checkout: scan all its files")
    args = ap.parse_args(argv)
    return run_scan(args.root, args.json, args.enforce, args.max_files, plain=args.plain)


if __name__ == "__main__":
    sys.exit(main())
