"""Build a reviewable patch for the reference project from a workspace change set.

Stdlib only. Run from the workspace root in isolated mode:

    py -I -B tools/integration/make_patch.py list
    py -I -B tools/integration/make_patch.py build <changeset>
    py -I -B tools/integration/make_patch.py check <changeset>

A change set lives in integration_package/changesets/<name>/changeset.toml and maps
workspace files (or folders) to target paths relative to the reference root.

`build` reads the reference (read-only) and writes, inside the workspace:
    integration_package/patches/<name>.patch          git-style unified diff (paths relative to the reference root)
    integration_package/patches/<name>.manifest.json  hashes before and after, for check and verification

`check` confirms the reference still matches the state the patch was built against
(new targets absent, modified targets unchanged). It also only reads.

The tool never writes inside the reference and never applies a patch. Applying is a
separate, owner-approved activity (PROJECT_RULES.md section 4).
"""
from __future__ import annotations

import argparse
import datetime as dt
import difflib
import fnmatch
import hashlib
import json
import os
import sys
import tomllib
from dataclasses import dataclass
from pathlib import Path, PurePosixPath, PureWindowsPath

WORKSPACE = Path(__file__).resolve().parents[2]
CONFIG = WORKSPACE / "config" / "reference_project.toml"
PACKAGE = WORKSPACE / "integration_package"
DEFAULT_EXCLUDE = ["__pycache__/*", "*/__pycache__/*", "*.pyc", "*.pyo", ".DS_Store", "Thumbs.db"]


class ChangeSetError(Exception):
    pass


@dataclass
class Entry:
    source: Path          # absolute workspace path of the new content
    target: str           # posix path relative to the reference root


@dataclass
class FileChange:
    target: str
    kind: str             # "add" or "modify"
    before_sha256: str | None
    after_sha256: str
    diff: str


# ---------------------------------------------------------------- paths and safety

def load_reference_root(config_path: Path = CONFIG) -> Path:
    """[reference] path; config/reference_project.local.toml (git-ignored, per machine) overrides it, and
    $GTDEBUG_REFERENCE_PATH is used when the configured path does not exist here."""
    with open(config_path, "rb") as f:
        cfg = tomllib.load(f)
    local = config_path.with_name("reference_project.local.toml")
    if local.is_file():
        with open(local, "rb") as f:
            cfg.setdefault("reference", {}).update(tomllib.load(f).get("reference") or {})
    raw = str((cfg.get("reference") or {}).get("path") or "")
    override = os.environ.get("GTDEBUG_REFERENCE_PATH")
    if override and (not raw or not Path(raw).exists()) and Path(override).exists():
        raw = override
    if not raw:
        raise SystemExit("the reference path is not configured: set [reference] path in config/reference_project.local.toml (git-ignored; see the .example) or $GTDEBUG_REFERENCE_PATH")
    return Path(raw).resolve()


def is_inside(child: Path, parent: Path) -> bool:
    try:
        child.resolve().relative_to(parent.resolve())
        return True
    except ValueError:
        return False


def guard_output(path: Path, workspace: Path, reference: Path) -> None:
    if is_inside(path, reference):
        raise ChangeSetError(f"refusing to write inside the reference: {path}")
    if not is_inside(path, workspace):
        raise ChangeSetError(f"refusing to write outside the workspace: {path}")


def clean_target(target: str) -> str:
    p = PurePosixPath(target.replace("\\", "/"))
    w = PureWindowsPath(str(p))  # "C:x" or "C:/x" is relative for POSIX but leaves the reference on Windows
    if p.is_absolute() or w.drive or w.root or ".." in p.parts or str(p) in ("", "."):
        raise ChangeSetError(f"target must be a relative path inside the reference: {target!r}")
    return str(p)


# ---------------------------------------------------------------- change set

def changeset_dir(name: str, package: Path = PACKAGE) -> Path:
    return package / "changesets" / name


def load_changeset(name: str, workspace: Path = WORKSPACE, package: Path = PACKAGE) -> tuple[dict, list[Entry]]:
    path = changeset_dir(name, package) / "changeset.toml"
    if not path.is_file():
        raise ChangeSetError(f"no change set at {path}")
    with open(path, "rb") as f:
        cs = tomllib.load(f)
    exclude = DEFAULT_EXCLUDE + list(cs.get("exclude", []))
    entries: list[Entry] = []
    for item in cs.get("files", []):
        src = (workspace / item["source"]).resolve()
        if not is_inside(src, workspace):
            raise ChangeSetError(f"source must be inside the workspace: {item['source']}")
        tgt = clean_target(item["target"])
        if src.is_file():
            entries.append(Entry(src, tgt))
        elif src.is_dir():
            for f in sorted(p for p in src.rglob("*") if p.is_file()):
                rel = f.relative_to(src).as_posix()
                if any(fnmatch.fnmatch(rel, pat) or fnmatch.fnmatch(f.name, pat) for pat in exclude):
                    continue
                entries.append(Entry(f, f"{tgt}/{rel}"))
        else:
            raise ChangeSetError(f"source does not exist: {item['source']}")
    targets = [e.target for e in entries]
    dupes = {t for t in targets if targets.count(t) > 1}
    if dupes:
        raise ChangeSetError(f"several sources map to the same target: {sorted(dupes)}")
    if not entries:
        raise ChangeSetError("the change set has no files")
    return cs, entries


# ---------------------------------------------------------------- diff

def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def text_sha256(path: Path) -> str:
    """Hash of a text file with line endings normalised to LF.

    `git apply` on Windows (core.autocrlf=true) writes CRLF, so exact byte hashes would
    report a correctly applied patch as drift.
    """
    return sha256(path.read_bytes().replace(b"\r\n", b"\n"))


def read_text(path: Path) -> str:
    data = path.read_bytes()
    if b"\0" in data:
        raise ChangeSetError(f"binary files are not supported in patches: {path}")
    try:
        return data.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise ChangeSetError(f"not UTF-8 text: {path}") from exc


def file_diff(target: str, before: str | None, after: str) -> str:
    head = [f"diff --git a/{target} b/{target}\n"]
    if before is None:
        head.append("new file mode 100644\n")
        a_name, before_lines = "/dev/null", []
    else:
        a_name, before_lines = f"a/{target}", before.splitlines(keepends=True)
    body = list(difflib.unified_diff(before_lines, after.splitlines(keepends=True),
                                     a_name, f"b/{target}", n=3))
    if not body:
        # Only an empty new file has no hunks; git accepts the bare header.
        return "".join(head) if before is None else ""
    # A last line without a newline needs git's marker on its own line.
    body = [ln if ln.endswith("\n") else ln + "\n\\ No newline at end of file\n" for ln in body]
    return "".join(head + body)


def compute_changes(entries: list[Entry], reference: Path) -> list[FileChange]:
    changes: list[FileChange] = []
    for e in entries:
        # New files are delivered with LF endings. An edit keeps the existing file's style so the
        # patch's context lines match it exactly.
        after = read_text(e.source).replace("\r\n", "\n")
        ref_file = reference / e.target
        if ref_file.is_file():
            before = read_text(ref_file)
            if "\r\n" in before:
                after = after.replace("\n", "\r\n")
            if before == after:
                continue
            kind, before_sha = "modify", text_sha256(ref_file)
        elif ref_file.exists():
            raise ChangeSetError(f"target exists in the reference and is not a file: {e.target}")
        else:
            before, kind, before_sha = None, "add", None
        changes.append(FileChange(e.target, kind, before_sha, text_sha256(e.source),
                                  file_diff(e.target, before, after)))
    return changes


# ---------------------------------------------------------------- commands

def build(name: str, workspace: Path = WORKSPACE, reference: Path | None = None,
          package: Path = PACKAGE) -> tuple[Path, Path]:
    reference = reference or load_reference_root()
    cs, entries = load_changeset(name, workspace, package)
    changes = compute_changes(entries, reference)
    if not changes:
        raise ChangeSetError("nothing to do: every target already matches the reference")
    modified = [c.target for c in changes if c.kind == "modify"]
    if modified and not cs.get("decision_record"):
        raise ChangeSetError(
            "the change set edits existing reference files but names no decision_record "
            f"(PROJECT_RULES section 4): {modified}")

    out_dir = package / "patches"
    patch_path, manifest_path = out_dir / f"{name}.patch", out_dir / f"{name}.manifest.json"
    for p in (patch_path, manifest_path):
        guard_output(p, workspace, reference)
    out_dir.mkdir(parents=True, exist_ok=True)

    patch_text = "".join(c.diff for c in changes)
    with open(patch_path, "w", encoding="utf-8", newline="\n") as f:
        f.write(patch_text)
    manifest = {
        "changeset": name,
        "title": cs.get("title", name),
        "version": cs.get("version", "0.0.0"),
        "status": cs.get("status", "draft"),
        "decision_record": cs.get("decision_record"),
        "built_at": dt.datetime.now(dt.UTC).isoformat(timespec="seconds"),
        "patch_file": patch_path.name,
        "patch_sha256": sha256(patch_text.encode("utf-8")),
        "summary": {"added": sum(c.kind == "add" for c in changes),
                    "modified": len(modified)},
        "hashes": "sha256 of the file with CRLF normalised to LF",
        "files": [{"target": c.target, "kind": c.kind,
                   "before_sha256": c.before_sha256, "after_sha256": c.after_sha256} for c in changes],
    }
    with open(manifest_path, "w", encoding="utf-8", newline="\n") as f:
        json.dump(manifest, f, indent=2)
        f.write("\n")
    return patch_path, manifest_path


def check(name: str, reference: Path | None = None, package: Path = PACKAGE) -> list[str]:
    """Return a list of problems; empty means the patch can be applied to this reference.

    It also reports when the patch is already applied (every target has its after hash).
    """
    reference = reference or load_reference_root()
    manifest_path = package / "patches" / f"{name}.manifest.json"
    if not manifest_path.is_file():
        return [f"no manifest; run: make_patch.py build {name}"]
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    patch_path = package / "patches" / manifest["patch_file"]
    problems: list[str] = []
    if not patch_path.is_file() or sha256(patch_path.read_bytes()) != manifest["patch_sha256"]:
        problems.append("patch file is missing or differs from the manifest; rebuild it")
    applied = 0
    for f in manifest["files"]:
        p = reference / f["target"]
        current = text_sha256(p) if p.is_file() else None
        if current == f["after_sha256"]:
            applied += 1
        elif f["kind"] == "add" and current is not None:
            problems.append(f"target already exists with other content: {f['target']}")
        elif f["kind"] == "modify" and current != f["before_sha256"]:
            problems.append(f"target changed since the patch was built: {f['target']}")
    if applied == len(manifest["files"]):
        return ["already applied: every target matches the patched content"]
    if applied:
        problems.append(f"partly applied: {applied} of {len(manifest['files'])} targets already patched")
    return problems


def list_changesets(package: Path = PACKAGE) -> list[str]:
    root = package / "changesets"
    return sorted(p.parent.name for p in root.glob("*/changeset.toml") if not p.parent.name.startswith("_"))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("list", help="list change sets")
    for cmd in ("build", "check"):
        sub.add_parser(cmd).add_argument("name")
    args = ap.parse_args(argv)

    if Path.cwd().resolve() != WORKSPACE:
        print(f"run from the workspace root ({WORKSPACE})", file=sys.stderr)
        return 2
    try:
        if args.cmd == "list":
            for n in list_changesets():
                print(n)
            return 0
        if args.cmd == "build":
            patch, manifest = build(args.name)
            info = json.loads(manifest.read_text(encoding="utf-8"))
            print(f"wrote {patch.relative_to(WORKSPACE)}  "
                  f"({info['summary']['added']} added, {info['summary']['modified']} modified)")
            print(f"wrote {manifest.relative_to(WORKSPACE)}")
            return 0
        problems = check(args.name)
        if not problems:
            print("OK: the patch can be applied to the current reference")
            return 0
        for p in problems:
            print(p)
        return 0 if problems[0].startswith("already applied") else 1
    except ChangeSetError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
