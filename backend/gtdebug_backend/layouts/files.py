"""The layout store: repo layouts (read-only files) and local layouts (one TOML per layout, written atomically). Stdlib + model only.

Every file name is built from a validated id (``model.ID_RE``), never from client text; a file whose name and ``id`` differ is reported
and skipped. A local layout may not reuse the id of a repo layout. Copy-on-write: a local layout with ``based_on`` remembers the sha256 of
the repo file it was copied from, ``repo_changed`` tells when the repo file differs now.
"""
from __future__ import annotations

import contextlib
import os
import tempfile
import threading
from typing import Any

from . import model as M

MAX_LOCAL = 50
MAX_FILES = 200
SUFFIX = ".toml"


class NotFoundError(LookupError):
    """No such layout."""


class ConflictError(ValueError):
    """The id is taken (by a repo layout, or the local limit is reached)."""


class LayoutStore:
    def __init__(self, repo_dir: str, local_dir: str, check_value: M.ValueCheck) -> None:
        self.repo_dir = repo_dir
        self.local_dir = local_dir
        self.check_value = check_value
        self._lock = threading.Lock()

    # ------------------------------------------------------------------ reading
    def _read(self, folder: str, source: str) -> tuple[list[dict], list[str]]:
        out: list[dict] = []
        problems: list[str] = []
        try:
            entries = sorted(e.name for e in os.scandir(folder) if e.is_file() and e.name.endswith(SUFFIX))
        except OSError:
            return out, problems
        for name in entries[:MAX_FILES]:
            stem = name[:-len(SUFFIX)]
            if not M.valid_id(stem):
                problems.append(f"{source}/{name[:60]}: file name is not a layout id, skipped")
                continue
            try:
                with open(os.path.join(folder, name), "rb") as fh:
                    data = fh.read(M.MAX_BYTES + 1)
                doc, warns = M.loads(data, self.check_value)
            except (OSError, M.LayoutError, RecursionError) as e:
                problems.append(f"{source}/{name}: {str(e)[:200]}")
                continue
            if doc["id"] != stem:
                problems.append(f"{source}/{name}: id {doc['id']!r} differs from the file name, skipped")
                continue
            doc.update(source=source, sha=M.sha256_hex(data), warnings=warns)
            out.append(doc)
        return out, problems

    def snapshot(self) -> dict[str, Any]:
        """{layouts: [...repo then local...], problems: [...]}; ``repo_changed`` set on local copies whose repo file changed."""
        repo, p1 = self._read(self.repo_dir, "repo")
        local, p2 = self._read(self.local_dir, "local")
        by_repo = {d["id"]: d for d in repo}
        keep: list[dict] = []
        collisions: list[dict] = []
        for d in local:
            if d["id"] in by_repo:
                p2.append(f"local/{d['id']}.toml: the id now belongs to a repo layout, skipped (Settings > Layouts: Rename my copy)")
                collisions.append({"id": d["id"], "title": d["title"]})
                continue
            r = by_repo.get(d.get("based_on", ""))
            d["repo_changed"] = bool(r and d.get("based_on_sha") and r["sha"] != d["based_on_sha"])
            d["repo_missing"] = bool(d.get("based_on") and r is None)
            keep.append(d)
        return {"layouts": repo + keep, "problems": p1 + p2, "collisions": collisions}

    def get(self, lid: str) -> dict:
        if not M.valid_id(lid):
            raise NotFoundError("no such layout")
        for d in self.snapshot()["layouts"]:
            if d["id"] == lid:
                return d
        raise NotFoundError(f"no layout {lid!r}")

    # ------------------------------------------------------------------ writing
    def _path(self, lid: str) -> str:
        if not M.valid_id(lid):
            raise M.LayoutError("bad layout id")
        path = os.path.join(self.local_dir, lid + SUFFIX)
        if os.path.dirname(os.path.abspath(path)) != os.path.abspath(self.local_dir):
            raise M.LayoutError("bad layout id")
        return path

    def save_local(self, raw: Any) -> tuple[dict, list[str]]:
        """Validate and write one local layout (atomic). Returns (stored document, warnings)."""
        doc, warns = M.validate(raw, self.check_value)
        snap = {d["id"]: d for d in self.snapshot()["layouts"]}
        if snap.get(doc["id"], {}).get("source") == "repo":
            raise ConflictError(f"{doc['id']!r} is a repo layout: save a copy under another id")
        if doc["id"] not in snap and sum(1 for d in snap.values() if d["source"] == "local") >= MAX_LOCAL:
            raise ConflictError(f"at most {MAX_LOCAL} local layouts")
        repo = snap.get(doc["based_on"]) if doc["based_on"] else None
        if repo is not None and repo["source"] == "repo" and not doc["based_on_sha"]:
            doc["based_on_sha"] = repo["sha"]
        text = M.dumps(doc)
        data = text.encode("utf-8")
        if len(data) > M.MAX_BYTES:
            raise M.LayoutError(f"layout larger than {M.MAX_BYTES // 1024} KiB")
        path = self._path(doc["id"])
        with self._lock:
            os.makedirs(self.local_dir, exist_ok=True)
            fd, tmp = tempfile.mkstemp(prefix=".layout.", suffix=".tmp", dir=self.local_dir)
            try:
                with os.fdopen(fd, "wb") as fh:
                    fh.write(data)
                os.replace(tmp, path)
            except BaseException:
                with contextlib.suppress(OSError):
                    os.remove(tmp)
                raise
        r = repo if repo is not None and repo["source"] == "repo" else None
        flags = {"repo_changed": bool(r and doc["based_on_sha"] and r["sha"] != doc["based_on_sha"]),
                 "repo_missing": bool(doc["based_on"] and r is None)}
        return {**doc, **flags, "source": "local", "sha": M.sha256_hex(data)}, warns

    def delete_local(self, lid: str, *, shadowed: bool = False) -> None:
        """Remove a local layout file; ``shadowed`` is for a local file whose id a repo layout took over (the repo layout stays)."""
        path = self._path(lid)
        for d in ([] if shadowed else self.snapshot()["layouts"]):
            if d["id"] == lid and d["source"] == "repo":
                raise ConflictError("a repo layout cannot be deleted here (edit or remove the file in config/layouts)")
        with self._lock:
            try:
                os.remove(path)
            except FileNotFoundError:
                raise NotFoundError(f"no local layout {lid!r}") from None

    def rename_collision(self, lid: str) -> dict:
        """A local layout whose id a pulled repo layout now uses: save it under a free id and remove the old file."""
        snap = self.snapshot()
        if not any(c["id"] == lid for c in snap["collisions"]):
            raise NotFoundError(f"no colliding local layout {lid!r}")
        try:
            with open(self._path(lid), "rb") as fh:
                doc, _w = M.loads(fh.read(M.MAX_BYTES + 1), self.check_value)
        except FileNotFoundError:
            raise NotFoundError(f"no colliding local layout {lid!r}") from None
        taken = {d["id"] for d in snap["layouts"]}
        n = 1
        new = f"{lid[:35]}-mine"
        while new in taken:
            n += 1
            suffix = f"-mine{n}"
            new = f"{lid[:40 - len(suffix)]}{suffix}"  # ids are at most 40 characters
        doc["id"] = new
        stored, _ = self.save_local(doc)
        self.delete_local(lid, shadowed=True)
        return stored

    def import_text(self, text: str) -> tuple[dict, list[str]]:
        """A layout from TOML text, stored as a new local layout. A taken id gets a numeric suffix; nothing is overwritten."""
        doc, warns = M.loads(text, self.check_value)
        taken = {d["id"] for d in self.snapshot()["layouts"]}
        base = doc["id"]
        n = 1
        while doc["id"] in taken:
            n += 1
            suffix = f"-{n}"
            doc["id"] = base[:40 - len(suffix)] + suffix
        if doc["id"] != base:
            warns.append(f"id {base} was taken: stored as {doc['id']}")
        doc["based_on"], doc["based_on_sha"] = "", ""
        return self.save_local(doc)[0], warns

    def export_text(self, lid: str) -> str:
        d = self.get(lid)
        keys = ("id", "title", "description", "tabs", "start_tab", "based_on", "based_on_sha", "values", "tab")
        return M.dumps({k: d.get(k) for k in keys})
