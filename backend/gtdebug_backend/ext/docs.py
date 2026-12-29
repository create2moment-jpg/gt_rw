"""Extension 'docs': the Markdown documents of the workspace for the Docs tab (features/docs_viewer.md). Read-only.

Routes (GET, under /api/x/docs):
  (root)          {name, documents: [{path, title, modified}], refs: {id: "path#anchor"}}
  page?path=      {path, title, modified, text}; 400 for a path that is no document, 404 when it is not there
  image?path=     {path, type: svg | png, data: base64}; same errors
  search?q=       {query, total, hits: [{path, title, heading, nth, snippet}]}, best first, at most 40
"""
from __future__ import annotations

from ..docs_pages import library
from ..store import BadRequest, NotFound

NAME = "docs"
DESCRIPTION = "Read and search the documents of the workspace"


def handle(app, method: str, parts: list[str], query: dict, body: bytes | None):
    if method not in ("GET", "HEAD"):
        raise BadRequest(f"{method} not allowed on /api/x/docs")
    root = app.workspace_root

    def arg(key: str) -> str:
        v = (query or {}).get(key) or ""
        return str(v[-1] if isinstance(v, list) else v)

    if not parts:
        return {"name": NAME, "documents": library.index(root), "refs": library.references(root)}
    if parts == ["page"]:
        return library.page(root, arg("path"))
    if parts == ["image"]:
        return library.picture(root, arg("path"))
    if parts == ["search"]:
        return library.search(root, arg("q"))
    raise NotFound(f"no docs route /api/x/docs/{'/'.join(parts)}")
