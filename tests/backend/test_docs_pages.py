"""The Docs tab: which files are documents, titles, search order, and that no other file can be read (docs_pages/library.py, ext/docs.py)."""
from __future__ import annotations

import base64
import os
import re
import subprocess
import sys
from types import SimpleNamespace

import helpers
import pytest
from gtdebug_backend.docs_pages import library as L
from gtdebug_backend.ext import docs as X
from gtdebug_backend.store import BadRequest, NotFound


def put(root, rel: str, text: str = "# T\n") -> None:
    p = root / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(text, encoding="utf-8")


@pytest.fixture
def ws(tmp_path):
    root = tmp_path / "ws"
    put(root, "README.md", "# Start\n")
    put(root, "docs/a/one.md", "---\n```sh\n# not a title\n```\n# The **lidar** [time](x.md) `check`\ntext\n## Fix\nshift the lidar clock\n")
    put(root, "docs/two.md", "no heading, the clock and the lidar\n")
    put(root, "docs/.hidden/x.md")
    put(root, "docs/key.toml", "secret")
    put(root, "config/x.md")
    put(root, "secret.md.txt", "secret")
    return root


def test_only_markdown_of_the_document_folders_is_listed(ws):
    assert [(d["path"], d["title"]) for d in L.index(str(ws))] == [("docs/a/one.md", "The lidar time check"), ("docs/two.md", "two"), ("README.md", "Start")]


@pytest.mark.parametrize("path", ["", "docs", "docs/key.toml", "../out.md", "docs/../../out.md", "docs/./two.md", "docs//two.md", "/etc/x.md", "C:/x.md", "docs\\two.md",
                                  "docs/two.md:s.md", "docs/a\0.md", "docs/.hidden/x.md", "config/x.md"])
def test_a_path_that_is_no_document_is_refused(ws, path):
    put(ws.parent, "out.md")
    with pytest.raises(BadRequest):
        L.page(str(ws), path)


def test_a_missing_or_too_large_document_is_not_found(ws, monkeypatch):
    for path in ("docs/none.md", "docs/none/x.md", "docs/two.md/x.md"):
        with pytest.raises(NotFound):
            L.page(str(ws), path)
    monkeypatch.setattr(L, "MAX_BYTES", 10)
    with pytest.raises(NotFound):
        L.page(str(ws), "docs/two.md")


def test_links_out_of_the_workspace_are_not_followed(ws):
    out = ws.parent / "out"
    put(out, "x.md", "secret")
    link = ws / "docs" / "link"
    if sys.platform == "win32":
        subprocess.run(["cmd", "/c", "mklink", "/J", str(link), str(out)], check=True, capture_output=True)
    else:
        os.symlink(out, link)
        os.symlink(out / "x.md", ws / "docs" / "l.md")
        with pytest.raises(NotFound):
            L.page(str(ws), "docs/l.md")
    assert all("link" not in d["path"] and d["path"] != "docs/l.md" for d in L.index(str(ws)))
    with pytest.raises(NotFound):
        L.page(str(ws), "docs/link/x.md")


def test_search_needs_every_word_and_puts_titles_first(ws):
    r = L.search(str(ws), "LIDAR clock")
    assert r["total"] == 2 and [h["path"] for h in r["hits"]] == ["docs/a/one.md", "docs/two.md"]
    assert r["hits"][0]["heading"] == "Fix" and r["hits"][0]["snippet"] == "shift the lidar clock"
    assert L.search(str(ws), "lidar absent")["total"] == 0 and L.search(str(ws), "  ")["hits"] == []


def test_the_routes(ws):
    app = SimpleNamespace(workspace_root=str(ws))
    assert len(X.handle(app, "GET", [], {}, None)["documents"]) == 3
    assert X.handle(app, "GET", ["page"], {"path": "README.md"}, None)["text"] == "# Start\n"
    assert X.handle(app, "GET", ["search"], {"q": ["clock"]}, None)["total"] == 2
    with pytest.raises(BadRequest):
        X.handle(app, "POST", [], {}, b"{}")
    with pytest.raises(NotFound):
        X.handle(app, "GET", ["other"], {}, None)


def test_every_document_of_this_repository_can_be_opened():
    docs = L.index(helpers.WS)
    assert all(L.page(helpers.WS, d["path"])["title"] == d["title"] for d in docs)


def test_no_diagram_text_uses_what_ends_a_statement_or_a_reserved_name():
    """A `;` in a message and a participant called Loop stop the diagram library: the page would show the source instead."""
    bad = []
    for doc in L.index(helpers.WS):
        for block in re.findall(r"```mermaid\n(.*?)```", L.page(helpers.WS, doc["path"])["text"], re.S):
            if re.match(r"\s*(sequenceDiagram|stateDiagram)", block) and re.search(r";|participant (loop|end|opt|alt|par|note)\b", block, re.I):
                bad.append(doc["path"])
    assert not bad


def test_an_id_leads_to_the_file_or_the_row_that_explains_it(tmp_path):
    put(tmp_path, "docs/p/FP-10_time.md")
    put(tmp_path, "docs/a/R-1_x.md")
    put(tmp_path, "docs/b/R-1_y.md")                       # two files: no link is better than a wrong one
    put(tmp_path, "docs/g/11_findings.md", "| ID | T |\n|---|---|\n| F-98 | box |\n```\n| F-99 | code |\n```\n")
    put(tmp_path, "docs/h/11_findings.md", "| F-98 | the same id, later |\n")
    put(tmp_path, "features/G-1_no.md")
    got = L.references(str(tmp_path))
    assert got["FP-10"] == "docs/p/FP-10_time.md"
    assert got["F-98"] == "docs/g/11_findings.md#f-98"
    assert "R-1" not in got and "G-1" not in got


def test_a_hit_names_which_of_equal_headings_it_means_and_skips_diagram_text(tmp_path):
    put(tmp_path, "docs/a.md", "# T\n```mermaid\nA[zebra] --> B\n```\n## Same\nx\n## Same\nthe zebra\n")
    hit = L.search(str(tmp_path), "zebra")["hits"][0]
    assert (hit["heading"], hit["nth"], hit["snippet"]) == ("Same", 1, "the zebra")


def test_every_concern_has_a_state():
    text = L.page(helpers.WS, "docs/improvement_plans/CONCERNS.md")["text"]
    entries = re.findall(r"^### ([DME]\d+) .*\n(.*)$", text, re.M)
    assert len(entries) >= 35
    assert not [k for k, line in entries if not re.match(r"- \*\*State:\*\* (open|confirmed|cleared|fixed)\b", line)]


def test_a_picture_is_read_and_nothing_else(ws, monkeypatch):
    put(ws, "docs/f/x.svg", "<svg/>")
    put(ws, "docs/f/x.html", "secret")
    put(ws, "config/x.svg", "secret")
    put(ws.parent, "out.svg", "secret")
    got = L.picture(str(ws), "docs/f/x.svg")
    assert (got["type"], base64.b64decode(got["data"])) == ("svg", b"<svg/>")
    assert X.handle(SimpleNamespace(workspace_root=str(ws)), "GET", ["image"], {"path": ["docs/f/x.svg"]}, None) == got
    for path in ("", "docs/f/x.html", "docs/two.md", "config/x.svg", "../out.svg", "docs/../../out.svg", "docs/.hidden/x.svg", "docs\\f\\x.svg", "/x.svg", "C:/x.svg"):
        with pytest.raises(BadRequest):
            L.picture(str(ws), path)
    with pytest.raises(NotFound):
        L.picture(str(ws), "docs/f/none.svg")
    monkeypatch.setattr(L, "MAX_BYTES", 3)
    with pytest.raises(NotFound):
        L.picture(str(ws), "docs/f/x.svg")


def test_the_figures_of_the_documents_are_up_to_date_and_there():
    done = subprocess.run([sys.executable, "-B", os.path.join(helpers.WS, "tools", "docs_figures", "build.py"), "--check"], capture_output=True, text=True, check=False, timeout=60)
    assert done.returncode == 0, done.stdout + done.stderr
