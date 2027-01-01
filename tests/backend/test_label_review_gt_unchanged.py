"""The judging of ground truth suspicions as it was before a second source came: ids, draw, answers to the page, the stored line and the table, byte for byte.
The hashes were made with the code of commit e7cb2a3. A change here loses or reorders answers people have already given."""
from __future__ import annotations

import hashlib
import json
import types
import uuid
from datetime import UTC, datetime

import pytest
from gtdebug_backend.ext import label_review as ROUTES
from gtdebug_backend.settings import registry as REG
from test_label_review import Review, table

BEFORE = {"queue": "07ce22ab49c0aff5", "largest": "9273848f64926b9c", "judge": "08e3b4d16829506c", "line": "739cc1faf1247549", "summary": "9708a4e62e0d2b3f", "table": "a7c424a40f6d2547"}


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()[:16]


def text(doc: object, folder: str) -> bytes:
    """The order of the keys counts too: the line is stored like this. Without the folder of this test, the same on Windows and Linux."""
    return json.dumps(doc, ensure_ascii=False).replace(json.dumps(folder)[1:-1], "").replace("\\\\", "/").encode()


@pytest.fixture()
def review(tmp_path, monkeypatch):
    e = Review(tmp_path, monkeypatch)
    moment = types.SimpleNamespace(now=lambda _tz: datetime(2027, 1, 1, 10, 0, tzinfo=UTC))
    monkeypatch.setattr(ROUTES, "datetime", moment)
    monkeypatch.setattr(ROUTES, "uuid", types.SimpleNamespace(uuid4=lambda: uuid.UUID(int=7)))
    yield e
    REG.set_registry(e.prev)


def test_ids_draw_answers_line_and_table_are_as_before(review, tmp_path):
    folder = str(tmp_path)
    got = {"queue": digest(text(review.ask("queue"), folder)), "largest": digest(text(review.ask("queue", order="largest"), folder))}
    first = review.ask("queue")["cases"][0]["case_id"]
    got["judge"] = digest(text(review.ask("judge", case_id=first, verdict="label_wrong", note="=half a metre"), folder))
    got["line"] = digest(review.file.read_bytes())
    got["summary"] = digest(text(review.ask("summary"), folder))
    got["table"] = digest(table(review.app, "test"))
    assert got == BEFORE
