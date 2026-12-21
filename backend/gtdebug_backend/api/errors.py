"""Error types of the workbench backend; the HTTP layer maps ``status`` and ``code`` onto the response.

Defined here (L0) so the kernel (guard, jobs, settings, resources) can raise and catch them without importing the
bundle store. ``gtdebug_backend.store`` re-exports them: ``store.NotFound is errors.NotFound``. Class names are
part of user-visible messages (``f"{type(e).__name__}: {e}"``) and stay as they are.
"""
from __future__ import annotations

from typing import Any


class StoreError(Exception):
    """Base class: an expected failure with an HTTP status (500 unless a subclass says otherwise)."""
    status = 500
    code = "internal_error"

    def __init__(self, message: str, details: Any = None):
        super().__init__(message)
        self.message = message
        self.details = details


class NotFound(StoreError):
    status = 404
    code = "not_found"


class BadRequest(StoreError):
    status = 400
    code = "bad_request"


class Forbidden(StoreError):
    status = 403
    code = "forbidden"


class SchemaError(StoreError):
    """A bundle file violates schema v1. `details` is a list of 'path: problem' strings."""
    status = 422
    code = "schema_error"

    def __init__(self, source: str, problems: list[str]):
        shown = problems[:20]
        more = f" (+{len(problems) - 20} more)" if len(problems) > 20 else ""
        super().__init__(f"{source}: schema v1 violation: " + "; ".join(shown) + more, problems)
        self.source = source
        self.problems = problems


__all__ = ["BadRequest", "Forbidden", "NotFound", "SchemaError", "StoreError"]
