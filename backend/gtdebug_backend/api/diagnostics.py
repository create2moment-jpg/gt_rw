"""Diagnostics contract (P1.3): the check record, the status vocabulary and the seam through which a package
contributes real-data checks, so ``sensors`` need not import ``diagnostics``. Stdlib only.

- ``OK`` / ``WARN`` / ``FAIL``: check statuses.
- ``check(...)``: builds one check record ``{id, group, title, status, detail, hint?, data?, ms?}``.
- ``RunSample``: the sample frame of one run a real-data check reads (``shared`` carries values between checks,
  e.g. the point clouds read by the points check and used by the ego and health checks).
- ``DiagnosticCheck``: one contributed real-data check. A package exposes ``DIAGNOSTIC_CHECKS: list[DiagnosticCheck]``;
  ``diagnostics`` runs all contributions ordered by ``order`` (ties keep list order).
"""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

OK, WARN, FAIL = "ok", "warn", "fail"


def check(cid: str, group: str, title: str, status: str, detail: str, hint: str | None = None,
          data: Any = None, ms: float | None = None) -> dict:
    out: dict[str, Any] = {"id": cid, "group": group, "title": title, "status": status, "detail": detail}
    if hint:
        out["hint"] = hint
    if data is not None:
        out["data"] = data
    if ms is not None:
        out["ms"] = round(ms, 1)
    return out


@dataclass
class RunSample:
    """Sample frame of one run: ``run`` (store Run), ``seq`` / ``ix`` (first frame of the first sequence),
    ``frame`` (its decoded JSON), ``cams`` (its camera calibrations), ``model_cams`` (camera ids of the model)."""
    run: Any
    rid: str
    seq: str
    ix: int
    frame: dict
    cams: list
    model_cams: list
    shared: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class DiagnosticCheck:
    """A real-data check: ``run(sample)`` returns zero or more check records (see ``check``)."""
    name: str
    order: int
    run: Callable[[RunSample], list[dict]]
