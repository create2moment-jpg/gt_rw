"""perfkit: analysis of the capture's raw profile records (stdlib only; a leaf: it imports nothing of this workspace).

The capture (``gtdebug_capture.perf``) measures and writes ``profile/records.jsonl`` + ``meta.json`` (schemas/profile.md);
perfkit turns them into ``summary.json``, a bottleneck verdict, ``report.md`` and a self-contained ``report.html``.
Both the capture (at the end of a run) and, later, the backend use the same code.
"""
from __future__ import annotations

SCHEMA_RAW = "gtdebug.perf.raw"
SCHEMA_SUMMARY = "gtdebug.perf.summary"
SCHEMA_VERSION = "1.0.0"
