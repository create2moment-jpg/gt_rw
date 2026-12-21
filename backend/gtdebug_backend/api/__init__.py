"""L0 contracts of the workbench (decision 0013): stable types every layer may import, importing nothing above them.

- ``errors``: the HTTP-mapped error types (``status``, ``code``) raised anywhere in the backend.
- ``capabilities``: the vocabulary of capability tokens (what a run provides, what a study or tab needs).
- ``protocols``: the extension Protocols, added card by card as each seam is introduced.

Rules: stdlib only; no import from any other ``gtdebug_backend`` module (tests/backend/test_layers.py); a breaking
change bumps ``PLUGIN_API_VERSION`` major.
"""
from __future__ import annotations

PLUGIN_API_VERSION = (1, 0)  # (major, minor): major = breaking change, minor = additions

__all__ = ["PLUGIN_API_VERSION"]
