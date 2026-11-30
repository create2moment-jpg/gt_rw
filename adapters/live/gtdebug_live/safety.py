"""Safety rails of the live what-if server.

- :func:`check_bind_host`: the server binds to a loopback address only; anything else is refused unless the
  explicit ``allow_remote_bind`` flag is set (config/live.toml ``[server] allow_remote_bind`` or CLI flag).
- :class:`OutputRoot`: every file the server writes (session exports, logs) goes through it; paths are resolved
  (links followed) and must stay inside the configured root, which itself must not be or contain the read-only
  reference project (reuses ``gtdebug_capture.safety``).
- :class:`WeightGuard`: fingerprints all parameters and buffers of the model at start and re-checks after every
  intervention (``gtdebug_capture.explain.attrib.param_fingerprint`` / ``assert_unchanged``); a change raises
  ``ParameterChangedError`` and the server refuses further work. The fingerprint function is injectable (tests use
  fakes, no torch).
"""
from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Any, Callable

from gtdebug_capture.explain.attrib import ParameterChangedError, assert_unchanged, changed_entries
from gtdebug_capture.safety import SafetyError, assert_output_allowed, is_inside

LOOPBACK_HOSTS = {"127.0.0.1", "localhost", "::1", "[::1]"}


def is_loopback(host: str) -> bool:
    h = (host or "").strip().lower()
    return h in LOOPBACK_HOSTS or re.fullmatch(r"127(\.\d{1,3}){3}", h) is not None


def check_bind_host(host: str, allow_remote_bind: bool = False) -> str:
    """The host to bind; refuses non-loopback hosts (incl. 0.0.0.0) unless explicitly allowed."""
    if not isinstance(host, str) or not host:
        raise SafetyError("bind host missing")
    if is_loopback(host):
        return "::1" if host.strip("[]") == "::1" else ("127.0.0.1" if host == "localhost" else host)
    if not allow_remote_bind:
        raise SafetyError(f"refusing to bind the live server to {host!r}: only 127.0.0.1 / localhost / ::1 are "
                          f"allowed (set allow_remote_bind deliberately to override)")
    return host


class OutputRoot:
    """A directory the server may write into, and nothing else."""

    def __init__(self, root: Path | str, *, reference: Path | str | None = None,
                 workspace_root: Path | str | None = None) -> None:
        self.root = Path(os.path.realpath(str(root)))
        if reference is not None:
            assert_output_allowed(self.root, reference=reference, workspace_root=workspace_root,
                                  require_inside_workspace=workspace_root is not None)
        self.reference = reference

    def path(self, rel: str) -> Path:
        # "\\" and ":" are refused on every platform: on POSIX "..\x" is a legal file name and "C:/x" a relative
        # path, so allowing them would make the same export name mean different things on Windows and Linux
        if not isinstance(rel, str) or not rel or os.path.isabs(rel) or rel.startswith("/") or "\\" in rel or ":" in rel:
            raise SafetyError(f"output path must be relative to the output root, got {rel!r}")
        p = Path(os.path.realpath(str(self.root / rel)))
        if not is_inside(p, self.root):
            raise SafetyError(f"refusing to write outside the output root {self.root}: {rel!r}")
        if self.reference is not None and is_inside(p, self.reference):
            raise SafetyError(f"refusing to write inside the read-only reference: {p}")
        return p

    def write_json(self, rel: str, obj: Any) -> Path:
        p = self.path(rel)
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_name(p.name + ".tmp")
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(obj, f, indent=1, default=str)
        os.replace(tmp, p)
        return p


class WeightGuard:
    """Parameter/buffer fingerprint taken once; :meth:`check` after every intervention."""

    def __init__(self, module: Any, fingerprint: Callable[[Any], dict] | None = None,
                 grads: Callable[[Any], list] | None = None) -> None:
        if fingerprint is None:
            from gtdebug_capture.explain.attrib import param_fingerprint as fingerprint  # torch, lazily
        if grads is None:
            from gtdebug_capture.explain.attrib import grads_written as grads
        self.module = module
        self.fp = fingerprint
        self.grads = grads
        self.start = fingerprint(module)
        self.checks = 0
        self.broken: str | None = None

    def check(self, what: str = "intervention") -> dict:
        if self.broken:
            raise ParameterChangedError(f"weights changed earlier ({self.broken}); restart the live server")
        now = self.fp(self.module)
        self.checks += 1
        diff = changed_entries(self.start, now)
        g = self.grads(self.module)
        if diff or g:
            self.broken = f"{what}: changed {diff[:5]} grads {g[:5]}"
            if diff:
                assert_unchanged(self.start, now, f"model parameters/buffers after {what}")
            raise ParameterChangedError(f"parameter gradients written during {what}: {g[:5]}")
        return {"weights_unchanged": True, "checks": self.checks, "tensors": len(self.start)}
