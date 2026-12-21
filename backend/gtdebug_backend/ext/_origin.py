"""Same-origin check for the POST routes of the aeb extensions (server.py calls an extension's ``request_guard`` before ``handle``).

A mutating request from a browser carries an ``Origin`` header: if it is present it must be this server's own origin (the Host the
request was sent to), so another site open in the same browser cannot post verdicts or start screenings. A request without Origin
(curl, scripts, the tests) is not refused. On a loopback-bound server the Host must be a loopback name too (DNS rebinding). The
global server rules are untouched; GET routes are never checked here. Not an extension: a helper of ``aeb.py``, ``aeb_review.py``, ``radar_attrs.py`` and ``integ_ref/mf_bridge_ext.py`` (which also uses ``launch_gate`` and ``require_json``).
"""
from __future__ import annotations

import os
import re

from ..api.errors import Forbidden

_LOOPBACK_HOST = re.compile(r"^(localhost|127\.0\.0\.1|\[::1\])(:\d{1,5})?$")
LOOPBACK_BIND = ("127.0.0.1", "localhost", "::1", "[::1]")


def same_origin_guard(app, method: str, headers, subject: str) -> None:
    if method in ("GET", "HEAD", "OPTIONS"):
        return
    host = (headers.get("Host") or "").strip().lower()
    if str(getattr(app, "bind_host", "127.0.0.1")) in LOOPBACK_BIND and host and not _LOOPBACK_HOST.match(host):
        raise Forbidden(f"{subject} answers only on the loopback address (Host {host!r})")
    origin = (headers.get("Origin") or "").strip()
    if origin and origin.split("://", 1)[-1].lower() != host:       # "null" (a sandboxed frame) never matches either
        raise Forbidden(f"cross-origin request refused (Origin {origin!r}) for {subject}")
    if (headers.get("Sec-Fetch-Site") or "").strip().lower() == "cross-site":
        raise Forbidden(f"cross-site request refused for {subject}")


def launch_gate(app, subject: str) -> None:
    """Starting a process is allowed only on a loopback-bound server, or where the owner set GTWB_ALLOW_LAUNCH=1 (the rule of Run Control,
    ext/launcher.py): on a LAN-bound backend any machine that can reach the port could otherwise start commands."""
    if str(getattr(app, "bind_host", "127.0.0.1")) not in LOOPBACK_BIND and os.environ.get("GTWB_ALLOW_LAUNCH") != "1":
        raise Forbidden(f"{subject}: starting commands is off while the workbench listens on {getattr(app, 'bind_host', '?')} (not loopback). "
                        "Bind 127.0.0.1 and use an SSH tunnel, or set GTWB_ALLOW_LAUNCH=1 where the backend runs")


def require_json(headers, subject: str) -> None:
    """A POST must say it is JSON: a cross-site HTML form cannot send application/json without a CORS preflight."""
    ctype = (headers.get("Content-Type") or "").split(";", 1)[0].strip().lower()
    if ctype != "application/json":
        raise Forbidden(f"{subject}: POST needs Content-Type: application/json")


def strict_guard(app, headers, subject: str) -> None:
    """For routes that list folders of this machine (also on GET, which ``same_origin_guard`` skips): on a loopback-bound server the Host must be
    a loopback name (DNS rebinding); a foreign Origin and ``Sec-Fetch-Site`` cross-site / same-site are refused, so no other web page can read the
    answer or make this server touch a path (an <img> or fetch to /setup/browse). Same rules as Run Control's file browser (ext/launcher.py)."""
    host = (headers.get("Host") or "").strip().lower()
    if str(getattr(app, "bind_host", "127.0.0.1")) in LOOPBACK_BIND and host and not _LOOPBACK_HOST.match(host):
        raise Forbidden(f"{subject} answers only on the loopback address (Host {host!r})")
    origin = (headers.get("Origin") or "").strip()
    if origin and origin.split("://", 1)[-1].lower() != host:
        raise Forbidden(f"cross-origin request refused (Origin {origin!r}) for {subject}")
    site = (headers.get("Sec-Fetch-Site") or "").strip().lower()
    if site in ("cross-site", "same-site"):
        raise Forbidden(f"cross-site request refused (Sec-Fetch-Site {site!r}) for {subject}")
