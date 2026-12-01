"""Stdlib HTTP front-end of the live what-if server (``gtdebug.live/1`` under ``/v1/``), engine-agnostic.

Binds to 127.0.0.1 by default and refuses other hosts unless ``allow_remote_bind`` (safety.check_bind_host).
Requests whose ``Host`` header is not a loopback name are refused too (DNS-rebinding guard) unless remote binding
was allowed. Session exports are written only through the :class:`~gtdebug_live.safety.OutputRoot`.
"""
from __future__ import annotations

import concurrent.futures as cf
import json
import math
import re
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any
from urllib.parse import parse_qs, unquote, urlsplit

from . import LIVE_CODE_VERSION
from . import protocol as P
from . import timing as T
from .routes import dispatch
from .safety import OutputRoot, ParameterChangedError, SafetyError, check_bind_host, is_loopback
from .sessions import SessionError, SessionStore

MAX_BODY = 1 << 20
ORIGIN_RE = re.compile(r"^https?://(localhost|127\.0\.0\.1|\[::1\])(:\d{1,5})?$")


def _clean(o: Any) -> Any:
    if isinstance(o, float):
        return o if math.isfinite(o) else None
    if isinstance(o, dict):
        return {str(k): _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple, set)):
        return [_clean(v) for v in o]
    return o


def dumps(o: Any) -> bytes:
    with T.stage("encode", "json"):
        return json.dumps(_clean(o), separators=(",", ":"), default=str).encode("utf-8")


def _host_of(h: str) -> str:
    """Host name of a Host header value (port stripped; IPv6 literals keep their brackets)."""
    if h.startswith("["):
        return h.split("]")[0] + "]"
    return h.rsplit(":", 1)[0] if ":" in h else h


def error_doc(e: BaseException) -> tuple[int, dict]:
    if isinstance(e, (SessionError, P.InterventionError)):
        st, code, msg = getattr(e, "status", 400), getattr(e, "code", "bad_request"), getattr(e, "message", str(e))
    elif isinstance(e, P.UnsupportedIntervention):
        return e.status, {"error": {"status": e.status, "code": e.code, "message": str(e),
                                    "details": {"op": e.op, "reason": e.reason}}}
    elif isinstance(e, ParameterChangedError):
        st, code, msg = 500, "weights_changed", str(e)
    elif isinstance(e, SafetyError):
        st, code, msg = 403, "forbidden", str(e)
    else:
        st, code, msg = 500, "internal_error", f"{type(e).__name__}: {e}"
    return st, {"error": {"status": st, "code": code, "message": msg, "details": None}}


class LiveServer:
    def __init__(self, store: SessionStore, *, output_root: OutputRoot | None = None, allow_remote: bool = False,
                 frames_of=None, verbose: bool = False, request_timeout_s: float | None = 120.0,
                 workers: int = 8) -> None:
        self.store = store
        # hang guard: every request runs on a bounded pool and the HTTP thread waits at most request_timeout_s
        # (None = inline, no timeout); a timed-out session is marked unhealthy so later requests fail fast
        self.request_timeout_s = request_timeout_s
        self._pool = cf.ThreadPoolExecutor(max_workers=max(1, workers), thread_name_prefix="gtwb-live")
        self.timeouts = 0
        self.output_root = output_root
        self.allow_remote = allow_remote
        self.frames_of = frames_of
        self.verbose = verbose
        self.httpd: ThreadingHTTPServer | None = None

    def save_export(self, sid: str, doc: dict) -> str:
        if self.output_root is None:
            raise SessionError("no output root configured", 404, "not_found")
        rel = f"exports/{re.sub(r'[^A-Za-z0-9_-]', '_', sid)}_{int(time.time())}.json"
        self.output_root.write_json(rel, doc)
        return rel

    def handle_timed(self, method: str, path: str, headers: dict, body: bytes | None) -> tuple[int, bytes, str]:
        """``handle`` under a stage recorder (W31): (status, JSON bytes, Server-Timing value)."""
        t0 = time.perf_counter()
        with T.recording() as rec:
            st, data = self.handle(method, path, headers, body)
        try:
            timing = T.server_timing(rec, elapsed_ms=(time.perf_counter() - t0) * 1000.0)
        except Exception:   # timing never breaks a response
            timing = ""
        return st, data, timing

    def handle(self, method: str, path: str, headers: dict, body: bytes | None) -> tuple[int, bytes]:
        """One request -> (status, JSON bytes). Pure (no socket): unit-testable."""
        host = _host_of(headers.get("Host") or headers.get("host") or "")
        if host and not is_loopback(host) and not self.allow_remote:
            return 403, dumps({"error": {"status": 403, "code": "forbidden",
                                         "message": f"Host {host!r} refused: the live server answers loopback only"}})
        u = urlsplit(path)
        segs = [unquote(s) for s in u.path.split("/") if s]
        if not segs or segs[0] != "v1":
            if segs in ([], ["health"]):
                return 200, dumps({"ok": True, "api_version": P.API_VERSION, "version": LIVE_CODE_VERSION})
            return 404, dumps({"error": {"status": 404, "code": "not_found", "message": "routes live under /v1/"}})
        if any(s in ("..", ".") for s in segs):
            return 400, dumps({"error": {"status": 400, "code": "bad_request", "message": "bad path"}})
        q = parse_qs(u.query, keep_blank_values=True)
        try:
            if segs[1:] == ["health"]:
                return 200, dumps({"ok": True, "api_version": P.API_VERSION, "version": LIVE_CODE_VERSION,
                                   "engines": sorted(self.store.engines)})
            if segs[1:] == ["guard"]:
                return 200, dumps(self.guard(method, body))
            res = self._run(lambda: dispatch(self.store, method, segs[1:], q, body, frames_of=self.frames_of,
                                             save_export=self.save_export), segs[1:])
            return 200, dumps(res)
        except Exception as e:  # noqa: BLE001 - every error becomes a JSON envelope
            st, doc = error_doc(e)
            return st, dumps(doc)

    def _run(self, fn: Any, parts: list[str]) -> Any:
        if self.request_timeout_s is None:
            return fn()
        fut = self._pool.submit(T.wrap(fn))     # the request's stage recorder follows onto the pool thread
        try:
            return fut.result(timeout=self.request_timeout_s)
        except cf.TimeoutError:
            self.timeouts += 1
            reason = f"a request exceeded {self.request_timeout_s:g} s"
            if len(parts) >= 2 and parts[0] == "sessions":
                self.store.mark_unhealthy(parts[1], reason)
            raise SessionError(f"{reason}; the work continues in the background and the session is marked "
                               "unhealthy (delete it and open a new one)", 504, "deadline_exceeded") from None

    def guard(self, method: str, body: bytes | None) -> dict:
        """GET/POST /v1/guard: GPU guard status; POST {replay_batch_cap, release_vram} from the workbench guard."""
        b: dict = {}
        if method == "POST" and body:
            try:
                b = json.loads(body.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError) as e:
                raise SessionError(f"body is not JSON: {e}") from None
            if not isinstance(b, dict):
                raise SessionError("body must be a JSON object")
        out: dict[str, Any] = {"timeouts": self.timeouts, "request_timeout_s": self.request_timeout_s, "engines": {}}
        for name, eng in self.store.engines.items():
            if method == "POST" and hasattr(eng, "guard_control"):
                out["engines"][name] = eng.guard_control(b)
            elif hasattr(eng, "guard_status"):
                out["engines"][name] = eng.guard_status()
        return out

    def make_handler(self):
        srv = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"
            server_version = "gtdebug-live/" + LIVE_CODE_VERSION
            # TCP_NODELAY: headers and body are separate small writes; with Nagle on, a reused keep-alive
            # connection waits ~40 ms on Linux for the client's delayed ACK (docs/research/scale_benchmark.md)
            disable_nagle_algorithm = True

            def log_message(self, fmt, *args):
                if srv.verbose:
                    super().log_message(fmt, *args)

            def _go(self, method: str):
                body = None
                if method in ("POST", "PUT", "DELETE"):
                    self.close_connection = True
                    n = self.headers.get("Content-Length")
                    if n is not None and n.isdigit():
                        if int(n) > MAX_BODY:
                            return self._send(413, dumps({"error": {"status": 413, "code": "too_large", "message": "body too large"}}))
                        body = self.rfile.read(int(n))
                st, data, timing = srv.handle_timed(method, self.path, dict(self.headers.items()), body)
                self._send(st, data, timing)

            def _send(self, st: int, data: bytes, timing: str = ""):
                self.send_response(st)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Content-Length", str(len(data)))
                self.send_header("Cache-Control", "no-store")
                if timing:
                    self.send_header("Server-Timing", timing)
                origin = self.headers.get("Origin")
                if origin and ORIGIN_RE.match(origin):
                    self.send_header("Access-Control-Allow-Origin", origin)
                    self.send_header("Vary", "Origin")
                    self.send_header("Access-Control-Allow-Methods", "GET, POST, DELETE, OPTIONS")
                    self.send_header("Access-Control-Allow-Headers", "Content-Type")
                    self.send_header("Access-Control-Expose-Headers", "Server-Timing")
                self.end_headers()
                if self.command != "HEAD":
                    self.wfile.write(data)

            def do_GET(self):
                self._go("GET")

            def do_HEAD(self):
                self._go("HEAD")

            def do_POST(self):
                self._go("POST")

            def do_DELETE(self):
                self._go("DELETE")

            def do_OPTIONS(self):
                self._send(204, b"")

        return Handler

    def bind(self, host: str = "127.0.0.1", port: int = 8790) -> ThreadingHTTPServer:
        h = check_bind_host(host, self.allow_remote)
        cls = ThreadingHTTPServer
        if ":" in h:
            import socket

            class V6(ThreadingHTTPServer):
                address_family = socket.AF_INET6
            cls = V6
        self.httpd = cls((h.strip("[]"), port), self.make_handler())
        self.httpd.daemon_threads = True
        return self.httpd

    def serve_background(self, host: str = "127.0.0.1", port: int = 0) -> tuple[threading.Thread, int]:
        httpd = self.bind(host, port)
        t = threading.Thread(target=httpd.serve_forever, daemon=True)
        t.start()
        return t, httpd.server_address[1]

    def shutdown(self) -> None:
        self._pool.shutdown(wait=False, cancel_futures=True)
        if self.httpd is not None:
            self.httpd.shutdown()
            self.httpd.server_close()
            self.httpd = None
