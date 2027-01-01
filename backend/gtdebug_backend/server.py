"""Workbench HTTP API v1 (schemas/README.md) on the stdlib ThreadingHTTPServer.

Routes (GET unless noted):
  /api/health
  /api/plugins           every plugin with its state, routes and tabs
  /api/runs
  /api/runs/{run}/manifest
  /api/runs/{run}/profile                    resolved model profile (slot groups, capabilities, notes)
  /api/runs/{run}/summary                    [dist_thr, score_thr]
  /api/runs/{run}/frames/{seq}/{index}       [dist_thr, score_thr, dup_dist, loc_max, bg_dist, fov_max_valid]
  /api/runs/{run}/frames/{seq}/{index}/tensors
  /api/runs/{run}/frames/{seq}/{index}/blob  (Range)
  /api/runs/{run}/queries/{seq}/{index}/{slot}
  /api/runs/{run}/tracks/{seq}               [dist_thr, score_thr]  list; {"tracks": [], "unavailable"} without memory
  /api/compare/{runA}/{runB}/frames/{seq}/{index} [dist_thr, score_thr]
  /api/sessions, /api/sessions/{id} (GET, PUT, DELETE)
  /artifacts/{run}/...   static files from the run dir (Range)
  /  and /index.html     frontend/index.html
  /static/...            files under frontend/
  /plugins/{id}/static/... browser files of an enabled plugin (its static/ folder)
  /tests/frontend/...    browser unit tests (tests/frontend/), read-only
Errors are JSON: {"error": {"status", "code", "message", "details"}}.
"""
from __future__ import annotations

import contextlib
import hashlib
import json
import math
import mimetypes
import os
import re
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, unquote, urlsplit

from . import (
    SCHEMA_VERSION,
    SUPPORTED_SCHEMA_VERSIONS,
    __version__,
    codeversion,  # imported at start-up: the snapshot behind /api/health 'code.stale'
    workspace,
)
from .analysis import frame_with_analysis, params_from_query
from .compare import check_same_frames, comparable_runs, compare_frame
from .diagnostics import tier
from .lineage import query_record
from .multiroot_store import make_multi_root_store
from .resources.api import set_store_factory
from .sensors.warm import foreground
from .sessions import MAX_BYTES, SessionStore
from .stages import recording, server_timing, stage
from .store import BadRequest, Forbidden, NotFound, Store, StoreError, safe_join
from .store_virtual import VirtualRun

set_store_factory(make_multi_root_store)   # the resource kernel may not import the data layer (P1.7)

ORIGIN_RE = re.compile(r"^https?://(localhost|127\.0\.0\.1|\[::1\])(:\d{1,5})?$")
CONTENT_TYPES = {".js": "text/javascript; charset=utf-8", ".mjs": "text/javascript; charset=utf-8",
                 ".css": "text/css; charset=utf-8", ".html": "text/html; charset=utf-8",
                 ".json": "application/json; charset=utf-8", ".png": "image/png", ".jpg": "image/jpeg",
                 ".jpeg": "image/jpeg", ".svg": "image/svg+xml", ".bin": "application/octet-stream",
                 ".md": "text/markdown; charset=utf-8", ".txt": "text/plain; charset=utf-8",
                 ".ico": "image/x-icon", ".wasm": "application/wasm", ".map": "application/json"}
ARTIFACT_CACHE_CONTROL = "private, max-age=600"
PLUGIN_ASSET_TYPES = {e: CONTENT_TYPES[e] for e in (".js", ".css", ".json", ".svg", ".png")}
PLACEHOLDER = (b"<!doctype html><meta charset=utf-8><title>GT Workbench</title>"
               b"<p>frontend/index.html not found. The API is at <a href='/api/health'>/api/health</a>.</p>")


def plugin_asset(plugin_id: str, rel: str) -> tuple[str, str]:
    """(path, content type) of a browser file of an enabled plugin: only below its ``static/`` folder and only the types
    of PLUGIN_ASSET_TYPES. NotFound / Forbidden otherwise (a link that leaves the folder is Forbidden)."""
    from .plugins import registry

    plugin = next((p for p in registry().enabled() if p.id == plugin_id), None)
    ctype = PLUGIN_ASSET_TYPES.get(os.path.splitext(rel)[1].lower())
    if plugin is None or ctype is None:
        raise NotFound("not found")
    return safe_join(safe_join(str(plugin.root), "static"), rel), ctype


class RangeNotSatisfiable(StoreError):
    status = 416
    code = "range_not_satisfiable"


def parse_range(header: str | None, size: int):
    """(start, end_inclusive) for a single 'bytes=' range, None to send the whole file."""
    if not header:
        return None
    m = re.fullmatch(r"\s*bytes\s*=\s*(\d*)\s*-\s*(\d*)\s*", header)
    if not m:
        return None  # unsupported (e.g. multi-range): serve the full body
    a, b = m.groups()
    if a == "" and b == "":
        return None
    if a == "":
        n = int(b)
        if n == 0 or size == 0:
            raise RangeNotSatisfiable(f"unsatisfiable range {header!r}", {"size": size})
        return max(0, size - n), size - 1
    start = int(a)
    end = int(b) if b else size - 1
    if start >= size or end < start:
        raise RangeNotSatisfiable(f"unsatisfiable range {header!r}", {"size": size})
    return start, min(end, size - 1)


def _sanitize(o):
    if isinstance(o, float):
        return o if math.isfinite(o) else None
    if isinstance(o, dict):
        return {k: _sanitize(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_sanitize(v) for v in o]
    return o


def dumps(obj) -> bytes:
    try:
        s = json.dumps(obj, separators=(",", ":"), allow_nan=False)
    except ValueError:
        s = json.dumps(_sanitize(obj), separators=(",", ":"), allow_nan=False)
    return s.encode("utf-8")


def _run_provider():
    """The plugin that offers runs without a bundle (``[provides.data] runs``), or None. Asked every time, so switching works at once."""
    from .plugins import registry

    return registry().data_module("runs")


class App:
    def __init__(self, runs_dir: str, sessions_dir: str, frontend_dir: str, verbose: bool = False,
                 workspace_root: str | None = None):
        self.store = Store(runs_dir, _run_provider)
        self.sessions = SessionStore(sessions_dir)
        self.frontend_dir = os.path.realpath(frontend_dir)
        # Browser unit tests of the frontend (tests/frontend next to frontend/), read-only.
        self.frontend_tests_dir = os.path.realpath(os.path.join(os.path.dirname(self.frontend_dir), "tests", "frontend"))
        self.verbose = verbose
        # Workspace root: extension modules keep their data under it (e.g. artifacts/evidence). Without one, the
        # parent of frontend/ (tests build an App around a temporary folder).
        self.workspace_root = os.path.realpath(workspace_root) if workspace_root else os.path.dirname(self.frontend_dir)
        self.ext_state: dict = {}  # per-extension caches, keyed by extension name
        # RAM budget for all registered caches: config/cache.toml [ram] max_mb, env GTWB_RAM_MAX_MB (W24)
        from .resources.registry import registry
        self.ram = registry.configure(self.workspace_root)
        # W26 diagnostics: request timing ring buffer; W25 settings: advanced.* (window, request logging)
        from .diagnostics.timing import DEFAULT_WINDOW, RequestTimings
        from .settings.registry import get as setting
        self.started_at = time.time()
        self.port: int | None = None
        self.server: ThreadingHTTPServer | None = None      # set by main; restart.py stops it
        self.restart = False
        self.bind_host: str = "127.0.0.1"   # set by make_server; Run Control checks it
        self.timings = RequestTimings(int(setting("advanced.diagnostics_window", DEFAULT_WINDOW)))
        self.verbose = verbose or bool(setting("advanced.debug_logging", False))
        # the RAM budget from the settings registry (hardware (auto) < config < user < env), not only config/cache.toml
        ram_mb, free_mb = setting("resources.ram.max_mb", None), setting("resources.ram.min_free_mb", None)
        if isinstance(ram_mb, (int, float)) and ram_mb > 0:
            self.ram = registry.set_budget(float(ram_mb), float(free_mb) if isinstance(free_mb, (int, float)) else None)


def _segments(path: str) -> list[str]:
    raw = path.split("/")
    segs = []
    for s in raw[1:]:
        d = unquote(s)
        if d in ("..", ".") or "\x00" in d or "/" in d or "\\" in d:
            raise Forbidden(f"illegal path segment {d!r}")
        segs.append(d)
    while segs and segs[-1] == "":
        segs.pop()
    if any(s == "" for s in segs):
        raise NotFound("empty path segment")
    return segs


def _int(s: str, what: str) -> int:
    if not re.fullmatch(r"\d{1,9}", s):
        raise BadRequest(f"{what} must be a non-negative integer, got {s!r}")
    return int(s)


def make_handler(app: App):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"
        server_version = "gtdebug-backend/" + __version__
        # TCP_NODELAY (StreamRequestHandler.setup): the headers and the body go out as separate small writes; with
        # Nagle on, every small response on a reused keep-alive connection waits ~40 ms on Linux for the client's
        # delayed ACK (W32, docs/research/scale_benchmark.md)
        disable_nagle_algorithm = True

        def log_message(self, fmt, *args):
            if app.verbose:
                super().log_message(fmt, *args)

        def send_response(self, code, message=None):
            self._status = code   # for the request timing ring buffer (W26)
            super().send_response(code, message)

        # ---------------------------------------------------------- plumbing
        def _cors(self):
            origin = self.headers.get("Origin")
            if origin and ORIGIN_RE.match(origin):
                self.send_header("Access-Control-Allow-Origin", origin)
                self.send_header("Vary", "Origin")
                self.send_header("Access-Control-Allow-Methods", "GET, HEAD, POST, PUT, DELETE, OPTIONS")
                self.send_header("Access-Control-Allow-Headers", "Content-Type, Range")
                self.send_header("Access-Control-Expose-Headers",
                                 "Content-Range, Content-Length, Accept-Ranges, X-Compute-Ms, ETag, X-Source-Tier, X-Disk-Class, "
                                 "Server-Timing, X-GTWB-Decimated")

        def _timing(self):
            """W31: Server-Timing of this request so far (stages.py; unattributed server time as compute "other")."""
            rec, t0 = getattr(self, "_stage_rec", None), getattr(self, "_t0", None)
            if rec is None or t0 is None:
                return
            try:
                v = server_timing(rec, elapsed_ms=(time.perf_counter() - t0) * 1000.0)
            except Exception:   # timing must never break a response
                return
            if v:
                self.send_header("Server-Timing", v)

        def _send_bytes(self, status: int, body: bytes | memoryview, ctype: str, extra: dict | None = None, head=False):
            self.send_response(status)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            if "Cache-Control" not in (extra or {}):
                self.send_header("Cache-Control", "no-store")
            for k, v in {**(extra or {}), **(getattr(self, "_guard_headers", None) or {})}.items():
                self.send_header(k, v)
            self._timing()
            self._cors()
            self.end_headers()
            if not head:
                self.wfile.write(body)

        def _json(self, obj, status=200, t0=None):
            extra = None
            if t0:
                ms = (time.perf_counter() - t0) * 1000
                extra = {"X-Compute-Ms": f"{ms:.1f}", "X-Source-Tier": tier.json_tier(ms)}
            with stage("encode", "json") as st:
                body = dumps(obj)
                st.desc = f"json {len(body) // 1024} KB"
            self._send_bytes(status, body, "application/json; charset=utf-8", extra, head=self.command == "HEAD")

        def _error(self, e: StoreError):
            extra = None
            if isinstance(e, RangeNotSatisfiable):
                extra = {"Content-Range": f"bytes */{(e.details or {}).get('size', 0)}"}
            extra = {**(extra or {}), **(getattr(e, "headers", None) or {})} or None   # guard: Retry-After
            body = dumps({"error": {"status": e.status, "code": e.code, "message": e.message,
                                    "details": e.details}})
            self._send_bytes(e.status, body, "application/json; charset=utf-8", extra,
                             head=self.command == "HEAD")

        def _file(self, path: str, ctype: str | None = None, cache: str = "no-cache", nosniff: bool = False):
            """Static file with Range, a weak ETag (size + mtime) and 304 on If-None-Match. ``cache`` is the
            Cache-Control value: run artifacts (camera JPEGs) may be reused for a few minutes without revalidation."""
            try:
                st = os.stat(path)
            except OSError:
                raise NotFound("file not found") from None
            if not os.path.isfile(path):
                raise NotFound("file not found")
            size = st.st_size
            etag = f'W/"{size:x}-{st.st_mtime_ns:x}"'
            inm = self.headers.get("If-None-Match")
            if inm and not self.headers.get("Range") and etag in [t.strip() for t in inm.split(",")]:
                self.send_response(304)
                self.send_header("ETag", etag)
                self.send_header("Cache-Control", cache)
                self._timing()
                self._cors()
                self.end_headers()
                return
            rng = parse_range(self.headers.get("Range"), size)
            if ctype is None:
                ext = os.path.splitext(path)[1].lower()
                ctype = CONTENT_TYPES.get(ext) or mimetypes.guess_type(path)[0] or "application/octet-stream"
            start, end = (0, size - 1) if rng is None else rng
            length = max(0, end - start + 1)
            self.send_response(206 if rng else 200)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(length))
            self.send_header("Accept-Ranges", "bytes")
            self.send_header("Cache-Control", cache)
            self.send_header("ETag", etag)
            self.send_header("X-Source-Tier", "disk")
            self.send_header("X-Disk-Class", tier.disk_class(path))
            if nosniff:
                self.send_header("X-Content-Type-Options", "nosniff")
            if rng:
                self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
            self._timing()
            self._cors()
            self.end_headers()
            if self.command == "HEAD" or length == 0:
                return
            with open(path, "rb") as f:
                f.seek(start)
                left = length
                while left > 0:
                    chunk = f.read(min(65536, left))
                    if not chunk:
                        break
                    self.wfile.write(chunk)
                    left -= len(chunk)

        def _content(self, body: bytes | memoryview, ctype: str):
            """Bytes that are no file (a virtual run): ETag from the content, 304, Range. Always revalidated."""
            etag = f'"{hashlib.blake2b(body, digest_size=12).hexdigest()}"'
            extra = {"ETag": etag, "Cache-Control": "private, no-cache", "Accept-Ranges": "bytes", "X-Source-Tier": "original",
                     "X-Content-Type-Options": "nosniff"}
            inm = self.headers.get("If-None-Match")
            head = self.command == "HEAD"
            if inm and not self.headers.get("Range") and etag in [t.strip() for t in inm.split(",")]:
                return self._send_bytes(304, b"", ctype, extra, head=True)
            rng = parse_range(self.headers.get("Range"), len(body))
            if rng is None:
                return self._send_bytes(200, body, ctype, extra, head=head)
            start, end = rng
            return self._send_bytes(206, body[start:end + 1], ctype, {**extra, "Content-Range": f"bytes {start}-{end}/{len(body)}"}, head=head)

        def _dispatch(self, method: str):
            t0 = time.perf_counter()
            if method in ("PUT", "POST", "DELETE"):
                self.close_connection = True  # never reuse a connection whose body may be unread
            self._status = 0
            self._t0 = t0
            rec_ctx = recording()   # W31 stage timing of this request (stages.py), emitted as Server-Timing
            self._stage_rec = rec_ctx.__enter__()
            from .jobs import resume as job_resume
            job_resume.begin(method, self.path)   # recorded only if a job answers 202 (restart resume)
            try:
                u = urlsplit(self.path)
                segs = _segments(u.path)
                q = {k: v[-1] for k, v in parse_qs(u.query, keep_blank_values=True).items()}
                from .guard.http import serve  # memory / hang guard: health fast path, deadlines, admission

                def route() -> None:
                    with foreground():   # server-side read-ahead (sensors/warm.py) waits while requests are served
                        self._route(method, segs, q, t0)
                serve(self, app, method, segs, q, t0, route)
            except StoreError as e:
                self._error(e)
            except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                pass
            except Exception as e:  # pragma: no cover - last-resort JSON error
                self._error(StoreError(f"{type(e).__name__}: {e}"))
            finally:
                rec_ctx.__exit__(None, None, None)
                self._drain_body(method)
                if method != "OPTIONS":
                    st = {r["name"]: r["dur"] for r in self._stage_rec.merged()}
                    app.timings.record(method, self.path, self._status, (time.perf_counter() - t0) * 1000, st)
                self._stage_rec = None

        def do_GET(self):
            self._dispatch("GET")

        def do_HEAD(self):
            self._dispatch("HEAD")

        def do_PUT(self):
            self._dispatch("PUT")

        def do_DELETE(self):
            self._dispatch("DELETE")

        def do_POST(self):
            self._dispatch("POST")

        def do_OPTIONS(self):
            self.send_response(204)
            self.send_header("Content-Length", "0")
            self.send_header("Access-Control-Max-Age", "600")
            self._cors()
            self.end_headers()

        def _read_body(self) -> bytes:
            n = self.headers.get("Content-Length")
            if n is None or not n.isdigit():
                raise BadRequest("Content-Length required")
            n = int(n)
            if n > MAX_BYTES:
                raise BadRequest(f"body too large ({n} bytes)")
            self._body_read = True
            data = self.rfile.read(n)
            from .jobs import resume as job_resume
            job_resume.set_body(data)
            return data

        def _drain_body(self, method: str) -> None:
            """A request refused before its body was read (origin guard, unknown route): take the body off the socket, at most 64 KB and 1 s.
            Closing with unread bytes resets the connection, and the client then sees "connection aborted" instead of the answer."""
            read, self._body_read = getattr(self, "_body_read", False), False
            n = self.headers.get("Content-Length")
            if read or method not in ("POST", "PUT") or n is None or not n.isdigit():
                return
            left, end = min(int(n), 65536), time.monotonic() + 1.0
            before = self.connection.gettimeout()
            try:
                self.wfile.flush()
                while left > 0 and (wait := end - time.monotonic()) > 0:
                    self.connection.settimeout(wait)
                    got = self.rfile.read1(left)
                    if not got:
                        break
                    left -= len(got)
            except OSError:
                pass   # the client is gone or slow: nothing left to answer
            finally:
                self.connection.settimeout(before)

        # ---------------------------------------------------------- extensions
        def _extension(self, method: str, parts: list[str], q: dict, t0: float):
            """/api/x/<name>/... -> gtdebug_backend.ext.<name>.handle(app, method, rest, query, body).

            handle() returns a JSON-serialisable object, or an ExtResponse(status, body_bytes, content_type).
            Errors are raised as store.BadRequest / NotFound / StoreError and become JSON error envelopes.
            """
            from . import ext

            if not parts:
                return self._json({"extensions": ext.available()}, t0=t0)
            mod = ext.get(parts[0])
            if mod is None:
                raise NotFound(ext.why_not(parts[0]))
            guard = getattr(mod, "request_guard", None)   # optional per-extension header checks (e.g. launcher)
            if guard is not None:
                guard(app, method, self.headers)
            route_guard = getattr(mod, "route_guard", None)   # optional per-route checks (launcher: file browser)
            if route_guard is not None:
                route_guard(app, method, parts[1:], self.headers)
            body = self._read_body() if method in ("POST", "PUT") else None
            multi = getattr(mod, "MULTI", ())   # query keys this extension takes repeated (?f=a&f=b); every other key keeps its last value
            if multi:
                full = parse_qs(urlsplit(self.path).query, keep_blank_values=True)
                q = {**q, **{k: full[k] for k in multi if k in full}}
            res = mod.handle(app, method, parts[1:], q, body)
            if isinstance(res, ext.ExtResponse):
                return self._send_bytes(res.status, res.body, res.content_type, head=method == "HEAD")
            return self._json(res, t0=t0)

        # ---------------------------------------------------------- routing
        def _route(self, method: str, s: list[str], q: dict, t0: float):
            read = method in ("GET", "HEAD")
            if not s or s == ["index.html"]:
                if not read:
                    raise BadRequest(f"{method} not allowed here")
                idx = os.path.join(app.frontend_dir, "index.html")
                if os.path.isfile(idx):
                    return self._file(idx)
                return self._send_bytes(200, PLACEHOLDER, "text/html; charset=utf-8", head=method == "HEAD")
            if s[0] == "static":
                if not read or len(s) < 2:
                    raise NotFound("not found")
                return self._file(safe_join(app.frontend_dir, "/".join(s[1:])))
            if s[0] == "plugins":
                if not read or len(s) < 4 or s[2] != "static":
                    raise NotFound("not found")
                path, ctype = plugin_asset(s[1], "/".join(s[3:]))
                return self._file(path, ctype, nosniff=True)
            if s[:2] == ["tests", "frontend"]:
                if not read or not os.path.isdir(app.frontend_tests_dir):
                    raise NotFound("not found")
                return self._file(safe_join(app.frontend_tests_dir, "/".join(s[2:]) or "index.html"))
            if s[0] == "artifacts":
                if not read or len(s) < 3:
                    raise NotFound("not found")
                run = app.store.get(s[1])
                if isinstance(run, VirtualRun):
                    return self._content(*run.artifact("/".join(s[2:])))
                # bundle files are written once (atomically) per frame; the ETag still catches a rewritten run
                return self._file(safe_join(run.path, "/".join(s[2:])), cache=ARTIFACT_CACHE_CONTROL)
            if s[0] != "api" or len(s) < 2:
                raise NotFound(f"no route for /{'/'.join(s)}")
            a = s[1:]
            if a[0] == "sessions":
                return self._sessions(method, a, t0)
            if a[0] == "x":
                return self._extension(method, a[1:], q, t0)
            if a[0] in ("settings", "diagnostics"):   # W25 / W26
                from .diagnostics import api as diagnostics_api
                from .settings import api as settings_api
                mod = settings_api if a[0] == "settings" else diagnostics_api
                if a[0] == "settings" and method not in ("GET", "HEAD", "OPTIONS"):
                    # settings decide what the file browser may show: JSON only, plus the loopback rules when loopback-bound
                    from .ext import launcher as ext_launcher

                    ext_launcher.settings_write_guard(app, method, self.headers)
                body = self._read_body() if method in ("POST", "PUT") else None
                return self._json(mod.handle(app, method, a[1:], q, body), t0=t0)
            if not read:
                raise BadRequest(f"{method} not allowed on /api/{'/'.join(a)}")
            if a == ["plugins"]:
                from .api import PLUGIN_API_VERSION
                from .plugins import registry as plugin_registry

                return self._json({"api_version": ".".join(map(str, PLUGIN_API_VERSION)),
                                   "plugins": plugin_registry().available()}, t0=t0)
            if a == ["health"]:
                return self._json({"ok": True, "version": __version__, "schema_version": SCHEMA_VERSION,
                                   "supported_schema_versions": SUPPORTED_SCHEMA_VERSIONS,
                                   "runs_dir": app.store.runs_dir, "code": codeversion.status()}, t0=t0)
            if a == ["hardware", "live"]:   # top-bar CPU / GPU / VRAM meters (hardware/live.py)
                from .hardware import live as hw_live

                return self._json(hw_live.usage(), t0=t0)
            if a == ["runs"]:
                return self._json(app.store.list_runs(), t0=t0)
            if a[0] == "runs" and len(a) >= 3:
                run = app.store.get(a[1])
                rest = a[2:]
                if rest == ["manifest"]:
                    return self._json(run.manifest, t0=t0)
                if rest == ["profile"]:
                    return self._json(run.resolved_profile(), t0=t0)
                if rest == ["summary"]:   # W32: background job, 202 + job status while computing (jobs/http.py)
                    from .jobs.http import summary_response
                    st, body = summary_response(app, run, q)
                    return self._json(body, status=st, t0=t0)
                if rest[0] == "frames" and len(rest) in (3, 4):
                    seq, index = rest[1], _int(rest[2], "frame index")
                    run.check_frame(seq, index)
                    if len(rest) == 3:
                        from .resources.api import prefetch_focus
                        if not run.virtual:
                            prefetch_focus(app, run.key, seq, index)   # W24: warm the neighbours (enqueue only, bounded)
                        return self._json(frame_with_analysis(run, seq, index, params_from_query(q, run=run.key)), t0=t0)
                    if rest[3] == "tensors":
                        return self._json(run.idx(seq, index), t0=t0)
                    if rest[3] == "blob":
                        run.idx(seq, index)  # validates the bundle
                        if isinstance(run, VirtualRun):
                            return self._content(run.blob(seq, index), "application/octet-stream")
                        return self._file(run.tensor_paths(seq, index)[0], "application/octet-stream")
                if rest[0] == "queries" and len(rest) == 4:
                    seq, index, slot = rest[1], _int(rest[2], "frame index"), _int(rest[3], "slot")
                    return self._json(query_record(run, seq, index, slot), t0=t0)
                if rest[0] == "tracks" and len(rest) == 2:
                    if rest[1] not in run.seq_frames:
                        raise NotFound(f"run {run.key!r}: unknown sequence {rest[1]!r}")
                    from .jobs.http import tracks_response
                    st, body = tracks_response(app, run, rest[1], q)
                    return self._json(body, status=st, t0=t0)
            if a[0] == "compare" and len(a) == 2:   # the runs worth choosing as run B
                return self._json(comparable_runs(app.store, app.store.get(a[1])), t0=t0)
            if a[0] == "compare" and len(a) == 6 and a[3] == "frames":
                ra, rb = app.store.get(a[1]), app.store.get(a[2])
                seq, index = a[4], _int(a[5], "frame index")
                check_same_frames(ra, rb, seq, index)
                return self._json(compare_frame(ra, rb, seq, index, params_from_query(q)), t0=t0)
            raise NotFound(f"no route for /api/{'/'.join(a)}")

        def _sessions(self, method: str, a: list[str], t0: float):
            if len(a) == 1:
                if method in ("GET", "HEAD"):
                    return self._json(app.sessions.list(), t0=t0)
                raise BadRequest(f"{method} not allowed on /api/sessions")
            if len(a) != 2:
                raise NotFound("no such sessions route")
            sid = a[1]
            if method in ("GET", "HEAD"):
                return self._json(app.sessions.get(sid), t0=t0)
            if method == "PUT":
                return self._json(app.sessions.put(sid, self._read_body()), t0=t0)
            if method == "DELETE":
                return self._json(app.sessions.delete(sid), t0=t0)
            raise BadRequest(f"{method} not allowed on /api/sessions/{{id}}")

    return Handler


class _Server(ThreadingHTTPServer):
    # listen backlog: the stdlib default of 5 refused connections (WinError 10061) when a frame switch on real data
    # (several 1-10 s point / stats requests, 5 images, prefetch) overlapped with rapid switching
    # (a perf probe of the reference reader, features/real_test_data.md)
    request_queue_size = 128
    # Windows: SO_REUSEADDR would let a second server bind a busy port silently; use SO_EXCLUSIVEADDRUSE there
    allow_reuse_address = sys.platform != "win32"

    def server_bind(self) -> None:
        from .startup import set_exclusive_bind
        set_exclusive_bind(self.socket)
        super().server_bind()


def make_server(app: App, host: str = "127.0.0.1", port: int = 8765) -> ThreadingHTTPServer:
    app.bind_host = host   # Run Control (ext/launcher.py) starts processes only on a loopback-bound server
    srv = _Server((host, port), make_handler(app))
    srv.daemon_threads = True
    return srv


def default_paths() -> dict:
    """Defaults from the workspace root (workspace.py) and the browser files that go with it."""
    ws = str(workspace.root())
    return {"runs_dir": os.path.join(ws, "artifacts", "runs"), "sessions_dir": os.path.join(ws, "sessions"),
            "frontend_dir": str(workspace.frontend_dir())}


def _attach_cache_runs_soon(app: App) -> None:
    """Runs in the data cache appear in the run list from the start (before, only after the first Resources call);
    in a thread so a slow cache disk never delays the first page."""
    def go() -> None:
        try:
            from .resources.api import attach_runs
            attach_runs(app)
        except Exception as e:   # the cache is optional: never stop the server for it
            if getattr(app, "verbose", False):
                print(f"cache runs not attached: {type(e).__name__}: {e}", flush=True)

    threading.Thread(target=go, name="attach-cache-runs", daemon=True).start()


def _open_original_data_soon(app: App) -> None:
    """Reading the tables of an original dataset takes seconds the first time: do it in a thread, not in the first request."""
    def go() -> None:
        for key in app.store.virtual_keys():
            with contextlib.suppress(Exception):     # the run list shows the reason
                app.store.get(key)

    threading.Thread(target=go, name="open-original-data", daemon=True).start()


def start_background(app, host: str, port: int, ephemeral: bool = False):
    """Start-up side effects on the user's workspace; returns the port file path (None when ephemeral).

    ``ephemeral`` (throwaway instance, e.g. the check.py frontend gate) touches nothing shared: no job resume
    (which re-POSTs and may drop open job records), no cache-run attach, no watchdog, no port file."""
    if ephemeral:
        return None
    from .guard import start as start_guard
    start_guard(app)   # memory / hang watchdog thread (config/hardware.toml [guard]; GTWB_GUARD=0 disables)
    _open_original_data_soon(app)
    _attach_cache_runs_soon(app)   # W24: data-cache runs in the run list from the start
    from .jobs import resume as job_resume
    job_resume.configure(app.workspace_root)
    job_resume.resume_soon(host, port, log=lambda m: print(m, flush=True))   # jobs running at the last stop
    from .startup import write_port_file
    return write_port_file(host, port)


def player_main(argv: list[str] | None = None) -> int:
    """``gtwb-player``: the solution ``player`` on 127.0.0.1, port 8770 or the next free one. Other options as :func:`main`."""
    args = list(sys.argv[1:] if argv is None else argv)
    if any(a == "--host" or a.startswith("--host=") for a in args):
        print("the player listens on this computer only (127.0.0.1); use an SSH tunnel to reach it from elsewhere", file=sys.stderr)
        return 2
    os.environ["GTWB_SOLUTION_ACTIVE"] = "player"
    os.environ.setdefault("GTWB_SENSOR_STATE_ENABLED", "1")
    return main([*([] if any(a == "--port" or a.startswith("--port=") for a in args) else ["--port", "8770"]), *args])


def main(argv=None) -> int:
    import argparse
    d = default_paths()
    # allow_abbrev=False: "--hos 0.0.0.0" must not mean "--host" (player_main refuses that option by its exact text)
    ap = argparse.ArgumentParser(prog="gtdebug_backend", description="GT Observability Workbench backend", allow_abbrev=False)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=None,
                    help="port (default: env GTWB_PORT, config/server.toml [server] port, else 8765); 0 = any free port")
    ap.add_argument("--no-port-auto", dest="port_auto", action="store_false",
                    help="fail if the port is busy instead of trying the next free ones")
    ap.add_argument("--port-tries", type=int, default=20, help="how many consecutive ports to try when busy")
    ap.add_argument("--runs-dir", default=d["runs_dir"])
    ap.add_argument("--sessions-dir", default=d["sessions_dir"])
    ap.add_argument("--frontend-dir", default=d["frontend_dir"])
    ap.add_argument("--verbose", action="store_true")
    ap.add_argument("--ephemeral", action="store_true",
                    help="throwaway instance: no job resume, cache-run attach, watchdog or port file (for test gates)")
    ap.add_argument("--check", action="store_true", help="only see whether this version starts: no port, nothing written (asked before a restart)")
    args = ap.parse_args(argv)
    from . import hardware
    hardware.use_policy_file(workspace.data_path("config", "hardware.toml"))     # the workspace file, else the packaged one
    from .startup import access_hint, bind_first_free, configured_port, remove_port_file
    app = App(args.runs_dir, args.sessions_dir, args.frontend_dir, args.verbose, str(workspace.root()))
    if args.check:
        from . import ext
        ext.available()
        print(f"gtdebug backend {__version__} starts", flush=True)
        return 0
    want, source = configured_port(args.port, app.workspace_root)
    srv, port, skipped = bind_first_free(lambda p: make_server(app, args.host, p), want,
                                         auto=args.port_auto, tries=args.port_tries)
    if skipped:
        print(f"port {want} ({source}) is in use; skipped {skipped[0]}..{skipped[-1]} and using {port}", flush=True)
    print(f"gtdebug backend {__version__} on http://{args.host}:{port}  runs={app.store.runs_dir}", flush=True)
    print(access_hint(args.host, port), flush=True)
    app.port = port
    app.server = srv
    port_file = start_background(app, args.host, port, args.ephemeral)
    import signal
    import threading as _threading
    if hasattr(signal, "SIGTERM") and _threading.current_thread() is _threading.main_thread():
        signal.signal(signal.SIGTERM, lambda _sig, _frm: sys.exit(0))   # a normal exit: the finally below and atexit hooks (running downloads) run
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()
        if port_file:
            remove_port_file(port_file)
    if app.restart:
        from . import restart
        restart.replace(port)
    return 0
