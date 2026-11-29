"""Workbench HTTP API v1 (schemas/README.md) on the stdlib ThreadingHTTPServer.

Routes (GET unless noted):
  /api/health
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
  /tests/frontend/...    browser unit tests (tests/frontend/), read-only
Errors are JSON: {"error": {"status", "code", "message", "details"}}.
"""
from __future__ import annotations

import json
import math
import mimetypes
import os
import re
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, unquote, urlsplit

from . import SCHEMA_VERSION, __version__
from .analysis import frame_with_analysis, params_from_query
from .compare import check_same_frames, compare_frame
from .lineage import query_record
from .sessions import MAX_BYTES, SessionStore
from .store import BadRequest, Forbidden, NotFound, SchemaError, Store, StoreError, safe_join
from .summary import run_summary
from .tracks import tracks_payload

ORIGIN_RE = re.compile(r"^https?://(localhost|127\.0\.0\.1|\[::1\])(:\d{1,5})?$")
CONTENT_TYPES = {".js": "text/javascript; charset=utf-8", ".mjs": "text/javascript; charset=utf-8",
                 ".css": "text/css; charset=utf-8", ".html": "text/html; charset=utf-8",
                 ".json": "application/json; charset=utf-8", ".png": "image/png", ".jpg": "image/jpeg",
                 ".jpeg": "image/jpeg", ".svg": "image/svg+xml", ".bin": "application/octet-stream",
                 ".md": "text/markdown; charset=utf-8", ".txt": "text/plain; charset=utf-8",
                 ".ico": "image/x-icon", ".wasm": "application/wasm", ".map": "application/json"}
PLACEHOLDER = (b"<!doctype html><meta charset=utf-8><title>GT Workbench</title>"
               b"<p>frontend/index.html not found. The API is at <a href='/api/health'>/api/health</a>.</p>")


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


class App:
    def __init__(self, runs_dir: str, sessions_dir: str, frontend_dir: str, verbose: bool = False):
        self.store = Store(runs_dir)
        self.sessions = SessionStore(sessions_dir)
        self.frontend_dir = os.path.realpath(frontend_dir)
        # Browser unit tests of the frontend (tests/frontend next to frontend/), read-only.
        self.frontend_tests_dir = os.path.realpath(os.path.join(os.path.dirname(self.frontend_dir), "tests", "frontend"))
        self.verbose = verbose
        # Workspace root (parent of frontend/): extension modules keep their data under it (e.g. artifacts/evidence).
        self.workspace_root = os.path.dirname(self.frontend_dir)
        self.ext_state: dict = {}  # per-extension caches, keyed by extension name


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

        def log_message(self, fmt, *args):
            if app.verbose:
                super().log_message(fmt, *args)

        # ---------------------------------------------------------- plumbing
        def _cors(self):
            origin = self.headers.get("Origin")
            if origin and ORIGIN_RE.match(origin):
                self.send_header("Access-Control-Allow-Origin", origin)
                self.send_header("Vary", "Origin")
                self.send_header("Access-Control-Allow-Methods", "GET, HEAD, POST, PUT, DELETE, OPTIONS")
                self.send_header("Access-Control-Allow-Headers", "Content-Type, Range")
                self.send_header("Access-Control-Expose-Headers",
                                 "Content-Range, Content-Length, Accept-Ranges, X-Compute-Ms")

        def _send_bytes(self, status: int, body: bytes, ctype: str, extra: dict | None = None, head=False):
            self.send_response(status)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            for k, v in (extra or {}).items():
                self.send_header(k, v)
            self._cors()
            self.end_headers()
            if not head:
                self.wfile.write(body)

        def _json(self, obj, status=200, t0=None):
            extra = {"X-Compute-Ms": f"{(time.perf_counter() - t0) * 1000:.1f}"} if t0 else None
            self._send_bytes(status, dumps(obj), "application/json; charset=utf-8", extra,
                             head=self.command == "HEAD")

        def _error(self, e: StoreError):
            extra = None
            if isinstance(e, RangeNotSatisfiable):
                extra = {"Content-Range": f"bytes */{(e.details or {}).get('size', 0)}"}
            body = dumps({"error": {"status": e.status, "code": e.code, "message": e.message,
                                    "details": e.details}})
            self._send_bytes(e.status, body, "application/json; charset=utf-8", extra,
                             head=self.command == "HEAD")

        def _file(self, path: str, ctype: str | None = None):
            if not os.path.isfile(path):
                raise NotFound("file not found")
            size = os.path.getsize(path)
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
            self.send_header("Cache-Control", "no-cache")
            if rng:
                self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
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

        def _dispatch(self, method: str):
            t0 = time.perf_counter()
            if method in ("PUT", "POST", "DELETE"):
                self.close_connection = True  # never reuse a connection whose body may be unread
            try:
                u = urlsplit(self.path)
                segs = _segments(u.path)
                q = {k: v[-1] for k, v in parse_qs(u.query, keep_blank_values=True).items()}
                self._route(method, segs, q, t0)
            except StoreError as e:
                self._error(e)
            except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                pass
            except Exception as e:  # pragma: no cover - last-resort JSON error
                self._error(StoreError(f"{type(e).__name__}: {e}"))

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
            return self.rfile.read(n)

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
                raise NotFound(f"no extension {parts[0]!r} (available: {ext.available()})")
            body = self._read_body() if method in ("POST", "PUT") else None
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
            if s[:2] == ["tests", "frontend"]:
                if not read or not os.path.isdir(app.frontend_tests_dir):
                    raise NotFound("not found")
                return self._file(safe_join(app.frontend_tests_dir, "/".join(s[2:]) or "index.html"))
            if s[0] == "artifacts":
                if not read or len(s) < 3:
                    raise NotFound("not found")
                run = app.store.get(s[1])
                return self._file(safe_join(run.path, "/".join(s[2:])))
            if s[0] != "api" or len(s) < 2:
                raise NotFound(f"no route for /{'/'.join(s)}")
            a = s[1:]
            if a[0] == "sessions":
                return self._sessions(method, a, t0)
            if a[0] == "x":
                return self._extension(method, a[1:], q, t0)
            if not read:
                raise BadRequest(f"{method} not allowed on /api/{'/'.join(a)}")
            if a == ["health"]:
                return self._json({"ok": True, "version": __version__, "schema_version": SCHEMA_VERSION,
                                   "supported_schema_versions": ["1.0", "1.1"],
                                   "runs_dir": app.store.runs_dir}, t0=t0)
            if a == ["runs"]:
                return self._json(app.store.list_runs(), t0=t0)
            if a[0] == "runs" and len(a) >= 3:
                run = app.store.get(a[1])
                rest = a[2:]
                if rest == ["manifest"]:
                    return self._json(run.manifest, t0=t0)
                if rest == ["profile"]:
                    return self._json(run.resolved_profile(), t0=t0)
                if rest == ["summary"]:
                    return self._json(run_summary(run, params_from_query(q)), t0=t0)
                if rest[0] == "frames" and len(rest) in (3, 4):
                    seq, index = rest[1], _int(rest[2], "frame index")
                    run.check_frame(seq, index)
                    if len(rest) == 3:
                        return self._json(frame_with_analysis(run, seq, index, params_from_query(q)), t0=t0)
                    if rest[3] == "tensors":
                        return self._json(run.idx(seq, index), t0=t0)
                    if rest[3] == "blob":
                        run.idx(seq, index)  # validates the bundle
                        return self._file(run.tensor_paths(seq, index)[0], "application/octet-stream")
                if rest[0] == "queries" and len(rest) == 4:
                    seq, index, slot = rest[1], _int(rest[2], "frame index"), _int(rest[3], "slot")
                    return self._json(query_record(run, seq, index, slot), t0=t0)
                if rest[0] == "tracks" and len(rest) == 2:
                    if rest[1] not in run.seq_frames:
                        raise NotFound(f"run {run.key!r}: unknown sequence {rest[1]!r}")
                    return self._json(tracks_payload(run, rest[1], params_from_query(q)), t0=t0)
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
    # (tests/loomy_direct/perf_frame_switch.py, features/real_test_data.md)
    request_queue_size = 128


def make_server(app: App, host: str = "127.0.0.1", port: int = 8765) -> ThreadingHTTPServer:
    srv = _Server((host, port), make_handler(app))
    srv.daemon_threads = True
    return srv


def default_paths() -> dict:
    """Workspace-relative defaults (backend/ is one level below the workspace root)."""
    ws = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    return {"runs_dir": os.path.join(ws, "artifacts", "runs"), "sessions_dir": os.path.join(ws, "sessions"),
            "frontend_dir": os.path.join(ws, "frontend")}


def main(argv=None) -> int:
    import argparse
    d = default_paths()
    ap = argparse.ArgumentParser(prog="gtdebug_backend", description="GT Observability Workbench backend")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--runs-dir", default=d["runs_dir"])
    ap.add_argument("--sessions-dir", default=d["sessions_dir"])
    ap.add_argument("--frontend-dir", default=d["frontend_dir"])
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args(argv)
    app = App(args.runs_dir, args.sessions_dir, args.frontend_dir, args.verbose)
    srv = make_server(app, args.host, args.port)
    print(f"gtdebug backend {__version__} on http://{args.host}:{srv.server_address[1]}  runs={app.store.runs_dir}",
          flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()
    return 0
