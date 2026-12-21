"""Proxy from the workbench backend to the model-side live server (``adapters/live``), config ``config/live.toml``.

Same safety as the insights AI client (``ext/insights.py``): the model server URL must be http(s) on a loopback
host (localhost / 127.x / ::1) unless ``allow_remote = true`` is set deliberately; no credentials in the URL; a
proxy-less opener (environment proxies could forward loopback traffic elsewhere) that refuses redirects.
"""
from __future__ import annotations

import json
import os
import re
import time
import tomllib
import urllib.error
import urllib.request
from urllib.parse import quote, urlencode, urlsplit

from .. import workspace
from ..store import StoreError

LOOPBACK = {"localhost", "127.0.0.1", "::1", "[::1]"}
DEFAULT = {"model_server_url": "http://127.0.0.1:8790", "timeout_s": 60, "health_timeout_s": 2,
           "allow_remote": False}
SID_RE = re.compile(r"^[A-Za-z0-9_-]{1,48}$")


class LiveUnavailable(StoreError):
    status = 503
    code = "live_unavailable"


class LiveRefused(StoreError):
    status = 403
    code = "live_refused"


class Upstream(StoreError):
    """An error envelope returned by the model server, passed through with its status and code."""

    def __init__(self, status: int, code: str, message: str, details=None):
        super().__init__(message, details)
        self.status = status
        self.code = code


def validate_url(url, allow_remote: bool = False) -> tuple[bool, str]:
    if not isinstance(url, str) or not url:
        return False, "model_server_url missing"
    try:
        u = urlsplit(url)
    except ValueError:
        return False, f"model_server_url {url!r} is not a URL"
    if u.scheme not in ("http", "https"):
        return False, f"model_server_url scheme must be http or https, got {u.scheme!r}"
    host = (u.hostname or "").lower()
    if not host:
        return False, "model_server_url has no host"
    if u.username or u.password:
        return False, "model_server_url must not contain credentials"
    if u.query or u.fragment:
        return False, "model_server_url must not have a query or fragment"
    loop = host in LOOPBACK or re.fullmatch(r"127(\.\d{1,3}){3}", host) is not None
    if not loop and not allow_remote:
        return False, (f"refusing non-localhost live model server host {host!r}: set allow_remote = true in "
                       f"config/live.toml to allow it deliberately")
    return True, ""


def load_config(workspace_root: str, state: dict) -> dict:
    """Merged [live] config {live, valid, error, path}; ``state['config']`` (a dict) overrides the file (tests)."""
    path = state.get("config_path") or str(workspace.data_path("config", "live.toml", root=workspace_root))
    cfg = dict(DEFAULT)
    err = None
    if os.path.isfile(path):
        mt = os.path.getmtime(path)
        cached = state.get("_cfg_file")
        if cached and cached[0] == (path, mt):
            raw = cached[1]
        else:
            try:
                with open(path, "rb") as f:
                    raw = tomllib.load(f)
                state["_cfg_file"] = ((path, mt), raw)
            except (OSError, tomllib.TOMLDecodeError) as e:
                raw = None
                err = f"cannot read {path}: {e}"
        if raw:
            cfg.update(raw.get("live") or {})
    if isinstance(state.get("config"), dict):
        cfg.update(state["config"])
    ok, why = validate_url(cfg.get("model_server_url"), cfg.get("allow_remote") is True)
    if not ok:
        err = err or why
    return {"live": cfg, "valid": err is None, "error": err, "path": path}


def public_config(cfg: dict) -> dict:
    lv = cfg["live"]
    return {"model_server_url": lv.get("model_server_url"), "timeout_s": lv.get("timeout_s"),
            "allow_remote": lv.get("allow_remote") is True, "valid": cfg["valid"], "error": cfg["error"],
            "path": cfg["path"]}


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):  # noqa: D401
        raise urllib.error.HTTPError(req.full_url, code, f"redirect to {newurl!r} refused", headers, fp)


def _opener():
    return urllib.request.build_opener(urllib.request.ProxyHandler({}), _NoRedirect())


def request(cfg: dict, method: str, parts: list[str], query: dict | None = None, body: dict | None = None,
            timeout: float | None = None):
    """``method <model_server_url>/v1/<parts>`` -> parsed JSON (raises LiveRefused / LiveUnavailable / Upstream)."""
    lv = cfg["live"]
    ok, why = validate_url(lv.get("model_server_url"), lv.get("allow_remote") is True)
    if not ok:
        raise LiveRefused(why)
    for p in parts:
        if p in ("", ".", "..") or "/" in p or "\\" in p:
            raise LiveRefused(f"bad path segment {p!r}")
    url = lv["model_server_url"].rstrip("/") + "/v1/" + "/".join(quote(p, safe="") for p in parts)
    if query:
        url += "?" + urlencode({k: (v[-1] if isinstance(v, list) else v) for k, v in query.items()})
    data = json.dumps(body).encode("utf-8") if body is not None else None
    req = urllib.request.Request(url, data=data, method=method,
                                 headers={"Content-Type": "application/json", "Accept": "application/json",
                                          "User-Agent": "gtdebug-workbench"})
    t0 = time.perf_counter()
    try:
        with _opener().open(req, timeout=timeout or float(lv.get("timeout_s") or 60)) as r:
            raw = r.read()
            _forward_timing(r.headers.get("Server-Timing"), (time.perf_counter() - t0) * 1000.0)
    except urllib.error.HTTPError as e:
        try:
            env = json.loads(e.read().decode("utf-8")).get("error") or {}
        except Exception:  # noqa: BLE001
            env = {}
        raise Upstream(e.code, env.get("code") or "upstream_error",
                       f"live model server: {env.get('message') or e.reason}", env.get("details"))
    except (urllib.error.URLError, TimeoutError, ConnectionError, OSError) as e:
        raise LiveUnavailable(f"live model server {lv['model_server_url']} is not reachable: "
                              f"{getattr(e, 'reason', e)}. Start adapters/live (run_live_server) on the model "
                              f"machine and forward its port to localhost, or fix config/live.toml.")
    try:
        from ..stages import stage
        with stage("decode", f"model server json {len(raw) // 1024} KB"):
            return json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError):
        raise LiveUnavailable("live model server returned non-JSON content")


def _forward_timing(header: str | None, wall_ms: float) -> None:
    """W31: the model server's Server-Timing stages (gpu_h2d / gpu_compute / gpu_d2h / encode ...) become stages of
    this request (desc "model server: ..."); the rest of the round trip stays in the request's unattributed time."""
    from ..stages import add_stage, parse_header
    try:
        rows = parse_header(header)
    except Exception:
        return
    for name, dur, desc in rows:
        add_stage(name, min(float(dur), wall_ms), f"model server{': ' + desc if desc else ''}")


def health(cfg: dict) -> dict:
    if not cfg["valid"]:
        return {"ok": False, "error": cfg["error"], "url": cfg["live"].get("model_server_url")}
    try:
        r = request(cfg, "GET", ["health"], timeout=float(cfg["live"].get("health_timeout_s") or 2))
        return {"ok": bool(r.get("ok")), "url": cfg["live"]["model_server_url"], "server": r}
    except StoreError as e:
        return {"ok": False, "error": e.message, "url": cfg["live"].get("model_server_url")}
