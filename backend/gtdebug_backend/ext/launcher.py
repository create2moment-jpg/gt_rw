"""/api/x/launcher/... : Run Control - start the commands/ scripts, follow their logs, stop them (W34, launcher.py).

Routes
  GET  catalog                     commands that can be started, their parameters with defaults (env.local.sh),
                                   can_launch + reason, exported runs (for the run parameter); every Config
                                   parameter lists the reference's registered configs (integ_ref/configs.py) + "configs"
  GET  configs                     the model configs of config_collection.py (integ_ref/configs.py): names, groups, builder,
                                   module, override registry, default, file read, error
  POST preview                     {"command", "params"} -> the same run as a terminal command (checks parameters)
  POST start                       {"command", "params", "force": false} -> {"job", "group", "terminal"}
  GET  runs?limit=50               run folders (newest first; terminal and workbench runs) with status, group,
                                   progress, exported run, report files; plus jobs without a run folder yet. A run
                                   whose command asks for it (RUN_FACTS of the command table: scene_facts, overnight)
                                   carries "facts": {"mode", "store", "data", "split", "name", "version", ...} from its launch
                                   record, or from its command.txt when it was started in a terminal; only "mode" when the setups
                                   gate is closed. Jobs carry it too
  GET  log?run=<name>&offset=-1    log.txt from offset (-1 = the last 256 KB) -> {"text", "offset", "size"}
  GET  job?id=<job>                console output of a job started here (before its run folder exists)
  GET  file?run=<name>&path=<rel>  a text report file of the run (report/...)
  POST dismiss_job                 {"job"} -> forget a finished job that never got a run folder
  POST stop                        {"run"} ("job:<id>" for a job without a run folder) -> Ctrl-C to the run's process group, SIGTERM after the grace time,
                                   then SIGKILL (in the background); never the workbench's own group
  GET  processes                   output of commands/95_processes.sh (every process of this workspace)
  POST processes/stop_stale        95_processes.sh stop stale
  GET  replay_presets?run=<name>   which head-only re-run presets the run's sensors allow: {"groups", "presets":
                                   {name: {"ok", "reason"}}} (a run without lidar: drop_lidar is not ok)
  GET  size?run=<name>             run folder and produced data with sizes (what a delete would remove)
  POST rerun                       {"run", "force"} -> the run's command again with the same options
  GET  run_values?run=<name>       the options a run was started with -> {"run", "command", "values"}, to put them into
                                   the form; same gate and guard as the setups
  POST delete                      {"runs": [...], "include_data": false, "dry_run": true} -> what is / would be removed
  GET  nights?recording=<key>      what each overnight run evaluated, its results folder, and whether it can be deleted; the folders added by hand;
                                   with a recording also which of them have it
  POST night_add                   {"folder"} -> a results folder copied from another computer joins the list: {"added": [ids]}
  POST night_forget                {"id"} -> off the list again, its files stay
  GET  night_trash                 the trashed results folders of nights
  POST night_trash                 {"run", "dry_run": true} -> its size; dry_run false: moved to _trash beside it -> "trash_id"
  POST night_restore               {"run", "trash_id"} -> moved back
  POST night_compare               {"run", "beside"} -> its results copied into _compare beside the nights: {"store", "base", "run_ids"}
  POST night_trash_empty           {} -> preview with "token"; {"confirm": token} -> deleted for good
  GET  browse_roots                the folders the file browser may show (env.local.sh and recent values, the
                                   model.checkpoint_roots setting, home, artifacts/) -> {"allowed", "roots", ...}
  GET  browse?path=<abs>&sort=&dir=&q=&only=&hidden=&offset=&limit=
                                   one folder's entries (metadata only), inside the roots only
  GET  checkpoints?refresh=0|1     the newest checkpoints under the roots (background scan, cached) -> {"state", "items"}
  POST open_capture                {"run", "capture"} -> a validation capture becomes a workbench run (a link
                                   artifacts/runs/<work folder>.<capture>) -> {"run_id"}
  GET  setups?command=<id>         Recent setups (config + checkpoint + source + local data root, recorded at every
                                   Start) for that command's form: {"items": [setup + {"status": {"checkpoint":
                                   ok|missing|unknown|default, "data_root": ok|missing|unknown|n/a}, "fits", "why",
                                   "applies": [roles]}], "max", "pin_max"}; pinned first, then newest first
  POST setups/pin                  {"id", "pinned"} -> {"ok", "item"}; 400 at the pin limit
  POST setups/forget               {"id"} or {"all": true, "pinned_too": false} -> {"ok", "removed"}
  POST setups/import               {"source_by_config": {config: source}} -> {"ok", "imported"}: the one-time move of
                                   a browser's Source memory (only configs not yet remembered)

Safety (request_guard): every route needs a Host of the bound loopback address; POST needs JSON and, when the
browser sends an Origin, a loopback origin; the file browser routes (browse_roots, browse, checkpoints), run_values and
the setups routes also refuse a cross-origin Origin (route_guard); changing setups (pin / forget / import) needs a loopback-bound
server (or GTWB_ALLOW_LAUNCH=1), like deleting runs. The file browser needs a loopback-bound server too (any OS). Starting and stopping need a loopback-bound server (127.0.0.1 / ::1,
the SSH-forward set-up) unless GTWB_ALLOW_LAUNCH=1 is set where the backend runs.
"""
from __future__ import annotations

import json
import os
import re

from .. import launcher as L
from .. import launcher_browse as B
from ..plugins import registry
from ..store import BadRequest, Forbidden, NotFound
from . import ExtResponse

NAME = "launcher"
DESCRIPTION = "Run Control: start the commands/ scripts (sensor export, validation), follow logs, stop runs"

_LOOPBACK_ORIGIN = re.compile(r"^https?://(localhost|127\.0\.0\.1|\[::1\])(:\d{1,5})?$")
_LOOPBACK_HOST = re.compile(r"^(localhost|127\.0\.0\.1|\[::1\])(:\d{1,5})?$")


def _bound_loopback(app) -> bool:
    return str(getattr(app, "bind_host", "127.0.0.1")) in L.LOOPBACK_HOSTS


def launch_allowed(app) -> tuple[bool, str]:
    ok, why = L.posix_ok()
    if not ok:
        return False, why
    if not _bound_loopback(app) and os.environ.get("GTWB_ALLOW_LAUNCH") != "1":
        return False, (f"the workbench listens on {getattr(app, 'bind_host', '?')} (not loopback): starting commands "
                       "is off. Bind 127.0.0.1 and use an SSH tunnel, or set GTWB_ALLOW_LAUNCH=1 where the backend runs")
    return True, ""


BROWSE_ROUTES = ("browse_roots", "browse", "checkpoints", "nights", "night_trash")
SETUPS_ROUTES = ("setups", "setups/pin", "setups/forget", "setups/import")   # paths of Recent setups: same guard
VALUES_ROUTES = ("run_values",)                                              # the options of a run hold paths too


def _check_origin(headers, host: str) -> None:
    origin = (headers.get("Origin") or "").strip()
    if origin and not _LOOPBACK_ORIGIN.match(origin):
        allowed = os.environ.get("GTWB_ALLOW_LAUNCH") == "1" and host and origin.split("://", 1)[-1].lower() == host
        if not allowed:
            raise Forbidden(f"cross-origin request refused (Origin {origin!r})")


def route_guard(app, method: str, parts: list[str], headers) -> None:
    """Per-route header check (server.py, after request_guard): the file browser lists folders, so a GET from
    another origin is refused too (other GET routes are unchanged)."""
    if "/".join(parts) in BROWSE_ROUTES + SETUPS_ROUTES + VALUES_ROUTES:
        _check_origin(headers, (headers.get("Host") or "").strip().lower())
        site = (headers.get("Sec-Fetch-Site") or "").strip().lower()   # browsers only; curl and tests send none
        if site in ("cross-site", "same-site"):
            raise Forbidden(f"cross-site request refused (Sec-Fetch-Site {site!r})")


def browse_allowed(app) -> tuple[bool, str]:
    """The file browser works on any OS, but only on a loopback-bound workbench (or GTWB_ALLOW_LAUNCH=1)."""
    if not _bound_loopback(app) and os.environ.get("GTWB_ALLOW_LAUNCH") != "1":
        return False, "the file browser needs a loopback-bound workbench (SSH tunnel) or GTWB_ALLOW_LAUNCH=1"
    return True, ""


def request_guard(app, method: str, headers, subject: str = "Run Control") -> None:
    """Called by the server before handle(): blocks cross-site requests and DNS rebinding."""
    host = (headers.get("Host") or "").strip().lower()
    if _bound_loopback(app) and host and not _LOOPBACK_HOST.match(host):
        raise Forbidden(f"{subject} answers only on the loopback address (Host {host!r})")
    if method in ("GET", "HEAD", "OPTIONS"):
        return
    ctype = (headers.get("Content-Type") or "").split(";")[0].strip().lower()
    if ctype != "application/json":
        raise Forbidden(f"{subject} needs Content-Type: application/json")
    _check_origin(headers, host)


def settings_write_guard(app, method: str, headers) -> None:
    """Settings writes (PUT / POST / DELETE /api/settings...): always JSON only (a JSON body forces a CORS preflight,
    so a cross-site form cannot send it); the loopback Host / Origin rules only on a loopback-bound server, so a
    workbench bound to a LAN address keeps working (features/remote_access.md)."""
    if _bound_loopback(app):
        request_guard(app, method, headers, subject="Settings")
        return
    ctype = (headers.get("Content-Type") or "").split(";")[0].strip().lower()
    if ctype != "application/json":
        raise Forbidden("Settings needs Content-Type: application/json")


def _body(body: bytes | None) -> dict:
    if not body:
        return {}
    try:
        d = json.loads(body.decode("utf-8"))
    except (UnicodeDecodeError, ValueError) as e:
        raise BadRequest(f"invalid JSON body: {e}") from e
    if not isinstance(d, dict):
        raise BadRequest("body must be a JSON object")
    return d


def _int(q: dict, k: str, default: int) -> int:
    v = q.get(k)
    if v is None or v == "":
        return default
    try:
        return int(v)
    except ValueError as e:
        raise BadRequest(f"{k} must be an integer") from e


def config_catalog(app) -> dict:
    """The model configs the integration plugin knows (``[provides.data] configs``); an error entry when there is none."""
    mod = registry().data_module("configs")
    if mod is not None:
        return mod.for_app(app)
    return {"path": None, "configs": [], "groups": [], "default": None, "registry": None, "names": [], "tried": [],
            "source": "fallback", "error": "no config catalog: the plugin that lists the model configs (integ.ref) is missing or off"}


def with_configs(app, out: dict) -> dict:
    """Every Config parameter offers all registered configs of the reference (not only the scripts' two defaults);
    a value from env.local.sh that the registry does not know stays selectable (the form marks it)."""
    cf = config_catalog(app)
    for c in out.get("commands", []):
        for p in c.get("params", []):
            if p.get("kind") == "config":
                p["choices"] = list(cf["names"])
    out["configs"] = {k: cf.get(k) for k in ("path", "default", "groups", "configs", "error", "source")}
    return out


def handle(app, method: str, parts: list[str], query: dict, body: bytes | None):
    lc = L.get(app)
    route = "/".join(parts)
    read = method in ("GET", "HEAD")
    if route in ("", "catalog") and read:
        out = lc.catalog()
        ok, why = launch_allowed(app)
        if ok and not out["can_launch"]:     # the gate allows it, but there is nothing to start (no commands, not POSIX)
            ok, why = False, out["reason"]
        out["can_launch"], out["reason"] = ok, why
        return with_configs(app, out)
    if route == "configs" and read:
        return config_catalog(app)
    if route == "runs" and read:
        out = lc.runs(limit=_int(query, "limit", 50))
        if not browse_allowed(app)[0]:   # paths of the model machine: the gate of the setups; what kind of run it was stays
            for r in [*out["runs"], *out["jobs"]]:
                if "facts" in r:
                    r["facts"] = {"mode": r["facts"].get("mode", "")}
        return out
    if route in ("nights", "night_trash") and read:   # names folders of the model machine: the same gate as the file browser
        ok, why = browse_allowed(app)
        if not ok:
            raise Forbidden(why)
        return lc.nights(str(query.get("recording") or "")) if route == "nights" else lc.night_trash_list()
    if route == "run_values" and read:
        ok, why = browse_allowed(app)
        if not ok:
            raise Forbidden(why)
        return lc.run_values(str(query.get("run") or ""))
    if route == "log" and read:
        return lc.log(str(query.get("run") or ""), offset=_int(query, "offset", -1),
                      max_bytes=_int(query, "max", L.MAX_LOG_CHUNK))
    if route == "job" and read:
        return lc.job_output(str(query.get("id") or ""))
    if route == "file" and read:
        data, ctype = lc.file(str(query.get("run") or ""), str(query.get("path") or ""))
        return ExtResponse(200, data, ctype)
    if route == "replay_presets" and read:   # which What-if presets the run's sensors allow (reads one manifest)
        return lc.replay_presets(str(query.get("run") or ""))
    if route == "processes" and read:
        return lc.processes("list")
    if route == "size" and read:
        return lc.run_sizes(str(query.get("run") or ""))
    if route == "data_source" and read:   # runs 17_data_source.sh (model environment): same guard as a Start
        ok, why = launch_allowed(app)
        if not ok:
            return {"state": "unavailable", "config": str(query.get("config") or ""), "reason": why}
        return lc.data_source(str(query.get("config") or ""), str(query.get("data_root") or ""),
                              str(query.get("split_sha") or ""), refresh=str(query.get("refresh") or "") == "1")
    if route == "setups" and read:   # paths of the model machine: the same gate as the file browser
        ok, why = browse_allowed(app)
        if not ok:
            return {"items": [], "max": L.M.SETUPS_MAX, "pin_max": L.M.SETUPS_PIN_MAX, "reason": why}
        return lc.setups(str(query.get("command") or ""))
    if route == "browse_roots" and read:
        ok, why = browse_allowed(app)
        if not ok:
            return {"allowed": False, "reason": why, "roots": [], "skipped": []}
        info = lc.browse_roots()
        return {"allowed": True, "reason": "", "os": os.name, "sep": os.sep, "home": os.path.expanduser("~"), "workspace": lc.ws,
                "roots": info["roots"], "skipped": info["skipped"], "ckpt_exts": list(B.CKPT_EXTS)}
    if route == "browse" and read:
        ok, why = browse_allowed(app)
        if not ok:
            raise Forbidden(why)
        d = str(query.get("dir") or "desc")
        if d not in ("asc", "desc"):
            raise BadRequest("dir: asc or desc")
        return lc.browse(str(query.get("path") or ""), sort=str(query.get("sort") or "mtime"), desc=d == "desc",
                         q=str(query.get("q") or ""), only=str(query.get("only") or ""),
                         hidden=str(query.get("hidden") or "") == "1", offset=_int(query, "offset", 0),
                         limit=_int(query, "limit", B.LIST_LIMIT_DEFAULT))
    if route == "speeds" and read:   # names the dataset folder: the same gate as the file browser
        return lc.speeds() if browse_allowed(app)[0] else {"rows": [], "problem": ""}
    if route == "checkpoints" and read:
        ok, why = browse_allowed(app)
        if not ok:
            return {"state": "unavailable", "reason": why, "items": []}
        return lc.checkpoints(refresh=str(query.get("refresh") or "") == "1")
    if method != "POST":
        raise NotFound(f"no route {method} /api/x/launcher/{route}")
    b = _body(body)
    if route == "preview":
        return lc.preview(str(b.get("command") or ""), b.get("params") or {})
    if route == "results_folder":   # names folders of the model machine: the same gate as the file browser
        ok, why = browse_allowed(app)
        return lc.results_folder(str(b.get("command") or ""), b.get("params") or {}) if ok else {}
    if route == "delete":   # files only: no POSIX needed, but only on a loopback-bound server (or explicitly allowed)
        if not _bound_loopback(app) and os.environ.get("GTWB_ALLOW_LAUNCH") != "1":
            raise Forbidden("deleting runs needs a loopback-bound workbench (or GTWB_ALLOW_LAUNCH=1)")
        return lc.delete(b.get("runs") or [], include_data=b.get("include_data") is True,
                         dry_run=b.get("dry_run") is not False)
    if route in ("night_trash", "night_restore", "night_trash_empty"):   # results folders of nights (night_results.py)
        if not _bound_loopback(app) and os.environ.get("GTWB_ALLOW_LAUNCH") != "1":
            raise Forbidden("deleting results needs a loopback-bound workbench (or GTWB_ALLOW_LAUNCH=1)")
        run = str(b.get("run") or "")
        if route == "night_trash":
            return lc.night_trash(run, dry_run=b.get("dry_run") is not False)
        return lc.night_restore(run, str(b.get("trash_id") or "")) if route == "night_restore" else lc.night_trash_empty(str(b.get("confirm") or ""))
    if route == "night_compare":   # copies results into a folder beside them (night_compare.py)
        if not _bound_loopback(app) and os.environ.get("GTWB_ALLOW_LAUNCH") != "1":
            raise Forbidden("comparing nights needs a loopback-bound workbench (or GTWB_ALLOW_LAUNCH=1)")
        return lc.night_compare(str(b.get("run") or ""), str(b.get("beside") or ""))
    if route in ("night_add", "night_forget"):   # a list of folders, no file of theirs is touched (added_results.py)
        if not _bound_loopback(app) and os.environ.get("GTWB_ALLOW_LAUNCH") != "1":
            raise Forbidden("adding results needs a loopback-bound workbench (or GTWB_ALLOW_LAUNCH=1)")
        return lc.night_add(str(b.get("folder") or "")) if route == "night_add" else lc.night_forget(str(b.get("id") or ""))
    if route == "dismiss_job":  # in-memory only; same guard as delete
        if not _bound_loopback(app) and os.environ.get("GTWB_ALLOW_LAUNCH") != "1":
            raise Forbidden("dismissing jobs needs a loopback-bound workbench (or GTWB_ALLOW_LAUNCH=1)")
        return lc.dismiss_job(str(b.get("job") or ""))
    if route in ("setups/pin", "setups/forget", "setups/import"):   # the memory file only: no POSIX needed
        if not _bound_loopback(app) and os.environ.get("GTWB_ALLOW_LAUNCH") != "1":
            raise Forbidden("changing the recent setups needs a loopback-bound workbench (or GTWB_ALLOW_LAUNCH=1)")
        if route == "setups/pin":
            return lc.pin_setup(str(b.get("id") or ""), b.get("pinned") is True)
        if route == "setups/forget":
            return lc.forget_setups(str(b.get("id") or ""), everything=b.get("all") is True,
                                    pinned_too=b.get("pinned_too") is True)
        return lc.import_sources(b.get("source_by_config"))
    ok, why = launch_allowed(app)
    if not ok:
        raise Forbidden(why)
    if route == "start":
        return lc.start(str(b.get("command") or ""), b.get("params") or {}, force=b.get("force") is True)
    if route == "stop":
        return lc.stop(str(b.get("run") or ""))
    if route == "processes/stop_stale":
        return lc.processes("stop_stale")
    if route == "open_capture":
        return lc.open_capture(str(b.get("run") or ""), str(b.get("capture") or ""))
    if route == "rerun":
        return lc.rerun(str(b.get("run") or ""), force=b.get("force") is True)

    raise NotFound(f"no route POST /api/x/launcher/{route}")
