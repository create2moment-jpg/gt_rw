"""Extension 'mf_bridge': download an Azure ML run's checkpoint and composed config with the user's Model Forensic (MF), then use them in
Run Control (decision 0010). Optional: without an MF folder (or with ``mf.enabled`` off) the routes that need MF answer 404 and the tab stays
hidden. MF is only ever started as ``<mf> download <run> --profile checkpoint_only|configs --yes`` in a separate process.

Routes (/api/x/mf_bridge/...):
  GET   status                    {enabled, found, available, runnable, path, source, reason, version, command, cache_dir, orphan, ...}; always 200
  POST  downloads                 {run_id, profile: checkpoint_only | configs | both} -> the job. 403 unless the server is loopback-bound (or
                                  GTWB_ALLOW_LAUNCH=1) and the body is JSON (every POST here has that rule); 400 on a bad run id; 409 while another download runs
  GET   downloads                 the jobs, newest first                       (works while a job exists, also when MF is no longer found)
  GET   downloads/{id}?tail=N     one job: state queued | running | done | failed | cancelled | timeout, step, elapsed_s, summary, result, log tail
  POST  downloads/{id}/cancel     stop the process tree                        (same)
  GET   setup[?folder=]           what discovery looked at, the environment, the command candidates (of the folder), where config/mf.local.toml is
  GET   setup/detect              bounded search for Model Forensic folders (time budget, no symlinks, no deep walk)
  GET   setup/browse?path=        the sub-folders of a folder (names only), MF folders marked: the folder picker
  POST  setup                     {path?, command_id?, venv?, cache_dir?}: write config/mf.local.toml (folder checked as an MF folder, command only from
                                  the detected candidates by id - a command string is refused - download folder must exist); "" / "auto" clears a key.
                                  venv = a Python environment folder (uv / venv): needs pyvenv.cfg and bin/mf, its real path inside the folder,
                                  not broken (the interpreter exists); the program written is that folder's own mf, never typed text
  POST  setup/clear               {keys?: [path|command|cache_dir]}: remove the GUI-written values (all when no keys)
  POST  setup/confirm             {command_id?}: the owner confirms the full program path (needed before a program chosen here is run: 409 otherwise)
  POST  setup/repair              move an unreadable config/mf.local.toml aside (mf.local.toml.broken-<time>)
  POST  setup/test                {command_id?}: run '<mf> --help' (30 s limit) with the current or a candidate command; output returned
  POST  export                    {run_id, path, on_conflict?: ask|replace|keep}: link / copy a downloaded checkpoint of the run into mf.checkpoint_dir as
                                  <run name>_<file name> (a job; result.export = {state: placed|same|clash, target, how}); no program is started
  POST  list                      {run_id}: run 'mf download RUN --list --json' as a short job (the run's remote files; nothing is downloaded); the list is kept
                                  here for download_files
  POST  download_files            {run_id, paths: [<run>::<path>, ...]}: run 'mf download RUN --path P ... --yes' for at most 50 files that the last
                                  list of that run contained
  GET   files?run=                the last list of that run (404 before a list job ended)
  POST  plan                      {run_id, profile}: run 'mf download RUN --profile P --plan' as a short job (files and bytes per profile in result.plan;
                                  nothing is downloaded); same gate, confirmation and single slot as a download
  POST  doctor                    {live?: bool}: run 'mf doctor [--live]' as a job (log in the tab); same single slot as a download
                                  (every setup route needs the launch gate, GET ones too; they are JSON-only like the other POSTs)
  POST  search                    {query?, limit?}: run 'mf search --limit N --json -- QUERY' (Model Forensic's run index; no job slot, one search at
                                  a time, 60 s limit) -> {runs: [{run, backend, run_id, name, experiment, status, user, created_at, metric}], ...}
  POST  sync                      {}: run 'mf sync' as a job (fills Model Forensic's run index from Azure ML); same single slot as a download
  POST  downloads/kill_orphan     kill a download left behind by an earlier, killed backend (pid file in artifacts/mf_bridge; only a process
                                  whose recorded start time matches is ever killed)
  GET   runs                      the runs with a download manifest in MF's folder, with their checkpoint and composed configs
  GET   resolve?run=<ws:run id>   {run, checkpoint, configs}, every path verified to exist inside MF's download folder; 404 when not downloaded
When MF becomes unavailable (switched off, folder gone) every running download is cancelled. No download outlives the backend (atexit, also on SIGTERM: server.py turns it into a normal exit).
"""
from __future__ import annotations

import atexit
import contextlib
import json
import os

from gtdebug_backend.ext._origin import LOOPBACK_BIND, launch_gate, require_json, same_origin_guard, strict_guard
from gtdebug_backend.store import BadRequest, NotFound, StoreError

from .mf_bridge import discovery as D
from .mf_bridge import export as X
from .mf_bridge import runner as RN
from .mf_bridge import runs as R
from .mf_bridge import setup as S
from .mf_bridge import venv as V

NAME = "mf_bridge"
DESCRIPTION = "Model Forensic bridge: download a run's checkpoint and composed config with the user's Model Forensic tool, use them for a recompute (optional add-on)"
MAX_TAIL = 400
SUBJECT = "the Model Forensic bridge"


class Conflict(StoreError):
    status = 409
    code = "conflict"


def _q1(q: dict, k: str, default: str = "") -> str:
    v = q.get(k)
    if isinstance(v, list):
        v = v[-1] if v else None
    return default if v is None else str(v)


def _body(body: bytes | None) -> dict:
    if not body:
        return {}
    try:
        d = json.loads(body.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError, RecursionError) as e:
        raise BadRequest(f"body is not JSON: {e!s:.200}") from e
    if not isinstance(d, dict):
        raise BadRequest("body must be a JSON object")
    return d


def _runner(app) -> RN.Runner:
    st = app.ext_state.setdefault(NAME, {})
    if "runner" not in st:
        r = RN.Runner(os.path.join(app.workspace_root, "artifacts", "mf_bridge"))
        st["runner"] = r
        atexit.register(r.shutdown)       # no download process outlives the backend
    return st["runner"]


def _bridge(app) -> D.Bridge:
    """Discovery now; when MF is no longer available the running downloads are cancelled."""
    b = D.discover(D.load_config(), app.workspace_root)
    if not b.available:
        st = app.ext_state.get(NAME) or {}
        if st.get("runner") is not None:
            st["runner"].cancel_all()
    return b


def _need(app) -> D.Bridge:
    b = _bridge(app)
    if not b.available:
        raise NotFound(f"Model Forensic not found: {b.reason}")
    return b


def request_guard(app, method: str, headers) -> None:
    """POST routes: another origin is refused (ext/_origin.py) and the body must be JSON."""
    same_origin_guard(app, method, headers, SUBJECT)
    if method == "POST":
        require_json(headers, SUBJECT)


def route_guard(app, method: str, parts: list[str], headers) -> None:
    """Every POST of this extension (start, cancel, kill_orphan, setup, doctor) and every setup GET (it lists folders of the machine) needs the
    launch gate: loopback bind or GTWB_ALLOW_LAUNCH=1."""
    if parts[:1] == ["setup"]:
        strict_guard(app, headers, SUBJECT)           # every method: Host, Origin and Sec-Fetch-Site (a GET lists folders / touches paths)
        launch_gate(app, SUBJECT)
    elif method == "POST":
        launch_gate(app, SUBJECT)


def _confirm_info(app, b: D.Bridge) -> dict:
    needs, ok = S.confirm_state(S.read_local(S.local_file(app.workspace_root))[0], b)
    state, text = S.state_of(b, needs, ok)
    return {"needs_confirm": needs, "confirmed": ok, "program": b.argv[0] if b.argv else "", "state": state, "state_text": text}


def _environment(app, b: D.Bridge) -> dict | None:
    """Which of the three environments of the tab is in use, ``{id, path, how}``; id "other": $VIRTUAL_ENV, the PATH or a command set elsewhere."""
    if not b.argv:
        return None
    local = S.read_local(S.local_file(app.workspace_root))[0]
    row = next((r for r in S.environments(b.path, S.command_candidates(b.path), local, b) if r["selected"]), None)
    return {"id": row["id"] if row else "other", "path": row["path"] if row else V.venv_of_program(b.argv[0]), "how": "python" if V.MODULE in b.argv else "mf"}


def _require_confirmed(app, b: D.Bridge, program: str, force: bool = False) -> None:
    """A program chosen in the Setup card (folder or command in config/mf.local.toml) runs only after the owner confirmed its full path."""
    local = S.read_local(S.local_file(app.workspace_root))[0]
    needs, _ok = S.confirm_state(local, b)
    needs = needs or force
    if needs and os.path.normcase(str(local.get(S.CONFIRMED) or "")) != os.path.normcase(program):
        raise Conflict(f"confirm the program first (Setup card, \"Confirm and allow\"): {program}")
    if needs and S.confirm_changed(local, program):
        raise Conflict(f"the program changed since it was confirmed: confirm again (Setup card, \"Confirm and allow\"): {program}")


def _launch_info(app) -> dict:
    host = str(getattr(app, "bind_host", "127.0.0.1"))
    return {"bind_host": host, "launch_allowed": host in LOOPBACK_BIND or os.environ.get("GTWB_ALLOW_LAUNCH") == "1",
            "local_file": S.local_file(app.workspace_root)}


def _setup_doc(app, folder_q: str = "") -> dict:
    b = D.discover(D.load_config(), app.workspace_root)
    path = S.local_file(app.workspace_root)
    local, lerr = S.read_local(path)
    folder, preview_problem = b.path, ""
    if folder_q:
        try:
            folder = S.check_folder(folder_q)
        except S.SetupError as e:
            folder, preview_problem = "", str(e)
    found = S.command_candidates(folder) if folder else []
    cands = [S.public_candidate(c) for c in found]
    cur = b.argv[0] if b.argv else ""
    for c in cands:
        c["selected"] = bool(cur) and c["program"] == cur
    chosen_venv = local.get("venv") if isinstance(local.get("venv"), str) else ""      # venv_problem refuses network paths before touching them
    auto_cache = D.cache_dir(D.Config(), b.path, os.environ) if b.found else ("", "")
    return {"workspace": app.workspace_root, "sibling": os.path.abspath(os.path.join(app.workspace_root, os.pardir, D.SIBLING)),
            "local_file": path, "local": {k: local.get(k, "") for k in S.KEYS if isinstance(local.get(k, ""), str)}, "local_error": lerr,
            "locations": S.locations(app.workspace_root, local, os.environ, b), "shadowed": S.shadowed(local, os.environ),
            "env": S.env_report(os.environ), "candidates": cands, "environments": S.environments(folder, found, local, b) if folder else [], "candidates_for": folder, "preview_problem": preview_problem,
            "cache_auto": {"path": auto_cache[0], "source": auto_cache[1], "exists": bool(auto_cache[0]) and os.path.isdir(auto_cache[0])},
            "venv_problem": V.venv_problem(chosen_venv) if chosen_venv else "",
            "cache_dir_exists": bool(b.cache_dir) and os.path.isdir(b.cache_dir), "status": {**b.public(), **_confirm_info(app, b)}, **_launch_info(app)}


def _setup_write(app, body: dict) -> dict:
    unknown = sorted(set(body) - {"path", "command_id", "cache_dir", "venv", "checkpoint_dir"})
    if "command" in unknown:
        raise BadRequest("a command cannot be typed here: choose one of the detected candidates (command_id)")
    if unknown:
        raise BadRequest(f"unknown field(s): {', '.join(unknown)}")
    if not body:
        raise BadRequest("nothing to change: send path, command_id, venv, cache_dir and/or checkpoint_dir")
    if "venv" in body and "command_id" in body:
        raise BadRequest("send either venv or command_id, not both")
    for k, v in body.items():
        if not isinstance(v, str):
            raise BadRequest(f"{k} must be a string")
    f = S.local_file(app.workspace_root)
    before, _err = S.read_local(f)
    prev = {k: (before[k] if isinstance(before.get(k), str) else None) for k in (*S.KEYS, S.CONFIRMED, S.CONFIRMED_ID)}
    wrote = False
    try:
        updates: dict[str, str | None] = {}
        if "path" in body:
            new = S.check_folder(body["path"]) if body["path"].strip() else None
            updates["path"] = new
            if new != prev["path"]:                        # another folder: the old program and its confirmation do not carry over
                updates.update(S.UNCONFIRM)
                if "command_id" not in body and "venv" not in body:
                    updates["command"] = None
                    updates["venv"] = None
        if "cache_dir" in body:
            updates["cache_dir"] = S.check_dir(body["cache_dir"]) if body["cache_dir"].strip() else None
        if "checkpoint_dir" in body:
            updates["checkpoint_dir"] = S.check_writable_dir(body["checkpoint_dir"]) if body["checkpoint_dir"].strip() else None
        if updates:
            S.write_local(f, updates)
            wrote = True
        if "command_id" in body or "venv" in body:
            venv: str | None = None
            if "venv" in body:
                if body["venv"].strip():
                    venv, argv = S.check_venv(body["venv"])
                    cmd = json.dumps(argv)
                else:
                    cmd = None
            else:
                cid = body["command_id"].strip()
                if cid in ("", "auto"):
                    cmd = None
                else:
                    S.refresh_registry()
                    b = D.discover(D.load_config(), app.workspace_root)      # the folder actually in use (an environment override included)
                    if not b.found:
                        raise S.SetupError("no Model Forensic folder to take a command from: choose the folder first")
                    cand = S.pick(b.path, cid)
                    cmd = json.dumps(list(cand["argv"]))
                    venv = cand.get("venv") or None
            S.write_local(f, {"command": cmd, "venv": venv, **(S.UNCONFIRM if cmd != prev["command"] else {})})
            wrote = True
    except S.SetupError as e:
        if wrote:                                          # all or nothing
            with contextlib.suppress(S.SetupError, OSError):
                S.write_local(f, prev)
        raise BadRequest(str(e)) from None
    except OSError as e:
        raise BadRequest(f"cannot write config/{S.LOCAL_NAME}: {e.strerror or type(e).__name__}") from None
    S.refresh_registry()
    _bridge(app)
    return _setup_doc(app)


def _setup_clear(app, body: dict) -> dict:
    keys = body.get("keys")
    if keys is None:
        keys = list(S.KEYS)
    if not isinstance(keys, list) or not all(k in S.KEYS for k in keys):
        raise BadRequest(f"keys: a list of {', '.join(S.KEYS)}")
    drop = [*keys, *(["venv"] if "command" in keys else []), *([S.CONFIRMED, S.CONFIRMED_ID] if "path" in keys or "command" in keys or "venv" in keys else [])]
    if "venv" in keys and "command" not in keys:
        drop.append("command")                                 # the command was this environment's program
    try:
        S.write_local(S.local_file(app.workspace_root), {k: None for k in drop})
    except S.SetupError as e:
        raise BadRequest(str(e)) from None
    except OSError as e:
        raise BadRequest(f"cannot write config/{S.LOCAL_NAME}: {e.strerror or type(e).__name__}") from None
    S.refresh_registry()
    _bridge(app)
    return _setup_doc(app)


def _setup_repair(app) -> dict:
    try:
        moved = S.repair_local(S.local_file(app.workspace_root))
    except S.SetupError as e:
        raise BadRequest(str(e)) from None
    S.refresh_registry()
    _bridge(app)
    return {**_setup_doc(app), "moved_to": moved}


def _program_of(b: D.Bridge, cid: str) -> list[str]:
    if cid:
        try:
            return S.pick_candidate(b.path, cid)
        except S.SetupError as e:
            raise BadRequest(str(e)) from None
    if not b.argv:
        raise BadRequest(b.reason or "no program: pick a candidate")
    return list(b.argv)


def _setup_confirm(app, body: dict) -> dict:
    """The owner saw the full program path in the tab and allows it: stored as ``confirmed_command`` (a run of any other program is a 409)."""
    b = _need(app)
    prog = _program_of(b, str(body.get("command_id") or "").strip())[0]
    try:
        S.write_local(S.local_file(app.workspace_root), {S.CONFIRMED: prog, S.CONFIRMED_ID: S.program_identity(prog)})
    except S.SetupError as e:
        raise BadRequest(str(e)) from None
    S.refresh_registry()
    return _setup_doc(app)


def _setup_test(app, body: dict) -> dict:
    b = _need(app)
    cid = str(body.get("command_id") or "").strip()
    argv = _program_of(b, cid)
    # a candidate outside the MF folder (a parent .venv, $VIRTUAL_ENV) is confirmed before even --help runs
    _require_confirmed(app, b, argv[0], force=cid.startswith(("parent_venv_", "virtual_env_")))
    try:
        res = RN.run_once([*argv, "--help"], b.path, runner=_runner(app))
        if res["ok"]:                                     # the second short start: does ``download`` take --list / --path? (kept in the status)
            sub = RN.run_once([*argv, "download", "--help"], b.path, runner=_runner(app))
            if sub["ok"]:
                _runner(app).set_single_file_support(argv[0], "--path" in sub["output"] and "--list" in sub["output"])
    except RN.Busy as e:
        raise Conflict(str(e)) from None
    return {**res, "command": [D.mask(x) for x in argv], "check": "<mf> --help (starts the program and loads Model Forensic without touching Azure)"}


def _job(app, job_id: str):
    j = _runner(app).get(job_id)
    if j is None:
        raise NotFound(f"no download job {job_id!r}")
    return j


def _tail(q: dict) -> int:
    try:
        return max(0, min(MAX_TAIL, int(_q1(q, "tail", str(RN.TAIL_DEFAULT)))))
    except ValueError:
        raise BadRequest("tail must be an integer") from None


def _start(app, body: dict) -> dict:
    b = _need(app)
    if b.argv:
        _require_confirmed(app, b, b.argv[0])
    try:
        return _runner(app).start(b, *_run_profile(body)).public()
    except RN.Busy as e:
        raise Conflict(str(e)) from None
    except ValueError as e:
        raise BadRequest(str(e)) from None


def _setup_route(app, method: str, parts: list[str], query: dict, body: bytes | None):
    read = method in ("GET", "HEAD")
    if not D.load_config().enabled:                       # contract 0010: switched off = every route answers "not found"
        raise NotFound("Model Forensic bridge is switched off (setting mf.enabled)")
    if parts == ["setup"]:
        if read:
            return _setup_doc(app, _q1(query, "folder"))
        if method == "POST":
            return _setup_write(app, _body(body))
    elif parts == ["setup", "detect"] and read:
        b = D.discover(D.load_config(), app.workspace_root)
        res = S.find_folders(app.workspace_root, S.checkpoint_roots(), os.path.expanduser("~"))
        for f in res["folders"]:
            f["current"] = bool(b.found) and os.path.normcase(f["path"]) == os.path.normcase(b.path)
        return res
    elif parts == ["setup", "browse"] and read:
        try:
            return S.browse(_q1(query, "path"), app.workspace_root)
        except S.SetupError as e:
            raise BadRequest(str(e)) from None
    elif parts == ["setup", "clear"] and method == "POST":
        return _setup_clear(app, _body(body))
    elif parts == ["setup", "confirm"] and method == "POST":
        return _setup_confirm(app, _body(body))
    elif parts == ["setup", "repair"] and method == "POST":
        return _setup_repair(app)
    elif parts == ["setup", "test"] and method == "POST":
        return _setup_test(app, _body(body))
    raise NotFound(f"no mf_bridge route {method} /{'/'.join(parts)}")


def _run_profile(body: dict) -> tuple[str, str]:
    """``run_id`` and ``profile`` of a body: strings only (a number or list is a 400, never turned into text)."""
    run, profile = body.get("run_id", ""), body.get("profile", "both")
    if not isinstance(run, str) or not isinstance(profile, str):
        raise BadRequest("run_id and profile must be text")
    return run, profile


def _files_job(app, body: dict, what: str) -> dict:
    b = _need(app)
    if b.argv:
        _require_confirmed(app, b, b.argv[0])
    try:
        if what == "list":
            return _runner(app).start_list(b, _run_profile({**body, "profile": "both"})[0]).public()
        return _runner(app).start_paths(b, _run_profile({**body, "profile": "both"})[0], body.get("paths")).public()
    except RN.Busy as e:
        raise Conflict(str(e)) from None
    except ValueError as e:
        raise BadRequest(str(e)) from None


def _export(app, body: dict) -> dict:
    """Place a downloaded checkpoint of ``run_id`` in the checkpoint folder as ``<run name>_<file>``. ``path`` must be one of the run's listed
    checkpoints (inside Model Forensic's download folder); the folder is checked again here."""
    b = _need(app)
    run, _p = _run_profile({**body, "profile": "both"})
    path, how = body.get("path"), body.get("on_conflict", "ask")
    if not isinstance(path, str) or not isinstance(how, str):
        raise BadRequest("path and on_conflict must be text")
    if not b.checkpoint_dir:
        raise BadRequest("no checkpoint folder: choose one in Setup (Checkpoint folder)")
    try:
        folder = S.check_writable_dir(b.checkpoint_dir)
        res = R.resolve(b.cache_dir, run)
    except S.SetupError as e:
        raise BadRequest(f"checkpoint folder: {e}") from None
    except R.NotDownloaded as e:
        raise NotFound(str(e)) from None
    except ValueError as e:
        raise BadRequest(str(e)) from None
    hit = next((c for c in res["checkpoints"] if c["path"] == path), None)
    if hit is None:
        raise BadRequest("path: not one of the checkpoints of this run in Model Forensic's download folder")
    same_name = sum(1 for c in res["checkpoints"] if c["name"] == hit["name"])
    name = X.export_name(res["run_id"], hit["name"], hit.get("stage", ""), with_stage=same_name > 1)      # two stages with a last.ckpt: both names carry the stage
    try:
        return _runner(app).start_export(b, run, hit["path"], folder, name, how, str(R.runs_root(b.cache_dir))).public()
    except RN.Busy as e:
        raise Conflict(str(e)) from None
    except ValueError as e:
        raise BadRequest(str(e)) from None


def _plan(app, body: dict) -> dict:
    b = _need(app)
    if b.argv:
        _require_confirmed(app, b, b.argv[0])
    try:
        return _runner(app).start_plan(b, *_run_profile(body)).public()
    except RN.Busy as e:
        raise Conflict(str(e)) from None
    except ValueError as e:
        raise BadRequest(str(e)) from None


def _doctor(app, body: dict) -> dict:
    b = _need(app)
    if b.argv:
        _require_confirmed(app, b, b.argv[0])
    try:
        return _runner(app).start_doctor(b, body.get("live", True) is True).public()
    except RN.Busy as e:
        raise Conflict(str(e)) from None
    except ValueError as e:
        raise BadRequest(str(e)) from None


def _search(app, body: dict) -> dict:
    b = _need(app)
    if b.argv:
        _require_confirmed(app, b, b.argv[0])
    try:
        return _runner(app).search(b, body.get("query", ""), body.get("limit"))
    except RN.Busy as e:
        raise Conflict(str(e)) from None
    except ValueError as e:
        raise BadRequest(str(e)) from None


def _sync(app) -> dict:
    b = _need(app)
    if b.argv:
        _require_confirmed(app, b, b.argv[0])
    try:
        return _runner(app).start_sync(b).public()
    except RN.Busy as e:
        raise Conflict(str(e)) from None
    except ValueError as e:
        raise BadRequest(str(e)) from None


def handle(app, method: str, parts: list[str], query: dict, body: bytes | None):
    read = method in ("GET", "HEAD")
    if parts == ["search"] and method == "POST":
        return _search(app, _body(body))
    if parts == ["sync"] and method == "POST":
        _body(body)
        return _sync(app)
    if parts[:1] == ["setup"]:
        return _setup_route(app, method, parts, query, body)
    if parts == ["export"] and method == "POST":
        return _export(app, _body(body))
    if parts == ["list"] and method == "POST":
        return _files_job(app, _body(body), "list")
    if parts == ["download_files"] and method == "POST":
        return _files_job(app, _body(body), "paths")
    if parts == ["files"] and read:
        _bridge(app)
        try:
            doc = _runner(app).listing(R.validate_run_id(_q1(query, "run")))
        except ValueError as e:
            raise BadRequest(str(e)) from None
        if doc is None:
            raise NotFound("no file list for this run yet: press \"Choose files\"")
        return doc
    if parts == ["plan"] and method == "POST":
        return _plan(app, _body(body))
    if parts == ["doctor"] and method == "POST":
        return _doctor(app, _body(body))
    if not parts and read:
        return {"name": NAME, "description": DESCRIPTION,
                "routes": ["status", "setup", "setup/detect", "setup/browse", "setup (POST)", "setup/clear (POST)", "setup/confirm (POST)", "setup/repair (POST)", "setup/test (POST)", "doctor (POST)", "plan (POST)", "search (POST)", "sync (POST)", "list (POST)", "download_files (POST)", "export (POST)", "files?run=", "downloads (POST)", "downloads", "downloads/{id}", "downloads/{id}/cancel (POST)", "downloads/kill_orphan (POST)",
                           "runs", "resolve?run="]}
    if parts == ["status"] and read:
        r = _runner(app)
        b = _bridge(app)
        default = D.cache_dir(D.Config(), b.path, os.environ)[0] if b.found else ""
        return {**b.public(), "orphan": r.orphan(), "orphan_unverified": r.unverified, "mf_wrote_to": r.last_folder,
                "cache_has_runs": bool(b.cache_dir) and os.path.isdir(os.path.join(b.cache_dir, "runs")),
                "mf_default_dir": default, "mf_default_has_runs": bool(default) and os.path.isdir(os.path.join(default, "runs")),
                "single_file": r.single_file_support(b.argv[0]) if b.argv else None, "environment": _environment(app, b), **_launch_info(app), **_confirm_info(app, b)}
    if parts == ["downloads"]:
        if method == "POST":
            return _start(app, _body(body))
        if read:
            _bridge(app)                                  # cancels the jobs when MF went away; listing them still works
            return {"jobs": _runner(app).snapshot()}
    elif parts == ["downloads", "kill_orphan"] and method == "POST":
        try:
            return _runner(app).kill_orphan()
        except LookupError as e:
            raise NotFound(str(e)) from None
        except RuntimeError as e:
            raise Conflict(str(e)) from None
    elif len(parts) == 2 and parts[0] == "downloads" and read:
        _bridge(app)
        return _job(app, parts[1]).public(_tail(query))
    elif len(parts) == 3 and parts[0] == "downloads" and parts[2] == "cancel" and method == "POST":
        _job(app, parts[1])
        job = _runner(app).cancel(parts[1])
        return job.public(_tail(query)) if job else {}
    elif parts == ["runs"] and read:
        b = _need(app)
        return {"cache_dir": b.cache_dir, **R.list_runs_doc(b.cache_dir)}
    elif parts == ["resolve"] and read:
        b = _need(app)
        try:
            return R.resolve(b.cache_dir, _q1(query, "run"))
        except R.NotDownloaded as e:
            raise NotFound(str(e)) from None
        except ValueError as e:
            raise BadRequest(str(e)) from None
    raise NotFound(f"no mf_bridge route {method} /{'/'.join(parts)}")
