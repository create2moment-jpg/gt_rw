"""AEB simulator isolation: one-way imports, feature switch, fault isolation (no run data needed)."""
from __future__ import annotations

import ast
import http.client
import json
import os
import re
import shutil
import subprocess
import sys
import threading
from typing import Any

import helpers
import pytest
from gtdebug_backend import ext
from gtdebug_backend import launcher as L
from gtdebug_backend.server import App, make_server

WS = helpers.WS
BACKEND = os.path.join(WS, "backend", "gtdebug_backend")
AEB_DIR = os.path.join(BACKEND, "aeb")
CORE = ("model", "params", "corridor", "predict", "gates", "simulator")
# The only files outside the aeb package that may import it: the extensions and the AEB CLI (the job kinds live in
# aeb/job.py and reach the job layer through the registry's string list, jobs/registry.py).
ALLOWED_IMPORTERS = {
    os.path.join(BACKEND, "ext", "aeb.py"),
    os.path.join(BACKEND, "ext", "aeb_review.py"),            # the review view: only the store (checked below)
    os.path.join(WS, "tools", "aeb", "aeb_report.py"),
    os.path.join(WS, "tools", "aeb", "aeb_screen.py"),
    os.path.join(WS, "tools", "aeb", "aeb_batch.py"),
}
# Pass C layers, in the order they may depend on each other: the stdlib-only leaves, then clip, then review / batch_report.
LEAVES = ("clip_player", "review_store", "quality")
UPPER = {"quality", "runinput", "report", "screen", "overlay", "triage", "expectations", "clip", "clip_player", "review", "review_store", "batch_report"}


def _py_files(root: str):
    for d, dirs, files in os.walk(root):
        dirs[:] = [x for x in dirs if x not in {".venv", "__pycache__", ".git", "node_modules"}]
        for f in files:
            if f.endswith(".py"):
                yield os.path.join(d, f)


def _imports_aeb(path: str) -> bool:
    """True if the file imports the aeb package (gtdebug_backend.aeb[.x], `from ..aeb import x`, `from . import aeb`)."""
    with open(path, encoding="utf-8") as fh:
        tree = ast.parse(fh.read(), filename=path)
    for n in ast.walk(tree):
        if isinstance(n, ast.Import):
            if any("aeb" in a.name.split(".") and a.name.startswith("gtdebug_backend") for a in n.names):
                return True
        elif isinstance(n, ast.ImportFrom):
            mod = (n.module or "").split(".")
            if "aeb" in mod and (n.level > 0 or mod[0] == "gtdebug_backend"):
                return True
            if n.level > 0 and (n.module or "") == "" and any(a.name == "aeb" for a in n.names):
                return True
    return False


def test_nothing_outside_the_aeb_modules_imports_the_aeb_package():
    offenders = []
    for root in (BACKEND, os.path.join(WS, "tools"), os.path.join(WS, "adapters")):
        for p in _py_files(root):
            if p.startswith(AEB_DIR + os.sep) or p in ALLOWED_IMPORTERS:
                continue
            if _imports_aeb(p):
                offenders.append(os.path.relpath(p, WS))
    assert offenders == []


def _absolute_roots(path: str) -> set[str]:
    """Top-level names of every absolute import in a file (``import a.b`` / ``from a.b import c`` -> ``a``)."""
    with open(path, encoding="utf-8") as fh:
        tree = ast.parse(fh.read(), filename=path)
    roots: set[str] = set()
    for n in ast.walk(tree):
        if isinstance(n, ast.ImportFrom) and n.level == 0:
            roots.add((n.module or "").split(".")[0])
        elif isinstance(n, ast.Import):
            roots |= {a.name.split(".")[0] for a in n.names}
    return roots


def _string_imports_of_aeb(path: str) -> list[str]:
    """``importlib.import_module("...aeb...")`` / ``__import__("...aeb...")`` calls whose argument text names the aeb package: an import
    that the AST import check above cannot see."""
    with open(path, encoding="utf-8") as fh:
        tree = ast.parse(fh.read(), filename=path)
    hits: list[str] = []
    for n in ast.walk(tree):
        if not isinstance(n, ast.Call):
            continue
        f = n.func
        name = f.attr if isinstance(f, ast.Attribute) else getattr(f, "id", "")
        if name not in ("import_module", "__import__"):
            continue
        text = "".join(c.value for a in n.args[:1] for c in ast.walk(a) if isinstance(c, ast.Constant) and isinstance(c.value, str))
        if re.search(r"(^|\.)aeb(\.|$)", text):
            hits.append(f"{os.path.relpath(path, WS)}:{n.lineno} {text!r}")
    return hits


def test_nothing_outside_the_aeb_modules_reaches_the_aeb_package_by_a_string_import():
    offenders: list[str] = []
    for root in (BACKEND, os.path.join(WS, "tools"), os.path.join(WS, "adapters")):
        for p in _py_files(root):
            if p.startswith(AEB_DIR + os.sep) or p in ALLOWED_IMPORTERS:
                continue
            offenders += _string_imports_of_aeb(p)
    assert offenders == []


def test_the_string_import_check_sees_what_it_is_meant_to_see(tmp_path):
    bad = tmp_path / "x.py"
    bad.write_text('import importlib\nimportlib.import_module("gtdebug_backend.aeb.report")\n__import__("a.aeb")\n'
                   'importlib.import_module(f"{p}.aeb.model")\nimportlib.import_module("gtdebug_backend.store")\n', encoding="utf-8")
    assert len(_string_imports_of_aeb(str(bad))) == 3


@pytest.mark.parametrize("name", CORE)
def test_core_modules_import_only_their_siblings_and_the_stdlib(name):
    """model / params / corridor / predict / gates / simulator never reach into the rest of the backend, or into any third party:
    every absolute import is in ``sys.stdlib_module_names`` (numpy, yaml, ... would fail here); relative ones are siblings."""
    p = os.path.join(AEB_DIR, name + ".py")
    with open(p, encoding="utf-8") as fh:
        tree = ast.parse(fh.read(), filename=p)
    siblings = {os.path.splitext(f)[0] for f in os.listdir(AEB_DIR) if f.endswith(".py")}
    assert _absolute_roots(p) <= set(sys.stdlib_module_names), _absolute_roots(p) - set(sys.stdlib_module_names)
    for n in ast.walk(tree):
        if isinstance(n, ast.ImportFrom) and n.level:
            assert n.level == 1, f"{name}: import leaves the aeb package (level {n.level})"
            head = (n.module or "").split(".")[0]
            assert head in siblings or (head == "" and all(a.name in siblings for a in n.names)), f"{name}: {n.module}"


def test_core_modules_do_not_depend_on_the_io_layers():
    """The layering inside the package: core < runinput / report < screen / overlay (never upwards)."""
    upper = UPPER
    for name in CORE:
        with open(os.path.join(AEB_DIR, name + ".py"), encoding="utf-8") as fh:
            tree = ast.parse(fh.read())
        for n in ast.walk(tree):
            if isinstance(n, ast.ImportFrom) and n.level == 1:
                names = {(n.module or "").split(".")[0]} | {a.name for a in n.names}
                assert not (names & upper), f"{name} imports {names & upper}"


def test_new_modules_stay_small():
    files = [os.path.join(AEB_DIR, f) for f in os.listdir(AEB_DIR) if f.endswith(".py")]
    files.append(os.path.join(BACKEND, "ext", "aeb.py"))
    files += [os.path.join(WS, "frontend", "js", "tabs", "ext", f) for f in ("aeb.js", "aeb_logic.js", "aeb_api.js")]
    files += [os.path.join(WS, "frontend", "js", "tabs", "ext", f) for f in ("aeb_review.js", "aeb_review_logic.js")]
    files += [os.path.join(BACKEND, "ext", "aeb_review.py"), os.path.join(WS, "adapters", "capture", "gtdebug_capture", "recorder", "aeb_trigger.py"),
              os.path.join(WS, "adapters", "capture", "gtdebug_capture", "recorder", "aeb_core.py")]
    files += [os.path.join(WS, "tools", "aeb", f) for f in ("aeb_report.py", "aeb_screen.py", "aeb_batch.py", "aeb_overnight.py")]
    big = {}
    for p in files:
        with open(p, encoding="utf-8") as fh:
            n = sum(1 for _ in fh)
        if n > 500:
            big[os.path.relpath(p, WS)] = n
    assert big == {}


# ------------------------------------------------------------------------------------------------ switch and faults
class _Server:
    def __init__(self, tmp_path) -> None:
        runs = tmp_path / "runs"
        runs.mkdir(exist_ok=True)
        self.srv = make_server(App(str(runs), str(tmp_path / "sessions"), os.path.join(WS, "frontend")), "127.0.0.1", 0)
        self.port = self.srv.server_address[1]
        threading.Thread(target=self.srv.serve_forever, daemon=True).start()

    def get(self, path: str) -> tuple[int, Any]:
        c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=30)
        c.request("GET", path)
        r = c.getresponse()
        body = r.read()
        c.close()
        return r.status, json.loads(body or b"null") if "json" in (r.getheader("Content-Type") or "") else body

    def close(self) -> None:
        self.srv.shutdown()
        self.srv.server_close()


@pytest.fixture()
def clean_ext(monkeypatch):
    """A private copy of the extension caches so a test never leaks a failure into another."""
    monkeypatch.setattr(ext, "_cache", dict(ext._cache))
    monkeypatch.setattr(ext, "_errors", {})


def test_the_workbench_works_with_the_aeb_extension_switched_off(monkeypatch, clean_ext, tmp_path):
    monkeypatch.setattr(ext, "EXTENSIONS", tuple(n for n in ext.EXTENSIONS if n != "aeb"))
    ext._cache.pop("aeb", None)
    s = _Server(tmp_path)
    try:
        st, doc = s.get("/api/x")
        assert st == 200
        names = {e["name"] for e in doc["extensions"]}
        assert "aeb" not in names and {"player", "jobs", "launcher"} <= names
        assert all(e["loaded"] for e in doc["extensions"] if e["name"] in {"jobs", "launcher"})
        st, body = s.get("/api/x/aeb/profiles")
        assert st == 404 and body["error"]["code"] == "not_found"
        assert s.get("/api/x/launcher/configs")[0] == 200
        assert s.get("/")[0] == 200
    finally:
        s.close()


def test_a_failing_aeb_extension_breaks_nothing_else(monkeypatch, clean_ext, tmp_path):
    real = ext.importlib.import_module

    def boom(name, *a, **k):
        if name.endswith(".aeb"):
            raise RuntimeError("simulated broken aeb module")
        return real(name, *a, **k)

    monkeypatch.setattr(ext.importlib, "import_module", boom)
    ext._cache.pop("aeb", None)
    s = _Server(tmp_path)
    try:
        st, doc = s.get("/api/x")
        assert st == 200
        by = {e["name"]: e for e in doc["extensions"]}
        assert by["aeb"]["loaded"] is False and "simulated broken aeb module" in by["aeb"]["error"]
        assert by["jobs"]["loaded"] and by["launcher"]["loaded"]
        st, body = s.get("/api/x/aeb/profiles")
        assert st == 404 and "aeb" in body["error"]["message"]      # a clear error for the AEB route only
        assert s.get("/api/x/launcher/configs")[0] == 200
    finally:
        s.close()


def test_aeb_route_errors_are_json_errors_not_crashes(tmp_path):
    s = _Server(tmp_path)
    try:
        st, body = s.get("/api/x/aeb/runs/no_such_run/report?expect=none")
        assert st == 404 and body["error"]["code"] == "not_found"
        st, body = s.get("/api/x/aeb/profiles?profile=nope")
        assert st < 500
        st, body = s.get("/api/x/aeb/runs/x/report?profile=does_not_exist")
        assert 400 <= st < 500 and "error" in body
        assert s.get("/api/x/launcher/configs")[0] == 200            # the server is still fine afterwards
    finally:
        s.close()


def test_frontend_tab_is_loaded_lazily_and_isolated():
    """The tab module is only imported on demand (dynamic import) and the shell catches a failing load."""
    with open(os.path.join(WS, "frontend", "js", "tabs", "registry.js"), encoding="utf-8") as fh:
        reg = fh.read()
    assert "load: () => import('./ext/aeb.js')" in reg
    assert "from './ext/aeb" not in reg and "from \"./ext/aeb" not in reg


# ------------------------------------------------------------------------------------------------ pass C: review, clips, capture
def _imports(path: str) -> list[tuple[int, str, list[str]]]:
    """(level, module, names) of every import in a file."""
    with open(path, encoding="utf-8") as fh:
        tree = ast.parse(fh.read(), filename=path)
    out: list[tuple[int, str, list[str]]] = []
    for n in ast.walk(tree):
        if isinstance(n, ast.ImportFrom):
            out.append((n.level, n.module or "", [a.name for a in n.names]))
        elif isinstance(n, ast.Import):
            out += [(0, a.name, []) for a in n.names]
    return out


@pytest.mark.parametrize("name", LEAVES)
def test_the_review_leaves_are_stdlib_only(name):
    """The store and the player import nothing of the workbench, not even their siblings: either can be replaced alone."""
    p = os.path.join(AEB_DIR, name + ".py")
    assert _absolute_roots(p) <= set(sys.stdlib_module_names), _absolute_roots(p) - set(sys.stdlib_module_names)
    assert all(level == 0 for level, _mod, _names in _imports(p)), name              # no sibling either


def test_the_review_layers_only_depend_downwards():
    allowed = {"clip": {"overlay", "clip_player", "model", "params"},
               "review": {"clip", "overlay", "params", "review_store"},
               "batch_report": {"model", "report", "review_store"}}
    for name, ok in allowed.items():
        for level, mod, names in _imports(os.path.join(AEB_DIR, name + ".py")):
            if level == 1:
                got = {mod.split(".")[0]} if mod else set(names)
                assert got <= ok, f"{name} imports {got - ok}"
    for name in ("review", "batch_report", "clip", "clip_player", "review_store"):
        assert not any(m.startswith(("gtdebug_capture", "adapters")) for _l, m, _n in _imports(os.path.join(AEB_DIR, name + ".py")))


def test_the_two_aeb_extensions_do_not_know_each_other():
    with open(os.path.join(BACKEND, "ext", "aeb_review.py"), encoding="utf-8") as fh:
        review = fh.read()
    with open(os.path.join(BACKEND, "ext", "aeb.py"), encoding="utf-8") as fh:
        main = fh.read()
    assert "aeb_review" not in main.replace("aeb_review.py", "")
    assert "from . import aeb" not in review and "ext.aeb " not in review
    rev_imports = {m for lvl, m, _n in _imports(os.path.join(BACKEND, "ext", "aeb_review.py")) if lvl == 2}
    assert rev_imports <= {"aeb", "aeb.model", "aeb.review_store", "aeb.clip"} | {"store"}, rev_imports       # nothing else of the backend


def test_the_backend_never_imports_the_capture_adapter():
    offenders = [os.path.relpath(p, WS) for p in _py_files(BACKEND)
                 if any(m.split(".")[0] == "gtdebug_capture" for _l, m, _n in _imports(p))]
    assert offenders == []


def test_the_capture_reaches_the_aeb_core_only_by_path_through_one_loader():
    """capture -> backend core, never the other way: no capture module imports gtdebug_backend; one file loads the core files."""
    cap = os.path.join(WS, "adapters", "capture", "gtdebug_capture")
    importers = [os.path.relpath(p, cap) for p in _py_files(os.path.join(cap, "recorder"))
                 if any(m.split(".")[0] == "gtdebug_backend" for _l, m, _n in _imports(p))]
    assert importers == []
    trig = _imports(os.path.join(cap, "recorder", "aeb_trigger.py"))
    assert {(lvl, m) for lvl, m, _n in trig if lvl > 0} <= {(1, ""), (1, "triggers")}
    assert not any(m.startswith(("gtdebug_backend", "gtwb_aeb")) for _l, m, _n in trig)
    with open(os.path.join(cap, "recorder", "aeb_core.py"), encoding="utf-8") as fh:
        src = fh.read()
    assert "gtdebug_backend" in src and "aeb_core.py" not in src and "ALIAS" in src and "GTDEBUG_AEB_DIR" in src
    # the files the loader imports are exactly the stdlib-only core
    assert {m for _l, m, _n in _imports(os.path.join(cap, "recorder", "aeb_core.py"))} <= {"__future__", "importlib", "importlib.machinery", "os", "sys", "pathlib", "types"}


def _capture_args(tmp_path, **env: str) -> list[str]:
    """The arguments 25_eval_capture.sh hands to ``capture``: the real script, run with the shell helpers stubbed (no model, no GPU)."""
    sh = shutil.which("sh")
    if sh is None:
        pytest.skip("no POSIX sh")
    d = tmp_path / "commands"
    d.mkdir(exist_ok=True)
    shutil.copy(os.path.join(WS, "commands", "25_eval_capture.sh"), d / "25_eval_capture.sh")
    (d / "_common.sh").write_text('WS=/ws\nuse_model_python() { :; }\ncapture() { for a in "$@"; do printf "ARG:%s\\n" "$a"; done; }\n', encoding="utf-8", newline="\n")
    clean = {k: v for k, v in os.environ.items() if not k.startswith(("EVAL_", "AEB_"))}
    # the script stamps the run id and (unset) seed from `date`: two calls straddling a second boundary would differ
    pinned = {"EVAL_RUN_ID": "eval_pinned", "EVAL_SEED": "1234"}
    r = subprocess.run([sh, str(d / "25_eval_capture.sh")], capture_output=True, text=True, timeout=60, check=False, cwd=str(tmp_path),
                       env={**clean, "EVAL_CHECKPOINT_PATH": "ck.pt", **pinned, **env})
    assert r.returncode == 0, r.stderr
    return [ln[4:] for ln in r.stdout.splitlines() if ln.startswith("ARG:")]


def test_nothing_of_pass_c_is_on_by_default(tmp_path):
    """Behavioural: the real capture script adds the recorder trigger only with EVAL_AEB_CLIPS=1; the launcher form does not switch it on."""
    off = _capture_args(tmp_path)
    assert "--recorder" not in off and "--trigger" not in off and not any("aeb" in a for a in off)
    assert _capture_args(tmp_path, EVAL_AEB_CLIPS="0") == off
    on = _capture_args(tmp_path, EVAL_AEB_CLIPS="1", EVAL_AEB_STAGE="partial", EVAL_AEB_PRE_S="3.0")
    assert "--recorder" in on and "--image-max-px" in on
    trig = on[on.index("--trigger") + 1]
    assert trig.startswith("aeb_activation:") and "stage=partial" in trig and "pre_s=3.0" in trig
    assert on[on.index("--level") + 1] == "standard"                                  # light background data, images only in windows
    assert _capture_args(tmp_path, EVAL_AEB_CLIPS="1", EVAL_LEVEL="detailed")[_capture_args(tmp_path, EVAL_AEB_CLIPS="1", EVAL_LEVEL="detailed").index("--level") + 1] == "detailed"
    lc = L.Launcher(WS, own_pgid=-1)
    _c, _argv, env = lc.build("eval_capture", {})
    assert env.get("EVAL_AEB_CLIPS", "") in ("", "0")


def test_a_failing_review_never_stops_the_report_cli(tmp_path):
    """tools/aeb/aeb_report.py: an unusable store is exit 2 with a message; without --review nothing else is touched."""
    with open(os.path.join(WS, "tools", "aeb", "aeb_report.py"), encoding="utf-8") as fh:
        src = fh.read()
    assert "if a.review:" in src and "sqlite3.Error" in src


def test_frontend_review_view_is_loaded_lazily_and_isolated():
    with open(os.path.join(WS, "frontend", "js", "tabs", "ext", "aeb.js"), encoding="utf-8") as fh:
        aeb = fh.read()
    assert "import('./aeb_review.js')" in aeb
    assert "from './aeb_review" not in aeb
    with open(os.path.join(WS, "frontend", "js", "tabs", "ext", "aeb_review.js"), encoding="utf-8") as fh:
        rev = fh.read()
    with open(os.path.join(WS, "frontend", "js", "tabs", "ext", "aeb_review_logic.js"), encoding="utf-8") as fh:
        logic = fh.read()
    assert "innerHTML" not in rev and "innerHTML" not in logic and "api/x/aeb_review/" in logic
    # the clip frame's sandbox comes from ONE constant of the logic module: scripts yes, same-origin never (the frame must not reach the API)
    m = re.search(r"export const CLIP_SANDBOX = '([^']*)'", logic)
    assert m is not None and m.group(1).split() == ["allow-scripts"]
    assert "sandbox: CLIP_SANDBOX" in rev and "allow-same-origin" not in rev and "allow-same-origin" not in logic
