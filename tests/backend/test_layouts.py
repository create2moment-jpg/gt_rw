"""Layouts add-on: schema validation, the settings allowlist, ids and path traversal, atomic save, copy-on-write sha, import / export,
the HTTP routes with the switch and the guards (same-origin, JSON body)."""
from __future__ import annotations

import http.client
import json
import os
import threading
from typing import Any

import helpers
import pytest
from gtdebug_backend import ext
from gtdebug_backend.ext import layouts as X
from gtdebug_backend.layouts import files as F
from gtdebug_backend.layouts import model as M
from gtdebug_backend.server import App, make_server
from gtdebug_backend.settings import registry as R

WS = helpers.WS


def ok_value(key: str, value: Any):
    """A permissive checker for the unit tests of the schema (the allowlist itself is tested through the registry below)."""
    return (value, None) if key.startswith(("appearance.", "camera.", "player.")) else (None, "not allowed")


def store(tmp_path, repo: dict[str, str] | None = None) -> F.LayoutStore:
    repo_dir = tmp_path / "repo"
    repo_dir.mkdir(exist_ok=True)
    for name, text in (repo or {}).items():
        (repo_dir / f"{name}.toml").write_text(text, encoding="utf-8")
    return F.LayoutStore(str(repo_dir), str(tmp_path / "local"), ok_value)


REPO_FOCUSED = 'id = "focused"\ntitle = "Focused"\ntabs = ["launcher", "overview"]\nstart_tab = "launcher"\n'


# ------------------------------------------------------------------------------------------------ schema


def test_a_full_layout_validates_and_round_trips_through_toml():
    raw = {"id": "my-view", "title": "Mine", "description": "d", "tabs": ["launcher", "overview"], "start_tab": "overview",
           "values": {"appearance.density": "compact", "player.point_size": 3},
           "tab": {"player": {"panels": {"side": False, "tools": True}, "splits": {"main": 0.7}}}}
    doc, warns = M.validate(raw, ok_value)
    assert warns == [] and doc["tabs"] == ["launcher", "overview"] and doc["tab"]["player"]["splits"] == {"main": 0.7}
    text = M.dumps(doc)
    again, w2 = M.loads(text, ok_value)
    assert w2 == [] and again == doc


def test_without_tabs_every_tab_is_shown_and_an_empty_list_is_kept():
    assert M.validate({"id": "a"}, ok_value)[0]["tabs"] is None
    assert M.validate({"id": "a", "tabs": []}, ok_value)[0]["tabs"] == []
    assert "tabs =" not in M.dumps(M.validate({"id": "a"}, ok_value)[0])


@pytest.mark.parametrize("bad", ["", "A", "-x", "a b", "a/b", "..", "a.b", "x" * 41, None, 5, "con\u0301"])
def test_a_bad_id_is_refused(bad):
    with pytest.raises(M.LayoutError):
        M.validate({"id": bad}, ok_value)


def test_a_document_that_is_not_a_table_is_refused():
    with pytest.raises(M.LayoutError):
        M.validate([1], ok_value)
    with pytest.raises(M.LayoutError):
        M.loads("id = ", ok_value)
    with pytest.raises(M.LayoutError):
        M.loads("x" * (M.MAX_BYTES + 1), ok_value)


def test_bad_entries_are_dropped_with_a_warning_not_an_error():
    raw = {"id": "a", "tabs": ["ok", "Bad Tab", "ok", 5], "start_tab": "missing", "bogus": 1, "based_on": "../x", "based_on_sha": "zz",
           "tab": {"player": {"panels": {"a": 1, "B": True, "c": False}, "splits": {"s": 2.0, "t": float("nan"), "u": True, "v": 0.5},
                              "other": 1}, "Bad": {}, "x": 5}}
    doc, warns = M.validate(raw, ok_value)
    assert doc["tabs"] == ["ok"] and doc["start_tab"] == "" and doc["based_on"] == "" and doc["based_on_sha"] == ""
    assert doc["tab"] == {"player": {"panels": {"c": False}, "splits": {"v": 0.5}}}
    text = "\n".join(warns)
    for needle in ("Bad Tab", "listed twice", "start_tab", "unknown key 'bogus'", "based_on", "panels.a", "splits.s", "splits.t", "splits.u", "tab.Bad"):
        assert needle in text, needle


def test_limits_on_tabs_values_and_names():
    doc, w = M.validate({"id": "a", "tabs": [f"t{i}" for i in range(80)]}, ok_value)
    assert len(doc["tabs"]) == M.MAX_TABS and any("more than" in x for x in w)
    vals = {f"player.k{i}": i for i in range(100)}
    doc, w = M.validate({"id": "a", "values": vals}, ok_value)
    assert len(doc["values"]) == M.MAX_VALUES
    panels = {f"p{i}": True for i in range(50)}
    doc, _ = M.validate({"id": "a", "tab": {"t": {"panels": panels}}}, ok_value)
    assert len(doc["tab"]["t"]["panels"]) == M.MAX_NAMES


def test_layout_and_ui_layout_settings_can_never_be_set_by_a_layout():
    doc, warns = M.validate({"id": "a", "values": {"layouts.enabled": True, "ui.layout.active": "x", "appearance.density": "compact"}},
                            lambda k, v: (v, None))
    assert doc["values"] == {"appearance.density": "compact"} and len(warns) == 2


def _gad(value):
    doc, warns = M.validate({"id": "a", "tab": {"player": {"gadgets": value}}}, ok_value)
    return doc["tab"].get("player", {}).get("gadgets", []), "\n".join(warns)


@pytest.mark.parametrize("bad", ["camera\n", "camera:m\n", "cam\n:m", "\ncamera", "camera ", "camera\r"])
def test_a_gadget_entry_with_a_trailing_newline_is_refused(bad):
    got, text = _gad(["ok:s", bad])
    assert got == ["ok:s"] and "gadgets" in text


@pytest.mark.parametrize("raw", [
    {"id": "a\n"}, {"id": "a", "tabs": ["x\n"], "start_tab": "x\n"}, {"id": "a", "based_on": "x\n"},
    {"id": "a", "based_on": "x", "based_on_sha": "0" * 64 + "\n"}, {"id": "a", "tab": {"t\n": {"panels": {"p": True}}}},
    {"id": "a", "tab": {"t": {"panels": {"p\n": True}}}},
])
def test_every_name_check_refuses_a_trailing_newline(raw):
    """``$`` matches before a final newline; the layout names, ids and hashes are checked with fullmatch."""
    if raw["id"] == "a\n":
        with pytest.raises(M.LayoutError):
            M.validate(raw, ok_value)
        return
    doc, warns = M.validate(raw, ok_value)
    assert warns, raw
    assert "\\n" not in json.dumps(doc), doc          # no value with a newline got through


def test_valid_gadgets_are_kept_in_order_and_round_trip_through_toml():
    raw = {"id": "a", "tab": {"player": {"splits": {"gadgets": 0.8}, "gadgets": ["camera:m", "bev_mini:s", "plain", "x1:l"]}}}
    doc, warns = M.validate(raw, ok_value)
    assert warns == [] and doc["tab"]["player"]["gadgets"] == ["camera:m", "bev_mini:s", "plain", "x1:l"]
    assert doc["tab"]["player"]["splits"] == {"gadgets": 0.8}
    again, w2 = M.loads(M.dumps(doc), ok_value)
    assert w2 == [] and again == doc
    # no gadgets: the key is not written and a tab table is not created for nothing
    assert "gadgets =" not in M.dumps(M.validate({"id": "a", "tab": {"p": {"panels": {"s": True}}}}, ok_value)[0])
    # an explicit empty list is kept (and written): it says "none here" to a later re-base
    empty = M.validate({"id": "a", "tab": {"p": {"gadgets": []}}}, ok_value)[0]
    assert empty["tab"] == {"p": {"panels": {}, "splits": {}, "gadgets": []}}
    assert "gadgets = []" in M.dumps(empty) and M.loads(M.dumps(empty), ok_value)[0] == empty


@pytest.mark.parametrize("bad", ["Camera", "1cam", "cam-era", "cam:x", "cam:M", "cam:", ":m", "", "a" * 33, "cam:m:s", "../x", 5, None, ["x"], {"a": 1}])
def test_a_bad_gadget_entry_is_dropped_with_a_warning(bad):
    got, text = _gad(["ok:s", bad])
    assert got == ["ok:s"] and "gadgets" in text


def test_more_than_four_gadgets_keep_the_first_four():
    got, text = _gad([f"g{i}:s" for i in range(7)])
    assert got == ["g0:s", "g1:s", "g2:s", "g3:s"] and "more than 4" in text


def test_a_duplicate_gadget_id_is_dropped_even_with_another_size():
    got, text = _gad(["cam:s", "cam:l", "bev"])
    assert got == ["cam:s", "bev"] and "listed twice" in text


@pytest.mark.parametrize("bad", ["camera:m", 5, {"a": 1}, True])
def test_gadgets_that_is_not_a_list_is_ignored(bad):
    got, text = _gad(bad)
    assert got == [] and "must be a list" in text


def test_the_toml_text_escapes_hostile_strings():
    doc, _ = M.validate({"id": "a", "title": 'x"\nid = "evil', "description": "\\ \"q\" \u2028"}, ok_value)
    back, _ = M.loads(M.dumps(doc), ok_value)
    assert back["id"] == "a" and back["title"] == doc["title"]


# ------------------------------------------------------------------------------------------------ allowlist (the real registry)


@pytest.fixture()
def reg(tmp_path):
    prev = R.set_registry(R.SettingsRegistry(WS, env={}, user_file=str(tmp_path / "u.toml")))
    r = R.registry()
    r.register_client([
        {"key": "appearance.density", "type": "enum", "default": "normal", "choices": ["compact", "normal"], "group": "appearance"},
        {"key": "camera.view", "type": "enum", "default": "native", "choices": ["native", "rectified"], "group": "camera"},
        {"key": "eval.thing", "type": "int", "default": 1, "group": "eval"},
        {"key": "plot.runscoped", "type": "int", "default": 1, "group": "plot", "scope": "run"},
    ])
    yield r
    R.set_registry(prev)


def why(key: str, value: Any) -> str:
    return X.check_value(key, value)[1] or ""


def test_only_allowlisted_settings_pass_and_values_are_validated(reg):
    assert X.check_value("appearance.density", "compact") == ("compact", None)
    assert X.check_value("camera.view", "rectified")[1] is None
    assert "not allowed" in why("eval.thing", 3)            # wrong group
    assert "not allowed" in why("plot.runscoped", 3)        # per-run scope
    assert "not allowed" in why("layouts.enabled", True)
    assert "unknown" in why("nope.nothing", 1)
    assert "not one of" in why("appearance.density", "huge")


def test_readonly_settings_are_refused(reg, monkeypatch):
    s = reg.schema()["appearance.density"]
    monkeypatch.setattr(s, "readonly", True)
    assert "not allowed" in why("appearance.density", "compact")


# ------------------------------------------------------------------------------------------------ store


def test_save_is_atomic_and_leaves_no_temp_files(tmp_path):
    st = store(tmp_path)
    doc, _ = st.save_local({"id": "mine", "title": "Mine", "tabs": ["launcher"]})
    assert doc["source"] == "local"
    folder = tmp_path / "local"
    assert sorted(os.listdir(folder)) == ["mine.toml"]
    assert st.get("mine")["tabs"] == ["launcher"]
    st.save_local({"id": "mine", "title": "Mine 2"})
    assert st.get("mine")["title"] == "Mine 2" and sorted(os.listdir(folder)) == ["mine.toml"]


def test_a_failed_write_keeps_the_old_file_and_cleans_up(tmp_path, monkeypatch):
    st = store(tmp_path)
    st.save_local({"id": "mine", "title": "one"})

    def boom(*a, **k):
        raise OSError("disk full")
    monkeypatch.setattr(os, "replace", boom)
    with pytest.raises(OSError):
        st.save_local({"id": "mine", "title": "two"})
    monkeypatch.undo()
    assert st.get("mine")["title"] == "one" and sorted(os.listdir(tmp_path / "local")) == ["mine.toml"]


@pytest.mark.parametrize("bad", ["../evil", "..\\evil", "a/b", "/abs", "C:\\x", "con.", "", "a\x00b"])
def test_path_traversal_ids_never_reach_the_disk(tmp_path, bad):
    st = store(tmp_path)
    with pytest.raises(M.LayoutError):
        st.save_local({"id": bad})
    with pytest.raises((M.LayoutError, F.NotFoundError)):
        st.delete_local(bad)
    with pytest.raises(F.NotFoundError):
        st.get(bad)
    assert not (tmp_path / "evil.toml").exists() and not os.path.exists(tmp_path / "local")


def test_a_repo_id_cannot_be_overwritten_or_deleted(tmp_path):
    st = store(tmp_path, {"focused": REPO_FOCUSED})
    with pytest.raises(F.ConflictError):
        st.save_local({"id": "focused", "title": "mine"})
    with pytest.raises(F.ConflictError):
        st.delete_local("focused")
    assert st.get("focused")["source"] == "repo"


def test_the_local_limit_and_size_cap(tmp_path, monkeypatch):
    st = store(tmp_path)
    monkeypatch.setattr(F, "MAX_LOCAL", 2)
    st.save_local({"id": "a"})
    st.save_local({"id": "b"})
    with pytest.raises(F.ConflictError):
        st.save_local({"id": "c"})
    st.save_local({"id": "a", "title": "again"})                    # an overwrite is not a new layout
    monkeypatch.setattr(M, "MAX_BYTES", 200)
    with pytest.raises(M.LayoutError):
        st.save_local({"id": "a", "description": "x" * 300, "title": "t" * 80})


def test_copy_on_write_remembers_the_repo_sha_and_flags_a_changed_repo_file(tmp_path):
    st = store(tmp_path, {"focused": REPO_FOCUSED})
    repo = st.get("focused")
    st.save_local({"id": "focused-mine", "title": "Focused (mine)", "based_on": "focused", "tabs": ["launcher"]})
    mine = st.get("focused-mine")
    assert mine["based_on"] == "focused" and mine["based_on_sha"] == repo["sha"] and mine["repo_changed"] is False
    (tmp_path / "repo" / "focused.toml").write_text(REPO_FOCUSED + 'description = "new"\n', encoding="utf-8")
    assert st.get("focused-mine")["repo_changed"] is True
    # "keep mine": saving with the new sha clears the flag
    st.save_local({**mine, "based_on_sha": st.get("focused")["sha"]})
    assert st.get("focused-mine")["repo_changed"] is False
    # the repo layout disappears
    os.remove(tmp_path / "repo" / "focused.toml")
    assert st.get("focused-mine")["repo_missing"] is True


def test_broken_files_are_reported_and_skipped_not_fatal(tmp_path):
    st = store(tmp_path, {"good": 'id = "good"\n', "bad": "id = ", "other": 'id = "different"\n', "Up-Per": 'id = "x"\n'})
    st.save_local({"id": "ok"})
    (tmp_path / "local" / "notes.txt").write_text("x")
    (tmp_path / "local" / "good.toml").write_text('id = "good"\n')                 # same id as a repo layout
    snap = st.snapshot()
    assert [d["id"] for d in snap["layouts"]] == ["good", "ok"]
    text = "\n".join(snap["problems"])
    assert "bad.toml" in text and "differs from the file name" in text and "Up-Per.toml" in text and "belongs to a repo layout" in text


def test_import_never_overwrites_and_export_round_trips(tmp_path):
    st = store(tmp_path, {"focused": REPO_FOCUSED})
    doc, warns = st.import_text(REPO_FOCUSED)
    assert doc["id"] == "focused-2" and doc["source"] == "local" and any("taken" in w for w in warns)
    doc3, _ = st.import_text(REPO_FOCUSED)
    assert doc3["id"] == "focused-3"
    text = st.export_text("focused-2")
    again, _ = M.loads(text, ok_value)
    assert again["tabs"] == ["launcher", "overview"] and again["id"] == "focused-2"
    with pytest.raises(M.LayoutError):
        st.import_text("not = [valid")
    with pytest.raises(F.NotFoundError):
        st.export_text("nope")


# ------------------------------------------------------------------------------------------------ routes


class _Server:
    def __init__(self, tmp_path) -> None:
        runs = tmp_path / "runs"
        runs.mkdir(exist_ok=True)
        self.srv = make_server(App(str(runs), str(tmp_path / "sessions"), os.path.join(WS, "frontend")), "127.0.0.1", 0)
        self.port = self.srv.server_address[1]
        threading.Thread(target=self.srv.serve_forever, daemon=True).start()

    def call(self, method: str, path: str, body: Any = None, headers: dict | None = None, raw: bytes | None = None) -> tuple[int, Any]:
        c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=30)
        data = raw if raw is not None else (json.dumps(body).encode() if body is not None else None)
        h = dict(headers or {})
        if data is not None and "Content-Type" not in h:
            h["Content-Type"] = "application/json"
        c.request(method, path, body=data, headers=h)
        r = c.getresponse()
        out = r.read()
        c.close()
        return r.status, json.loads(out or b"null") if "json" in (r.getheader("Content-Type") or "") else out.decode("utf-8", "replace")

    def close(self) -> None:
        self.srv.shutdown()
        self.srv.server_close()


@pytest.fixture()
def srv(tmp_path, monkeypatch):
    monkeypatch.setenv("GTWB_LAYOUTS_DIR", str(tmp_path / "local"))
    monkeypatch.setenv("GTWB_LAYOUTS_ENABLED", "1")
    prev = R.set_registry(R.SettingsRegistry(WS, user_file=str(tmp_path / "u.toml")))
    R.registry().register_client([{"key": "appearance.density", "type": "enum", "default": "normal", "choices": ["compact", "normal"],
                                   "group": "appearance"}])
    s = _Server(tmp_path)
    yield s
    s.close()
    R.set_registry(prev)


def test_the_repo_layouts_of_the_workbench_are_valid(srv):
    st, doc = srv.call("GET", "/api/x/layouts")
    assert st == 200 and doc["enabled"] is True
    by = {d["id"]: d for d in doc["layouts"]}
    assert {"full", "focused"} <= set(by) and by["focused"]["source"] == "repo"
    assert by["focused"]["tabs"][0] == "launcher" and by["focused"]["start_tab"] == "launcher" and by["full"]["tabs"] is None
    assert by["focused"]["warnings"] == [] and by["full"]["warnings"] == [] and doc["problems"] == []
    assert by["focused"]["values"] == {}          # a shipped layout never overrides a setting of the user


def test_routes_save_get_list_export_import_delete(srv):
    st, out = srv.call("PUT", "/api/x/layouts/local", {"id": "mine", "title": "Mine", "tabs": ["overview"], "values": {"nope.x": 1}})
    assert st == 200 and out["layout"]["id"] == "mine" and any("nope.x" in w for w in out["warnings"])
    assert srv.call("GET", "/api/x/layouts/get?id=mine")[1]["tabs"] == ["overview"]
    assert "mine" in [d["id"] for d in srv.call("GET", "/api/x/layouts/list")[1]["layouts"]]
    st, text = srv.call("GET", "/api/x/layouts/export?id=mine")
    assert st == 200 and 'id = "mine"' in text
    st, imp = srv.call("POST", "/api/x/layouts/import", {"text": text})
    assert st == 200 and imp["layout"]["id"] == "mine-2"
    assert srv.call("DELETE", "/api/x/layouts/local?id=mine-2")[0] == 200
    assert srv.call("DELETE", "/api/x/layouts/local?id=mine-2")[0] == 404
    assert srv.call("GET", "/api/x/layouts/get?id=mine-2")[0] == 404


def test_route_errors_are_json(srv):
    assert srv.call("PUT", "/api/x/layouts/local", {"id": "../x"})[0] == 400
    assert srv.call("PUT", "/api/x/layouts/local", {"id": "focused"})[0] == 409
    assert srv.call("PUT", "/api/x/layouts/local", raw=b"[1]")[0] == 400
    assert srv.call("PUT", "/api/x/layouts/local", raw=b"{bad")[0] == 400
    assert srv.call("POST", "/api/x/layouts/import", {"text": ""})[0] == 400
    assert srv.call("POST", "/api/x/layouts/import", {"text": "id = "})[0] == 400
    assert srv.call("DELETE", "/api/x/layouts/local?id=focused")[0] == 409
    assert srv.call("GET", "/api/x/layouts/get?id=../../x")[0] == 404
    assert srv.call("GET", "/api/x/layouts/nothing")[0] == 404


def test_writes_are_guarded_same_origin_and_json(srv):
    body = {"id": "x1"}
    host = f"127.0.0.1:{srv.port}"
    assert srv.call("PUT", "/api/x/layouts/local", body, {"Origin": "http://evil.example"})[0] == 403
    assert srv.call("PUT", "/api/x/layouts/local", body, {"Origin": "null"})[0] == 403
    assert srv.call("PUT", "/api/x/layouts/local", body, {"Sec-Fetch-Site": "cross-site"})[0] == 403
    assert srv.call("PUT", "/api/x/layouts/local", body, {"Content-Type": "text/plain"})[0] == 403
    assert srv.call("POST", "/api/x/layouts/import", {"text": "x"}, {"Content-Type": "application/x-www-form-urlencoded"})[0] == 403
    assert srv.call("DELETE", "/api/x/layouts/local?id=x1", headers={"Origin": "http://evil.example"})[0] == 403
    assert srv.call("PUT", "/api/x/layouts/local", body, {"Host": "evil.example"})[0] == 403          # DNS rebinding
    assert srv.call("PUT", "/api/x/layouts/local", body, {"Origin": f"http://{host}"})[0] == 200
    assert srv.call("GET", "/api/x/layouts/list", headers={"Origin": "http://evil.example"})[0] == 403


def test_off_by_default_every_route_but_the_root_is_404(tmp_path, monkeypatch):
    monkeypatch.setenv("GTWB_LAYOUTS_DIR", str(tmp_path / "local"))
    monkeypatch.delenv("GTWB_LAYOUTS_ENABLED", raising=False)
    prev = R.set_registry(R.SettingsRegistry(WS, env={}, user_file=str(tmp_path / "u.toml")))
    s = _Server(tmp_path)
    try:
        st, doc = s.call("GET", "/api/x/layouts")
        assert st == 200 and doc["enabled"] is False and doc["routes"] == [] and "layouts" not in doc
        for method, path in (("GET", "/api/x/layouts/list"), ("GET", "/api/x/layouts/get?id=full"), ("PUT", "/api/x/layouts/local"),
                             ("POST", "/api/x/layouts/import"), ("GET", "/api/x/layouts/export?id=full")):
            assert s.call(method, path, {"id": "a"} if method != "GET" else None)[0] == 404, path
        assert not (tmp_path / "local").exists()
    finally:
        s.close()
        R.set_registry(prev)


def test_the_extension_is_registered_and_loads():
    assert "layouts" in ext.EXTENSIONS and ext.get("layouts") is not None


# ------------------------------------------------------------------------------------------------ review fixes


def test_a_stored_browser_only_value_survives_while_the_client_schema_is_not_registered(tmp_path, monkeypatch):
    monkeypatch.setenv("GTWB_LAYOUTS_ENABLED", "1")
    prev = R.set_registry(R.SettingsRegistry(WS, user_file=str(tmp_path / "u.toml")))
    try:
        assert R.registry().client_registered_at is None
        v, why = X.check_value("appearance.density", "compact")
        assert (v, why) == ("compact", None)                          # kept, not dropped as unknown
        assert X.check_value("run.secret", 1)[1] == "unknown setting"  # only browser-side groups are kept
        assert X.check_value("appearance.x", {"a": 1})[1] == "unknown setting"
        R.registry().register_client([{"key": "appearance.density", "type": "enum", "default": "normal", "choices": ["compact", "normal"],
                                       "group": "appearance"}])
        assert X.check_value("appearance.density", "huge")[1] is not None        # registered: checked for real
        assert X.check_value("appearance.nothing", 1)[1] == "unknown setting"
    finally:
        R.set_registry(prev)


def test_a_deeply_nested_toml_is_a_layout_error_not_a_crash():
    deep = "a = " + "[" * 100000 + "]" * 100000
    with pytest.raises(M.LayoutError):
        M.loads(deep, ok_value)
    with pytest.raises(M.LayoutError):
        M.loads("[" + "a." * 50000 + "b]\n", ok_value)


def test_a_planted_deep_file_is_a_problem_and_an_import_is_a_400(srv, tmp_path):
    local = tmp_path / "local"
    local.mkdir(exist_ok=True)
    (local / "deep.toml").write_text("a = " + "[" * 100000 + "]" * 100000, encoding="utf-8")
    st, doc = srv.call("GET", "/api/x/layouts")
    assert st == 200 and any("deep.toml" in p for p in doc["problems"])
    st, out = srv.call("POST", "/api/x/layouts/import", {"text": "a = " + "[" * 100000 + "]" * 100000})
    assert st == 400 and isinstance(out, dict)
    assert srv.call("GET", "/api/x/layouts/get?id=deep")[0] in (400, 404)


def test_a_save_reports_repo_changed_and_repo_missing(tmp_path):
    st = store(tmp_path, {"focused": REPO_FOCUSED})
    doc, _ = st.save_local({"id": "mine", "title": "Mine", "based_on": "focused"})
    assert doc["repo_changed"] is False and doc["repo_missing"] is False
    (tmp_path / "repo" / "focused.toml").write_text(REPO_FOCUSED + 'description = "new"\n', encoding="utf-8")
    doc, _ = st.save_local({**doc})
    assert doc["repo_changed"] is True
    os.remove(tmp_path / "repo" / "focused.toml")
    assert st.save_local({**doc})[0]["repo_missing"] is True


def test_a_local_layout_that_collides_with_a_pulled_repo_id_can_be_renamed(tmp_path):
    st = store(tmp_path)
    st.save_local({"id": "team", "title": "My team view", "tabs": ["overview"]})
    (tmp_path / "repo" / "team.toml").write_text('id = "team"\ntitle = "Team"\n', encoding="utf-8")   # a pull brings the same id
    snap = st.snapshot()
    assert snap["collisions"] == [{"id": "team", "title": "My team view"}]
    assert [d["source"] for d in snap["layouts"] if d["id"] == "team"] == ["repo"]
    out = st.rename_collision("team")
    assert out["id"] == "team-mine" and out["tabs"] == ["overview"]
    snap = st.snapshot()
    assert snap["collisions"] == [] and {d["id"] for d in snap["layouts"]} == {"team", "team-mine"}
    assert not (tmp_path / "local" / "team.toml").exists()
    with pytest.raises(F.NotFoundError):
        st.rename_collision("team")


def test_the_rename_route_and_the_shipped_focused_layout_on_a_fresh_backend(srv, tmp_path):
    local = tmp_path / "local"
    local.mkdir(exist_ok=True)
    (local / "focused.toml").write_text('id = "focused"\ntitle = "Old mine"\n', encoding="utf-8")
    st, doc = srv.call("GET", "/api/x/layouts")
    assert doc["collisions"] == [{"id": "focused", "title": "Old mine"}]
    st, out = srv.call("POST", "/api/x/layouts/rename", {"id": "focused"})
    assert st == 200 and out["layout"]["id"] == "focused-mine"
    assert srv.call("POST", "/api/x/layouts/rename", {"id": "focused"})[0] == 404
    assert srv.call("POST", "/api/x/layouts/rename", {})[0] == 400
