"""Storage add-on (decision 0011): sizes by part, pins and protection, trash / restore / empty with the confirm echo, slim, path and id
guards, the launch gate, the switch. Temp folders only; no real run, cache or checkpoint is touched."""
from __future__ import annotations

import http.client
import json
import os
import threading
import time
from typing import Any

import helpers
import pytest
import storage_helpers as SH
from gtdebug_backend import settings as _settings  # noqa: F401  (registry import order)
from gtdebug_backend.ext import storage as X
from gtdebug_backend.server import App, make_server
from gtdebug_backend.storage import inventory as INV
from gtdebug_backend.storage import ops as OPS
from gtdebug_backend.storage import sizes as SZ
from gtdebug_backend.storage.state import State
from gtdebug_backend.store import BadRequest, NotFound, Store


@pytest.fixture()
def env(tmp_path, monkeypatch):
    monkeypatch.setattr(X, "_cache_root", lambda: "")
    monkeypatch.setattr(X, "_mf_cache", lambda app: "")
    monkeypatch.delenv("GTWB_ALLOW_LAUNCH", raising=False)
    runs = tmp_path / "runs"
    runs.mkdir()
    ws = tmp_path / "ws"
    (ws / "artifacts").mkdir(parents=True)
    sess = tmp_path / "sessions"
    sess.mkdir()
    return {"runs": str(runs), "ws": str(ws), "sess": str(sess), "tmp": tmp_path}


class _Server:
    def __init__(self, env) -> None:
        self.app = App(env["runs"], env["sess"], os.path.join(helpers.WS, "frontend"))
        self.app.workspace_root = env["ws"]
        self.srv = make_server(self.app, "127.0.0.1", 0)
        self.port = self.srv.server_address[1]
        threading.Thread(target=self.srv.serve_forever, daemon=True).start()

    def req(self, method: str, path: str, body: Any = None, headers: dict | None = None) -> tuple[int, Any]:
        c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=30)
        c.request(method, path, body=json.dumps(body) if body is not None else None, headers={"Content-Type": "application/json", **(headers or {})})
        r = c.getresponse()
        raw = r.read()
        c.close()
        return r.status, json.loads(raw or b"null")

    def scan(self) -> dict:
        assert self.req("POST", "/api/x/storage/scan", {})[0] == 200
        self.app.ext_state["storage"]["scanner"].wait(30)
        return self.req("GET", "/api/x/storage/inventory")[1]

    def close(self) -> None:
        self.srv.shutdown()
        self.srv.server_close()


@pytest.fixture()
def srv(env):
    s = _Server(env)
    yield s
    s.close()


def _ws_state(env) -> State:
    return State(os.path.join(env["ws"], "artifacts", "storage", "state.json"))


# ------------------------------------------------------------------------------------------------ inventory


def test_inventory_splits_sizes_by_part_and_sums_to_the_folder(env):
    d = SH.make_run(env["runs"], "r1")
    parts, files, complete = SZ.run_parts(d)
    assert complete and sum(parts.values()) == SH.tree_bytes(d) and files > 5
    assert parts["images"] >= 3 * 2004 and parts["sensor_points"] > 0 and parts["tensors"] > 0
    assert parts["recorder"] > 0 and parts["frames"] > 0 and parts["manifest"] > 0 and parts["patches"] == 0


def test_inventory_lists_runs_totals_and_per_checkpoint(srv, env):
    SH.make_run(env["runs"], "a1", checkpoint="/c/one.ckpt")
    SH.make_run(env["runs"], "a2", checkpoint="/c/one.ckpt")
    SH.make_run(env["runs"], "b1", checkpoint="/c/two.ckpt", images=False)
    doc = srv.scan()
    inv = doc["inventory"]
    assert doc["scan"]["state"] == "done" and [r["run_id"] for r in inv["runs"]] == ["a1", "a2", "b1"]
    r = inv["runs"][0]
    assert r["checkpoint"] == "/c/one.ckpt" and r["config_name"] == "cfg_x" and r["capture_level"] == "standard" and r["frames"] == 3 and r["sequences"] == 1
    assert r["created"] and r["measured"] and r["bytes"] == sum(r["parts"].values()) and r["pinned"] is False and r["protected"] == []
    cp = {c["checkpoint"]: c for c in inv["by_checkpoint"]}
    assert cp["/c/one.ckpt"]["runs"] == 2 and cp["/c/two.ckpt"]["runs"] == 1
    assert inv["totals"]["bytes"] == sum(x["bytes"] for x in inv["runs"]) and doc["disk"]["free"] > 0 and inv["disk"]["warn_free_gb"] == 20.0


def test_scan_timeout_marks_runs_not_measured(env):
    SH.make_run(env["runs"], "t1")
    p = INV.ScanParams(root=env["runs"], sessions_root=None, state=_ws_state(env), workspace=env["ws"], timeout_s=-1.0)
    res = INV.build(p)
    assert res["complete"] is False and res["runs"][0]["measured"] is False and res["runs"][0]["bytes"] is None


def test_last_opened_is_recorded_for_runs_loaded_at_scan_time(env):
    SH.make_run(env["runs"], "o1")
    st = _ws_state(env)
    p = INV.ScanParams(root=env["runs"], sessions_root=None, state=st, workspace=env["ws"], loaded=lambda: ["o1", "gone"])
    res = INV.build(p)
    assert res["runs"][0]["last_opened"] and "gone" not in st.opened()


def test_caches_and_checkpoint_folders_are_listed_read_only(env):
    cache = env["tmp"] / "cache"
    (cache / "objects").mkdir(parents=True)
    (cache / "objects" / "x").write_bytes(b"1" * 100)
    ck = env["tmp"] / "ck"
    ck.mkdir()
    (ck / "m.ckpt").write_bytes(b"2" * 50)
    (env["ws"] and env["tmp"] / "ws" / "artifacts" / "evidence").mkdir()
    p = INV.ScanParams(root=env["runs"], sessions_root=None, state=_ws_state(env), workspace=env["ws"], cache_root=str(cache),
                       checkpoint_roots=[str(ck), str(env["tmp"] / "missing")], mf_cache_dir=str(ck))
    res = INV.build(p)
    c = {x["name"]: x for x in res["caches"]}
    assert c["objects"]["bytes"] == 100 and c["objects"]["clear_scope"] == "namespace:derived" and c["evidence"]["clear_scope"] == ""
    assert res["checkpoint_roots"][0]["bytes"] == 50 and res["checkpoint_roots"][1]["exists"] is False and res["mf"]["bytes"] == 50


def test_the_results_store_is_measured_once_with_its_copies_and_night_folders(env):
    """A store inside the artifacts folder is not counted there again; a folder without a catalog is no store."""
    arts = env["tmp"] / "ws" / "artifacts" / "sensor_state"
    store = arts / "my_results"
    for name, n in (("catalog", 1), ("objects", 1000), ("compact", 200), ("export", 30)):
        (store / name).mkdir(parents=True)
        (store / name / "x").write_bytes(b"1" * n)
    for name, n in (("my_results.night", 40), ("my_results.night_b", 5), ("other.night", 7)):
        (arts / name).mkdir()
        (arts / name / "x").write_bytes(b"1" * n)
    p = INV.ScanParams(root=env["runs"], sessions_root=None, state=_ws_state(env), workspace=env["ws"], results_store=str(store))
    res = INV.build(p)
    got = res["results_store"]
    assert (got["bytes"], got["objects"], got["compact"], got["export"], got["nights"], got["complete"]) == (1231, 1000, 200, 30, {"count": 2, "bytes": 45}, True)
    c = next(x for x in res["caches"] if x["name"] == "sensor_state")
    assert c["bytes"] == 40 + 5 + 7 and c["what"].startswith("results stores")
    p.results_store = str(env["tmp"])
    assert INV.build(p)["results_store"] is None and res["complete"]


# ------------------------------------------------------------------------------------------------ pins, protection, trash


def test_pin_blocks_trash_and_slim_and_unpin_frees_it(srv, env):
    SH.make_run(env["runs"], "p1")
    assert srv.req("POST", "/api/x/storage/pin", {"run_id": "p1", "pinned": True, "note": "baseline"})[0] == 200
    assert "p1" in _ws_state(env).pins()
    st, body = srv.req("POST", "/api/x/storage/trash", {"run_id": "p1"})
    assert st == 409 and "pinned" in body["error"]["message"] and os.path.isdir(os.path.join(env["runs"], "p1"))
    assert srv.req("GET", "/api/x/storage/slim_preview?run=p1")[0] == 200
    prev = srv.req("GET", "/api/x/storage/slim_preview?run=p1")[1]
    assert srv.req("POST", "/api/x/storage/slim", {"run_id": "p1", "confirm": f"p1:{prev['bytes']}"})[0] == 409
    assert os.path.isdir(os.path.join(env["runs"], "p1", "tensors"))
    assert srv.scan()["inventory"]["runs"][0]["protected"] == ["pinned"]
    srv.req("POST", "/api/x/storage/pin", {"run_id": "p1", "pinned": False})
    assert srv.req("POST", "/api/x/storage/trash", {"run_id": "p1"})[0] == 200


def test_a_run_named_in_a_session_is_protected(srv, env):
    SH.make_run(env["runs"], "s_used")
    SH.make_run(env["runs"], "s_free")
    with open(os.path.join(env["sess"], "inv1.json"), "w", encoding="utf-8") as fh:
        json.dump({"title": "x", "state": {"run": "s_used", "compare": ["s_used", "other"]}}, fh)
    inv = srv.scan()["inventory"]
    assert {r["run_id"]: r["protected"] for r in inv["runs"]} == {"s_free": [], "s_used": ["used by session inv1"]}
    st, body = srv.req("POST", "/api/x/storage/trash", {"run_id": "s_used"})
    assert st == 409 and "session inv1" in body["error"]["message"]


def test_a_live_run_is_protected(srv, env):
    d = SH.make_run(env["runs"], "live1")
    with open(os.path.join(d, "progress.json"), "w", encoding="utf-8") as fh:
        json.dump({"state": "running"}, fh)
    st, body = srv.req("POST", "/api/x/storage/trash", {"run_id": "live1"})
    assert st == 409 and "live" in body["error"]["message"]


def test_trash_restore_round_trip_keeps_every_byte_and_other_tabs_stop_listing_it(srv, env):
    d = SH.make_run(env["runs"], "rt1")
    before = SH.tree_bytes(d)
    assert [r["run_id"] for r in srv.req("GET", "/api/runs")[1]["runs"]] == ["rt1"] if isinstance(srv.req("GET", "/api/runs")[1], dict) else True
    srv.app.store.get("rt1")                                       # loaded in the Store cache
    st, out = srv.req("POST", "/api/x/storage/trash", {"run_id": "rt1"})
    meta_size = os.path.getsize(os.path.join(env["runs"], "_trash", out["trash_id"], "trash.json"))
    assert st == 200 and out["bytes"] == before + meta_size and not os.path.exists(d)
    tid = out["trash_id"]
    assert os.path.isfile(os.path.join(env["runs"], "_trash", tid, "trash.json"))
    assert srv.app.store.run_keys() == [] and "rt1" not in srv.app.store._runs
    with pytest.raises(NotFound):
        srv.app.store.get("rt1")
    assert srv.req("GET", "/api/x/storage/trash")[1]["count"] == 1
    st, back = srv.req("POST", "/api/x/storage/restore", {"trash_id": tid})
    assert st == 200 and SH.tree_bytes(d) == before and not os.path.exists(os.path.join(d, "trash.json"))
    assert srv.app.store.get("rt1").key == "rt1"
    assert back["run_id"] == "rt1"


def test_restore_refuses_when_the_target_exists(srv, env):
    SH.make_run(env["runs"], "c1")
    tid = srv.req("POST", "/api/x/storage/trash", {"run_id": "c1"})[1]["trash_id"]
    SH.make_run(env["runs"], "c1")
    st, body = srv.req("POST", "/api/x/storage/restore", {"trash_id": tid})
    assert st == 409 and "exists" in body["error"]["message"] and os.path.isdir(os.path.join(env["runs"], "_trash", tid))


def test_cross_device_is_refused_and_nothing_is_copied(env, monkeypatch):
    d = SH.make_run(env["runs"], "xd1")
    monkeypatch.setattr(OPS, "_same_device", lambda a, b: False)
    with pytest.raises(BadRequest, match="another drive"):
        OPS.trash_run(env["runs"], "xd1", lambda: [])
    assert os.path.isdir(d) and not os.path.exists(os.path.join(d, "trash.json"))
    monkeypatch.undo()
    import errno

    def boom(a, b):
        raise OSError(errno.EXDEV, "cross-device")
    monkeypatch.setattr(os, "rename", boom)
    with pytest.raises(BadRequest, match="another filesystem"):
        OPS.trash_run(env["runs"], "xd1", lambda: [])
    assert os.path.isdir(d) and not os.path.exists(os.path.join(d, "trash.json"))


def test_bad_ids_traversal_and_symlinks_are_refused(srv, env):
    SH.make_run(env["runs"], "ok1")
    outside = env["tmp"] / "outside"
    outside.mkdir()
    (outside / "manifest.json").write_text("{}")
    for bad in ("../outside", "..", "a/b", "a\\b", "_trash", ".hidden", "", "x" * 200, "ok1/../ok1", "C:evil"):
        st, _ = srv.req("POST", "/api/x/storage/trash", {"run_id": bad})
        assert st in (400, 404), bad
    for bad in ("../outside", "..", "x", "ok1__20260101T000000/../..", 5):
        assert srv.req("POST", "/api/x/storage/restore", {"trash_id": bad})[0] in (400, 404), bad
    assert outside.is_dir() and (outside / "manifest.json").exists() and os.path.isdir(os.path.join(env["runs"], "ok1"))
    try:
        os.symlink(str(outside), os.path.join(env["runs"], "linked"), target_is_directory=True)
    except (OSError, NotImplementedError):
        pytest.skip("symlinks not available")
    st, body = srv.req("POST", "/api/x/storage/trash", {"run_id": "linked"})
    assert st == 400 and "link" in body["error"]["message"] and (outside / "manifest.json").exists()


def test_a_trash_entry_that_is_a_link_is_never_followed_or_deleted_through(env):
    outside = env["tmp"] / "keep"
    outside.mkdir()
    (outside / "precious.txt").write_text("x")
    tr = os.path.join(env["runs"], "_trash")
    os.makedirs(tr)
    try:
        os.symlink(str(outside), os.path.join(tr, "evil__20260101T000000"), target_is_directory=True)
    except (OSError, NotImplementedError):
        pytest.skip("symlinks not available")
    assert OPS.list_trash(env["runs"])["count"] == 0
    pre = OPS.empty_trash(env["runs"], {})
    r = OPS.empty_trash(env["runs"], {"confirm": pre["token"], "ids": []})
    assert r["deleted"] and r["count"] == 0 and (outside / "precious.txt").exists()
    with pytest.raises(NotFound):
        OPS.restore(env["runs"], "evil__20260101T000000")


# ------------------------------------------------------------------------------------------------ empty trash


def test_empty_trash_token_binds_the_entries_and_deletes_only_those(srv, env):
    SH.make_run(env["runs"], "e1")
    SH.make_run(env["runs"], "e2")
    SH.make_run(env["runs"], "keep")
    for r in ("e1", "e2"):
        assert srv.req("POST", "/api/x/storage/trash", {"run_id": r})[0] == 200
    pre = srv.req("POST", "/api/x/storage/empty_trash", {})[1]
    ids = [i["trash_id"] for i in pre["items"]]
    assert pre["deleted"] is False and pre["count"] == 2 and pre["complete"] and len(pre["token"]) == 64 and [i["run_id"] for i in pre["items"]] == ["e1", "e2"]
    url = "/api/x/storage/empty_trash"
    assert srv.req("POST", url, {"confirm": pre["token"]})[0] == 400                                    # ids are required with a token
    for bad in ("2", f"2:{pre['bytes']}", "", 2, {"count": 2}, "0" * 64):
        assert srv.req("POST", url, {"confirm": bad, "ids": ids})[0] == 409, bad
    assert srv.req("POST", url, {"confirm": pre["token"], "ids": ids[:1]})[0] == 409                    # another selection, another token
    assert srv.req("POST", url, {"confirm": pre["token"], "ids": []})[0] == 409                         # ids == [] means nothing is selected
    assert srv.req("GET", "/api/x/storage/trash")[1]["count"] == 2
    SH.make_run(env["runs"], "e3")                                                                      # a new entry after the preview is not deleted
    e3 = srv.req("POST", "/api/x/storage/trash", {"run_id": "e3"})[1]["trash_id"]
    st, out = srv.req("POST", url, {"confirm": pre["token"], "ids": ids})
    assert st == 200 and out["deleted"] and out["count"] == 2 and out["bytes"] == pre["bytes"] and out["failed"] == []
    assert [i["trash_id"] for i in srv.req("GET", "/api/x/storage/trash")[1]["items"]] == [e3] and os.path.isdir(os.path.join(env["runs"], "keep"))
    assert srv.req("POST", url, {"confirm": pre["token"], "ids": ids})[0] == 409                        # a replay finds nothing


def test_empty_trash_token_changes_when_an_entry_changes_size(srv, env):
    SH.make_run(env["runs"], "g1")
    tid = srv.req("POST", "/api/x/storage/trash", {"run_id": "g1"})[1]["trash_id"]
    pre = srv.req("POST", "/api/x/storage/empty_trash", {})[1]
    with open(os.path.join(env["runs"], "_trash", tid, "extra.bin"), "wb") as fh:
        fh.write(b"1" * 10)
    st, _ = srv.req("POST", "/api/x/storage/empty_trash", {"confirm": pre["token"], "ids": [tid]})
    assert st == 409 and os.path.isdir(os.path.join(env["runs"], "_trash", tid))


def test_an_incomplete_measure_refuses_to_delete(env, monkeypatch):
    SH.make_run(env["runs"], "h1")
    OPS.trash_run(env["runs"], "h1", lambda: [])
    monkeypatch.setattr(OPS, "MEASURE_BUDGET_S", -1.0)
    pre = OPS.empty_trash(env["runs"], {})
    assert pre["complete"] is False and pre["token"] == ""
    with pytest.raises(OPS.Conflict, match="measured completely"):
        OPS.empty_trash(env["runs"], {"confirm": pre["token"], "ids": [pre["items"][0]["trash_id"]]})
    assert OPS.list_trash(env["runs"])["count"] == 1


def test_empty_trash_older_than_filter_and_bad_arguments(srv, env):
    SH.make_run(env["runs"], "f1")
    SH.make_run(env["runs"], "f2")
    t1 = srv.req("POST", "/api/x/storage/trash", {"run_id": "f1"})[1]["trash_id"]
    t2 = srv.req("POST", "/api/x/storage/trash", {"run_id": "f2"})[1]["trash_id"]
    old = time.time() - 10 * 86400
    os.utime(os.path.join(env["runs"], "_trash", t1), (old, old))
    pre = srv.req("POST", "/api/x/storage/empty_trash", {"older_than_days": 7})[1]
    assert pre["count"] == 1
    out = srv.req("POST", "/api/x/storage/empty_trash", {"older_than_days": 7, "confirm": pre["token"], "ids": [t1]})[1]
    assert out["count"] == 1 and [i["trash_id"] for i in srv.req("GET", "/api/x/storage/trash")[1]["items"]] == [t2]
    assert srv.req("POST", "/api/x/storage/empty_trash", {"older_than_days": -1})[0] == 400
    assert srv.req("POST", "/api/x/storage/empty_trash", {"ids": "x"})[0] == 400


# ------------------------------------------------------------------------------------------------ slim


def test_slim_keeps_detections_gt_manifest_and_the_run_still_loads(srv, env):
    d = SH.make_run(env["runs"], "sl1")
    before = SH.tree_bytes(d)
    prev = srv.req("GET", "/api/x/storage/slim_preview?run=sl1")[1]
    assert prev["bytes"] > 0 and sorted(prev["removes"]) == ["images", "tensors"]
    run = srv.app.store.get("sl1")
    assert run.has_tensors("s1", 0)
    st, _ = srv.req("POST", "/api/x/storage/slim", {"run_id": "sl1", "confirm": "sl1:1"})
    assert st == 409 and os.path.isdir(os.path.join(d, "tensors"))
    st, out = srv.req("POST", "/api/x/storage/slim", {"run_id": "sl1", "confirm": f"sl1:{prev['bytes']}"})
    assert st == 200 and out["failed"] == [] and sorted(out["removed"]) == ["images", "tensors"]
    assert not os.path.exists(os.path.join(d, "tensors")) and not os.path.exists(os.path.join(d, "images"))
    assert os.path.isfile(os.path.join(d, "frames", "s1", "000000.json")) and os.path.isfile(os.path.join(d, "events.jsonl"))
    assert SH.tree_bytes(d) < before - prev["bytes"] + 2000
    with open(os.path.join(d, "manifest.json"), encoding="utf-8") as fh:
        m = json.load(fh)
    assert sorted(m["source"]["slimmed"]["removed"]) == ["images", "tensors"] and m["source"]["slimmed"]["bytes"] == prev["bytes"] and m["source"]["slimmed"]["time"]
    assert m["source"]["slimmed"]["state"] == "done" and not os.path.exists(os.path.join(d, "manifest.json.preslim"))
    assert not [n for n in os.listdir(d) if ".tmp" in n or "__slim_" in n]
    fresh = Store(env["runs"]).get("sl1")                               # the validated loader still accepts it
    assert fresh.manifest["source"]["slimmed"] and fresh.frame("s1", 1)["detections"] and fresh.has_tensors("s1", 0) is False
    assert srv.app.store.get("sl1").has_tensors("s1", 0) is False        # the running Store dropped its stale entry
    assert srv.req("GET", "/api/runs/sl1/frames/s1/0")[0] == 200
    assert srv.req("POST", "/api/x/storage/slim", {"run_id": "sl1", "confirm": "sl1:0"})[0] == 400      # nothing left to remove (and no self-lockout by our own write)
    inv = srv.scan()["inventory"]["runs"][0]
    assert inv["slimmed"] and inv["parts"]["tensors"] == 0 and inv["slim_saves"] == 0


# ------------------------------------------------------------------------------------------------ guards and switch


def test_destructive_posts_are_403_on_a_lan_bind_but_reads_pins_and_scans_work(srv, env, monkeypatch):
    SH.make_run(env["runs"], "lan1")
    srv.app.bind_host = "0.0.0.0"
    for route, body in (("trash", {"run_id": "lan1"}), ("restore", {"trash_id": "lan1__20260101T000000"}), ("empty_trash", {"confirm": "0:0"}),
                        ("slim", {"run_id": "lan1", "confirm": "lan1:0"}), ("clear_cache", {"scope": "namespace:derived"})):
        st, b = srv.req("POST", f"/api/x/storage/{route}", body)
        assert st == 403 and "not loopback" in b["error"]["message"], route
    assert os.path.isdir(os.path.join(env["runs"], "lan1", "tensors")) and not os.path.exists(os.path.join(env["runs"], "_trash"))
    assert srv.req("GET", "/api/x/storage/inventory")[0] == 200 and srv.req("POST", "/api/x/storage/scan", {})[0] == 200
    srv.app.ext_state["storage"]["scanner"].wait(30)
    monkeypatch.setenv("GTWB_ALLOW_LAUNCH", "1")
    assert srv.req("POST", "/api/x/storage/trash", {"run_id": "lan1"})[0] == 200


def test_posts_need_json_and_the_same_origin(srv, env):
    SH.make_run(env["runs"], "og1")
    assert srv.req("POST", "/api/x/storage/trash", {"run_id": "og1"}, {"Origin": "http://attacker.example"})[0] == 403
    c = http.client.HTTPConnection("127.0.0.1", srv.port, timeout=30)
    c.request("POST", "/api/x/storage/trash", body='{"run_id": "og1"}', headers={"Content-Type": "text/plain"})
    r = c.getresponse()
    r.read()
    c.close()
    assert r.status == 403 and os.path.isdir(os.path.join(env["runs"], "og1"))
    assert srv.req("POST", "/api/x/storage/trash", {"run_id": "og1"}, {"Origin": f"http://127.0.0.1:{srv.port}"})[0] == 200


def test_clear_cache_only_accepts_the_derived_scope(srv):
    assert srv.req("POST", "/api/x/storage/clear_cache", {"scope": "all"})[0] == 400
    assert srv.req("POST", "/api/x/storage/clear_cache", {"scope": "run:x"})[0] == 400


def test_the_toggle_off_answers_404_except_the_root(srv, env, monkeypatch):
    SH.make_run(env["runs"], "off1")
    monkeypatch.setattr(X, "_setting", lambda k, d: False if k == "storage.enabled" else d)
    st, root = srv.req("GET", "/api/x/storage")
    assert st == 200 and root["enabled"] is False and root["routes"] == []
    for m, p, b in (("GET", "inventory", None), ("POST", "trash", {"run_id": "off1"}), ("POST", "scan", {}), ("POST", "empty_trash", {"confirm": "0:0"})):
        assert srv.req(m, f"/api/x/storage/{p}", b)[0] == 404, p
    assert os.path.isdir(os.path.join(env["runs"], "off1", "tensors"))


def test_a_broken_pin_file_fails_closed_and_is_left_untouched(srv, env):
    SH.make_run(env["runs"], "bp1")
    st = _ws_state(env)
    st.set_pin("other", True)
    with open(st.path, "w", encoding="utf-8") as fh:
        fh.write("{not json")
    for route, body in (("trash", {"run_id": "bp1"}), ("slim", {"run_id": "bp1", "confirm": "bp1:1"}), ("pin", {"run_id": "bp1", "pinned": True})):
        r, b = srv.req("POST", f"/api/x/storage/{route}", body)
        assert r == 409 and "pins are unknown" in b["error"]["message"], route
    assert os.path.isdir(os.path.join(env["runs"], "bp1", "tensors")) and not os.path.exists(st.path + ".bad")
    with open(st.path, encoding="utf-8") as fh:
        assert fh.read() == "{not json"
    inv = srv.scan()["inventory"]
    assert "pins are unknown" in inv["state_problem"]


def test_the_pin_file_is_written_atomically_and_one_state_serves_the_app(srv, env):
    SH.make_run(env["runs"], "at1")
    srv.req("POST", "/api/x/storage/pin", {"run_id": "at1", "pinned": True})
    folder = os.path.dirname(_ws_state(env).path)
    assert sorted(os.listdir(folder)) == ["state.json"]
    assert X._state(srv.app) is X._state(srv.app)


def test_unpinning_needs_the_launch_gate(srv, env):
    SH.make_run(env["runs"], "up1")
    assert srv.req("POST", "/api/x/storage/pin", {"run_id": "up1", "pinned": True})[0] == 200
    srv.app.bind_host = "0.0.0.0"
    assert srv.req("POST", "/api/x/storage/pin", {"run_id": "up1", "pinned": True})[0] == 200
    assert srv.req("POST", "/api/x/storage/pin", {"run_id": "up1", "pinned": False})[0] == 403
    assert "up1" in _ws_state(env).pins()


# ------------------------------------------------------------------------------------------------ junctions, live runs, roots, bundles


def _junction(target: str, link: str) -> None:
    try:
        import _winapi
        _winapi.CreateJunction(target, link)
    except (ImportError, AttributeError, OSError):
        pytest.skip("junctions not available")


def test_a_trash_junction_is_refused_by_every_operation_and_nothing_outside_is_touched(srv, env):
    outside = env["tmp"] / "outside"
    (outside / "x__20260101T000000").mkdir(parents=True)
    (outside / "x__20260101T000000" / "precious.txt").write_text("keep")
    _junction(str(outside), os.path.join(env["runs"], "_trash"))
    SH.make_run(env["runs"], "j1")
    for body in ({}, {"confirm": "0" * 64, "ids": ["x__20260101T000000"]}):
        st, b = srv.req("POST", "/api/x/storage/empty_trash", body)
        assert st == 400 and "junction" in b["error"]["message"]
    assert srv.req("POST", "/api/x/storage/trash", {"run_id": "j1"})[0] == 400
    assert srv.req("POST", "/api/x/storage/restore", {"trash_id": "x__20260101T000000"})[0] == 400
    assert (outside / "x__20260101T000000" / "precious.txt").exists() and os.path.isdir(os.path.join(env["runs"], "j1"))
    assert srv.req("GET", "/api/x/storage/trash")[1]["problem"]


def test_a_junction_entry_and_a_junction_run_are_never_followed(srv, env):
    outside = env["tmp"] / "outside2"
    outside.mkdir()
    (outside / "manifest.json").write_text("{}")
    (outside / "precious.txt").write_text("keep")
    os.makedirs(os.path.join(env["runs"], "_trash"))
    _junction(str(outside), os.path.join(env["runs"], "_trash", "evil__20260101T000000"))
    _junction(str(outside), os.path.join(env["runs"], "jrun"))
    assert OPS.list_trash(env["runs"])["count"] == 0
    pre = OPS.empty_trash(env["runs"], {})
    assert pre["count"] == 0
    assert srv.req("POST", "/api/x/storage/restore", {"trash_id": "evil__20260101T000000"})[0] == 404
    assert srv.req("POST", "/api/x/storage/trash", {"run_id": "jrun"})[0] == 400
    assert (outside / "precious.txt").exists()
    assert OPS._rmtree(os.path.join(env["runs"], "jrun"))[0].endswith("not deleted") and (outside / "precious.txt").exists()
    assert SZ.walk_size(env["runs"]).bytes < 100          # the junction target is not counted


def test_a_run_with_a_fresh_manifest_and_no_progress_file_is_live(srv, env):
    d = SH.make_run(env["runs"], "lv1", old=False)
    assert not os.path.exists(os.path.join(d, "progress.json"))
    st, b = srv.req("POST", "/api/x/storage/trash", {"run_id": "lv1"})
    assert st == 409 and "live: manifest.json changed" in b["error"]["message"]
    prev = srv.req("GET", "/api/x/storage/slim_preview?run=lv1")[1]
    assert srv.req("POST", "/api/x/storage/slim", {"run_id": "lv1", "confirm": f"lv1:{prev['bytes']}"})[0] == 409
    row = srv.scan()["inventory"]["runs"][0]
    assert row["protected"] and all(w.startswith("live: ") for w in row["protected"])
    SH.backdate(d)
    assert srv.req("POST", "/api/x/storage/trash", {"run_id": "lv1"})[0] == 200


def test_new_frame_files_and_a_running_progress_of_any_age_mean_live(srv, env):
    d = SH.make_run(env["runs"], "lv2")
    assert OPS.live_reasons(d) == []
    t = time.time()
    os.utime(os.path.join(d, "frames", "s1"), (t, t))
    assert any("frame files changed" in w for w in OPS.live_reasons(d))
    SH.backdate(d)
    with open(os.path.join(d, "progress.json"), "w", encoding="utf-8") as fh:
        json.dump({"state": "running"}, fh)
    SH.backdate(d)
    assert [w for w in OPS.live_reasons(d) if "progress.json says running" in w]
    st, _ = srv.req("POST", "/api/x/storage/trash", {"run_id": "lv2"})
    assert st == 409
    st, out = srv.req("POST", "/api/x/storage/trash", {"run_id": "lv2", "force": True})     # the owner knows it stopped
    assert st == 200 and out["run_id"] == "lv2"


def test_force_never_overrides_a_pin_or_a_session(srv, env):
    SH.make_run(env["runs"], "fp1")
    srv.req("POST", "/api/x/storage/pin", {"run_id": "fp1", "pinned": True})
    assert srv.req("POST", "/api/x/storage/trash", {"run_id": "fp1", "force": True})[0] == 409


def test_protection_is_checked_inside_the_lock_right_before_the_act(env):
    SH.make_run(env["runs"], "rc1")
    calls = []

    def why():
        calls.append(os.path.isdir(os.path.join(env["runs"], "rc1")))          # the run is still in place when it is asked
        return ["pinned"]
    with pytest.raises(OPS.Conflict):
        OPS.trash_run(env["runs"], "rc1", why)
    assert calls == [True] and os.path.isdir(os.path.join(env["runs"], "rc1")) and not os.path.exists(os.path.join(env["runs"], "_trash"))


def _guards(env, ref):
    return OPS.Guards((env["ws"], os.path.expanduser("~"), ref), (ref,), env["ws"])


def test_dangerous_roots_are_refused_inside_above_and_equal(env):
    tmp = str(env["tmp"])
    ref = os.path.join(tmp, "project")                                   # the reference project
    os.makedirs(os.path.join(ref, "artifacts", "runs"))
    g = _guards(env, ref)
    home = os.path.expanduser("~")
    users = os.path.dirname(home)
    for bad in (os.path.abspath(os.sep), home, users, os.path.dirname(users), env["ws"], tmp, ref, os.path.join(ref, "artifacts", "runs"),
                os.path.join(ref, "artifacts")):
        with pytest.raises(BadRequest):
            OPS.check_root(bad, g)
    # the default root (inside the workspace) and an ordinary folder beside everything are allowed
    default = os.path.join(env["ws"], "artifacts", "runs")
    os.makedirs(default)
    OPS.check_root(default, g)
    OPS.check_root(env["runs"], OPS.Guards((env["ws"], ref), (ref,), env["ws"]))
    SH.make_run(env["runs"], "dr1")
    with pytest.raises(BadRequest):
        OPS.trash_run(tmp, "dr1", lambda: [], g)
    assert os.path.isdir(os.path.join(env["runs"], "dr1"))


def test_git_directly_in_the_root_is_refused_unless_the_root_is_inside_the_workspace(env):
    SH.make_run(env["runs"], "dr2")
    g = OPS.Guards((env["ws"],), (), env["ws"])
    os.makedirs(os.path.join(env["runs"], ".git"))
    with pytest.raises(BadRequest, match="repository"):
        OPS.trash_run(env["runs"], "dr2", lambda: [], g)
    ws_runs = os.path.join(env["ws"], "artifacts", "runs")
    os.makedirs(os.path.join(ws_runs, ".git"))
    OPS.check_root(ws_runs, g)                                           # inside the workspace: allowed
    parent_git = env["tmp"] / "p"
    (parent_git / ".git").mkdir(parents=True)
    (parent_git / "runs").mkdir()
    OPS.check_root(str(parent_git / "runs"), OPS.Guards((), (), env["ws"]))   # a .git only in a parent is not searched for
    assert os.path.isdir(os.path.join(env["runs"], "dr2"))


def test_a_folder_that_is_not_a_valid_bundle_is_not_touched(srv, env):
    SH.make_run(env["runs"], "vb1")
    mp = os.path.join(env["runs"], "vb1", "manifest.json")
    with open(mp, encoding="utf-8") as fh:
        m = json.load(fh)
    m["run_id"] = "someone_else"
    with open(mp, "w", encoding="utf-8") as fh:
        json.dump(m, fh)
    SH.backdate(os.path.join(env["runs"], "vb1"))
    st, b = srv.req("POST", "/api/x/storage/trash", {"run_id": "vb1"})
    assert st == 400 and "run_id" in b["error"]["message"]
    m["run_id"] = "vb1"
    m["schema_version"] = "9.0.0"
    with open(mp, "w", encoding="utf-8") as fh:
        json.dump(m, fh)
    SH.backdate(os.path.join(env["runs"], "vb1"))
    assert srv.req("POST", "/api/x/storage/trash", {"run_id": "vb1"})[0] == 400
    assert os.path.isdir(os.path.join(env["runs"], "vb1", "tensors"))


def test_an_interrupted_slim_is_finished_by_a_second_slim_and_leftovers_count(srv, env):
    d = SH.make_run(env["runs"], "is1")
    os.rename(os.path.join(d, "tensors"), os.path.join(d, "tensors.__slim_20260101T000000"))
    SH.backdate(d)
    prev = srv.req("GET", "/api/x/storage/slim_preview?run=is1")[1]
    assert prev["leftovers"] == ["tensors.__slim_20260101T000000"] and prev["bytes"] > 0 and prev["complete"]
    row = srv.scan()["inventory"]["runs"][0]
    assert row["slim_saves"] == prev["bytes"]
    st, out = srv.req("POST", "/api/x/storage/slim", {"run_id": "is1", "confirm": f"is1:{prev['bytes']}"})
    assert st == 200 and not [n for n in os.listdir(d) if "__slim_" in n] and out["partial"] is False


def test_an_incomplete_slim_measure_refuses(env, monkeypatch):
    d = SH.make_run(env["runs"], "ic1")
    monkeypatch.setattr(OPS, "MEASURE_BUDGET_S", -1.0)
    with pytest.raises(OPS.Conflict, match="measured completely"):
        OPS.slim_run(env["runs"], "ic1", "ic1:0", lambda: [])
    assert os.path.isdir(os.path.join(d, "tensors"))


def test_a_removed_run_is_not_served_from_a_stale_scan(srv, env):
    SH.make_run(env["runs"], "st1")
    SH.make_run(env["runs"], "st2")
    assert len(srv.scan()["inventory"]["runs"]) == 2
    import shutil
    shutil.rmtree(os.path.join(env["runs"], "st1"))                      # removed outside the tab
    assert [r["run_id"] for r in srv.req("GET", "/api/x/storage/inventory")[1]["inventory"]["runs"]] == ["st2"]


def test_the_root_reports_availability_for_the_tab_probe(srv, monkeypatch):
    assert srv.req("GET", "/api/x/storage")[1]["available"] is True
    monkeypatch.setattr(X, "_setting", lambda k, d: False if k == "storage.enabled" else d)
    assert srv.req("GET", "/api/x/storage")[1]["available"] is False


def test_slim_does_not_lock_itself_out_and_force_slim_needs_a_live_reason(srv, env):
    d = SH.make_run(env["runs"], "ns1")
    mp = os.path.join(d, "manifest.json")
    with open(mp, encoding="utf-8") as fh:
        before = json.load(fh)
    prev = srv.req("GET", "/api/x/storage/slim_preview?run=ns1")[1]
    assert srv.req("POST", "/api/x/storage/slim", {"run_id": "ns1", "confirm": f"ns1:{prev['bytes']}"})[0] == 200
    assert OPS.live_reasons(d) == []                                        # the fresh manifest is our own write
    with open(mp, encoding="utf-8") as fh:
        after = json.load(fh)
    assert {k: v for k, v in after.items() if k != "source"} == {k: v for k, v in before.items() if k != "source"}     # nothing normalised in place
    assert {k: v for k, v in after["source"].items() if k != "slimmed"} == before["source"]
    t = time.time()
    os.utime(mp, (t + 30, t + 30))                                           # someone else touched it: live again
    assert OPS.live_reasons(d)
    assert srv.req("POST", "/api/x/storage/trash", {"run_id": "ns1"})[0] == 409
    assert srv.req("POST", "/api/x/storage/trash", {"run_id": "ns1", "force": True})[0] == 200


def test_force_slim_of_a_live_run_and_the_original_backup_survives_a_partial_slim_and_its_retry(srv, env, monkeypatch):
    d = SH.make_run(env["runs"], "fs1", old=False)
    mp = os.path.join(d, "manifest.json")
    with open(mp, encoding="utf-8") as fh:
        original = fh.read()
    prev = srv.req("GET", "/api/x/storage/slim_preview?run=fs1")[1]
    tok = {"run_id": "fs1", "confirm": f"fs1:{prev['bytes']}"}
    assert srv.req("POST", "/api/x/storage/slim", tok)[0] == 409                      # live without force
    monkeypatch.setattr(OPS, "_rmtree", lambda p: [f"{p}: simulated failure"])
    st, out = srv.req("POST", "/api/x/storage/slim", {**tok, "force": True})
    assert st == 200 and out["partial"] is True and out["failed"]
    with open(mp + ".preslim", encoding="utf-8") as fh:
        assert fh.read() == original
    with open(mp, encoding="utf-8") as fh:
        assert json.load(fh)["source"]["slimmed"]["state"] == "partial"
    monkeypatch.undo()
    prev2 = srv.req("GET", "/api/x/storage/slim_preview?run=fs1")[1]
    assert prev2["leftovers"] and prev2["bytes"] == prev["bytes"]
    assert srv.req("POST", "/api/x/storage/slim", {"run_id": "fs1", "confirm": f"fs1:{prev2['bytes']}", "force": True})[0] == 200
    assert not [n for n in os.listdir(d) if "__slim_" in n or n.endswith(".preslim")]


@pytest.mark.skipif(os.name != "nt", reason="Windows extended-length paths")
def test_extended_length_prefix_does_not_hide_the_reference_project(env):
    ref = os.path.join(str(env["tmp"]), "project")
    os.makedirs(os.path.join(ref, "artifacts", "runs"))
    with pytest.raises(BadRequest):
        OPS.check_root("\\\\?\\" + os.path.join(os.path.abspath(ref), "artifacts", "runs"), _guards(env, ref))
