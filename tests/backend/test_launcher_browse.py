"""Run Control file browser (launcher_browse.py + /api/x/launcher/browse_roots, browse, checkpoints): allowed roots,
traversal / symlink / credential-folder refusals, listing, the checkpoint scan with a fake clock, the cached
background scanner, and the HTTP routes with their Origin check."""
from __future__ import annotations

import os
import threading
import time
import unittest
from typing import Any
from unittest import mock

from gtdebug_backend import launcher as L
from gtdebug_backend import launcher_browse as B
from gtdebug_backend.ext import launcher as XL
from gtdebug_backend.store import BadRequest, Forbidden, NotFound
from helpers import tmpdir
from test_launcher import _H, Server, fake_workspace


def touch(path: str, mtime: float | None = None, size: int = 1) -> str:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb") as f:
        f.write(b"x" * size)
    if mtime is not None:
        os.utime(path, (mtime, mtime))
    return path


def make_tree() -> tuple[str, str]:
    """root/exps/runA/checkpoints/{last.ckpt (t=300), step=...ckpt (t=100)}, runB/checkpoints_qat/last.ckpt (t=200)."""
    base = tmpdir()
    root = os.path.join(base, "root")
    out = os.path.join(base, "outside")
    touch(os.path.join(root, "exps", "runA", "checkpoints", "last.ckpt"), 300, 30)
    touch(os.path.join(root, "exps", "runA", "checkpoints", "step=100-min-val_total_loss_epoch=1.000.ckpt"), 100, 10)
    touch(os.path.join(root, "exps", "runB", "checkpoints_qat", "last.ckpt"), 200, 20)
    touch(os.path.join(root, "exps", "runB", "notes.txt"), 50)
    touch(os.path.join(root, ".hidden", "x.ckpt"), 10)
    touch(os.path.join(root, ".ssh", "id"), 10)
    touch(os.path.join(out, "secret.ckpt"), 400)
    return root, out


def roots_of(*paths: str, depth: int = 6) -> list[B.Root]:
    return [{"path": p, "label": os.path.basename(p), "source": "settings", "exists": True, "scan_depth": depth}
            for p in paths]


def symlink_or_skip(test: unittest.TestCase, target: str, link: str) -> None:
    try:
        os.symlink(target, link, target_is_directory=os.path.isdir(target))
    except (OSError, NotImplementedError, AttributeError):
        test.skipTest("symlinks are not available here")


class Derive(unittest.TestCase):
    def test_file_value_gives_checkpoints_folder_and_experiments(self):
        root, _ = make_tree()
        val = os.path.join(root, "exps", "runA", "checkpoints", "last.ckpt")
        found, skipped = B.derive_roots(val, "file", root)
        self.assertEqual(found, [os.path.join(root, "exps", "runA", "checkpoints"), os.path.join(root, "exps")])
        self.assertEqual(skipped, [])

    def test_dir_value_and_nearest_existing_parent(self):
        root, _ = make_tree()
        self.assertEqual(B.derive_roots(os.path.join(root, "exps"), "dir", root)[0], [os.path.join(root, "exps")])
        self.assertEqual(B.derive_roots(os.path.join(root, "exps", "new_copy"), "path", root)[0],
                         [os.path.join(root, "exps")])

    def test_too_broad_roots_are_skipped_and_reported(self):
        anchor = os.path.splitdrive(os.getcwd())[0] + os.sep
        found, skipped = B.derive_roots(anchor, "dir", anchor)
        self.assertEqual(found, [])
        self.assertEqual(len(skipped), 1)
        self.assertIn("too broad", skipped[0]["reason"])

    def test_junk_values_give_nothing(self):
        for v in ("", "  ", "a\nb", "x" * 5000):
            self.assertEqual(B.derive_roots(v, "file", "/ws"), ([], []))

    def test_browse_roots_sources_dedupe_and_artifacts_not_scanned(self):
        root, _ = make_tree()
        val = os.path.join(root, "exps", "runA", "checkpoints", "last.ckpt")
        ws = tmpdir()
        os.makedirs(os.path.join(ws, "artifacts"))
        info = B.browse_roots(ws, [("env.local.sh:EVAL_CHECKPOINT_PATH", val, "file"),
                                   ("recent:EVAL_CHECKPOINT_PATH", val, "file")],
                              [os.path.join(root, "exps"), "relative/dir", ""], "")
        by_path = {B.norm(r["path"]): r for r in info["roots"]}
        self.assertEqual(len(by_path), len(info["roots"]))   # no duplicates
        self.assertEqual(info["roots"][0]["source"], "env.local.sh:EVAL_CHECKPOINT_PATH")
        self.assertEqual(info["seeds"], [os.path.join(root, "exps", "runA", "checkpoints")])
        art = by_path[B.norm(os.path.join(ws, "artifacts"))]
        self.assertEqual((art["source"], art["scan_depth"]), ("artifacts", 0))
        self.assertEqual([s["reason"] for s in info["skipped"]],
                         ["setting entries must be absolute paths", "not a usable path"])


class Breadth(unittest.TestCase):
    def test_anchor_level_settings_and_home_are_refused(self):
        anchor = os.path.splitdrive(os.getcwd())[0] + os.sep
        info = B.browse_roots(tmpdir(), [], [anchor], anchor)
        reasons = " | ".join(s["reason"] for s in info["skipped"])
        self.assertIn("too broad", reasons)
        self.assertIn("top of the file system", reasons)
        self.assertEqual({r["source"] for r in info["roots"]}, {"artifacts"})


class ListDir(unittest.TestCase):
    def setUp(self):
        self.root, self.out = make_tree()
        self.roots = [self.root]

    def ls(self, rel: str = "", **kw: Any) -> dict[str, Any]:
        return B.list_dir(os.path.join(self.root, rel) if rel else self.root, self.roots, **kw)

    def names(self, rel: str = "", **kw: Any) -> list[str]:
        return [e["name"] for e in self.ls(rel, **kw)["entries"]]

    def test_traversal_and_outside_paths_are_forbidden(self):
        with self.assertRaises(Forbidden):
            B.list_dir(os.path.join(self.root, "exps", "..", "..", "outside"), self.roots)
        with self.assertRaises(Forbidden):
            B.list_dir(self.out, self.roots)

    def test_credential_folder_is_forbidden_and_always_hidden(self):
        with self.assertRaises(Forbidden):
            self.ls(".ssh")
        self.assertNotIn(".ssh", self.names(hidden=True))

    def test_hidden_entries_off_by_default(self):
        self.assertNotIn(".hidden", self.names())
        self.assertEqual(self.ls()["hidden_count"], 1)
        self.assertIn(".hidden", self.names(hidden=True))

    def test_missing_file_and_bad_input(self):
        with self.assertRaises(NotFound):
            self.ls("nope")
        with self.assertRaises(NotFound):
            B.list_dir(os.path.join(self.root, "exps", "runB", "notes.txt"), self.roots)
        r = self.roots
        for call in (lambda: B.list_dir(self.root, r, sort="colour"), lambda: B.list_dir(self.root, r, only="x"),
                     lambda: B.list_dir(self.root, r, limit=0), lambda: B.list_dir(self.root, r, limit=99999),
                     lambda: B.list_dir(self.root, r, offset=-1)):
            with self.assertRaises(BadRequest):
                call()
        for bad in ("", "a\nb", "a\0b", "x" * 5000):
            with self.assertRaises(BadRequest):
                B.list_dir(bad, self.roots)

    def test_sorts(self):
        rows = self.ls("exps/runA/checkpoints")["entries"]
        self.assertEqual(rows[0]["name"], "last.ckpt")   # newest first
        self.assertEqual([e["size"] for e in self.ls("exps/runA/checkpoints", sort="size")["entries"]], [30, 10])
        self.assertEqual(self.names("exps/runB", sort="mtime", desc=False), ["notes.txt", "checkpoints_qat"])
        by_name = self.names("exps/runB", sort="name", desc=False)
        self.assertEqual(by_name, ["checkpoints_qat", "notes.txt"])   # folders first

    def test_paging(self):
        r = self.ls("exps/runA/checkpoints", limit=1, offset=1)
        self.assertEqual((r["total"], len(r["entries"]), r["truncated"]), (2, 1, False))
        r = self.ls("exps/runA/checkpoints", limit=1)
        self.assertEqual((r["total"], len(r["entries"]), r["truncated"]), (2, 1, True))

    def test_scan_cap(self):
        with mock.patch.object(B, "LIST_SCAN_MAX", 1):
            r = self.ls("exps/runA/checkpoints")
        self.assertTrue(r["scan_capped"])
        self.assertEqual(r["scanned"], 1)

    def test_flags_and_filters(self):
        touch(os.path.join(self.root, "exps", "runC", "model.safetensors"), 5)
        touch(os.path.join(self.root, "exps", "runC", "readme.txt"), 5)
        by = {e["name"]: e for e in self.ls("exps/runC")["entries"]}
        self.assertTrue(by["model.safetensors"]["ckpt"])
        self.assertFalse(by["readme.txt"]["ckpt"])
        self.assertTrue({e["name"]: e for e in self.ls("exps/runB")["entries"]}["checkpoints_qat"]["ckpt_dir"])
        self.assertEqual(self.names("exps/runC", only="ckpt"), ["model.safetensors"])
        self.assertEqual(self.names("exps/runB", only="dirs"), ["checkpoints_qat"])
        for name in ("limits.toml", "notes.txt"):
            open(os.path.join(self.root, "exps", "runB", name), "w").close()
        self.assertEqual(sorted(self.names("exps/runB", only="policy")), ["checkpoints_qat", "limits.toml"])      # the field Policy file
        self.assertEqual(self.names("exps/runC", q="READ"), ["readme.txt"])

    def test_bin_is_a_checkpoint_only_inside_a_checkpoints_folder(self):
        touch(os.path.join(self.root, "exps", "runA", "checkpoints", "w.bin"), 5)
        touch(os.path.join(self.root, "exps", "runB", "w.bin"), 5)
        self.assertTrue({e["name"]: e for e in self.ls("exps/runA/checkpoints")["entries"]}["w.bin"]["ckpt"])
        self.assertFalse({e["name"]: e for e in self.ls("exps/runB")["entries"]}["w.bin"]["ckpt"])

    def test_parent_is_none_at_the_root(self):
        self.assertIsNone(self.ls()["parent"])
        self.assertEqual(self.ls("exps")["parent"], self.root)

    def test_symlink_out_is_listed_but_cannot_be_entered(self):
        symlink_or_skip(self, self.out, os.path.join(self.root, "link_out"))
        row = next(e for e in self.ls()["entries"] if e["name"] == "link_out")
        self.assertEqual((row["kind"], row["target_kind"], row["escapes"]), ("symlink", "dir", True))
        with self.assertRaises(Forbidden):
            self.ls("link_out")

    def test_symlink_inside_can_be_entered(self):
        symlink_or_skip(self, os.path.join(self.root, "exps"), os.path.join(self.root, "link_in"))
        row = next(e for e in self.ls()["entries"] if e["name"] == "link_in")
        self.assertFalse(row["escapes"])
        self.assertIn("runA", self.names("link_in"))


class Scan(unittest.TestCase):
    def setUp(self):
        self.root, self.out = make_tree()

    def test_finds_newest_first_with_experiments(self):
        r = B.scan_checkpoints(roots_of(self.root))
        self.assertEqual([(i["experiment"], i["name"]) for i in r["items"]],
                         [("runA", "last.ckpt"), ("runB", "last.ckpt"),
                          ("runA", "step=100-min-val_total_loss_epoch=1.000.ckpt")])
        self.assertEqual((r["total_found"], r["partial"]), (3, False))

    def test_depth_limit(self):
        self.assertEqual(B.scan_checkpoints(roots_of(self.root, depth=1))["total_found"], 0)
        self.assertEqual(B.scan_checkpoints(roots_of(self.root, depth=4))["total_found"], 3)

    def test_artifacts_style_root_is_not_scanned_but_seeds_are(self):
        art = roots_of(self.root, depth=0)
        art[0]["source"] = "artifacts"
        self.assertEqual(B.scan_checkpoints(art)["total_found"], 0)
        seed = os.path.join(self.root, "exps", "runA", "checkpoints")
        self.assertEqual(B.scan_checkpoints(art, seeds=[seed])["total_found"], 2)

    def test_time_budget_with_fake_clock(self):
        ticks = iter([0.0, 0.0, 10.0, 20.0, 30.0, 40.0, 50.0, 60.0, 70.0, 80.0])
        r = B.scan_checkpoints(roots_of(self.root), budget_s=1.0, clock=lambda: next(ticks))
        self.assertTrue(r["partial"])
        self.assertIn("time", r["why_partial"])

    def test_folder_cap(self):
        r = B.scan_checkpoints(roots_of(self.root), max_dirs=1)
        self.assertTrue(r["partial"])
        self.assertEqual(r["dirs_scanned"], 1)

    def test_hidden_and_skipped_folders(self):
        touch(os.path.join(self.root, "wandb", "a.ckpt"), 5)
        touch(os.path.join(self.root, "node_modules", "b.ckpt"), 5)
        self.assertEqual(B.scan_checkpoints(roots_of(self.root))["total_found"], 3)   # not .hidden, wandb, node_modules

    def test_lightning_logs_is_scanned(self):
        touch(os.path.join(self.root, "lightning_logs", "version_0", "checkpoints", "epoch=1.ckpt"), 500)
        r = B.scan_checkpoints(roots_of(self.root))
        self.assertEqual((r["items"][0]["experiment"], r["total_found"]), ("version_0", 4))

    def test_checkpoints_folder_is_read_one_level_below_the_depth_limit(self):
        touch(os.path.join(self.root, "lightning_logs", "version_0", "checkpoints", "epoch=1.ckpt"), 500)
        r = B.scan_checkpoints(roots_of(self.root, depth=2))   # root(2) -> lightning_logs(1) -> version_0(0) -> checkpoints
        self.assertIn("epoch=1.ckpt", {i["name"] for i in r["items"]})

    def test_bin_files_only_inside_a_checkpoints_folder(self):
        touch(os.path.join(self.root, "cache", "blob.bin"), 500)
        touch(os.path.join(self.root, "exps", "runA", "checkpoints", "weights.bin"), 500)
        names = {i["name"] for i in B.scan_checkpoints(roots_of(self.root))["items"]}
        self.assertNotIn("blob.bin", names)
        self.assertIn("weights.bin", names)

    def test_seed_folder_does_not_hide_its_subfolders(self):
        seed = os.path.join(self.root, "exps", "runA", "checkpoints")
        touch(os.path.join(seed, "ep1", "b.ckpt"), 600)
        r = B.scan_checkpoints(roots_of(self.root), seeds=[seed])
        self.assertIn("b.ckpt", {i["name"] for i in r["items"]})

    def test_nested_checkpoints_folders_are_not_chained_below_the_limit(self):
        touch(os.path.join(self.root, "a", "checkpoints", "checkpoints", "checkpoints", "deep.ckpt"), 5)
        r = B.scan_checkpoints(roots_of(self.root, depth=1))   # root(1) -> a(0) -> checkpoints(0) -> stop
        self.assertNotIn("deep.ckpt", {i["name"] for i in r["items"]})

    def test_bin_symlink_outside_a_checkpoints_folder_is_not_listed(self):
        touch(os.path.join(self.root, "cache", "real.bin"), 5)
        symlink_or_skip(self, os.path.join(self.root, "cache", "real.bin"), os.path.join(self.root, "cache", "link.bin"))
        names = {i["name"] for i in B.scan_checkpoints(roots_of(self.root))["items"]}
        self.assertNotIn("link.bin", names)

    def test_denied_root_is_not_scanned(self):
        touch(os.path.join(self.root, ".ssh", "keys", "k.ckpt"), 5)
        r = B.scan_checkpoints(roots_of(os.path.join(self.root, ".ssh")))
        self.assertEqual(r["total_found"], 0)

    def test_fanout_cap_skips_data_folders_but_not_checkpoint_folders(self):
        with mock.patch.object(B, "SCAN_DIR_FANOUT_MAX", 6):
            for i in range(8):
                touch(os.path.join(self.root, "big", f"f{i}.ckpt"), 5)
            for i in range(8):
                touch(os.path.join(self.root, "exps", "runD", "checkpoints", f"e{i}.ckpt"), 5)
            r = B.scan_checkpoints(roots_of(self.root))
        names = {i["name"] for i in r["items"]}
        self.assertNotIn("f0.ckpt", names)
        self.assertIn("e0.ckpt", names)

    def test_folder_symlink_is_not_followed(self):
        symlink_or_skip(self, self.out, os.path.join(self.root, "link_out"))
        names = {i["name"] for i in B.scan_checkpoints(roots_of(self.root))["items"]}
        self.assertNotIn("secret.ckpt", names)

    def test_file_symlink_only_when_inside_the_roots(self):
        d = os.path.join(self.root, "exps", "runA", "checkpoints")
        symlink_or_skip(self, os.path.join(d, "last.ckpt"), os.path.join(self.root, "exps", "runB", "latest.ckpt"))
        symlink_or_skip(self, os.path.join(self.out, "secret.ckpt"), os.path.join(self.root, "exps", "runB", "leak.ckpt"))
        r = B.scan_checkpoints(roots_of(self.root))
        by = {i["name"]: i for i in r["items"]}
        self.assertTrue(by["latest.ckpt"]["link"])
        self.assertNotIn("leak.ckpt", by)


class Scanner(unittest.TestCase):
    def wait(self, sc: B.CheckpointScanner, roots: list[B.Root], **kw: Any) -> dict[str, Any]:
        deadline = time.time() + 20
        while time.time() < deadline:
            got = sc.get(roots, [], **kw)
            if got["state"] != "scanning":
                return got
            time.sleep(0.02)
        self.fail("the scan stayed scanning")

    def test_scanning_then_ready_cache_and_refresh(self):
        root, _ = make_tree()
        calls: list[int] = []

        def scan(roots: list[B.Root], **kw: Any) -> dict[str, Any]:
            calls.append(1)
            return B.scan_checkpoints(roots, **kw)

        sc = B.CheckpointScanner(scan=scan)
        roots = roots_of(root)
        first = sc.get(roots, [])
        self.assertEqual(first["state"], "scanning")
        got = self.wait(sc, roots)
        self.assertEqual((got["state"], got["total_found"]), ("ready", 3))
        sc.get(roots, [])
        self.assertEqual(len(calls), 1)   # cached within the ttl
        sc.get(roots, [], refresh=True)
        self.wait(sc, roots)
        self.assertEqual(len(calls), 2)

    def test_error_state_keeps_previous_items(self):
        root, _ = make_tree()
        boom = {"on": False}

        def scan(roots: list[B.Root], **kw: Any) -> dict[str, Any]:
            if boom["on"]:
                raise RuntimeError("disk gone")
            return B.scan_checkpoints(roots, **kw)

        sc = B.CheckpointScanner(scan=scan)
        roots = roots_of(root)
        sc.get(roots, [])
        self.wait(sc, roots)
        boom["on"] = True
        sc.get(roots, [], refresh=True)
        got = self.wait(sc, roots, refresh=False)
        self.assertEqual(got["state"], "error")
        self.assertIn("disk gone", got["error"])


class ScannerHang(unittest.TestCase):
    def test_hung_scan_becomes_a_cached_error_and_no_second_thread(self):
        release = threading.Event()
        calls: list[int] = []

        def scan(roots: list[B.Root], **kw: Any) -> dict[str, Any]:
            calls.append(1)
            release.wait(30)
            return {"items": [], "total_found": 0, "dirs_scanned": 0, "elapsed_s": 0.0, "partial": False,
                    "why_partial": "", "roots": []}

        sc = B.CheckpointScanner(scan=scan, budget_s=0.05, stuck_extra_s=0.05)
        roots = roots_of(tmpdir())
        try:
            self.assertEqual(sc.get(roots, [])["state"], "scanning")
            time.sleep(0.3)
            got = sc.get(roots, [])
            self.assertEqual(got["state"], "error")
            self.assertIn("did not answer", got["error"])
            for _ in range(5):   # cached for the ttl; refresh does not start a thread while the old one is alive
                self.assertEqual(sc.get(roots, [])["state"], "error")
            self.assertEqual(sc.get(roots, [], refresh=True)["state"], "error")
            time.sleep(0.2)
            self.assertEqual(sc.get(roots, [], refresh=True)["state"], "error")
            self.assertEqual(len(calls), 1)
        finally:
            release.set()


class Http(unittest.TestCase):
    def setUp(self):
        self.root, self.out = make_tree()
        self.home = tmpdir()   # the tree lives under the real home: use an empty one so "outside" stays outside
        patch = mock.patch.dict(os.environ, {"HOME": self.home, "USERPROFILE": self.home})
        patch.start()
        self.addCleanup(patch.stop)
        self.ws = fake_workspace()
        with open(os.path.join(self.ws, "commands", "env.local.sh"), "w", newline="\n") as f:
            f.write(f'export EVAL_CHECKPOINT_PATH="{os.path.join(self.root, "exps", "runA", "checkpoints", "last.ckpt")}"\n'
                    .replace("\\", "/"))
        self.s = Server(self.ws)

    def tearDown(self):
        self.s.close()

    def q(self, path: str) -> str:
        return path.replace("\\", "/").replace(":", "%3A").replace("/", "%2F")

    def test_roots_and_listing(self):
        st, d = self.s.req("GET", "/api/x/launcher/browse_roots")
        self.assertEqual(st, 200)
        self.assertTrue(d["allowed"])
        self.assertIn("EVAL_CHECKPOINT_PATH", d["roots"][0]["label"])
        self.assertEqual(d["roots"][0]["source"], "env.local.sh:EVAL_CHECKPOINT_PATH")
        st, d = self.s.req("GET", "/api/x/launcher/browse?path=" + self.q(os.path.join(self.root, "exps")))
        self.assertEqual(st, 200)
        self.assertEqual({e["name"] for e in d["entries"]}, {"runA", "runB"})

    def test_refusals(self):
        base = "/api/x/launcher/browse?path="
        self.assertEqual(self.s.req("GET", base + self.q(self.out))[0], 403)
        self.assertEqual(self.s.req("GET", base + self.q(os.path.join(self.root, "exps", "nope")))[0], 404)
        self.assertEqual(self.s.req("GET", base + self.q(os.path.join(self.root, "exps")) + "&limit=x")[0], 400)
        self.assertEqual(self.s.req("GET", base)[0], 400)

    def test_cross_origin_is_refused_on_the_browse_routes_only(self):
        evil = {"Origin": "https://evil.example"}
        for r in ("browse_roots", "browse?path=x", "checkpoints"):
            self.assertEqual(self.s.req("GET", "/api/x/launcher/" + r, headers=evil)[0], 403, r)
        self.assertEqual(self.s.req("GET", "/api/x/launcher/runs", headers=evil)[0], 200)   # unchanged
        ok = {"Origin": f"http://127.0.0.1:{self.s.port}"}
        self.assertEqual(self.s.req("GET", "/api/x/launcher/browse_roots", headers=ok)[0], 200)

    def test_checkpoints_route_scans_in_the_background(self):
        deadline = time.time() + 20
        d: dict[str, Any] = {}
        while time.time() < deadline:
            st, d = self.s.req("GET", "/api/x/launcher/checkpoints")
            self.assertEqual(st, 200)
            if d["state"] != "scanning":
                break
            time.sleep(0.05)
        self.assertEqual(d["state"], "ready")
        self.assertIn("last.ckpt", [i["name"] for i in d["items"]])

    def test_not_allowed_when_not_loopback_bound(self):
        app = type("A", (), {"bind_host": "0.0.0.0"})()
        old = os.environ.pop("GTWB_ALLOW_LAUNCH", None)
        try:
            ok, why = XL.browse_allowed(app)
            self.assertFalse(ok)
            self.assertIn("loopback", why)
            lc = L.Launcher(self.ws)
            app.ext_state = {"launcher": {"launcher": lc}}
            self.assertEqual(XL.handle(app, "GET", ["checkpoints"], {}, None)["state"], "unavailable")
            self.assertFalse(XL.handle(app, "GET", ["browse_roots"], {}, None)["allowed"])
            with self.assertRaises(Forbidden):
                XL.handle(app, "GET", ["browse"], {"path": self.root}, None)
        finally:
            if old is not None:
                os.environ["GTWB_ALLOW_LAUNCH"] = old

    def test_sec_fetch_site_cross_site_is_refused(self):
        for site, want in (("cross-site", 403), ("same-site", 403), ("same-origin", 200), ("none", 200)):
            st, _ = self.s.req("GET", "/api/x/launcher/browse_roots", headers={"Sec-Fetch-Site": site})
            self.assertEqual(st, want, site)
        self.assertEqual(self.s.req("GET", "/api/x/launcher/runs", headers={"Sec-Fetch-Site": "cross-site"})[0], 200)

    def test_settings_writes_need_json_and_a_loopback_origin(self):
        evil = {"Origin": "https://evil.example"}
        body = {"values": {"model.checkpoint_roots": ["/"]}}
        self.assertEqual(self.s.req("PUT", "/api/settings", body, headers=evil)[0], 403)
        self.assertEqual(self.s.req("POST", "/api/settings/reset", {"all": True}, headers=evil)[0], 403)
        self.assertEqual(self.s.req("POST", "/api/settings/import", {"values": {}}, headers=evil)[0], 403)
        self.assertEqual(self.s.req("POST", "/api/settings/auto", {"keys": ["compute.batch"]},
                                    headers={"Content-Type": "text/plain"})[0], 403)
        self.assertEqual(self.s.req("GET", "/api/settings", headers=evil)[0], 200)   # reading is unchanged

    def test_settings_writes_on_a_non_loopback_bind_need_json_only(self):
        app = type("A", (), {"bind_host": "0.0.0.0"})()
        host = "192.168.1.5:8765"
        ok = _H({"Host": host, "Origin": f"http://{host}", "Content-Type": "application/json"})
        XL.settings_write_guard(app, "PUT", ok)
        with self.assertRaises(Forbidden):
            XL.settings_write_guard(app, "PUT", _H({"Host": host, "Origin": f"http://{host}", "Content-Type": "text/plain"}))
        loop = type("A", (), {"bind_host": "127.0.0.1"})()
        with self.assertRaises(Forbidden) as cm:
            XL.settings_write_guard(loop, "PUT", _H({"Host": "127.0.0.1:1", "Origin": "https://evil.example",
                                                      "Content-Type": "application/json"}))
        self.assertNotIn("Run Control", str(cm.exception))

    def test_route_guard_unit(self):
        app = type("A", (), {"bind_host": "127.0.0.1"})()
        XL.route_guard(app, "GET", ["runs"], _H({"Host": "127.0.0.1:1", "Origin": "https://evil.example"}))
        with self.assertRaises(Forbidden):
            XL.route_guard(app, "GET", ["browse"], _H({"Host": "127.0.0.1:1", "Origin": "https://evil.example"}))


if __name__ == "__main__":
    unittest.main()
