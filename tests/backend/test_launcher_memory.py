"""Run Control form memory and Recent setups (launcher_memory.py): tolerant reading, atomic writing, dedupe and caps,
pin limit, forget, the one-time import, and the existence check with its time budget. Only temp folders."""
from __future__ import annotations

import json
import os
import threading
import time
import unittest
from unittest import mock

from gtdebug_backend import launcher_memory as M
from helpers import tmpdir


def mem_path() -> str:
    return os.path.join(tmpdir(), "_launcher", "form_memory.json")


def read_text(path: str) -> str:
    with open(path, encoding="utf-8") as fh:
        return fh.read()


def rec(mem: M.FormMemory, n: int = 0, *, source: str = "remote", data_root: str = "") -> M.Setup:
    """Record a setup that differs by ``n`` (the checkpoint)."""
    return M.record_setup(mem, config="cfg_a", checkpoint=f"/ck/{n}.ckpt", source=source, data_root=data_root,
                          split="TEST", split_sha="", command_id="eval_capture", now=1000.0 + n)


class Reading(unittest.TestCase):
    def test_missing_file_is_empty(self):
        self.assertEqual(M.load(mem_path()), M.empty())

    def test_corrupt_file_is_set_aside_and_the_next_save_works(self):
        p = mem_path()
        os.makedirs(os.path.dirname(p))
        with open(p, "w", encoding="utf-8") as fh:
            fh.write("{not json")
        self.assertEqual(M.load(p), M.empty())                      # a plain read never moves the file
        self.assertEqual(os.listdir(os.path.dirname(p)), ["form_memory.json"])
        self.assertEqual(M.load(p, quarantine=True), M.empty())
        names = sorted(os.listdir(os.path.dirname(p)))
        self.assertEqual(len(names), 1)
        self.assertTrue(names[0].startswith("form_memory.json.corrupt-"))
        store = M.MemoryStore(lambda: p)
        store.update(lambda m: rec(m, 1))
        self.assertEqual(len(store.read()["setups"]), 1)
        with open(p, "w", encoding="utf-8") as fh:   # damaged again: still one corrupt copy only
            fh.write("[1, 2]")
        self.assertEqual(M.load(p, quarantine=True), M.empty())
        self.assertEqual(len([n for n in os.listdir(os.path.dirname(p)) if ".corrupt-" in n]), 1)

    def test_a_damaged_file_that_cannot_be_set_aside_is_not_overwritten(self):
        p = mem_path()
        os.makedirs(os.path.dirname(p))
        with open(p, "w", encoding="utf-8") as fh:
            fh.write("{broken")
        store = M.MemoryStore(lambda: p)
        with mock.patch("os.replace", side_effect=OSError("locked")), self.assertRaises(OSError):
            store.update(lambda m: rec(m, 1))
        self.assertEqual(read_text(p), "{broken")
        self.assertEqual(store.read(), M.empty())                   # a read of it is empty, nothing moved
        self.assertEqual(os.listdir(os.path.dirname(p)), ["form_memory.json"])

    def test_an_unreadable_file_is_never_overwritten(self):
        """A transient read error (permissions, a hung mount) must not look like an empty memory."""
        p = mem_path()
        store = M.MemoryStore(lambda: p)
        first = rec(M.empty(), 1)
        store.update(lambda m: M.pin(m, M.record_setup(m, config="cfg_a", checkpoint="/ck/1.ckpt", source="remote",
                                                       data_root="", split="TEST", split_sha="", command_id="x", now=1.0)["id"], True))
        before = read_text(p)
        self.assertEqual(first["checkpoint"], "/ck/1.ckpt")
        for quiet in (False, True):
            with mock.patch("builtins.open", side_effect=PermissionError("denied")), self.assertRaises(OSError):
                store.update(lambda m: rec(m, 2), quiet=quiet)
        with mock.patch("builtins.open", side_effect=PermissionError("denied")):
            self.assertEqual(store.read(), M.empty())               # a read-only answer degrades, nothing is written
        self.assertEqual(read_text(p), before)
        mem = store.read()
        self.assertEqual([(x["checkpoint"], x["pinned"]) for x in mem["setups"]], [("/ck/1.ckpt", True)])
        with self.assertRaises(PermissionError), mock.patch("builtins.open", side_effect=PermissionError("denied")):
            M.load(p)

    def test_old_file_without_setups_still_reads(self):
        p = mem_path()
        os.makedirs(os.path.dirname(p))
        with open(p, "w", encoding="utf-8") as fh:
            json.dump({"last": {"validate": {"VAL_FRAMES": "5"}}, "recent": {"EVAL_CHECKPOINT_PATH": ["/a"]}}, fh)
        mem = M.load(p)
        self.assertEqual(mem["last"]["validate"]["VAL_FRAMES"], "5")
        self.assertEqual((mem["setups"], mem["last_at"], mem["source_by_config"], mem["migrated"]), ([], {}, {}, {}))

    def test_invalid_entries_are_dropped(self):
        good = {"config": "cfg_a", "checkpoint": "/ck/a.ckpt", "source": "local", "data_root": "/data/x",
                "split": "VAL", "split_sha": "", "commands": ["validate", "../x"], "first_at": 1, "last_at": 2,
                "uses": 3, "pinned": True}
        raw = {"setups": [good, {**good, "checkpoint": "/ck/b\nc.ckpt"}, {**good, "checkpoint": "/" + "x" * 5000},
                          {**good, "source": "ftp"}, {**good, "config": "", "checkpoint": ""}, "text", None,
                          {**good, "checkpoint": "/ck/c.ckpt", "uses": -4, "last_at": "yesterday"}],
               "source_by_config": {"cfg_a": {"source": "local", "data_root": "/d"}, "bad name": {"source": "local"},
                                    "cfg_b": {"source": "ftp"}, "cfg_c": {"source": "remote", "data_root": "/ignored"}},
               "last_at": {"eval_capture": 5, "validate": "x", "t": True},
               "recent": {"EVAL_CHECKPOINT_PATH": ["/a", "", 3, "/b\n", "/c"]}, "last": {"x": {"A": "1", "B": 2, "C": "a\0"}}}
        mem = M.normalize(raw)
        self.assertEqual([s["checkpoint"] for s in mem["setups"]], ["/ck/a.ckpt", "/ck/c.ckpt"])
        self.assertEqual(mem["setups"][0]["commands"], ["validate"])
        self.assertEqual((mem["setups"][1]["uses"], mem["setups"][1]["last_at"]), (1, 0.0))
        self.assertEqual(sorted(mem["source_by_config"]), ["cfg_a", "cfg_c"])
        self.assertEqual(mem["source_by_config"]["cfg_c"]["data_root"], "")
        self.assertEqual(mem["last_at"], {"eval_capture": 5.0})
        self.assertEqual(mem["recent"]["EVAL_CHECKPOINT_PATH"], ["/a", "/c"])
        self.assertEqual(mem["last"]["x"], {"A": "1"})

    def test_checkpoint_role_tells_the_default_from_no_checkpoint(self):
        mem = M.empty()
        a = M.record_setup(mem, config="c", checkpoint="", source="remote", data_root="", split="", split_sha="",
                           command_id="eval_capture", now=1.0, checkpoint_role=True)
        b = M.record_setup(mem, config="c", checkpoint="", source="remote", data_root="", split="", split_sha="",
                           command_id="sensors_remote", now=2.0, checkpoint_role=False)
        self.assertNotEqual(a["id"], b["id"])
        self.assertEqual((a["checkpoint_role"], b["checkpoint_role"]), (True, False))
        again = M.normalize(json.loads(json.dumps(mem)))
        self.assertEqual([(x["checkpoint_role"], x["id"]) for x in again["setups"]], [(False, b["id"]), (True, a["id"])])
        c = rec(mem, 5)
        self.assertTrue(c["checkpoint_role"])                       # a checkpoint implies the role

    def test_split_sha_is_only_overwritten_by_a_command_that_has_it(self):
        mem = M.empty()
        M.record_setup(mem, config="c", checkpoint="/ck", source="remote", data_root="", split="TEST", split_sha="abcdef1",
                       command_id="eval_capture", now=1.0)
        s = M.record_setup(mem, config="c", checkpoint="/ck", source="remote", data_root="", split="VAL", split_sha=None,
                           command_id="head_replay", now=2.0)
        self.assertEqual((s["split"], s["split_sha"]), ("VAL", "abcdef1"))

    def test_unpinning_moves_to_the_top_so_the_cap_keeps_it(self):
        mem = M.empty()
        first = rec(mem, 0)
        M.pin(mem, first["id"], True)
        for n in range(1, M.SETUPS_MAX + 1):
            rec(mem, n)
        M.pin(mem, first["id"], False)
        self.assertEqual(mem["setups"][0]["id"], first["id"])
        self.assertIn("/ck/0.ckpt", [x["checkpoint"] for x in mem["setups"]])

    def test_orphaned_temp_files_are_cleaned_on_save(self):
        p = mem_path()
        d = os.path.dirname(p)
        os.makedirs(d)
        old, new = os.path.join(d, ".form_memory.old.tmp"), os.path.join(d, ".form_memory.new.tmp")
        for f in (old, new):
            open(f, "w").close()
        past = time.time() - 2 * 3600
        os.utime(old, (past, past))
        M.MemoryStore(lambda: p).update(lambda m: rec(m, 1))
        self.assertEqual(sorted(os.listdir(d)), [".form_memory.new.tmp", "form_memory.json"])

    def test_data_root_only_counts_for_local(self):
        mem = M.empty()
        a = rec(mem, 1, source="remote", data_root="/d")
        b = rec(mem, 1, source="remote", data_root="")
        self.assertEqual((a["id"], a["data_root"]), (b["id"], ""))
        self.assertEqual(len(mem["setups"]), 1)
        c = rec(mem, 1, source="local", data_root="/d")
        d = rec(mem, 1, source="local", data_root="/e")
        self.assertEqual(len({a["id"], c["id"], d["id"]}), 3)


class Writing(unittest.TestCase):
    def test_failed_replace_leaves_the_original_and_no_temp_file(self):
        p = mem_path()
        store = M.MemoryStore(lambda: p)
        store.update(lambda m: rec(m, 1))
        before = read_text(p)
        with mock.patch("os.replace", side_effect=OSError("disk full")), self.assertRaises(OSError):
            store.update(lambda m: rec(m, 2))
        self.assertEqual(read_text(p), before)
        self.assertEqual(os.listdir(os.path.dirname(p)), ["form_memory.json"])
        with mock.patch("os.replace", side_effect=OSError("disk full")):
            store.update(lambda m: rec(m, 3), quiet=True)   # a Start never fails because of the memory
        self.assertEqual(len(store.read()["setups"]), 1)

    def test_a_failing_change_saves_nothing(self):
        p = mem_path()
        store = M.MemoryStore(lambda: p)
        with self.assertRaises(M.UnknownSetupError):
            store.update(lambda m: M.pin(m, "nope", True))
        self.assertFalse(os.path.exists(p))

    def test_concurrent_records_keep_a_valid_file(self):
        p = mem_path()
        store = M.MemoryStore(lambda: p)
        errors: list[BaseException] = []

        def work(t: int) -> None:
            try:
                for i in range(25):
                    store.update(lambda m, k=t * 100 + i: rec(m, k))
            except BaseException as e:   # reported by the test thread
                errors.append(e)

        threads = [threading.Thread(target=work, args=(t,)) for t in range(8)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        self.assertEqual(errors, [])
        with open(p, encoding="utf-8") as fh:
            data = json.load(fh)
        self.assertEqual(len(data["setups"]), M.SETUPS_MAX)
        self.assertEqual(len({s["id"] for s in data["setups"]}), M.SETUPS_MAX)
        self.assertEqual([n for n in os.listdir(os.path.dirname(p)) if n != "form_memory.json"], [])


class Setups(unittest.TestCase):
    def test_same_combination_moves_to_the_top(self):
        mem = M.empty()
        rec(mem, 1)
        rec(mem, 2)
        again = M.record_setup(mem, config="cfg_a", checkpoint="/ck/1.ckpt", source="remote", data_root="", split="VAL",
                               split_sha="abcdef1", command_id="validate", now=5000.0)
        self.assertEqual([s["checkpoint"] for s in mem["setups"]], ["/ck/1.ckpt", "/ck/2.ckpt"])
        self.assertEqual((again["uses"], again["last_at"], again["first_at"]), (2, 5000.0, 1001.0))
        self.assertEqual((again["split"], again["split_sha"]), ("VAL", "abcdef1"))
        self.assertEqual(again["commands"], ["eval_capture", "validate"])

    def test_cap_drops_the_oldest_unpinned_and_pinned_survive(self):
        mem = M.empty()
        first = rec(mem, 0)
        M.pin(mem, first["id"], True)
        for n in range(1, M.SETUPS_MAX + 6):
            rec(mem, n)
        cks = [s["checkpoint"] for s in mem["setups"]]
        self.assertEqual(len(cks), M.SETUPS_MAX + 1)          # the pinned one is not counted
        self.assertIn("/ck/0.ckpt", cks)
        self.assertNotIn("/ck/1.ckpt", cks)                   # the oldest unpinned went
        self.assertEqual(M.forget(mem, everything=True), M.SETUPS_MAX)   # forget all keeps the pinned one
        self.assertEqual([s["checkpoint"] for s in mem["setups"]], ["/ck/0.ckpt"])
        self.assertEqual(M.forget(mem, everything=True, pinned_too=True), 1)
        self.assertEqual(mem["setups"], [])

    def test_pin_limit(self):
        mem = M.empty()
        ids = [rec(mem, n)["id"] for n in range(M.SETUPS_PIN_MAX + 1)]
        for sid in ids[:M.SETUPS_PIN_MAX]:
            M.pin(mem, sid, True)
        with self.assertRaises(M.PinLimitError):
            M.pin(mem, ids[-1], True)
        M.pin(mem, ids[0], True)                               # already pinned: fine
        M.pin(mem, ids[0], False)
        M.pin(mem, ids[-1], True)
        self.assertEqual(sum(s["pinned"] for s in mem["setups"]), M.SETUPS_PIN_MAX)

    def test_forget_one(self):
        mem = M.empty()
        a, b = rec(mem, 1), rec(mem, 2)
        self.assertEqual(M.forget(mem, [a["id"]]), 1)
        self.assertEqual([s["id"] for s in mem["setups"]], [b["id"]])
        self.assertEqual(M.forget(mem, ["nope"]), 0)

    def test_import_adds_only_unknown_configs_and_sets_the_flag(self):
        mem = M.empty()
        M.record_source(mem, "cfg_a", "remote", "", 50.0)
        n = M.import_sources(mem, {"cfg_a": "local", "cfg_b": "mirror", "cfg c": "local", "cfg_d": "ftp"}, "flag")
        self.assertEqual(n, 1)
        self.assertEqual(mem["source_by_config"]["cfg_a"]["source"], "remote")   # not overwritten
        self.assertEqual(mem["source_by_config"]["cfg_b"]["source"], "mirror")
        self.assertEqual(mem["migrated"], {"flag": True})

    def test_source_memory_is_capped(self):
        mem = M.empty()
        for i in range(M.SOURCE_MAX + 5):
            M.record_source(mem, f"cfg_{i}", "local", "/d", float(i))
        self.assertEqual(len(mem["source_by_config"]), M.SOURCE_MAX)
        self.assertNotIn("cfg_0", mem["source_by_config"])


class Status(unittest.TestCase):
    def test_hung_mounts_keep_the_thread_count_bounded(self):
        gate = threading.Event()

        def hang(_path: str) -> bool:
            gate.wait(30)
            return True

        ps = M.PathStatus(budget_s=0.05)
        base = threading.active_count()
        try:
            with mock.patch("os.path.isfile", side_effect=hang), mock.patch("os.path.isdir", side_effect=hang):
                same = [("file", f"/hung/{i}.ckpt") for i in range(6)]
                seen: list[int] = []
                for _ in range(5):
                    got = ps.check(same)                            # paths being checked are not dispatched again
                    self.assertEqual(set(got.values()), {"unknown"})
                    seen.append(threading.active_count() - base)
                self.assertEqual(seen[1:], [seen[1]] * 4)           # (the first call left two paths unstarted: call two took them)
                self.assertLessEqual(seen[-1], M.STATUS_MAX_THREADS)
                for rnd in range(10):                               # ever new hung paths: capped
                    got = ps.check([("file", f"/hung/new{rnd}_{i}.ckpt") for i in range(4)])
                    self.assertEqual(set(got.values()), {"unknown"})
                    self.assertLessEqual(threading.active_count() - base, M.STATUS_MAX_THREADS)
        finally:
            gate.set()
        time.sleep(0.3)
        self.assertLessEqual(threading.active_count() - base, 1)    # they all finish once the disk answers


    def test_ok_missing_and_cache(self):
        d = tmpdir()
        f = os.path.join(d, "a.ckpt")
        open(f, "w").close()
        ps = M.PathStatus()
        got = ps.check([("file", f), ("file", os.path.join(d, "gone.ckpt")), ("dir", d), ("dir", f)])
        self.assertEqual([got[k] for k in got], ["ok", "missing", "ok", "missing"])
        os.remove(f)
        self.assertEqual(ps.check([("file", f)])[("file", f)], "ok")      # kept for the TTL
        self.assertEqual(M.PathStatus(ttl_s=0.0).check([("file", f)])[("file", f)], "missing")

    def test_a_slow_disk_is_unknown_within_the_budget_and_answers_later(self):
        gate = threading.Event()
        real = os.path.isfile

        def slow(path: str) -> bool:
            if path == "/slow/a.ckpt":
                gate.wait(10)
                return True
            return real(path)

        ps = M.PathStatus(budget_s=0.3)
        t0 = time.monotonic()
        with mock.patch("os.path.isfile", side_effect=slow):
            got = ps.check([("file", "/slow/a.ckpt"), ("file", "/no/such.ckpt")])
            took = time.monotonic() - t0
            self.assertLess(took, 3.0)
            self.assertEqual(got[("file", "/slow/a.ckpt")], "unknown")
            self.assertEqual(got[("file", "/no/such.ckpt")], "missing")
            gate.set()
            time.sleep(0.3)                                                # the late answer fills the cache
            self.assertEqual(ps.check([("file", "/slow/a.ckpt")])[("file", "/slow/a.ckpt")], "ok")


if __name__ == "__main__":
    unittest.main()
