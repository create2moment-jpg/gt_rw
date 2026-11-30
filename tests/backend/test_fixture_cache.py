"""Shared fixture-run cache (fixture_cache.py): content key, reuse, concurrent builders (processes) publish one
complete entry, the mutation guard (added / changed / removed files) and private copies. Runs on a temporary
cache root; the real cache is not touched."""
import json
import os
import subprocess
import sys
import time
import unittest

import fixture_cache as FC
from helpers import tmpdir

HERE = os.path.dirname(os.path.abspath(__file__))

_CHILD = r"""
import json, os, sys, time
sys.path.insert(0, sys.argv[1])
import fixture_cache as fc

def build(d):
    os.makedirs(d)
    for i in range(30):
        with open(os.path.join(d, f"f{i:02d}.txt"), "w") as f:
            f.write(str(i) * 2000)
    time.sleep(0.4)                                  # a wide window for the other builders
    with open(os.environ["RACE_LOG"], "a") as f:
        f.write(f"{os.getpid()}\n")
    return {"n": 30}

d = fc.cached_dir({"kind": "race", "nonce": sys.argv[2]}, build)
print(json.dumps({"dir": d, "res": fc.cached_result(d), "check": fc.check_entry(os.path.dirname(d), hashes=True),
                  "files": sorted(os.listdir(d))}))
"""


class _Isolated(unittest.TestCase):
    """A private cache root; the module's process-wide bookkeeping is restored afterwards."""

    def setUp(self):
        self.root = os.path.join(tmpdir(), "cache")
        self.saved = (FC.CACHE_ROOT, dict(FC._used), dict(FC._memo), dict(FC._used_specs))
        FC.CACHE_ROOT = self.root

    def tearDown(self):
        FC.CACHE_ROOT = self.saved[0]
        FC._used.clear()
        FC._used.update(self.saved[1])
        FC._memo.clear()
        FC._memo.update(self.saved[2])
        FC._used_specs.clear()
        FC._used_specs.update(self.saved[3])


class KeyAndReuseTests(_Isolated):
    def test_built_once_then_reused(self):
        calls = []

        def build(d):
            os.makedirs(d)
            with open(os.path.join(d, "a.txt"), "w") as f:
                f.write("x")
            calls.append(d)
            return {"ok": 1}

        spec = {"kind": "t", "args": {"seed": 1}}
        d1 = FC.cached_dir(spec, build)
        d2 = FC.cached_dir(spec, build)
        self.assertEqual((d1, len(calls)), (d2, 1))
        self.assertEqual(FC.cached_result(d1), {"ok": 1})
        FC._memo.clear()                                  # a new process / session: found on disk, not rebuilt
        self.assertEqual(FC.cached_dir(spec, build), d1)
        self.assertEqual(len(calls), 1)
        self.assertNotEqual(FC.cached_dir({"kind": "t", "args": {"seed": 2}}, build), d1)   # other args: other entry
        self.assertTrue(d1.startswith(self.root))
        self.assertFalse([n for n in os.listdir(self.root) if n.startswith(".build-")])     # no leftovers

    def test_key_covers_args_order_free_and_code(self):
        k = FC.entry_key({"a": 1, "b": 2})
        self.assertEqual(k, FC.entry_key({"b": 2, "a": 1}))
        self.assertNotEqual(k, FC.entry_key({"a": 1, "b": 3}))
        self.assertNotEqual(k, FC.entry_key({"a": 1, "b": 2}, build=lambda d: None))
        cv = FC.code_version()
        try:
            FC._code_version = "other generator code"
            self.assertNotEqual(FC.entry_key({"a": 1, "b": 2}), k)
        finally:
            FC._code_version = cv

    def test_failed_build_leaves_nothing(self):
        def build(d):
            os.makedirs(d)
            raise RuntimeError("generator failed")
        with self.assertRaises(RuntimeError):
            FC.cached_dir({"kind": "fail"}, build)
        self.assertEqual([n for n in os.listdir(self.root) if not n.endswith(".lock")], [])


class ConcurrencyTests(_Isolated):
    def test_parallel_processes_publish_one_complete_entry(self):
        log = os.path.join(tmpdir(), "race.log")
        env = dict(os.environ, GTWB_FIXTURE_CACHE_DIR=self.root, RACE_LOG=log, PYTHONDONTWRITEBYTECODE="1")
        nonce = str(time.time())
        procs = [subprocess.Popen([sys.executable, "-B", "-c", _CHILD, HERE, nonce], env=env, stdout=subprocess.PIPE,
                                  stderr=subprocess.PIPE, text=True) for _ in range(4)]
        outs = []
        for p in procs:
            out, err = p.communicate(timeout=300)
            self.assertEqual(p.returncode, 0, err[-2000:])
            outs.append(json.loads(out.strip().splitlines()[-1]))
        self.assertEqual(len({o["dir"] for o in outs}), 1)
        self.assertTrue(all(o["check"] == [] and o["res"] == {"n": 30} and len(o["files"]) == 30 for o in outs))
        with open(log) as f:
            self.assertEqual(len(f.read().split()), 1)           # the lock: one builder, the others waited
        self.assertFalse([n for n in os.listdir(self.root) if n.startswith(".build-")])

    def test_lost_rename_race_uses_the_winner(self):
        """Builders whose locks do not see each other (e.g. Windows + Linux on one share): the loser's rename fails,
        it drops its copy and uses the published entry."""
        def build(tag):
            def b(d):
                os.makedirs(d)
                with open(os.path.join(d, "who.txt"), "w") as f:
                    f.write(tag)
            return b
        spec = {"kind": "rename_race"}
        key = FC.entry_key(spec)
        entry = os.path.join(self.root, key)
        os.makedirs(self.root, exist_ok=True)
        published = {}

        def loser(d):
            published.update(FC._build(entry, key, spec, build("first")))   # the other builder wins meanwhile
            build("second")(d)
        second = FC._build(entry, key, spec, loser)                  # its rename fails: the winner's entry is used
        self.assertEqual(published["files"], second["files"])
        self.assertEqual(FC._build(entry, key, spec, build("third"))["files"], second["files"])   # valid: kept
        with open(os.path.join(entry, "data", "who.txt")) as f:
            self.assertEqual(f.read(), "first")
        self.assertFalse([n for n in os.listdir(self.root) if n.startswith(".build-")])


class GuardTests(_Isolated):
    def _entry(self, nonce):
        def build(d):
            os.makedirs(os.path.join(d, "run", "frames"))
            for i in range(3):
                with open(os.path.join(d, "run", "frames", f"{i}.json"), "w") as f:
                    json.dump({"i": i}, f)
        return FC.cached_dir({"kind": "guard", "nonce": nonce}, build)

    def test_unchanged_entry_passes(self):
        d = self._entry("clean")
        self.assertEqual(FC.check_entry(os.path.dirname(d), hashes=True), [])
        self.assertNotIn(os.path.dirname(d), FC.verify_used(hashes=True))

    def test_mutations_are_detected_reported_and_the_entry_dropped(self):
        d = self._entry("dirty")
        entry = os.path.dirname(d)
        with open(os.path.join(d, "run", "frames", "0.json"), "w") as f:
            json.dump({"i": 99}, f)                                 # rewritten (size / mtime)
        os.remove(os.path.join(d, "run", "frames", "2.json"))
        with open(os.path.join(d, "run", "extra.json"), "w") as f:  # a bundle / file added next to the run
            f.write("{}")
        probs = FC.check_entry(entry)
        self.assertTrue(any(p.startswith("changed: data/run/frames/0.json") for p in probs), probs)
        self.assertIn("removed: data/run/frames/2.json", probs)
        self.assertIn("added: data/run/extra.json", probs)
        bad = FC.verify_used()
        self.assertIn(entry, bad)
        self.assertIn("FIXTURE CACHE MUTATED", FC.report(bad))
        self.assertFalse(os.path.exists(entry))                     # regenerated by the next session

    def test_same_size_same_mtime_rewrite_needs_the_hash_mode(self):
        d = self._entry("hash")
        p = os.path.join(d, "run", "frames", "1.json")
        st = os.stat(p)
        with open(p, "w") as f:
            json.dump({"i": 7}, f)                                  # same length
        os.utime(p, ns=(st.st_atime_ns, st.st_mtime_ns))
        self.assertEqual(FC.check_entry(os.path.dirname(d)), [])
        self.assertEqual(FC.check_entry(os.path.dirname(d), hashes=True), ["content changed: data/run/frames/1.json"])

    def test_private_copy_is_writable_and_separate(self):
        d = self._entry("copy")
        cp = FC.private_copy(os.path.join(d, "run"))
        with open(os.path.join(cp, "frames", "0.json"), "w") as f:
            f.write("changed")
        self.assertEqual(os.path.basename(cp), "run")
        self.assertEqual(FC.check_entry(os.path.dirname(d), hashes=True), [])
        self.assertFalse(cp.startswith(FC.CACHE_ROOT))


if __name__ == "__main__":
    unittest.main()
