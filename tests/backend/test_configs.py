"""Config discovery from config_collection.py (configs.py, owner request 2026-12-04): AST only, no import."""
from __future__ import annotations

import os
import time
import unittest
from pathlib import Path

from gtdebug_backend.ext import launcher as XL
from gtdebug_backend.integ_ref import configs as C
from helpers import tmpdir

SOURCE = '''
from typing import Final
from pkg.configs.model.release.model import release_a_config, release_b_config as rb
from pkg.configs.model.gt.model import gt_config
from pkg.overrides import override_registry_gt
import os


def deprecated_config_marker(alternative_config_name=None):
    raise RuntimeError("never executed by the parser")


raise SystemExit("importing this file would fail: the parser must not execute it")

_RELEASE_CONFIGS: Final = {
    "release_a": _make_config(release_a_config),
    "release_b": _make_config(rb),
    "release_old": _make_config(deprecated_config_marker(alternative_config_name="release_a")),
}

_GROUND_TRUTH_CONFIGS: Final = {
    "gt": MultimodalConfigWithOverride(build_config=gt_config, override_registry=override_registry_gt()),
}

_UTILITY_CONFIGS = {"util": DataQualityFilteringConfig(build_config=release_a_config, override_registry={})}

UNRELATED = {"x": 1}

ALL_CONFIGS: Final = {**_RELEASE_CONFIGS, **_GROUND_TRUTH_CONFIGS, **_UTILITY_CONFIGS}

DEFAULT_CONFIG: Final = "release_b"
'''


class ParseTests(unittest.TestCase):
    def test_registry_names_groups_and_builders(self):
        r = C.parse(SOURCE)
        self.assertEqual(r["registry"], "ALL_CONFIGS")
        self.assertEqual(r["default"], "release_b")
        self.assertEqual([c["name"] for c in r["configs"]], ["release_a", "release_b", "release_old", "gt", "util"])
        self.assertNotIn("x", [c["name"] for c in r["configs"]])   # only dicts spread into the registry
        self.assertEqual([g["id"] for g in r["groups"]], ["release", "ground truth", "utility"])
        by = {c["name"]: c for c in r["configs"]}
        self.assertEqual(by["release_a"]["builder"], "release_a_config")
        self.assertEqual(by["release_a"]["module"], "pkg.configs.model.release.model")
        self.assertEqual(by["release_b"]["builder"], "rb")                       # import alias resolved
        self.assertEqual(by["release_b"]["module"], "pkg.configs.model.release.model")
        self.assertIsNone(by["release_a"]["override_registry"])                   # default registry
        self.assertEqual(by["gt"]["override_registry"], "override_registry_gt")
        self.assertEqual(by["util"]["override_registry"], "none")
        self.assertTrue(by["release_old"]["deprecated"])
        self.assertEqual(by["release_old"]["alternative"], "release_a")

    def test_without_a_merged_registry_every_named_dict_counts(self):
        r = C.parse('A_CONFIGS = {"a": f(x)}\nB_CONFIGS = {"b": f(y)}\n')
        self.assertEqual([c["name"] for c in r["configs"]], ["a", "b"])
        self.assertIsNone(r["registry"])


class DiscoverTests(unittest.TestCase):
    def test_file_cache_and_errors(self):
        d = tmpdir()
        p = os.path.join(d, "config_collection.py")
        with open(p, "w", encoding="utf-8") as fh:
            fh.write(SOURCE)
        r = C.discover(p)
        self.assertNotIn("error", r)
        self.assertIs(C.discover(p), r)                                       # cached by mtime + size
        with open(p, "a", encoding="utf-8") as fh:
            fh.write('\nMORE = {**ALL_CONFIGS, **{"z": 1}}\n')
        st = os.stat(p)
        os.utime(p, (st.st_atime, time.time() + 5))
        self.assertIsNot(C.discover(p), r)
        self.assertIn("error", C.discover(os.path.join(d, "missing.py")))
        self.assertIn("error", C.discover(None))
        with open(os.path.join(d, "bad.py"), "w", encoding="utf-8") as fh:
            fh.write("def (:\n")
        self.assertIn("cannot parse", C.discover(os.path.join(d, "bad.py"))["error"])

    def test_path_setting_wins_over_reference(self):
        self.assertEqual(C.collection_path(" /x/cc.py ", "/ref"), "/x/cc.py")
        self.assertEqual(C.collection_path("", "/ref"), os.path.join("/ref", C.DEFAULT_REL))
        self.assertIsNone(C.collection_path("", None))


class LookupTests(unittest.TestCase):
    def test_workspace_inside_the_reference_finds_the_registry_above_it(self):
        ref = Path(tmpdir())
        f = ref / C.DEFAULT_REL
        f.parent.mkdir(parents=True)
        f.write_text(SOURCE, encoding="utf-8")
        ws = ref / "tmp" / "gt_rw"
        ws.mkdir(parents=True)
        tried = C.candidates("", str(ref / "tmp" / "gt_rw"), str(ws))   # a wrong reference path, as on the A6000
        self.assertEqual(tried[0], str(ws / C.DEFAULT_REL))
        self.assertIn(str(f), tried)
        self.assertEqual(next(c for c in tried if os.path.isfile(c)), str(f))
        self.assertEqual(C.candidates("/x/cc.py", None, None)[0], "/x/cc.py")
        self.assertEqual(len(C.candidates("", "/r", None, "/r")), 1)                           # no duplicates


class CatalogTests(unittest.TestCase):
    def test_config_params_get_every_registered_config(self):
        d = tmpdir()
        p = os.path.join(d, "config_collection.py")
        with open(p, "w", encoding="utf-8") as fh:
            fh.write(SOURCE)
        orig = C._settings_get
        C._settings_get = lambda key, default: p if key == "configs.collection_path" else default
        try:
            out = XL.with_configs(None, {"commands": [{"params": [{"kind": "config", "choices": ["a"]},
                                                                  {"kind": "split", "choices": ["TEST"]}]}]})
        finally:
            C._settings_get = orig
        params = out["commands"][0]["params"]
        self.assertEqual(params[0]["choices"], ["release_a", "release_b", "gt", "util"])   # deprecated hidden
        self.assertEqual(params[1]["choices"], ["TEST"])
        self.assertEqual(out["configs"]["source"], "registry")
        self.assertEqual(out["configs"]["default"], "release_b")

    def test_unreadable_registry_falls_back_to_the_script_defaults(self):
        orig = C._settings_get
        C._settings_get = lambda key, default: "/no/such/config_collection.py" if key == "configs.collection_path" else default
        try:
            r = C.for_app(None)
        finally:
            C._settings_get = orig
        self.assertEqual(r["names"], list(C.FALLBACK))
        self.assertEqual(r["source"], "fallback")
        self.assertIn("error", r)


if __name__ == "__main__":
    unittest.main()
