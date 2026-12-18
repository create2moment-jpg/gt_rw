import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from gtdebug_capture import run_capture, safety
from gtdebug_capture.safety import SafetyError

WS = Path(__file__).resolve().parents[2]


class PathGuardTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        root = Path(self.tmp.name)
        self.ref = root / "reference"
        self.ws = root / "workspace"
        (self.ref / "src").mkdir(parents=True)
        (self.ws / "artifacts").mkdir(parents=True)

    def tearDown(self):
        self.tmp.cleanup()

    def test_is_inside(self):
        self.assertTrue(safety.is_inside(self.ref / "src" / "x", self.ref))
        self.assertTrue(safety.is_inside(self.ref, self.ref))
        self.assertFalse(safety.is_inside(Path(str(self.ref) + "_sibling"), self.ref))  # prefix is not containment
        self.assertTrue(safety.is_inside(self.ref / "src" / ".." / "src", self.ref))
        if os.name == "nt":
            self.assertTrue(safety.is_inside(str(self.ref / "src").upper(), self.ref))

    def test_refuses_output_inside_reference(self):
        for bad in (self.ref, self.ref / "out", self.ref / "src" / "artifacts" / "runs" / "r1"):
            with self.assertRaises(SafetyError):
                safety.assert_output_allowed(bad, reference=self.ref, workspace_root=self.ws)

    def test_refuses_parent_of_reference_and_outside_workspace(self):
        with self.assertRaises(SafetyError):
            safety.assert_output_allowed(self.ref.parent, reference=self.ref, workspace_root=self.ws)
        with self.assertRaises(SafetyError):
            safety.assert_output_allowed(Path(self.tmp.name) / "elsewhere", reference=self.ref, workspace_root=self.ws)

    def test_accepts_workspace_run_dir(self):
        out = self.ws / "artifacts" / "runs" / "r1"
        self.assertEqual(safety.assert_output_allowed(out, reference=self.ref, workspace_root=self.ws), out)

    def test_pythonpath_roots(self):
        with self.assertRaises(SafetyError):
            safety.assert_not_inside_any(self.ref / "src" / "x", [str(self.ref / "src")])
        safety.assert_not_inside_any(self.ws / "x", [str(self.ref / "src"), ""])

    def test_isolated_environment_all_under_run(self):
        run = self.ws / "artifacts" / "runs" / "r1"
        env = safety.isolated_environment(run)
        for key in ("TMPDIR", "TORCH_HOME", "MPLCONFIGDIR", "HF_HOME", "TRITON_CACHE_DIR", "PYTHONPYCACHEPREFIX"):
            self.assertTrue(safety.is_inside(env[key], run), key)
        self.assertEqual(env["PYTHONDONTWRITEBYTECODE"], "1")
        tr = safety.tracer_environment(run, "+x")
        self.assertTrue(safety.is_inside(tr["INTROSPECTION_OUTPUT_DIR"], run))
        self.assertEqual(tr["INTROSPECTION_TAGS"], "+x")

    def test_apply_isolation_in_subprocess(self):
        run = self.ws / "artifacts" / "runs" / "r1"
        code = (
            "import sys, os, json, tempfile; sys.path.insert(0, sys.argv[1]);"
            "from gtdebug_capture import safety;"
            "env = safety.apply_isolation(sys.argv[2], reference=sys.argv[3], workspace_root=sys.argv[4]);"
            "print(json.dumps({'bc': sys.dont_write_bytecode, 'tmp': tempfile.gettempdir(),"
            " 'torch_home': os.environ['TORCH_HOME'], 'pdwb': os.environ['PYTHONDONTWRITEBYTECODE']}))"
        )
        r = subprocess.run([sys.executable, "-I", "-B", "-c", code, str(WS / "adapters" / "capture"), str(run),
                            str(self.ref), str(self.ws)], capture_output=True, text=True, cwd=str(self.ws))
        self.assertEqual(r.returncode, 0, r.stderr)
        out = json.loads(r.stdout)
        self.assertTrue(out["bc"])
        self.assertTrue(safety.is_inside(out["tmp"], run))
        self.assertTrue(safety.is_inside(out["torch_home"], run))
        self.assertEqual(out["pdwb"], "1")
        self.assertTrue((run / "_env" / "tmp").is_dir())
        self.assertEqual(list(self.ref.rglob("*")), [self.ref / "src"])  # nothing written into the fake reference

    def test_apply_isolation_refuses_reference(self):
        code = (
            "import sys; sys.path.insert(0, sys.argv[1]);"
            "from gtdebug_capture import safety;"
            "safety.apply_isolation(sys.argv[2], reference=sys.argv[3], workspace_root=sys.argv[4])"
        )
        bad = self.ref / "runs" / "r1"
        r = subprocess.run([sys.executable, "-I", "-B", "-c", code, str(WS / "adapters" / "capture"), str(bad),
                            str(self.ref), str(self.ws)], capture_output=True, text=True, cwd=str(self.ws))
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("SafetyError", r.stderr)
        self.assertFalse(bad.exists())

    def test_cwd_inside_reference_refused(self):
        old = Path.cwd()
        try:
            os.chdir(self.ref / "src")
            with self.assertRaises(SafetyError):
                safety.assert_cwd_outside_reference(self.ref)
        finally:
            os.chdir(old)


class IntegratedLayoutTests(unittest.TestCase):
    """The package as delivered into <project>/gt_workbench/ by the integration patch."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        root = Path(self.tmp.name)
        self.project = root / "project"
        self.pkg = self.project / "gt_workbench" / "gtdebug_capture"
        self.pkg.mkdir(parents=True)
        (self.pkg / "safety.py").write_text("", encoding="utf-8")
        self.out = root / "gtdebug_runs"
        self.old_env = os.environ.pop(safety.OUTPUT_ROOT_ENV_VAR, None)

    def tearDown(self):
        os.environ.pop(safety.OUTPUT_ROOT_ENV_VAR, None)
        if self.old_env is not None:
            os.environ[safety.OUTPUT_ROOT_ENV_VAR] = self.old_env
        self.tmp.cleanup()

    def config(self, out: str) -> None:
        (self.project / "gt_workbench" / "gtdebug.toml").write_text(
            f"[project]\nroot = '..'\n[output]\nroot = '{out}'\n", encoding="utf-8")

    def test_integrated_layout_protects_the_project(self):
        self.config(self.out.as_posix())
        layout = safety.resolve_layout(self.pkg / "safety.py")
        self.assertEqual(layout.mode, "integrated")
        self.assertEqual(layout.reference, self.project.resolve())
        self.assertEqual(layout.output_root, self.out.resolve())
        self.assertIsNone(layout.config_root)
        run = layout.output_root / "artifacts" / "runs" / "x"
        safety.assert_output_allowed(run, reference=layout.reference, workspace_root=layout.output_root)
        with self.assertRaises(SafetyError):
            safety.assert_output_allowed(self.project / "runs", reference=layout.reference,
                                         workspace_root=layout.output_root)

    def test_output_root_inside_project_or_relative_is_refused(self):
        for bad in ((self.project / "runs").as_posix(), "relative/runs", ""):
            self.config(bad)
            with self.assertRaises(SafetyError):
                safety.resolve_layout(self.pkg / "safety.py")

    def test_env_var_overrides_output_root(self):
        self.config((self.project / "inside").as_posix())
        os.environ[safety.OUTPUT_ROOT_ENV_VAR] = str(self.out)
        self.assertEqual(safety.resolve_layout(self.pkg / "safety.py").output_root, self.out.resolve())

    def test_workspace_mode_is_found_first_in_the_workspace(self):
        layout = safety.resolve_layout()
        self.assertEqual((layout.mode, layout.output_root, layout.config_root), ("workspace", WS, WS))


class RealConfigTests(unittest.TestCase):
    """Uses the real config/reference_project.toml; performs no writes."""

    def test_workspace_and_reference_from_config(self):
        ws = safety.find_workspace_root()
        self.assertEqual(ws, WS)
        try:
            ref = safety.reference_path(ws)
        except SafetyError as exc:
            self.skipTest(f"reference not configured on this machine: {exc}")
        cfg = safety.load_reference_config(ws)
        configured = str((cfg.get("reference") or {}).get("path") or "")
        # the configured path wins where it exists; otherwise $GTDEBUG_REFERENCE_PATH (e.g. WSL / Linux)
        expected = Path(configured) if configured and Path(configured).exists() else Path(os.environ["GTDEBUG_REFERENCE_PATH"])
        self.assertEqual(ref, expected)
        with self.assertRaises(SafetyError):
            safety.assert_output_allowed(ref / "artifacts" / "runs" / "x", reference=ref, workspace_root=ws)
        safety.assert_output_allowed(ws / "artifacts" / "runs" / "x", reference=ref, workspace_root=ws)

    def test_baseline_hash_matches_meta(self):
        metas = sorted((WS / "integrity" / "manifests").glob("*.meta.json"))
        if not metas:
            self.skipTest("no baseline meta")
        expected = json.loads(metas[-1].read_text(encoding="utf-8"))["manifest_sha256"]
        self.assertEqual(run_capture.latest_baseline_manifest_sha256(WS), expected)


class RunCaptureHelperTests(unittest.TestCase):
    def test_defaults_avoid_local_geometry(self):
        a = run_capture.parse_args(["--checkpoint", "x.ckpt"])
        self.assertEqual(a.config_name, "sparse_detection_temporal_1v5r_loomy_trifocal")
        self.assertEqual(a.environment, "none")
        self.assertEqual(a.run_mode, "long")
        self.assertFalse(a.allow_local_geometry)
        self.assertFalse(a.allow_partial_checkpoint)
        self.assertTrue(run_capture.parse_args(["--allow-partial-checkpoint"]).allow_partial_checkpoint)

    def test_attention_modes_and_tags(self):
        run = Path("/tmp/run")
        a = run_capture.parse_args(["--level", "standard"])
        self.assertEqual(run_capture.attention_mode(a), "off")
        self.assertEqual(run_capture.tracer_env_for(a, run), {})
        a = run_capture.parse_args(["--level", "detailed"])
        self.assertEqual(run_capture.tracer_env_for(a, run)["INTROSPECTION_TAGS"], run_capture.ATTENTION_ONLY_TAG)
        a = run_capture.parse_args(["--level", "detailed", "--attention", "trace"])
        self.assertEqual(run_capture.tracer_env_for(a, run)["INTROSPECTION_TAGS"], "+no_tags,tracking,attention")

    def test_sanitize_seq_id(self):
        taken = set()
        self.assertEqual(run_capture.sanitize_seq_id("CAS-CC02/2026 05:20", taken), "CAS-CC02_2026_05_20")
        self.assertEqual(run_capture.sanitize_seq_id("CAS-CC02/2026 05:20", taken), "CAS-CC02_2026_05_20_2")
        self.assertEqual(run_capture.sanitize_seq_id("..", taken), "seq")

    def test_sha256_file(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "f"
            p.write_bytes(b"abc")
            self.assertEqual(run_capture.sha256_file(p),
                             "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad")

    def test_no_torch_imported(self):
        # fresh interpreter: other tests in this process may legitimately have imported numpy already
        import subprocess
        code = ("import sys; sys.path.insert(0, sys.argv[1]); "
                "import gtdebug_capture.convert, gtdebug_capture.equivalence, gtdebug_capture.hooks; "
                "print(sorted(m for m in ('torch', 'numpy') if m in sys.modules))")
        out = subprocess.run([sys.executable, "-I", "-B", "-c", code, str(WS / "adapters" / "capture")],
                             capture_output=True, text=True, check=True).stdout.strip()
        self.assertEqual(out, "[]")


if __name__ == "__main__":
    unittest.main()
