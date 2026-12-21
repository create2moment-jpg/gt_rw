"""Golden harness: the real ``python -m gtdebug_capture.run_capture`` end to end, with a stand-in model.

Each scenario runs the CLI in a subprocess. ``golden_boot/sitecustomize.py`` (put on PYTHONPATH) installs the fakes of
fake_reference.py before the program starts, so run_capture runs as ``__main__`` exactly as with ``-m`` (its second
copy, imported by scene_source, too). Per scenario ``<out>/<name>/`` gets the bundle (``bundle/``), ``trace.json`` (the
ordered boundary calls), ``stdout.txt``, ``stderr.txt`` and ``result.json`` (the normalised record the goldens hold).

    python tests/capture/golden_capture.py --out artifacts/golden_run [--scenario NAME ...] [--coverage] [--list]

``--out`` must lie inside the workspace (the capture refuses other output dirs). To regenerate the committed goldens
after a change that is meant to alter the traces:  python tests/capture/golden_capture.py --update-goldens
Pinned for repeatable bundles: run id (``--run_id golden``), the checkpoint file (fixed bytes, one path per ``--out``),
the fake data (seeded by sequence name and frame index). ``tools/dev/bundle_diff.py`` decides bundle equality.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import tempfile
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
WS = HERE.parents[1]
CAPTURE = WS / "adapters" / "capture"
BOOT = HERE / "golden_boot"
GOLDEN_DIR = HERE / "golden"
DEFAULT_OUT = WS / "artifacts" / "golden_capture"
FIXTURES = WS / "artifacts" / "golden_fixtures"
CKPT_BYTES = b"gtdebug golden checkpoint v1\n"
SCENE_BYTES = b"gtdebug golden scene v1\n"
GT_CONFIG = "sparse_detection_temporal_ground_truth_loomy"


@dataclass(frozen=True)
class Scenario:
    """One CLI run: extra arguments after the common ones, env additions, and what it shows."""

    name: str
    doc: str
    args: tuple[str, ...]
    env: dict[str, str] = field(default_factory=dict)
    checkpoint: bool = True  # False: no --checkpoint (--random_weights or a probe)


def _s(name: str, doc: str, *args: str, env: dict[str, str] | None = None, checkpoint: bool = True) -> Scenario:
    return Scenario(name, doc, args, env or {}, checkpoint)


SCENARIOS: tuple[Scenario, ...] = (
    _s(
        "loomy_b1_standard",
        "batch 1, two sequences, level standard",
        "--level",
        "standard",
        "--sequences",
        "2",
        "--max_frames",
        "3",
    ),
    _s(
        "loomy_b1_full",
        "batch 1, two sequences, level full (all hooks, feature maps, V3 grids)",
        "--level",
        "full",
        "--sequences",
        "2",
        "--max_frames",
        "3",
    ),
    _s(
        "loomy_b1_full_xattn_p1",
        "level full, cross-attention weights, one sample point (config overrides)",
        "--level",
        "full",
        "--sequences",
        "1",
        "--max_frames",
        "2",
        "--overrides",
        "fake.compute_weights=True",
        "fake.num_pts=1",
    ),
    _s(
        "loomy_gt_lidar_full",
        "the lidar GT config: no radar, lidar feature maps, level full",
        "--config_name",
        GT_CONFIG,
        "--level",
        "full",
        "--sequences",
        "1",
        "--max_frames",
        "2",
    ),
    _s(
        "loomy_b2_standard",
        "batch 2: two slots side by side, padded dummy frames, recording tails",
        "--batch",
        "2",
        "--level",
        "standard",
        "--sequences",
        "3",
        "--max_frames",
        "3",
    ),
    _s(
        "scene_standard",
        "--source scene (second run_capture copy imported by scene_source)",
        "--source",
        "scene",
        "--scene",
        "{scene}",
        "--level",
        "standard",
        "--max_frames",
        "3",
    ),
    _s(
        "radar_k3_filter",
        "radar scans per sensor 3 and a radar point filter",
        "--level",
        "standard",
        "--sequences",
        "1",
        "--max_frames",
        "2",
        "--radar-frames-per-sensor",
        "3",
        "--radar-point-filter",
        "rcs < -10",
    ),
    _s(
        "head_inputs",
        "--save-head-inputs (pre-hook on the fusion head, .pt per frame)",
        "--level",
        "standard",
        "--sequences",
        "1",
        "--max_frames",
        "2",
        "--save-head-inputs",
    ),
    _s(
        "ctrl_c",
        "Ctrl-C (SIGINT) after two batches: the bundle is finalized as stopped by the user",
        "--level",
        "standard",
        "--sequences",
        "2",
        "--max_frames",
        "4",
        "--overrides",
        "fake.interrupt_after=2",
    ),
    _s(
        "radar_filter_error",
        "a radar filter rule on a column the radar tensor lacks: clean stop at the first frame",
        "--level",
        "standard",
        "--sequences",
        "1",
        "--max_frames",
        "2",
        "--radar-point-filter",
        "bogus_column > 1",
    ),
    _s(
        "print_eval_batch",
        "--print-eval-batch: config only, prints the eval batch size, no model",
        "--print-eval-batch",
        checkpoint=False,
    ),
    _s(
        "random_weights_minimal",
        "--random_weights at level minimal (no checkpoint, rank < standard branches)",
        "--random_weights",
        "--level",
        "minimal",
        "--sequences",
        "1",
        "--max_frames",
        "2",
        checkpoint=False,
    ),
    _s(
        "recorder_standard",
        "the flight recorder (schema 1.4) at level standard",
        "--level",
        "standard",
        "--sequences",
        "2",
        "--max_frames",
        "4",
        "--recorder",
        "--recorder-pre",
        "1",
        "--recorder-post",
        "1",
    ),
)
BY_NAME = {s.name: s for s in SCENARIOS}


# ---- running --------------------------------------------------------------------------------------------------------
def fixtures(root: Path) -> tuple[Path, Path]:
    """The pinned checkpoint and scene files (fixed bytes, one fixed path so manifests of any ``--out`` agree)."""
    d = FIXTURES
    d.mkdir(parents=True, exist_ok=True)
    ckpt, scene = d / "model.ckpt", d / "golden_scene.scene"
    for f, data in ((ckpt, CKPT_BYTES), (scene, SCENE_BYTES)):
        if not f.is_file() or f.read_bytes() != data:
            f.write_bytes(data)
    return ckpt, scene


def reference_dir() -> Path:
    """An existing dir outside the workspace that stands for the read-only reference (never written to)."""
    d = Path(tempfile.gettempdir()) / "gtdebug_golden_reference"
    d.mkdir(parents=True, exist_ok=True)
    return d


def command(sc: Scenario, bundle: Path, ckpt: Path, scene: Path) -> list[str]:
    """The CLI arguments: the pins first, then the scenario's own."""
    common = ["--run_id", "golden", "--device", "cpu", "--out", str(bundle), "--no-images"]
    if sc.checkpoint:
        common += ["--checkpoint", str(ckpt)]
    extra = [a.replace("{scene}", str(scene)) for a in sc.args]
    return [sys.executable, "-B", "-m", "gtdebug_capture.run_capture", *common, *extra]


def environment(extra: dict[str, str], trace: Path, coverage: Path | None) -> dict[str, str]:
    env = {k: v for k, v in os.environ.items() if not k.startswith(("GTDEBUG_", "INTROSPECTION_", "PYTHONPATH"))}
    env.update(
        {
            "GTDEBUG_GOLDEN": "1",
            "GTDEBUG_GOLDEN_TRACE": str(trace),
            "PYTHONDONTWRITEBYTECODE": "1",
            "GTDEBUG_REFERENCE_PATH": str(reference_dir()),
            "PYTHONIOENCODING": "utf-8",
            "PYTHONPATH": os.pathsep.join([str(BOOT), str(CAPTURE)]),
        }
    )
    if coverage is not None:
        env["GTDEBUG_GOLDEN_COVERAGE"] = str(coverage)
    env.update(extra)
    return env


def run_scenario(sc: Scenario, root: Path, *, coverage: bool = False, timeout: float = 120.0) -> Path:
    """Run one scenario under ``root/<name>/``; returns that directory (result.json is written)."""
    root = root.resolve()
    ckpt, scene = fixtures(root)
    d = root / sc.name
    if d.exists():
        import shutil

        shutil.rmtree(d)
    d.mkdir(parents=True)
    cmd = command(sc, d / "bundle", ckpt, scene)
    cov = d / "coverage.json" if coverage else None
    proc = subprocess.run(
        cmd,
        cwd=d,
        env=environment(sc.env, d / "trace.json", cov),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=timeout,
    )
    (d / "stdout.txt").write_text(proc.stdout, encoding="utf-8")
    (d / "stderr.txt").write_text(proc.stderr, encoding="utf-8")
    trace = json.loads((d / "trace.json").read_text(encoding="utf-8")) if (d / "trace.json").is_file() else []
    result = {
        "scenario": sc.name,
        "args": cmd[4:],
        "exit": exit_record(proc.returncode, proc.stderr),
        "stdout_lines": key_lines(proc.stdout, ("[summary]", "bundle written", "GTDEBUG_EVAL_BATCH")),
        "stderr_lines": key_lines(proc.stderr, ("WARNING", "ERROR")),
        "events": trace,
    }
    (d / "result.json").write_text(json.dumps(normalise(result, root, d), indent=1) + "\n", encoding="utf-8")
    return d


def exit_record(code: int, stderr: str) -> dict[str, Any]:
    """Exit code, with a Ctrl-C ending (platform dependent code) as ``interrupted`` and the last stderr line of a failure."""
    last = next((ln for ln in reversed(stderr.strip().splitlines()) if ln.strip()), "")
    if "KeyboardInterrupt" in last:
        return {"code": "interrupted", "message": "KeyboardInterrupt"}
    return {"code": code, "message": last if code else ""}


def key_lines(text: str, prefixes: Sequence[str]) -> list[str]:
    """Output lines that carry results (counts, messages); timing is cut out."""
    out = []
    for ln in text.splitlines():
        body = re.sub(r"^\[capture [^\]]*\] ", "", ln)
        if body.startswith(tuple(prefixes)):
            out.append(re.sub(r"wall [\d.]+ s", "wall <t> s", body))
    return out


def normalise(obj: Any, root: Path, scenario_dir: Path) -> Any:
    """Make paths identical on every machine: the out root, the workspace and the fake reference."""
    subs = [
        (_slash(scenario_dir), "<SCENARIO>"),
        (_slash(root), "<OUT>"),
        (_slash(WS), "<WS>"),
        (_slash(reference_dir()), "<REF>"),
    ]
    subs += [(_slash(p.resolve()), t) for p, t in ((scenario_dir, "<SCENARIO>"), (root, "<OUT>"), (WS, "<WS>"))]
    subs.sort(key=lambda x: -len(x[0]))

    def fix(v: Any) -> Any:
        if isinstance(v, str):
            s = _slash(v)
            for a, b in subs:
                s = s.replace(a, b)
            s = re.sub(r"^(<[A-Z]+>/\S*?)\.exe\b", r"\1", s)
            return re.sub(r"^\S*python[\d.]*(\.exe)? ", "python ", s)
        if isinstance(v, list):
            return [fix(x) for x in v]
        if isinstance(v, dict):
            return {k: fix(x) for k, x in v.items()}
        return v

    return fix(obj)


def _slash(p: Path | str) -> str:
    return str(p).replace("\\", "/")


def run_many(names: Sequence[str], root: Path, *, coverage: bool = False, workers: int = 4) -> dict[str, Path]:
    """Run several scenarios side by side (they share nothing but the read-only fixtures)."""
    fixtures(root.resolve())
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futs = {n: pool.submit(run_scenario, BY_NAME[n], root, coverage=coverage) for n in names}
        return {n: f.result() for n, f in futs.items()}


def golden_path(name: str) -> Path:
    return GOLDEN_DIR / f"{name}.json"


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT, help="run folder, inside the workspace")
    ap.add_argument("--scenario", action="append", help="scenario name (repeatable; default: all)")
    ap.add_argument("--list", action="store_true", help="list the scenarios and exit")
    ap.add_argument("--coverage", action="store_true", help="count the lines of run_capture.main and hooks.py that ran")
    ap.add_argument(
        "--update-goldens",
        action="store_true",
        help="run every scenario and overwrite tests/capture/golden/*.json (on purpose, then review the diff)",
    )
    a = ap.parse_args(argv)
    if a.list:
        for s in SCENARIOS:
            print(f"{s.name:28s} {s.doc}")
        return 0
    names = a.scenario or [s.name for s in SCENARIOS]
    unknown = [n for n in names if n not in BY_NAME]
    if unknown:
        ap.error(f"unknown scenario(s) {unknown}; --list shows them")
    out = a.out if not a.update_goldens else DEFAULT_OUT
    dirs = run_many(names, out, coverage=a.coverage)
    for n, d in dirs.items():
        res = json.loads((d / "result.json").read_text(encoding="utf-8"))
        print(f"{n:28s} exit {res['exit']['code']}  events {len(res['events'])}  {d}")
        if a.update_goldens:
            GOLDEN_DIR.mkdir(exist_ok=True)
            golden_path(n).write_text((d / "result.json").read_text(encoding="utf-8"), encoding="utf-8")
            print(f"  golden written: {golden_path(n)}")
    if a.coverage:
        import golden_coverage

        files = [d / "coverage.json" for d in dirs.values() if (d / "coverage.json").is_file()]
        for label, c in golden_coverage.summarise(files, CAPTURE).items():
            print(f"coverage {label}: {c['ran']}/{c['lines']} lines ({100.0 * c['ran'] / max(1, c['lines']):.1f} %)")
    return 0


if __name__ == "__main__":
    sys.path.insert(0, str(HERE))
    sys.exit(main())
