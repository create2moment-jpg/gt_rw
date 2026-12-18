"""Shared constants and the fake benchmark environment of tests/modelbench."""
from dataclasses import dataclass
from pathlib import Path

from gtdebug_backend.modelbench.gtdata import load_gt, open_bundle
from helpers import BundleBuilder, det, gt

WS = Path(__file__).resolve().parents[2]
SHIPPED = WS / "config" / "modelbench"
WATCHED = ("pkg/labels.py", "pkg/metrics/detection_metric.py")
GT_CONFIG = "sparse_detection_temporal_ground_truth_loomy"


@dataclass
class BenchEnv:
    """A fake reference, a private config directory and private result / run directories."""

    reference: Path
    config: Path
    results: Path
    runs: Path

    def cli(self, *args: str) -> int:
        from gtdebug_backend.modelbench.cli import main

        return main(["--config-dir", str(self.config), "--results-dir", str(self.results),
                     "--runs-dir", str(self.runs), "--reference", str(self.reference), *args])

    def reference_snapshot(self) -> dict:
        return {p.relative_to(self.reference).as_posix(): p.read_bytes() if p.is_file() else None
                for p in sorted(self.reference.rglob("*"))}


def make_bundle(env, run_id="gt_run", gts=None, frames=2, source=None, model=None, extra=None, dets=None):
    """Write a small bundle under env.runs and load its ground truth."""
    b = BundleBuilder(str(env.runs), run_id)
    for i in range(frames):
        b.add_frame("s1", i, [gt(0, 0, 10.0, 0.0), gt(1, 2, 20.0, 3.0)] if gts is None else gts,
                    [det(0, 0, 0, 0.9, 10.0, 0.0)] if dets is None else dets, extra=extra)
    manifest = b.manifest()
    manifest["source"].update({"config_name": GT_CONFIG, "task_id": "sparse_detection", "split": "TEST",
                               "split_shas": ["abc1234"], **(source or {})})
    manifest["model"].update(model or {})
    b.manifest_overrides = {"source": manifest["source"], "model": manifest["model"]}
    b.write()
    return load_gt(open_bundle(run_id, str(env.runs)))
