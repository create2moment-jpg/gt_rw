"""Runs of raw recordings (capture source scene, decision 0005): the manifest says source.data.gt is false, so the
backend reports no precision / recall and no ground truth instead of counting every detection as a false positive."""
from __future__ import annotations

import unittest

from gtdebug_backend.analysis import params_from_query
from gtdebug_backend.explain.common import NO_GT_LABEL, declares_no_gt, run_has_gt
from gtdebug_backend.store import Store
from gtdebug_backend.summary import run_summary
from helpers import synth_runs


class DeclaresNoGt(unittest.TestCase):
    def test_manifest_forms(self):
        self.assertTrue(declares_no_gt({"source": {"data": {"kind": "scene", "gt": False}}}))
        self.assertTrue(declares_no_gt({"synthetic": {"no_gt": True}}))
        self.assertFalse(declares_no_gt({"source": {"data": {"kind": "scene", "gt": True}}}))
        self.assertFalse(declares_no_gt({"source": {"data": {"kind": "dataset"}}}))   # gt not stated: not declared
        self.assertFalse(declares_no_gt({"source": {"data": "x"}}))
        self.assertFalse(declares_no_gt({}))


class SummaryOfARecording(unittest.TestCase):
    def test_summary_has_no_precision_or_recall_for_a_recording(self):
        run = Store(synth_runs()["runs_dir"]).get("synth_a")
        p = params_from_query({})
        base = run_summary(run, p)
        self.assertTrue(base["has_gt"])
        self.assertIsNone(base["no_gt_label"])
        self.assertIsNotNone(base["totals"]["precision"])
        other = Store(synth_runs()["runs_dir"]).get("synth_a")   # its own caches: the answer above is not reused
        other.manifest.setdefault("source", {})["data"] = {"kind": "scene", "gt": False}
        self.assertFalse(run_has_gt(other))
        s = run_summary(other, p)
        self.assertFalse(s["has_gt"])
        self.assertEqual(s["no_gt_label"], NO_GT_LABEL)
        self.assertIsNone(s["totals"]["precision"])
        self.assertIsNone(s["totals"]["recall"])
        self.assertTrue(all(r["precision"] is None and r["recall"] is None for r in s["per_class"]))
        # nothing about matching is claimed: no TP / FP / FN, no calibration, no hypotheses, no worst frames
        self.assertTrue(all(r["tp"] is None and r["fp"] is None and r["fn"] is None for r in s["per_class"]))
        self.assertEqual((s["totals"]["tp"], s["totals"]["fp"], s["totals"]["fn"], s["totals"]["fp_unexplained"]),
                         (None, None, None, None))
        self.assertEqual(s["totals"]["detections"], base["totals"]["tp"] + base["totals"]["fp"])
        self.assertEqual(sum(r["detections"] for r in s["per_class"]), s["totals"]["detections"])
        self.assertTrue(all(b["precision"] is None for b in s["calibration"]))
        self.assertTrue(any(b["count"] for b in s["calibration"]))      # the score histogram itself stays
        self.assertEqual((s["fp_hypotheses"], s["worst_frames"], s["unavailable_hypotheses"]), ({}, [], []))

    def test_studies_that_need_gt_see_a_recording_as_having_none(self):
        from gtdebug_backend.studies.context import RunContext

        runs_dir = synth_runs()["runs_dir"]
        plain = RunContext(Store(runs_dir).get("synth_a"), workers=1)
        self.assertTrue(plain.check("gt")[0])
        rec = Store(runs_dir).get("synth_a")
        rec.manifest.setdefault("source", {})["data"] = {"kind": "scene", "gt": False}
        self.assertFalse(RunContext(rec, workers=1).check("gt")[0])
        both = RunContext(Store(runs_dir).get("synth_a"), run_b=rec, workers=1)
        ok, why = both.check("gt")
        self.assertFalse(ok)
        self.assertIn("run B has no ground truth", why)


if __name__ == "__main__":
    unittest.main()
