"""Repeated --overrides must accumulate (the validator passes the owner's overrides, e.g.
loomy_data_config.use_local_dataset=False, plus check-specific ones; the last flag must not drop the first)."""
import unittest

from gtdebug_capture import run_capture


class OverridesAccumulateTests(unittest.TestCase):
    def test_repeated_flags_accumulate_in_order(self):
        a = run_capture.parse_args(["--checkpoint", "x.ckpt", "--overrides", "loomy_data_config.use_local_dataset=False",
                                    "--overrides", "a.b=True", "c.d=1"])
        self.assertEqual(a.overrides, ["loomy_data_config.use_local_dataset=False", "a.b=True", "c.d=1"])

    def test_default_is_empty_and_not_shared(self):
        run_capture.parse_args(["--checkpoint", "x.ckpt", "--overrides", "k=v"])
        self.assertEqual(run_capture.parse_args(["--checkpoint", "x.ckpt"]).overrides, [])


if __name__ == "__main__":
    unittest.main()
