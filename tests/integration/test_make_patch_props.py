"""Property tests (hypothesis) for the patch builder's path safety. Skipped where hypothesis is not installed."""
import unittest
from pathlib import PurePosixPath, PureWindowsPath

try:
    from hypothesis import given
    from hypothesis import strategies as st
except ImportError:  # stdlib runner without the dev environment
    raise unittest.SkipTest("hypothesis not installed (uv sync)") from None

import make_patch
from make_patch import ChangeSetError

segment = st.sampled_from(["a", "b", "..", ".", "", "x y", "gt_workbench", "C:", "~"])
target = st.lists(segment, min_size=1, max_size=6).map("/".join) | st.text(max_size=30)


class CleanTargetProperties(unittest.TestCase):
    @given(target, st.booleans(), st.booleans())
    def test_accepted_targets_stay_inside_the_reference(self, raw, leading_slash, backslashes):
        if leading_slash:
            raw = "/" + raw
        if backslashes:
            raw = raw.replace("/", "\\")
        try:
            cleaned = make_patch.clean_target(raw)
        except ChangeSetError:
            return
        p = PurePosixPath(cleaned)
        self.assertFalse(p.is_absolute())
        w = PureWindowsPath(cleaned)  # reference / target on Windows must not jump to another drive or root
        self.assertEqual((w.drive, w.root), ("", ""))
        self.assertNotIn("..", p.parts)
        self.assertNotIn(cleaned, ("", "."))
        self.assertNotIn("\\", cleaned)


if __name__ == "__main__":
    unittest.main()
