"""Start-up hook of a golden capture subprocess (see tests/capture/golden_capture.py).

Python imports ``sitecustomize`` before the program starts. With ``GTDEBUG_GOLDEN=1`` this installs the fake torch /
omegaconf / reference modules and the trace writer, then returns: ``python -m gtdebug_capture.run_capture`` runs
unchanged (as ``__main__``, with its second copy imported by scene_source). Without the variable it does nothing.
"""

import os
import sys

if os.environ.get("GTDEBUG_GOLDEN") == "1":
    _here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # tests/capture
    if _here not in sys.path:
        sys.path.append(_here)
    import fake_reference
    import fake_trace

    fake_reference.install()
    fake_trace.install_at_exit()
    if os.environ.get("GTDEBUG_GOLDEN_COVERAGE"):
        import golden_coverage

        golden_coverage.start(os.environ["GTDEBUG_GOLDEN_COVERAGE"])
