"""Host-side profiling of the capture (level L0). Imported only when the profiling mode is not off
(``gtdebug_capture.perf_gate``). Measuring only: the analysis and the report are ``perfkit`` (a stdlib leaf).

Imports no ``xtorch*`` / ``xcontract*`` / ``gtdebug_backend``; torch is looked up in ``sys.modules`` when present
(tests/capture/test_perf_isolation.py).
"""
