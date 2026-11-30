"""GPU / Linux validation of the GT Research Workspace (one command, one report).

Entry point: ``tools/validate/validate_gpu.py`` (wrapper ``tools/validate/run_validation.sh``); runbook
``docs/runbooks/GPU_VALIDATION.md``.

Modules (all stdlib; torch only inside the probe scripts that run in the model environment):

- ``core``     stage machinery: checks, statuses, time-boxing, failure isolation, Ctrl-C
- ``proc``     subprocess runner (timeout, process group kill, log file, RSS sampling, watch callback)
- ``env``      workspace / reference / PYTHONPATH / integrity / git / ports / HTTP helpers
- ``bundles``  stdlib bundle analyzers (store open, ego consistency, patches, contact sheet, live vs capture)
- ``measured`` W28/W29 measured values -> ``config/hardware.measured.json`` (read by the hardware policy)
- ``report``   report.json / report.md / --bundle-report zip
- ``stages``   S0-S8 (and the final integrity stage)
- ``probes/``  scripts run with the model environment's python (torch, the reference on PYTHONPATH)
"""

SCHEMA = "gtwb.gpu_validation/1"
VERSION = "1.0.0"
