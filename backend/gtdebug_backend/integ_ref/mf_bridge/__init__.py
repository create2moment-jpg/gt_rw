"""Model Forensic bridge (decision 0010): download an Azure ML run's checkpoint and composed config with the user's own
Model Forensic (MF) tool, as a separate process, and hand the files to Run Control.

An optional add-on, stdlib only: nothing here imports MF (or anything outside this package except the settings registry),
MF is never modified, and without an MF folder the feature is off. Modules: settings.py (declarations), discovery.py (where MF
is, how to run it), runs.py (run ids, the download manifest, path resolution), runner.py (the download job: a subprocess with a
timeout, a size cap and cancel). The routes are integ_ref/mf_bridge_ext.py; the switch is ``mf.enabled``.
"""
