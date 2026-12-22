"""Sensor state in the workbench (card S4.1, design/SCENE_VIEW.md): the stored facts of every labelled object, shown in the Sensor Player,
and the original dataset as a read-only run.

Optional plug-in (``task.sensor_state``, setting ``sensor_state.enabled``, default off). Route module: ``ext/sensor_state.py``.

Modules (each only imports the ones above it):
  settings    the declaration (enabled, store folder, dataset folder, split, cache size)
  safepath    a path from a manifest -> a file inside the store folder, or a refusal
  catalog     versions of a store: catalog entries, manifests, groups and columns (discovered, never listed here)
  query       filters / sorting / paging as bound parameters against the columns of the manifest (no free SQL)
  state       the store reader: DuckDB over the Parquet files of one version, read-only
  scene       the integration's source of the original data (data module ``scene_source``), opened once
  runs        the original dataset as a run (data module ``runs``, read by the run store)
  service     what the routes answer
  results     runs, match sets and predicted boxes of the store
  metrics     metrics for a selection: request checks, answers (``metrics_run``: the one process, cancel, kept answers; ``metrics_cli``: how the
              module is started; ``metrics_text``: condition or SELECT; ``query_files``: the folder commands/queries)

It does not import the sensor_state module (``modules/README.md``): the only contracts are the files with their manifest and
the module's command line, started as a separate process.
"""
from __future__ import annotations

NAME = "sensor_state"
