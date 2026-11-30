"""Training timeline (W27): probe bundles of one training run as a learning curve of the detector.

A *training run* is the set of probe bundles that share ``manifest.training.training_run_id`` (written by the
capture adapter's training probe, ``adapters/capture/gtdebug_capture/probe``). Each probe bundle is a normal run of
the store (it opens in every tab); this package lines them up on the training step axis.

Modules:
  discovery  training runs from ``<runs>/_trainprobe/<id>/index.json`` (preferred) or from manifests with a
             ``training`` block (fallback, e.g. bundles copied without their index)
  aggregate  per-step summary: counts, precision / recall, per-class recall, FP / FN, box error, slot usage,
             per-sensor contribution shares; one pass over all probe frames, cached
  objects    per-object evolution across steps (GT tracks aligned by id; FPs aligned by world position into
             "FP sites"), classifications (learned early / late, never, flicker, forgotten) and events
             ("learned at step", "FP appeared / disappeared")
  diff       two steps compared (metric deltas, newly learned / lost objects, FP sites gained / removed) and the
             W21 trace diff of one object between the two probe bundles (``explain.diff.trace_diff``, imported)
"""
