"""Live what-if replay (W19): versioned intervention API shared by the model-side server (this package) and the
synthetic engine of the workbench backend (``backend/gtdebug_backend/live``).

Modules (stdlib only unless noted):

- ``protocol``      API version, intervention validation, post-processing (top-k, threshold, memory keep),
                    metric matching vs GT and the baseline/intervened diff. One implementation for both engines.
- ``sessions``      engine-agnostic session store: baseline cache, history, undo, compare, export.
- ``safety``        localhost-only binding, output-root guard, weights-unchanged guard.
- ``server``        stdlib ``http.server`` front-end (``/v1/...`` routes), engine-agnostic.
- ``model_engine``  the real model (torch, imported lazily): head-only replay from cached ``FusionHeadInput``
                    reusing ``gtdebug_capture.explain.attrib``.
- ``run_live_server`` CLI (``python -B -m gtdebug_live.run_live_server``).
"""

LIVE_CODE_VERSION = "0.1.0"
