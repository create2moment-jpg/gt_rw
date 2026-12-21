"""Source kinds of the reference integration (read by ``resources.sources.make_source``): ``SOURCE_KINDS[kind](name, cfg)``."""
from __future__ import annotations

from typing import Any

from gtdebug_backend.resources.sources import RemoteSourceStub


class LoomyRuntimeStub(RemoteSourceStub):
    def needs(self) -> list[str]:
        return ["the Loomy runtime lives in the model environment (pyarrow, deltalake, azure SDKs; decision 0001): run "
                "adapters/capture (run_capture / --no-model) there; its bundles land in the cache's bundles namespace"]


SOURCE_KINDS: dict[str, Any] = {"loomy_runtime": LoomyRuntimeStub}

# Declared properties read by the kernel through ``gtdebug_backend.plugins.source_props`` (never imported from here).
SENSOR_TIMING_KEY = "loomy"                      # frame key with stream_dt_ms / radar_stream / datums
REGENERABLE_SOURCE_KINDS = ("loomy_direct",)     # bundles rebuilt from their source
PREPROCESSED_EGO_KIND = "loomy"                  # runs with preprocessed (relative, possibly subsampled) ego
