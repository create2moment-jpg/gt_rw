"""Reader `loomy`: a local Loomy folder. Everything that knows Loomy's names lives in this package."""

from __future__ import annotations

from dataclasses import dataclass
from importlib import resources
from typing import Any

from sensor_state.core.spec import LinkConfig, ReaderSpec
from sensor_state_loomy.reader import VERSION, LoomyReader


@dataclass(frozen=True)
class Params:
    split: str = "train"


def _factory(data: str, params: Params, link: LinkConfig) -> Any:
    return LoomyReader(data, params.split, link)


READER = ReaderSpec(
    name="loomy",
    version=VERSION,
    description="Local Loomy folder: Delta/Parquet tables, JSON labels, PCD point clouds (read-only).",
    factory=_factory,
    params=Params,
)

# Profiles that come with the plug-in (name -> TOML text); sensor_state adds them to its own when it loads this module.
PROFILES = {
    p.name[:-5]: p.read_text(encoding="utf-8")
    for p in resources.files("sensor_state_loomy").joinpath("profiles").iterdir()
    if p.name.endswith(".toml")
}
