"""Reader `loomy`: a local Loomy folder. Everything that knows Loomy's names lives in this package."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from sensor_state.core.spec import LinkConfig, ReaderSpec
from sensor_state.readers.loomy.reader import VERSION, LoomyReader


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
