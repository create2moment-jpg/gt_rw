"""Reader `loomy`: a local Loomy folder. Everything that knows Loomy's names lives in this package."""

from __future__ import annotations

from dataclasses import dataclass
from importlib import resources
from typing import Any

from sensor_state.core.spec import LinkConfig, ReaderSpec

from sensor_state_loomy.reader import VERSION, LoomyReader

PLUGIN_API = (1, 1)  # range of the sensor_state plug-in API this package supports


@dataclass(frozen=True)
class Params:
    split: str = "train"  # the usage folder: train, val, test, ...
    catalog_name: str = ""  # name of the dataset in <usage>/dataset/<name>_<usage>_v<N>; empty: the only or any one
    catalog_version: int = 0  # N of that folder; 0: the newest
    label_stream: str = "label_dyo_ground_truth"  # the stream whose labels are the facts (and whose times are the frames)
    task: str = "dyo_ground_truth"  # task name in the recordings' intervals (tells manual from automatic labels)
    dataset_name: str = ""  # empty: "<task>_<split>"
    lake_dir: str = ""  # folder of the data lake when it is not next to the split (a mounted or copied lake); flat or nested by 4 characters
    path_map: str = ""  # OLD=NEW[;OLD=NEW]: stored file paths that start with OLD are read from NEW (the data is mounted elsewhere)


def _factory(data: str, params: Params, link: LinkConfig) -> Any:
    return LoomyReader(data, params.split, link, params.label_stream, params.task, params.dataset_name, params.catalog_name,
                       params.catalog_version, params.lake_dir, params.path_map)


READER = ReaderSpec(
    name="loomy",
    version=VERSION,
    description="Local Loomy folder: Delta/Parquet tables, JSON labels, PCD point clouds (read-only).",
    factory=_factory,
    params=Params,
    plugin_api=PLUGIN_API,
    place_params=("dataset_name", "lake_dir", "path_map"),
    version_params=("split", "catalog_name", "catalog_version"),
)

# Profiles that come with the plug-in (name -> TOML text); sensor_state adds them to its own when it loads this module.
PROFILES = {
    p.name[:-5]: p.read_text(encoding="utf-8")
    for p in resources.files("sensor_state_loomy").joinpath("profiles").iterdir()
    if p.name.endswith(".toml")
}
