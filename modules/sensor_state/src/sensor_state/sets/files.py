"""Where sets live: packaged files and ``<store>/sets/NAME.toml``. Reading never writes; ``new_set`` writes one new file."""

from __future__ import annotations

from dataclasses import dataclass
from importlib import resources
from typing import Literal

from pyarrow import fs as pafs

from sensor_state.sets.model import SensorSet, SetError, UnknownSet, check_name, parse_set
from sensor_state.store.location import Location

Origin = Literal["packaged", "store"]
SETS_DIR = "sets"


@dataclass(frozen=True)
class LoadedSet:
    set: SensorSet
    origin: Origin


def packaged_names() -> list[str]:
    folder = resources.files("sensor_state.config").joinpath("sensor_sets")
    return sorted(p.name[:-5] for p in folder.iterdir() if p.name.endswith(".toml"))


def _packaged(name: str) -> SensorSet:
    path = resources.files("sensor_state.config").joinpath("sensor_sets", f"{name}.toml")
    return parse_set(path.read_text(encoding="utf-8"), name)


def _store_path(loc: Location, name: str) -> str:
    return loc.path(SETS_DIR, f"{check_name(name)}.toml")


def read_set_file(loc: Location, name: str) -> bytes | None:
    """The file of the store's own set, or None. A results folder also uses the sets of its base; a set of its own wins."""
    return next((x.read_bytes(_store_path(x, name)) for x in (loc.own, *loc.links) if x.is_file(_store_path(x, name))), None)


def store_names(loc: Location | None) -> list[str]:
    """Names of the set files in the store (every ``*.toml`` of ``sets/``; an unusable file name is not listed)."""
    if loc is None:
        return []
    infos = [i for x in (loc.own, *loc.links) for i in x.fs.get_file_info(pafs.FileSelector(x.path(SETS_DIR), allow_not_found=True))]
    names = {i.base_name[:-5] for i in infos if i.type == pafs.FileType.File and i.base_name.endswith(".toml")}
    out = []
    for n in names:
        try:
            out.append(check_name(n))
        except SetError:
            continue
    return sorted(out)


def load_set(name: str, loc: Location | None = None) -> LoadedSet:
    """A packaged set, or the store's own set of that name. Packaged names are reserved: a store file of the same name is not used."""
    check_name(name)
    if name in packaged_names():
        return LoadedSet(_packaged(name), "packaged")
    data = read_set_file(loc, name) if loc is not None else None
    if data is not None:
        return LoadedSet(parse_set(data.decode("utf-8", errors="replace"), name), "store")
    known = [*packaged_names(), *store_names(loc)]
    raise UnknownSet(f"there is no sensor set '{name}'; known: {', '.join(known)}")


def list_sets(loc: Location | None) -> tuple[list[LoadedSet], list[dict[str, str]]]:
    """Every usable set (packaged first) and the files that cannot be used, with the reason."""
    good = [LoadedSet(_packaged(n), "packaged") for n in packaged_names()]
    bad: list[dict[str, str]] = []
    for n in store_names(loc):
        if n in packaged_names():
            bad.append({"name": n, "problem": "the name belongs to a packaged set; the file is not used"})
            continue
        try:
            good.append(load_set(n, loc))
        except SetError as exc:
            bad.append({"name": n, "problem": str(exc)})
    return good, bad


def new_set(loc: Location, base: str, name: str, description: str = "") -> LoadedSet:
    """Copy set ``base`` to ``<store>/sets/NAME.toml`` so that it can be edited by hand. An existing file or a packaged
    name is refused; nothing is overwritten."""
    check_name(name)
    if name in packaged_names() or name in store_names(loc):
        raise SetError(f"a sensor set '{name}' exists already; choose another name (a set file is never overwritten)")
    src = load_set(base, loc).set
    copy = SensorSet(name=name, cameras=src.cameras, radars=src.radars, lidar=src.lidar, camera_range_m=src.camera_range_m,
                     radar_max_age_ms=src.radar_max_age_ms, thresholds=src.thresholds,
                     description=description or f"copy of {base}")
    parse_set(copy.to_toml(), name)  # what is written can be read again
    loc.put_small(_store_path(loc, name), copy.to_toml().encode("utf-8"))
    return LoadedSet(copy, "store")


def check_same_set(loc: Location, name: str, data: bytes, run_id: str) -> None:
    """Refuse a set file of another store when this one (or its base) has another set of that name: the runs that use it would change."""
    here = read_set_file(loc, name)
    if here is not None and here != data and parse_set(here.decode("utf-8", errors="replace"), name).fingerprint != parse_set(data.decode("utf-8", errors="replace"), name).fingerprint:
        raise SetError(f"this results folder, or its base, has another sensor set '{name}', and its runs must not change: give the set a new name in the "
                       f"store the run comes from (sets new --from {name} --name NEW, then sets assign --run {run_id} --set NEW) and take the run again")


def put_set_file(loc: Location, name: str, data: bytes) -> None:
    """Take a set file of another store into this one, unless there is one of that name (see :func:`check_same_set`)."""
    if read_set_file(loc, name) is None:
        loc.put_small(_store_path(loc, name), data)
