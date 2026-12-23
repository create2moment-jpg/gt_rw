"""Under which names the finished objects of a recording are looked up (DR-39).

An object is named by what its facts were made from: the group, its settings and the content of the recording. Reader settings that only say
WHERE the data is (``ReaderSpec.place_params``) or WHICH version of it (``ReaderSpec.version_params``) are not part of the name, because
``content_fingerprint`` of the reader covers all that the facts read. So a new version of a dataset computes only what really changed.

Stores made before had these settings in the name. Their objects stay as they are: the old name is looked up too, and what was found is
noted in one small file per recording (``names/``), new name -> old name, and in a second one to which content the old names belong: when the
old fingerprint is the same but the content is not (lidar position or image times corrected in place), they are not used. A note is only a
help: one that cannot be read or written costs computing or looking again, never the recording. A reader without such settings has one name only, the old one.
"""

from __future__ import annotations

import contextlib
import json
from collections.abc import Mapping, Sequence
from typing import Any

from sensor_state.core import keys, planner
from sensor_state.core.spec import FactSpec
from sensor_state.ports import DatasetReader, ObjectStore

Older = tuple[DatasetReader, Mapping[str, Any]]  # another version of the dataset, opened, and the build settings its objects are named with


def name_base(base: Mapping[str, Any], left_out: Sequence[str]) -> dict[str, Any]:
    """The build settings that are part of a name: all of them without the reader settings ``left_out``."""
    return {**base, "reader_params": {k: v for k, v in base["reader_params"].items() if k not in left_out}}


def content_of(reader: DatasetReader, recording_key: str) -> str:
    own = getattr(reader, "content_fingerprint", None)
    return own(recording_key) if callable(own) else reader.fingerprint(recording_key)


def _write(store: ObjectStore, note: str, names: Mapping[str, str]) -> None:
    with contextlib.suppress(OSError):  # full, read-only, or another build writes the same note at this moment
        store.note_old_names(note, names)


def find(store: ObjectStore, ordered: Sequence[FactSpec], params: Mapping[str, Any], base: Mapping[str, Any], reader: DatasetReader,
         recording_key: str, *, old_bases: Sequence[Mapping[str, Any]] = (), older: Sequence[Older] = (), keep: bool = True,
         ) -> tuple[dict[str, str], dict[str, Mapping[str, Any]], int]:
    """(name of the object of each group, the finished objects there are, how many of them were found under an old name just now).
    ``old_bases``: settings in old names of this same data. ``older``: other versions of the dataset; one counts only for a recording with
    the same content there. ``keep``: note what was found, so that it is found without the other version from now on."""
    content = content_of(reader, recording_key)
    fps = planner.fingerprints(ordered, params, base, recording_key, content)
    found = {n: i for n, fp in fps.items() if (i := store.object_info(fp)) is not None}
    if len(found) == len(fps) or not (old_bases or older):
        return fps, found, 0
    note = keys.fingerprint("names", recording_key, content, json.dumps(base, sort_keys=True, default=str))
    known = dict(store.old_names(note))
    learned: dict[str, str] = {}

    def take(old: Mapping[str, str], into: dict[str, str] | None) -> None:
        for n, fp in fps.items():
            if n not in found and n in old and (info := store.object_info(old[n])) is not None:
                found[n] = info
                if into is not None:
                    into[fp] = old[n]

    take({n: known[fp] for n, fp in fps.items() if fp in known}, None)
    sources: list[Older] = [*((reader, b) for b in old_bases), *older]
    for r, b in sources:
        if len(found) == len(fps):
            break
        try:
            if r is not reader and content_of(r, recording_key) != content:
                continue
            old_content = r.fingerprint(recording_key)
        except Exception:
            if r is reader:
                raise
            continue  # the recording is not in that version, or cannot be read there: nothing to take over
        tie = keys.fingerprint("tied", recording_key, old_content)
        tied = dict(store.old_names(tie))
        if tied.get("content", content) != content:
            continue
        new: dict[str, str] = {}
        take(planner.fingerprints(ordered, params, b, recording_key, old_content), new)
        learned.update(new)
        if new and keep:
            _write(store, tie, {**tied, **new, "content": content})
    if learned and keep:
        _write(store, note, {**known, **learned})
    return fps, found, len(learned)
