"""Which recordings the captures of a check would read: split hashes only, from the index of the dataset; no sensor file is read.

    python -B heldout_list.py --data <folder> --name <dataset> --version 14 -- <run_capture options of the check>

Prints, as its last line, one JSON object: ``part`` (hashes of the validation part that the capture would read: labelled,
and kept by the recording filter of the config built from the options), ``all`` (every hash of that part), ``rule`` (that
filter), ``test`` (every test version present; null + ``test_why`` = this folder has no test part) and ``train`` (the same
for the training part). Needs the model environment, so ``heldout.py`` starts it as a process of its own.
Exit codes: 0 listed; 2 not listed (``{"error": ...}``, no paths; the traceback goes to stderr).
"""
from __future__ import annotations

import argparse
import importlib
import json
import os
import re
import sys
import tempfile
import traceback
from collections.abc import Callable
from pathlib import Path
from typing import Any

WS = Path(__file__).resolve().parents[2]
HASH = re.compile(r"^[0-9a-fA-F]{32,128}$")
PART = "val"          # the project's folder of Usage.VALIDATION: xtorch_common/datasets/loomy/definitions.py USAGE_LOOMY_NAME_MAPPING
Rows = list[dict[str, Any]]


def hashes(rows: Rows, labelled: bool = False) -> list[str]:
    """Split hashes of recording rows, each once; ``labelled``: only recordings that have a stream of labels."""
    out = set()
    for r in rows:
        h = str(r.get("split_hash") or "")
        if HASH.match(h) and (not labelled or any(str(s).startswith("label") for s in r.get("streams_info") or {})):
            out.add(h.lower())
    return sorted(out)


def versions_of(names: list[str], part: str) -> list[tuple[str, int]]:
    """(dataset name, version) of the folders ``<name>_<part>_v<N>``."""
    pattern = re.compile(rf"^(.+)_{re.escape(part)}_v(\d+)$")
    return sorted((m[1], int(m[2])) for n in names if (m := pattern.match(n)))


def whole_part(catalog: Callable[[str, str, int], Any], names: list[str], has_folder: bool, part: str) -> tuple[list[str] | None, str]:
    """Every hash of every version of a part; (None, why) = there is no such part. A part that is there and cannot be
    listed raises: what it holds is then unknown."""
    found = versions_of(names, part)
    if not found:
        if has_folder:
            raise ValueError(f"the {part} part of this data folder is there but cannot be listed")
        return None, f"no {part} part in this data folder"
    out: set[str] = set()
    for name, version in found:
        out |= set(hashes(catalog(part, name, version).recordings()))
    return sorted(out), ""


def listing(catalog: Callable[[str, str, int], Any], folder: Callable[[str], tuple[list[str], bool]], name: str, version: int,
            passes: Callable[[Rows], Rows]) -> dict[str, Any]:
    """``catalog(part, name, version)``: a dataset index; ``folder(part)``: (dataset folder names, the part has a folder)."""
    rows = catalog(PART, name, version).recordings()
    labelled = [r for r in rows if hashes([r], labelled=True)]
    out: dict[str, Any] = {"part": hashes(passes(labelled)), "all": hashes(rows)}
    for key, part in (("test", "test"), ("train", "train")):
        names, there = folder(part)
        try:
            out[key], out[f"{key}_why"] = whole_part(catalog, names, there, part)
        except (ValueError, OSError, KeyError) as e:
            if key == "test":
                raise ValueError(f"the test part of this data folder is there but cannot be listed ({_words(e)})") from e
            out[key], out[f"{key}_why"] = None, _words(e)
    return out


def project_rule(argv: list[str], box_task: str | None = None) -> tuple[Callable[[Rows], Rows], list[str]]:
    """The recording filter of the capture these options would start: the config is built as the capture builds it, and
    the filter functions of its 3D box iterators are called on the rows of the index, as the dataset calls them
    (xtorch_common/datasets/loomy/multimodal_dataset.py, _get_recordings_per_iterator; the predict dataset has usage TEST:
    data_module.py build_predict_dataset). Returns (filter, its description)."""
    sys.path.insert(0, str(WS / "adapters" / "capture"))
    from gtdebug_capture import run_capture as rc  # pyrefly: ignore[missing-import]
    from gtdebug_capture import split_filter  # pyrefly: ignore[missing-import]
    from xcontract.data.definitions.usage import Usage  # pyrefly: ignore[missing-import]
    from xtorch_common.datasets.alliance.factory import BOX_3D_RELEASE_TASK_ID  # pyrefly: ignore[missing-import]

    box = box_task or BOX_3D_RELEASE_TASK_ID
    with tempfile.TemporaryDirectory() as d:      # build_config writes its composed config there, nothing else is kept
        (Path(d) / "_env").mkdir()
        config, _ = rc.build_config(rc.parse_args(argv), Path(d), Path(os.environ["GTDEBUG_REFERENCE_PATH"]))
    ldc = config.loomy_data_config
    own = json.loads(os.environ.get(split_filter.ENV_CHAIN) or "{}")     # the config's own filter of each iterator
    os.environ.pop(split_filter.ENV_MAP_DIR, None)
    used = [(i, c) for i, c in enumerate(ldc.iterator_configs.values()) if c.legacy_task_id == box]
    if not used:
        raise ValueError("the config has no data iterator for 3D boxes")
    rule = sorted({"{}.{} usage=TEST task={}".format(*(own.get(str(i)) or ["", "none"]), ldc.task_id_to_name_mapping[box].value)
                   for i, _ in used})

    def passes(rows: Rows) -> Rows:
        import pandas as pd  # pyrefly: ignore[missing-import]

        if not rows:
            return rows
        keep: set[str] = set()
        for _, c in used:
            owner = ldc.task_id_to_name_mapping[box]
            table = pd.DataFrame(rows)
            if "task" in table.columns:       # the dataset keeps only recordings of the task's owner
                table = table[table.task.apply(lambda t, o=owner.value: o in (t if t is not None else ())).astype(bool)]
            fn = getattr(importlib.import_module(c.recording_filter_module_name), c.recording_filter_function_name)
            keep |= {str(h) for h in fn(table, task_name=owner, usage=Usage.TEST)["split_hash"]}
        return [r for r in rows if str(r.get("split_hash")) in keep]

    return passes, rule


def _words(e: BaseException) -> str:
    """The catalog's own messages hold no paths; those of the system and the project may, so only their kind is given."""
    return str(e) if type(e).__name__ == "CatalogError" or str(e).startswith("the ") else type(e).__name__


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    cut = argv.index("--") if "--" in argv else len(argv)
    p = argparse.ArgumentParser(description=(__doc__ or "").split("\n")[0])
    for name in ("--data", "--name"):
        p.add_argument(name, required=True)
    p.add_argument("--version", type=int, required=True)
    a = p.parse_args(argv[:cut])
    sys.path[:0] = [str(WS / "modules" / m / "src") for m in ("sensor_state", "sensor_state_loomy")]
    try:
        from sensor_state_loomy.catalog import Catalog  # pyrefly: ignore[missing-import]
        from sensor_state_loomy.paths import is_dir, listdir, resolve_link  # pyrefly: ignore[missing-import]

        def folder(part: str) -> tuple[list[str], bool]:
            base = Path(a.data)
            there = is_dir(base / part) or (base / part).exists()
            root = resolve_link(base / part) if there else base
            return (list(listdir(root / "dataset")) if is_dir(root / "dataset") else []), there

        passes, rule = project_rule(argv[cut + 1:])
        out = listing(lambda part, name, version: Catalog(a.data, part, name, version), folder, a.name, a.version, passes)
        out["rule"] = rule
    except (Exception, SystemExit) as e:                 # any reason: said in one line, without paths
        traceback.print_exc()
        print(json.dumps({"error": _words(e)}))
        return 2
    print(json.dumps(out))
    return 0


if __name__ == "__main__":
    sys.exit(main())
