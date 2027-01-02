"""What the training ledger reads beside the tensors: which recording each frame comes from, and what the sampler
draws from. Reads only; a recording is kept as its dataset hash, never by its name or id."""
from __future__ import annotations

import hashlib
import re
from collections.abc import Iterable
from typing import Any

HASH = re.compile(r"[0-9a-fA-F]{32,128}")
SHORT = 12
LABEL_KINDS = ("manual", "auto")
QUOTED_PATH = re.compile(r"""(["'])([^"'\n]*[\\/][^"'\n]*)\1""")
PATH = re.compile(r"""[^\s'"=(),;<>]*[\\/](?:[^\\/'"<>:\n]*[\\/])*[^\s'"(),;<>:]*""")
PLAIN_FILES = {"py", "pyc", "pyd", "so", "dll", "ckpt", "pt", "pth", "json", "jsonl", "yaml", "yml", "toml", "txt", "log", "part"}


def _last_part(path: str) -> str:
    """The file name of a path, if it is code, settings or weights; else only its ending (a folder or a data file may
    carry the name of a recording)."""
    name = re.split(r"[\\/]", path.rstrip("\\/"))[-1].split("?")[0].split("#")[0].rstrip(".:")
    stem, dot, ending = name.rpartition(".")
    if dot and stem and ending.lower() in PLAIN_FILES:
        return name
    return f"<path>.{ending}" if dot and stem and ending.isalnum() and len(ending) <= 5 else "<path>"


def clean(words: str, names: Iterable[str] = ()) -> str:
    """A message that may go into a file: paths and URLs reduced to their last part, no recording name or id."""
    words = QUOTED_PATH.sub(lambda m: m[1] + _last_part(m[2]) + m[1], words)
    words = PATH.sub(lambda m: _last_part(m[0]), words)
    words = re.sub(r"\b([0-9a-fA-F]{32,128})_[\w.\-]+", r"\1", words)
    for name in sorted(names, key=len, reverse=True):
        words = words.replace(name, "<recording>")
    return words


def frame_meta(batch: Any, depth: int = 3) -> Any:
    """The object of a batch that has ``sequence_name`` and ``frame_idx``, found by those fields (no project import)."""
    if hasattr(batch, "sequence_name") and hasattr(batch, "frame_idx"):
        return batch
    if depth and isinstance(batch, dict):
        if "sequence_name" in batch and "frame_idx" in batch:
            from types import SimpleNamespace
            return SimpleNamespace(**batch)
        for v in batch.values():
            found = frame_meta(v, depth - 1)
            if found is not None:
                return found
    return None


def recording_of(sequence_name: str) -> tuple[str, str | None]:
    """``<split hash>_<recording id>`` -> (short id, hash). A name of another form is hashed as a whole and never
    looked up, so that no recording id is written."""
    part = sequence_name.split("_", 1)[0]
    if HASH.fullmatch(part):
        return part[:SHORT], part
    digest = hashlib.sha256(sequence_name.encode()).hexdigest()
    return digest[:SHORT], None


def _kinds_of_filter(name: str) -> set[str] | None:
    if "manual_labels_only" in name or "finetuning" in name:
        return {"manual"}
    return {"auto"} if "auto_labels_only" in name else None


def _running_generator(dataset: Any) -> Any:
    """The frame generator that is being iterated. The loader's ``__iter__`` hands a COPY of its generator to the
    iterator it makes (a new one every epoch), so the dataset's own generator never gets its recordings. A dataset that
    wraps another is followed to it."""
    for _ in range(4):
        if dataset is None:
            return None
        for owner in (getattr(dataset, "_current_iter", None), dataset):
            generator = getattr(owner, "_frame_generator", None)
            if getattr(generator, "_current_recording_iterators", None):
                return generator
        inner = getattr(dataset, "_iterable", None)              # the project's fixed-size wrapper
        dataset = getattr(dataset, "dataset", None) if inner is None else inner
    return None


def data_seed(trainer: Any) -> int | None:
    """The seed the data module's frame generator draws the order of the data with, or None when it cannot be read.
    (The config draws a random one per process when none is set, so the training's seed says nothing about it.)"""
    module = getattr(trainer, "datamodule", None)
    dataset = getattr(module, "train_dataset", None)
    dataset = getattr(module, "_train_dataset", None) if dataset is None else dataset
    for _ in range(4):
        if dataset is None:
            break
        seed = getattr(getattr(dataset, "_frame_generator", None), "_seed", None)
        if isinstance(seed, int):
            return seed
        inner = getattr(dataset, "_iterable", None)
        dataset = getattr(dataset, "dataset", None) if inner is None else inner
    return None


class Sampler:
    """The recordings the sampler of the training draws from.

    It reads the dataframes the running frame generator already holds, instead of loading the dataset index again (that
    goes through duckdb and an lru cache, which a second thread should not enter). A lookup is a few milliseconds and
    happens once per new recording, so it runs in the main thread and counts as ledger time. The generator is asked for
    again at every use: before the first frame, and right after a new epoch has begun, it has none.
    """

    def __init__(self, trainer: Any) -> None:
        self.trainer = trainer

    def running(self) -> Any:
        """The running generator, or None while there is none."""
        module = getattr(self.trainer, "datamodule", None)
        dataset = getattr(module, "train_dataset", None)          # never ``or``: a dataset may define its length
        return _running_generator(getattr(module, "_train_dataset", None) if dataset is None else dataset)

    @staticmethod
    def planned(generator: Any) -> dict[str, dict[str, float | int]]:
        return {name: {"planned": float(cfg.weight), "recordings": len(frame)}
                for name, (cfg, frame) in generator._current_recording_iterators.items()}

    @staticmethod
    def kinds(generator: Any, hashes: list[str]) -> dict[str, str]:
        """manual | auto | both | unknown per hash."""
        found: dict[str, set[str]] = {h: set() for h in hashes}
        for cfg, frame in generator._current_recording_iterators.values():
            rows = frame[frame["split_hash"].isin(hashes)]
            if not len(rows):
                continue
            fixed = _kinds_of_filter(str(getattr(cfg, "recording_filter_function_name", "")))
            task = None if fixed else getattr(generator, "_task_id_to_name_mapping", {}).get(cfg.legacy_task_id)
            for i, h in enumerate(rows["split_hash"]):
                if fixed:
                    found[h] |= fixed
                    continue
                intervals = rows["intervals"].iloc[i] if "intervals" in rows else None
                for entry in intervals if intervals is not None else ():
                    if task is not None and entry.get("task") == task and entry.get("task_info") in LABEL_KINDS:
                        found[h].add(entry["task_info"])
        return {h: ("both" if len(k) > 1 else next(iter(k)) if k else "unknown") for h, k in found.items()}
