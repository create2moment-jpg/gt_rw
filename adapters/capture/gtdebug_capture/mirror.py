"""Local mirror of a remote Loomy split or of some split SHAs (BACKLOG W33 step 4): download once, evaluate many times.

Runs in the MODEL environment, like ``run_capture`` (reference packages on PYTHONPATH, Azure access)::

    python -B -m gtdebug_capture.mirror --config_name <cfg> --split TEST --split_sha a1b2c3d            # dry run
    python -B -m gtdebug_capture.mirror --config_name <cfg> --split TEST --split_sha a1b2c3d --run      # download
    python -B -m gtdebug_capture.mirror --capture-args-for --config_name <cfg> --split TEST --split_sha a1b2c3d

How the remote dataset is found: the config is built with ``run_capture.build_config`` (the capture's own code, with
``loomy_data_config.use_local_dataset=False``), then the REMOTE fields of ``loomy_data_config`` are read:
``dataset_basepath``, ``dataset_name`` and ``dataset_version[Usage.<split>]``. Loomy's data module reads
``<basepath>/<usage folder>/dataset_index`` and the dataset ``<name>_<usage folder>``
(``xtorch_common/datasets/loomy/dataset.py:22-35``, ``definitions.py:88-97``); the mirror uses the same functions.

Which recordings: the remote recordings table (``xtorch_extensions/datasets/loomy/dataset_handling.py:163-193``,
columns ``recording_id``, ``name``, ``split_hash``, ``partition_id``) gives the partitions that hold the requested
split SHAs (full SHA or a unique prefix of >= 7 characters, as ``--split_sha`` of the capture).

How it downloads: ``loomy.tools.download_dataset.download_dataset`` (the body of the reference's own ADA downloader
``loomy_usecases/ada/pipelines/download_ada_dataset.py:31-53``). It copies the dataset catalog AND the referenced raw
data (images, point clouds, labels) into a local data lake and rewrites the storage locations, filtered by
``split_hash`` and restricted to one partition when all recordings sit in one. Loomy's offline converter
(``loomy/tools/convert_to_offline_dataset.py``) is NOT used: per partition it only converts the catalog and expects
the raw data to be in the local data lake already (its docstring: "Referenced raw data ... must be downloaded using a
separate script"), and it cannot select split SHAs. The ADA downloader is that separate mechanism, with the filter.

Local layout (what ``local_dataset_basepath`` must point to; the same layout the converter writes)::

    <mirror>/<usage folder>/dataset_index/      the local dataset index (one dataset, version 1 in a fresh mirror)
    <mirror>/<usage folder>/dataset/<name>_<usage folder>_v<N>/
    <mirror>/<usage folder>/data_lake_index/ , meta_data_index/
    <mirror>/data_lake/                         raw data (absolute local paths in the catalog: do not move the folder)
    <mirror>/mirror_manifest.json               what, when, from where, partitions, split SHAs, capture arguments

A second call with the same request finds the complete manifest and downloads nothing. The capture then reads the
mirror with ``--data_root <mirror> --dataset_name <name>`` (+ a ``local_dataset_version`` override when the config's
local version differs); ``--capture-args <mirror>`` / ``--capture-args-for`` print exactly those options (stdlib only).

Everything below ``LoomyEnv`` needs torch-free reference imports (Loomy, xtorch_common) and Azure; the rest is stdlib
and unit-tested with fakes (tests/capture/test_mirror.py).
"""
from __future__ import annotations

import argparse
import contextlib
import datetime as dt
import hashlib
import json
import os
import socket
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from . import CAPTURE_CODE_VERSION, safety
from .split_filter import matches, parse_shas

MANIFEST_NAME = "mirror_manifest.json"
LOCK_NAME = ".mirror.lock"
MIRROR_SCHEMA = 1
MIRROR_DIRNAME = "data_mirror"          # <workspace>/artifacts/data_mirror (artifacts/* is git-ignored)
RECORDING_COLUMNS = ("recording_id", "name", "split_hash", "partition_id")
DOWNLOAD_CALL = "loomy.tools.download_dataset.download_dataset"

# Fallback copy of xtorch_common/datasets/loomy/definitions.py:88-97 (USAGE_LOOMY_NAME_MAPPING) by Usage member name,
# for the stdlib paths and the tests. In the model environment the reference's own mapping is used and compared.
USAGE_FOLDERS = {
    "TRAINING": "train",
    "VALIDATION": "val",
    "TEST": "test",
    "CALIBRATION": "calibration",
    "QUANTIZATION_CHECK": "quantization_check",
    "VISUALIZATION": "visu",
    "TINY_VAL": "tiny_test",
}


class MirrorError(RuntimeError):
    pass


# ----------------------------------------------------------------------------------------------------------------
# pure helpers (stdlib; unit-tested)
# ----------------------------------------------------------------------------------------------------------------

def enum_name(key: Any) -> str:
    """``Usage.TEST`` / ``"TEST"`` / ``"Usage.TEST"`` -> ``"TEST"``."""
    name = getattr(key, "name", None)
    return str(name if name is not None else key).split(".")[-1]


def usage_folder(split: str, mapping: dict | None = None) -> str:
    """Loomy folder / name suffix of a split (``TEST`` -> ``test``, ``TINY_VAL`` -> ``tiny_test``)."""
    for k, v in (mapping if mapping is not None else USAGE_FOLDERS).items():
        if enum_name(k) == split:
            return str(v)
    raise MirrorError(f"split {split!r} has no Loomy folder (known: {', '.join(enum_name(k) for k in (mapping or USAGE_FOLDERS))})")


def version_for(versions: Any, split: str) -> tuple[bool, int | None]:
    """(present, version) of ``split`` in a ``dict[Usage, int | None]``; (False, None) for a None dict / no key."""
    if not versions:
        return False, None
    for k, v in dict(versions).items():
        if enum_name(k) == split:
            return True, (None if v is None else int(v))
    return False, None


def index_url(basepath: str, folder: str) -> str:
    """``get_dataset_index_location``: ``<basepath>/<usage folder>/dataset_index`` (same string, no normalising)."""
    return f"{basepath}/{folder}/dataset_index"


def full_dataset_name(name: str, folder: str) -> str:
    """``get_dataset_name``: ``<name>_<usage folder>``."""
    return f"{name}_{folder}"


@dataclass
class RemoteDataset:
    """The remote dataset of one split, read from a built config (plus the config's local settings for the split)."""

    basepath: str
    name: str
    split: str
    folder: str
    version_spec: int | None                 # the config's dataset_version[split]; None = latest in the index
    local_version_dict: bool = False         # the config has a local_dataset_version dict at all
    local_version: int | None = None         # the config's local_dataset_version[split] (None = latest / absent)

    @property
    def index_url(self) -> str:
        return index_url(self.basepath, self.folder)

    @property
    def full_name(self) -> str:
        return full_dataset_name(self.name, self.folder)

    def as_dict(self) -> dict:
        return {"basepath": self.basepath, "dataset_name": self.name, "split": self.split, "usage_folder": self.folder,
                "index_url": self.index_url, "full_name": self.full_name, "version_spec": self.version_spec}


def remote_from_config(config: Any, split: str, mapping: dict | None = None) -> RemoteDataset:
    """Remote dataset of ``split`` from ``config.loomy_data_config`` (the raw remote fields, not the effective ones)."""
    ldc = getattr(config, "loomy_data_config", None)
    if ldc is None:
        raise MirrorError("this config has no loomy_data_config (not a Loomy config)")
    basepath = getattr(ldc, "dataset_basepath", None)
    name = getattr(ldc, "dataset_name", None)
    if not basepath or not name:
        raise MirrorError("loomy_data_config has no dataset_basepath / dataset_name")
    present, version = version_for(getattr(ldc, "dataset_version", None), split)
    if not present:
        raise MirrorError(f"loomy_data_config.dataset_version has no entry for {split}")
    local_versions = getattr(ldc, "local_dataset_version", None)
    _, local_version = version_for(local_versions, split)
    return RemoteDataset(basepath=str(basepath), name=str(name), split=split, folder=usage_folder(split, mapping),
                         version_spec=version, local_version_dict=local_versions is not None,
                         local_version=local_version)


def rows_of(table: Any) -> list[dict]:
    """Rows of a pyarrow Table, a pandas DataFrame or a list of dicts."""
    if table is None:
        return []
    if isinstance(table, list):
        return [dict(r) for r in table]
    if hasattr(table, "to_pylist"):          # pyarrow.Table
        return list(table.to_pylist())
    if hasattr(table, "to_dict"):            # pandas.DataFrame
        return list(table.to_dict("records"))
    raise MirrorError(f"cannot read rows of {type(table).__name__}")


@dataclass
class Selection:
    requested: list[str]                     # SHAs as given ([] = whole split)
    resolved: list[str] = field(default_factory=list)        # full split_hash values found
    unresolved: list[str] = field(default_factory=list)      # requested SHAs without a recording
    ambiguous: dict[str, list[str]] = field(default_factory=dict)   # prefix -> several split hashes
    partitions: dict[int, int] = field(default_factory=dict)  # partition id -> recordings selected in it
    recordings: int = 0
    names: list[str] = field(default_factory=list)

    @property
    def whole_split(self) -> bool:
        return not self.requested

    def as_dict(self) -> dict:
        return {"requested_split_shas": self.requested, "resolved_split_shas": self.resolved,
                "unresolved_split_shas": self.unresolved, "ambiguous_prefixes": self.ambiguous,
                "partitions": {str(k): v for k, v in sorted(self.partitions.items())}, "recordings": self.recordings}


def select_partitions(table: Any, shas: list[str]) -> Selection:
    """Partitions and recordings of the requested split SHAs (all recordings when ``shas`` is empty)."""
    sel = Selection(requested=list(shas))
    per_sha: dict[str, set[str]] = {s: set() for s in shas}
    found: set[str] = set()
    for r in rows_of(table):
        h = str(r.get("split_hash") or "")
        if shas:
            hit = [s for s in shas if matches(h, [s])]
            if not hit:
                continue
            for s in hit:
                per_sha[s].add(h)
        pid = r.get("partition_id")
        if pid is None:
            raise MirrorError("the recordings table has no partition_id for a selected recording")
        pid = int(pid)
        sel.partitions[pid] = sel.partitions.get(pid, 0) + 1
        sel.recordings += 1
        if h:
            found.add(h)
        nm = r.get("name") or r.get("recording_id")
        if nm is not None:
            sel.names.append(str(nm))
    sel.resolved = sorted(found)
    sel.unresolved = [s for s in shas if not per_sha[s]]
    sel.ambiguous = {s: sorted(v) for s, v in per_sha.items() if len(v) > 1 and s not in v}
    return sel


def selection_key(shas: list[str]) -> str:
    """Folder name of a selection: ``all`` or ``sha-<12 hex of the sorted SHAs>`` (the list is in the manifest)."""
    if not shas:
        return "all"
    return "sha-" + hashlib.sha1(",".join(sorted(set(shas))).encode("utf-8")).hexdigest()[:12]


def version_label(version: int | None) -> str:
    return "latest" if version is None else f"v{version}"


def default_mirror_dir(root: Path, remote: RemoteDataset, shas: list[str]) -> Path:
    """``<root>/<name>_<usage>/<v N | latest>/<all | sha-...>`` (root default: <workspace>/artifacts/data_mirror)."""
    return Path(root) / remote.full_name / version_label(remote.version_spec) / selection_key(shas)


def local_index_path(mirror: Path, folder: str) -> Path:
    return Path(mirror) / folder / "dataset_index"


def download_plan(remote: RemoteDataset, version: int, sel: Selection, out: Path,
                  streams: list[str] | None = None) -> dict:
    """Arguments of ``loomy.tools.download_dataset.download_dataset`` (as in download_ada_dataset.run_download).

    input catalog ``<basepath>/<usage>`` with dataset ``<name>_<usage>``; output catalog ``<out>/<usage>`` (so the
    data module finds ``<out>/<usage>/dataset_index``) and data lake ``<out>/data_lake``; one output partition;
    the source partition only when every selected recording sits in one partition (else all partitions are scanned
    with the split_hash filter). The input data lake path is not read by the downloader (the stored data carry their
    own locations); it is set to the catalog base because StorageConfig requires a value.
    """
    folder = remote.folder
    partition_id = next(iter(sel.partitions)) if len(sel.partitions) == 1 and not sel.whole_split else None
    return {
        "input_storage": {"catalog_directory_path": f"{remote.basepath}/{folder}",
                          "data_lake_directory_path": remote.basepath,
                          "dataset_name": remote.full_name, "num_partitions": 1},
        "output_storage": {"catalog_directory_path": str(Path(out) / folder),
                           "data_lake_directory_path": str(Path(out)),
                           "dataset_name": remote.full_name, "num_partitions": 1},
        "dataset_version": int(version),
        "partition_id": partition_id,
        "split_hashes": [] if sel.whole_split else list(sel.resolved),
        "streams": list(streams) if streams else None,
        "limit_recordings": None,
    }


def version_override(split: str, local_version: int, remote: RemoteDataset | dict) -> str | None:
    """Dotlist override for the capture when the config would not pick the mirror's dataset version by itself.

    ``get_effective_dataset_version`` returns ``local_dataset_version`` when it is set, else the REMOTE versions
    (``data_module.py`` LoomyDataModuleConfig): a config without a local version dict would ask the mirror for the
    remote version number. A missing key / None means "latest", which in a fresh mirror is the only version.
    """
    if isinstance(remote, dict):
        has_dict, cfg_v = bool(remote.get("local_version_dict")), remote.get("local_version")
    else:
        has_dict, cfg_v = remote.local_version_dict, remote.local_version
    if has_dict and (cfg_v is None or int(cfg_v) == int(local_version)):
        return None
    return f"loomy_data_config.local_dataset_version.{split}={int(local_version)}"


def capture_args(manifest: dict) -> list[str]:
    """run_capture options that make the capture read this mirror (one list element per argv word)."""
    loc = manifest.get("local") or {}
    if not loc.get("basepath") or not loc.get("dataset_name"):
        raise MirrorError("manifest has no local dataset (mirror not complete)")
    out = ["--data_root", str(loc["basepath"]), "--dataset_name", str(loc["dataset_name"])]
    ov = loc.get("version_override")
    if ov:
        out += ["--overrides", str(ov)]
    return out


def utc_now() -> str:
    return dt.datetime.now(dt.UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def read_manifest(mirror: Path) -> dict | None:
    p = Path(mirror) / MANIFEST_NAME
    try:
        with open(p, encoding="utf-8") as fh:
            m = json.load(fh)
    except (OSError, ValueError):
        return None
    return m if isinstance(m, dict) else None


def write_manifest(mirror: Path, manifest: dict) -> Path:
    """Atomic write (tmp + replace): a reader never sees half a manifest."""
    p = Path(mirror) / MANIFEST_NAME
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + f".tmp{os.getpid()}")
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(manifest, fh, indent=2, sort_keys=True)
        fh.write("\n")
    os.replace(tmp, p)
    return p


def covers(manifest: dict, shas: list[str]) -> bool:
    """The mirror holds every requested split SHA (a whole-split mirror holds all)."""
    sel = manifest.get("selection") or {}
    if not sel.get("requested_split_shas"):
        return True
    have = [str(h) for h in sel.get("resolved_split_shas") or []]
    if not shas:
        return False
    return all(any(matches(h, [s]) for h in have) for s in shas)


def reuse_reason(manifest: dict | None, remote: RemoteDataset, shas: list[str],
                 streams: list[str] | None = None) -> tuple[bool, str]:
    """(reusable, why): a complete mirror of the same remote dataset / version spec / streams that covers the SHAs."""
    if not manifest:
        return False, "no manifest"
    if manifest.get("schema") != MIRROR_SCHEMA:
        return False, f"manifest schema {manifest.get('schema')} != {MIRROR_SCHEMA}"
    if manifest.get("state") != "complete":
        return False, f"previous mirror state: {manifest.get('state')}"
    r = manifest.get("remote") or {}
    for k, want in (("index_url", remote.index_url), ("full_name", remote.full_name),
                    ("version_spec", remote.version_spec)):
        if r.get(k) != want:
            return False, f"remote {k} differs ({r.get(k)!r} != {want!r})"
    if (manifest.get("request") or {}).get("streams") != (list(streams) if streams else None):
        return False, "different stream selection"
    if not covers(manifest, shas):
        return False, "the mirror does not hold all requested split SHAs"
    loc = manifest.get("local") or {}
    idx = loc.get("index")
    if not idx or not Path(idx).is_dir():
        return False, f"local dataset index missing: {idx}"
    return True, "complete mirror of the same dataset, version and split SHAs"


def find_mirrors(root: Path, config_name: str | None, split: str, shas: list[str] | None) -> list[tuple[Path, dict]]:
    """Complete mirrors under ``root`` (depth 3, the default layout) for this config / split covering ``shas``
    (None: any selection), newest first."""
    found: list[tuple[str, Path, dict]] = []
    root = Path(root)
    if not root.is_dir():
        return []
    for p in root.glob(f"*/*/*/{MANIFEST_NAME}"):
        m = read_manifest(p.parent)
        if not m or m.get("state") != "complete":
            continue
        req = m.get("request") or {}
        if config_name and req.get("config_name") != config_name:
            continue
        if req.get("split") != split:
            continue
        if shas is not None and not covers(m, shas):
            continue
        if not Path(str((m.get("local") or {}).get("index") or "")).is_dir():
            continue
        found.append((str(m.get("finished_utc") or ""), p.parent, m))
    found.sort(key=lambda t: t[0], reverse=True)
    return [(d, m) for _, d, m in found]


def shell_quote(s: str) -> str:
    if s and all(c.isalnum() or c in "@%+=:,./-_" for c in s):
        return s
    return "'" + s.replace("'", "'\"'\"'") + "'"


def usage_lines(manifest: dict, config_name: str, split: str, shas: list[str]) -> list[str]:
    """How to use the mirror: the capture options, the eval command and the direct run_capture call."""
    args = capture_args(manifest)
    loc = manifest.get("local") or {}
    sha_txt = f" SPLIT_SHA={','.join(shas)}" if shas else ""
    lines = [
        "use the mirror:",
        f"  local data root: {loc.get('basepath')}  (dataset {loc.get('dataset_name')}, "
        f"{loc.get('full_name')} v{loc.get('version')}, index {loc.get('index')})",
        f"  capture options: {' '.join(shell_quote(a) for a in args)}",
        f"  evaluation:      EVAL_DATA=mirror EVAL_CONFIG={config_name} EVAL_SPLIT={split}{sha_txt} "
        "sh commands/25_eval_capture.sh",
        f"  direct:          python -B -m gtdebug_capture.run_capture --config_name {config_name} --split {split} "
        + " ".join(shell_quote(a) for a in args)
        + (f" --split_sha {','.join(shas)}" if shas else "") + " --checkpoint <ckpt> ...",
    ]
    return lines


def plan_lines(remote: RemoteDataset, version: int | None, sel: Selection | None, out: Path,
               meta: dict | None, config_name: str, recording_type: str | None = None) -> list[str]:
    """Dry-run report: what would be downloaded, from where, to where."""
    lines = [
        f"config:    {config_name}, split {remote.split} (Loomy folder {remote.folder})",
        f"remote:    {remote.index_url}",
        f"dataset:   {remote.full_name}, version {version if version is not None else '?'}"
        + (" (config: latest)" if remote.version_spec is None else ""),
    ]
    if recording_type:
        lines.append(f"recording type: {recording_type}")
    if sel is None:
        lines.append("selection: not resolved (--no-index: the remote index was not read)")
    else:
        what = "whole split" if sel.whole_split else f"split SHA(s) {','.join(sel.requested)}"
        lines.append(f"selection: {what}: {sel.recordings} recording(s) in {len(sel.partitions)} partition(s) "
                     f"{sorted(sel.partitions)}")
        if sel.resolved and not sel.whole_split:
            lines.append(f"           split hashes: {', '.join(sel.resolved)}")
        if sel.unresolved:
            lines.append(f"WARN: not in this split / version: {', '.join(sel.unresolved)}")
        for p, hs in sel.ambiguous.items():
            lines.append(f"WARN: prefix {p} matches several split hashes: {', '.join(hs)} (all are mirrored)")
    parts = (meta or {}).get("partitions") or {}
    if sel is not None and parts:
        rec = sum(int((parts.get(p) or parts.get(str(p)) or {}).get("recordings") or 0) for p in sel.partitions)
        smp = sum(int((parts.get(p) or parts.get(str(p)) or {}).get("samples") or 0) for p in sel.partitions)
        lines.append(f"size:      the selected partitions hold {rec} recording(s), {smp} samples over all streams "
                     "(index statistics; the index has no byte sizes)")
    elif meta:
        lines.append(f"size:      the dataset holds {meta.get('recordings', '?')} recording(s) "
                     "(index statistics; the index has no byte sizes)")
    lines.append(f"target:    {out}")
    return lines


# ----------------------------------------------------------------------------------------------------------------
# lock (one writer per mirror folder)
# ----------------------------------------------------------------------------------------------------------------

def _pid_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    if pid == os.getpid():
        return True
    if sys.platform == "win32":   # os.kill(pid, 0) would TERMINATE the process on Windows (dev box only)
        import ctypes

        k = ctypes.windll.kernel32
        h = k.OpenProcess(0x1000, False, pid)          # PROCESS_QUERY_LIMITED_INFORMATION
        if not h:
            return False
        code = ctypes.c_ulong()
        ok = k.GetExitCodeProcess(h, ctypes.byref(code))
        k.CloseHandle(h)
        return bool(ok) and code.value == 259          # STILL_ACTIVE
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except (PermissionError, OSError):
        return True
    return True


@contextlib.contextmanager
def mirror_lock(mirror: Path):
    """Exclusive lock file with the owner's pid; a stale lock (dead pid) is taken over."""
    Path(mirror).mkdir(parents=True, exist_ok=True)
    p = Path(mirror) / LOCK_NAME
    for _ in range(2):
        try:
            fd = os.open(p, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except FileExistsError:
            try:
                pid = int((p.read_text(encoding="utf-8").split() or ["0"])[0])
            except (OSError, ValueError):
                pid = 0
            if _pid_alive(pid):
                raise MirrorError(f"another mirror run (pid {pid}) is writing {mirror}") from None
            with contextlib.suppress(OSError):
                p.unlink()
            continue
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(f"{os.getpid()} {socket.gethostname()}\n")
        try:
            yield p
        finally:
            with contextlib.suppress(OSError):
                p.unlink()
        return
    raise MirrorError(f"cannot take the lock {p}")


# ----------------------------------------------------------------------------------------------------------------
# orchestration (takes an environment object: LoomyEnv on the model machine, a fake in the tests)
# ----------------------------------------------------------------------------------------------------------------

def say(msg: str) -> None:
    print(f"[mirror {time.strftime('%H:%M:%S')}] {msg}", flush=True)


def resolve_remote(env: Any, opts: argparse.Namespace) -> RemoteDataset:
    config = env.build_config(opts.config_name, opts.split,
                              ["loomy_data_config.use_local_dataset=False", *opts.overrides])
    remote = remote_from_config(config, opts.split, env.usage_mapping())
    ref_url, ref_name = env.reference_names(remote.basepath, remote.name, opts.split)
    if (ref_url, ref_name) != (remote.index_url, remote.full_name):
        raise MirrorError(f"index / dataset name differ from the reference's: {ref_url} {ref_name} vs "
                          f"{remote.index_url} {remote.full_name}")
    return remote


def execute(opts: argparse.Namespace, env: Any, root: Path) -> int:
    """Dry run (default) or run. Returns the exit code."""
    shas = parse_shas(opts.split_sha)
    remote = resolve_remote(env, opts)
    out = Path(opts.out) if opts.out else default_mirror_dir(root, remote, shas)
    env.check_output(out)
    streams = [s for s in (opts.streams or "").replace(" ", ",").split(",") if s] or None

    existing = read_manifest(out)
    ok, why = reuse_reason(existing, remote, shas, streams)
    if ok and existing is not None:
        say(f"mirror already complete: {out} ({why}); nothing to download")
        if remote.version_spec is None:
            say(f"WARN: the config asks for the latest version; the mirror holds v"
                f"{(existing.get('remote') or {}).get('version')} resolved {existing.get('finished_utc')}; delete "
                "the folder to mirror a newer version")
        for line in usage_lines(existing, opts.config_name, opts.split, shas):
            print(line, flush=True)
        return 0
    if existing:
        say(f"existing manifest not reusable: {why}")

    if not shas and not opts.all and opts.run:
        raise MirrorError("no --split_sha: mirroring the WHOLE split can be terabytes; pass --all to confirm")
    if not shas:
        say("WARN: no --split_sha: this is the whole split (can be very large)")

    if opts.no_index:
        if opts.run:
            raise MirrorError("--no-index is for dry runs only")
        for line in plan_lines(remote, remote.version_spec, None, out, None, opts.config_name):
            print(line, flush=True)
        say("dry run: nothing downloaded (add --run to download)")
        return 0

    say(f"reading the remote index {remote.index_url} (metadata only)")
    meta = env.dataset_metadata(remote.index_url, remote.full_name, remote.version_spec)
    version = int(meta["version"])
    table, rtype = env.recordings(remote.index_url, remote.full_name, version)
    sel = select_partitions(table, shas)
    rtype_name = getattr(rtype, "__name__", str(rtype))
    for line in plan_lines(remote, version, sel, out, meta, opts.config_name, rtype_name):
        print(line, flush=True)
    if shas and sel.unresolved and not sel.resolved:
        raise MirrorError(f"none of the split SHAs {','.join(shas)} is in {remote.full_name} v{version}")
    plan = download_plan(remote, version, sel, out, streams)
    if not opts.run:
        say(f"dry run: nothing downloaded. Would call {DOWNLOAD_CALL}(dataset_version={version}, "
            f"partition_id={plan['partition_id']}, split_hashes={len(plan['split_hashes']) or 'all'}) "
            f"into {out}")
        say("add --run (or MIRROR_RUN=1 with commands/16_mirror_split.sh) to download")
        return 0

    if sel.unresolved:
        say(f"WARN: mirroring without {', '.join(sel.unresolved)} (not in this split / version)")
    request = {"config_name": opts.config_name, "split": opts.split, "overrides": list(opts.overrides),
               "split_shas": shas, "all": bool(opts.all), "streams": streams}
    manifest: dict[str, Any] = {
        "schema": MIRROR_SCHEMA, "tool": "gtdebug_capture.mirror", "capture_code_version": CAPTURE_CODE_VERSION,
        "state": "running", "created_utc": utc_now(), "finished_utc": None, "host": socket.gethostname(),
        "request": request,
        "remote": {**remote.as_dict(), "version": version, "recording_type": rtype_name},
        "config_local": {"local_version_dict": remote.local_version_dict, "local_version": remote.local_version},
        "selection": {"key": selection_key(shas), **sel.as_dict()},
        "method": {"call": DOWNLOAD_CALL, "plan": plan, "index_statistics": meta.get("partitions")},
        "local": None,
    }
    t0 = time.monotonic()
    with mirror_lock(out):
        write_manifest(out, manifest)
        try:
            say(f"downloading {sel.recordings} recording(s) (catalog + raw data) into {out}")
            env.download(plan, rtype)
            local_v = int(env.local_version(local_index_path(out, remote.folder), remote.full_name))
            ltable, _ = env.recordings(str(local_index_path(out, remote.folder)), remote.full_name, local_v)
            got = select_partitions(ltable, [])
            have = set(got.resolved)
            missing = [h for h in sel.resolved if h not in have]
            extra = sorted(have - set(sel.resolved)) if not sel.whole_split else []
            if missing:
                raise MirrorError(f"the mirror lacks split hashes {', '.join(missing)} after the download")
            if extra:
                say(f"WARN: the mirror holds {len(extra)} split hash(es) that were not asked for "
                    "(the split_hash filter did not apply?)")
            local = {"basepath": str(out), "dataset_name": remote.name, "full_name": remote.full_name,
                     "version": local_v, "index": str(local_index_path(out, remote.folder)),
                     "data_lake": str(Path(out) / "data_lake"), "recordings": got.recordings,
                     "split_hashes": sorted(have),
                     "version_override": version_override(opts.split, local_v, remote)}
            manifest["local"] = local
            # self-check: the capture's own config code must now resolve the mirror
            eff = env.effective_dataset(opts.config_name, opts.split, [*opts.overrides], capture_args(manifest))
            want = (str(out), remote.name)
            if (str(eff.get("basepath")), str(eff.get("name"))) != want or \
                    eff.get("version") not in (None, local_v):
                raise MirrorError(f"the capture config would not read the mirror: {eff} (want {want}, v{local_v})")
            manifest["self_check"] = {"effective": eff, "ok": True}
            manifest["state"] = "complete"
        except BaseException as e:
            manifest["state"] = "failed"
            manifest["error"] = f"{type(e).__name__}: {e}"
            raise
        finally:
            manifest["finished_utc"] = utc_now()
            manifest["seconds"] = round(time.monotonic() - t0, 1)
            write_manifest(out, manifest)
    say(f"mirror complete in {manifest['seconds']} s: {local['recordings']} recording(s), "
        f"{remote.full_name} v{local_v} at {out}")
    for line in usage_lines(manifest, opts.config_name, opts.split, shas):
        print(line, flush=True)
    return 0


# ----------------------------------------------------------------------------------------------------------------
# model-environment glue (reference imports only here; not run in the workspace tests)
# ----------------------------------------------------------------------------------------------------------------

class LoomyEnv:
    """Builds configs with run_capture.build_config, reads Loomy indices and calls the Loomy downloader."""

    def __init__(self, reference: Path, workspace: Path, work_dir: Path) -> None:
        self.reference = reference
        self.workspace = workspace
        self.work_dir = work_dir

    def check_output(self, out: Path) -> None:
        safety.assert_output_allowed(out, reference=self.reference, require_inside_workspace=False)
        safety.assert_not_inside_any(out, [p for p in os.environ.get("PYTHONPATH", "").split(os.pathsep) if p])

    def _config(self, config_name: str, split: str, overrides: list[str], data_args: list[str] | None = None) -> Any:
        from . import run_capture as rc

        argv = ["--config_name", config_name, "--split", split, *(data_args or [])]
        if overrides:
            argv += ["--overrides", *overrides]
        args = rc.parse_args(argv)
        config, _notes = rc.build_config(args, self.work_dir, self.reference)
        return config

    def build_config(self, config_name: str, split: str, overrides: list[str]) -> Any:
        return self._config(config_name, split, overrides)

    def usage_mapping(self) -> dict:
        from xtorch_common.datasets.loomy.definitions import USAGE_LOOMY_NAME_MAPPING

        return dict(USAGE_LOOMY_NAME_MAPPING)

    def reference_names(self, basepath: str, name: str, split: str) -> tuple[str, str]:
        from xcontract.data.definitions.usage import Usage
        from xtorch_common.datasets.loomy.dataset import get_dataset_index_location, get_dataset_name

        return get_dataset_index_location(basepath, Usage[split]), get_dataset_name(name, Usage[split])

    def dataset_metadata(self, index: str, full_name: str, version: int | None) -> dict:
        from xtorch_extensions.datasets.loomy.dataset_handling import get_dataset_metadata

        md = get_dataset_metadata(index, full_name, version)

        def _stats(st: Any) -> dict:
            return {"recordings": int(getattr(st, "num_recordings", 0) or 0),
                    "samples": int(sum((getattr(st, "sample_count", None) or {}).values()))}

        parts = {int(k): _stats(v) for k, v in (getattr(md, "stats_by_partition", None) or {}).items()}
        return {"version": int(md.version), "recordings": _stats(md.stats)["recordings"], "partitions": parts}

    def recordings(self, index: str, full_name: str, version: int | None) -> tuple[Any, Any]:
        from xtorch_extensions.datasets.loomy.dataset_handling import get_all_recordings_metadata

        arrow, _df, rtype = get_all_recordings_metadata(index, full_name, version, frozenset(RECORDING_COLUMNS))
        return arrow, rtype

    def download(self, plan: dict, recording_type: Any) -> None:
        import importlib

        def _get(module: str, name: str) -> Any:   # model-environment modules (not installed in the workspace venv)
            return getattr(importlib.import_module(module), name)

        column = _get("sqlalchemy", "column")
        CredentialRegistry = _get("azure_tools.credential", "CredentialRegistry")
        DEFAULT_LOGGING_CONFIG = _get("loomy.orchestration.logging.config", "DEFAULT_LOGGING_CONFIG")
        PipelineConfig = _get("loomy.orchestration.pipeline_config", "PipelineConfig")
        StorageConfig = _get("loomy.orchestration.pipeline_config", "StorageConfig")
        ProcessConfig = _get("loomy.orchestration.process_config", "ProcessConfig")
        download_dataset = _get("loomy.tools.download_dataset", "download_dataset")
        StreamName = _get("loomy_usecases.ada.definitions", "StreamName")
        get_ada_registry_mapping = _get("loomy_usecases.ada.type_registration", "get_ada_registry_mapping")

        CredentialRegistry.register_defaults()
        process = ProcessConfig(registry_mapping=get_ada_registry_mapping(), logging=DEFAULT_LOGGING_CONFIG)
        input_config = PipelineConfig(storage=StorageConfig(**plan["input_storage"]), process=process)
        output_config = PipelineConfig(storage=StorageConfig(**plan["output_storage"]), process=process)
        streams = plan["streams"] or [s.value for s in StreamName]
        # filter on the dataset's OWN recording type: Loomy ignores (with a warning) a filter for a type the index does
        # not hold, which would download the whole split (download_ada_dataset hard-codes AdaRecording)
        flt = {recording_type: column("split_hash").in_(plan["split_hashes"])} if plan["split_hashes"] else None
        download_dataset(input_config=input_config, output_config=output_config, output_streams=set(streams),
                         required_streams=set(), dataset_version=plan["dataset_version"],
                         partition_id=plan["partition_id"], limit_recordings=plan["limit_recordings"],
                         recording_type_to_filter=flt)

    def local_version(self, index: Path, full_name: str) -> int:
        from xtorch_extensions.datasets.loomy.dataset_handling import get_dataset_index

        v = get_dataset_index(str(index)).get_latest_version(full_name)
        if v is None:
            raise MirrorError(f"no {full_name} in the local index {index} after the download")
        return int(v)

    def effective_dataset(self, config_name: str, split: str, overrides: list[str], cap_args: list[str]) -> dict:
        from xcontract.data.definitions.usage import Usage

        config = self._config(config_name, split, overrides, list(cap_args))
        ldc = config.loomy_data_config
        return {"basepath": str(ldc.get_effective_dataset_basepath()), "name": ldc.get_effective_dataset_name(),
                "version": (ldc.get_effective_dataset_version() or {}).get(Usage[split])}


# ----------------------------------------------------------------------------------------------------------------
# CLI
# ----------------------------------------------------------------------------------------------------------------

def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(prog="gtdebug_capture.mirror", description=__doc__.split("\n")[0])
    p.add_argument("--config_name", "--config-name", dest="config_name",
                   default="sparse_detection_temporal_1v5r_loomy_trifocal")
    p.add_argument("--split", default="TEST", help="xtorch Usage member (TEST, VALIDATION, TINY_VAL, ...)")
    p.add_argument("--split_sha", "--split-sha", dest="split_sha", action="append", default=None,
                   help="mirror only recordings of these split SHAs (full or >= 7-char prefix); comma-separated or "
                        "repeated")
    p.add_argument("--all", action="store_true", help="confirm mirroring the whole split (no --split_sha)")
    p.add_argument("--overrides", nargs="*", action="extend", default=[], help="config overrides, as run_capture")
    p.add_argument("--out", default=None, help="mirror folder (default <root>/<dataset>_<usage>/v<N>/<selection>)")
    p.add_argument("--root", default=None, help="root of the default mirror folders and of --find "
                                                "(default $GTDEBUG_MIRROR_ROOT or <workspace>/artifacts/data_mirror)")
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--run", action="store_true", help="download (default: dry run)")
    mode.add_argument("--dry-run", "--dry_run", dest="dry_run", action="store_true", help="only print the plan")
    p.add_argument("--no-index", "--no_index", dest="no_index", action="store_true",
                   help="dry run without reading the remote index (config resolution only)")
    p.add_argument("--streams", default=None, help="comma-separated Loomy stream names (default: all streams)")
    p.add_argument("--concurrency", type=int, default=None,
                   help="parallel downloads inside Loomy (LOOMY_ASYNC_POOL_NUM_CONCURRENT; Loomy default 4)")
    q = p.add_argument_group("use an existing mirror (stdlib only, no Loomy needed)")
    q.add_argument("--capture-args", "--capture_args", dest="capture_args", default=None, metavar="MIRROR",
                   help="print the run_capture options of this mirror, one per line")
    q.add_argument("--capture-args-for", "--capture_args_for", dest="capture_args_for", action="store_true",
                   help="find the newest complete mirror for --config_name / --split / --split_sha under --root and "
                        "print its run_capture options, one per line")
    q.add_argument("--find", action="store_true", help="list the complete mirrors for --config_name / --split / "
                                                       "--split_sha under --root")
    return p.parse_args(argv)


def mirror_root(opts: argparse.Namespace) -> Path:
    if opts.root:
        return Path(opts.root)
    if os.environ.get("GTDEBUG_MIRROR_ROOT"):
        return Path(os.environ["GTDEBUG_MIRROR_ROOT"])
    return safety.resolve_layout().output_root / "artifacts" / MIRROR_DIRNAME


def lookup_main(opts: argparse.Namespace) -> int:
    """--capture-args / --capture-args-for / --find (stdlib; usable from any python)."""
    if opts.capture_args:
        m = read_manifest(Path(opts.capture_args))
        if not m or m.get("state") != "complete":
            print(f"no complete mirror in {opts.capture_args} (run gtdebug_capture.mirror --run first)",
                  file=sys.stderr)
            return 2
        print("\n".join(capture_args(m)))
        return 0
    shas = parse_shas(opts.split_sha)
    root = mirror_root(opts)
    found = find_mirrors(root, opts.config_name, opts.split, shas if (shas or not opts.find) else None)
    if opts.find:
        for d, m in found:
            loc = m.get("local") or {}
            print(f"{d}  {loc.get('full_name')} v{loc.get('version')}  {loc.get('recordings')} recording(s)  "
                  f"{m.get('finished_utc')}")
        return 0 if found else 1
    if not found:
        print(f"no complete mirror for {opts.config_name} / {opts.split}"
              + (f" / split SHA {','.join(shas)}" if shas else " (whole split)") + f" under {root}; create one with "
              "MIRROR_RUN=1 sh commands/16_mirror_split.sh (same config, split, SPLIT_SHA) or set MIRROR_DIR",
              file=sys.stderr)
        return 2
    print("\n".join(capture_args(found[0][1])))
    return 0


def main(argv: list[str] | None = None) -> int:
    opts = parse_args(argv)
    try:
        if opts.capture_args or opts.capture_args_for or opts.find:
            return lookup_main(opts)
        try:
            shas = parse_shas(opts.split_sha)
        except ValueError as e:
            raise MirrorError(f"--split_sha: {e}") from e
        opts.split_sha = shas
        if opts.concurrency:
            os.environ["LOOMY_ASYNC_POOL_NUM_CONCURRENT"] = str(int(opts.concurrency))
        # --- isolation before any reference import (as run_capture) ------------------------------------------------
        layout = safety.resolve_layout()
        ws, reference = layout.output_root, layout.reference
        root = mirror_root(opts)
        work = ws / "artifacts" / MIRROR_DIRNAME / "_work" / (dt.datetime.now().strftime("%Y%m%dT%H%M%S")
                                                              + f"_{os.getpid()}")
        safety.apply_isolation(work, reference=reference, workspace_root=ws)
        cwd = work / "_env" / "cwd"
        cwd.mkdir(parents=True, exist_ok=True)
        os.chdir(cwd)
        env = LoomyEnv(reference, ws, work)
        return execute(opts, env, root)
    except (MirrorError, safety.SafetyError) as e:
        print(f"mirror: {e}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
