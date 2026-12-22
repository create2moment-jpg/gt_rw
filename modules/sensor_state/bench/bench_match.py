"""Timing of ``add-run`` and ``match`` at scale, on SYNTHETIC data only (nothing real).

One small dataset (one recording: 40 frames x 50 labels, ego driving) is built by the normal build; its manifest is then
repeated for N recording keys (the same files, so the build time does not hide the time of the step measured). Stages run in
separate processes so that the peak memory of each is its own:

    python bench_match.py prepare STORE N          make the N-recording dataset version
    python bench_match.py addrun  STORE            add the synthetic run (up to ~220 boxes per frame)
    python bench_match.py match   STORE WORKERS [PATH_SCORE_MIN]   match it with the packaged rules (path facts of boxes from that
                                                   score up; default: the lowest stored score, DR-32)
"""

from __future__ import annotations

import ctypes
import ctypes.wintypes as wt
import sys
import time

import numpy as np


def peak_mb() -> float:
    """Peak working set of this process in MB (Windows); 0.0 elsewhere."""
    if sys.platform != "win32":
        return 0.0

    class Counters(ctypes.Structure):
        _fields_ = [("cb", wt.DWORD), ("PageFaultCount", wt.DWORD), ("PeakWorkingSetSize", ctypes.c_size_t),
                    ("WorkingSetSize", ctypes.c_size_t), ("a", ctypes.c_size_t), ("b", ctypes.c_size_t), ("c", ctypes.c_size_t),
                    ("d", ctypes.c_size_t), ("PagefileUsage", ctypes.c_size_t), ("PeakPagefileUsage", ctypes.c_size_t)]

    c = Counters()
    c.cb = ctypes.sizeof(c)
    kernel, psapi = ctypes.WinDLL("kernel32"), ctypes.WinDLL("psapi")
    kernel.GetCurrentProcess.restype = wt.HANDLE
    psapi.GetProcessMemoryInfo.argtypes = [wt.HANDLE, ctypes.c_void_p, wt.DWORD]
    psapi.GetProcessMemoryInfo(kernel.GetCurrentProcess(), ctypes.byref(c), c.cb)
    return c.PeakWorkingSetSize / 1e6


def key(i: int) -> str:
    return f"{i + 1:064x}"


def prepare(store: str, n: int) -> None:
    import sensor_state
    from sensor_state.readers.synthetic import SceneFrame, SceneRecording, box, ego_at, lidar_points, radar_points
    from sensor_state.store import open_existing, open_store, read_unit
    from sensor_state.store.formats import get_format

    ns = 1_000_000_000
    rng = np.random.default_rng(1)
    frames = []
    for f in range(40):
        labels = [box(t, (float(rng.uniform(3, 90)), float(rng.uniform(-8, 8)), 0.75), instance=f"o{t}") for t in range(50)]
        frames.append(SceneFrame(ns + f * ns // 2, labels, ego_at(5.0 * f, 0.0, 0.0, 10.0), radar_points([]), lidar_points([])))
    from sensor_state.readers.synthetic import SyntheticReader

    t0 = time.perf_counter()
    res = sensor_state.build(out=store, reader=SyntheticReader([SceneRecording(key=key(0), frames=frames)]))
    assert res.exit_code == 0, res.problems
    loc = open_existing(store)
    did, manifest = read_unit(loc, "dataset")  # type: ignore[misc]
    files = manifest["files"]
    for entry in files.values():
        one = next(iter(entry["recordings"].values()))
        entry["recordings"] = {key(i): one for i in range(n)}
        entry["rows"] = one["rows"] * n
    manifest["recordings"] = {**manifest.get("recordings", {}), "n": n}
    fmt = get_format(manifest.get("store", {}).get("format", "parquet"))
    st = open_store(store, fmt=fmt.name, options=fmt.options(**manifest["store"]["format_options"]))
    new_id = f"{int(did, 16) ^ 0x1234567:032x}"
    manifest["dataset_version"] = new_id
    st.commit("dataset", new_id, manifest, {"dataset_name": "bench", "recordings": n})
    print(f"prepared {n} recordings (one built in {time.perf_counter() - t0:.1f} s); peak {peak_mb():.0f} MB")


def addrun(store: str) -> None:
    from sensor_state.runs import add_run as ar
    from sensor_state.runs.commands import _store_for
    from sensor_state.runs.readers.synthetic import Noise, SyntheticPredictions, labels_from_store
    from sensor_state.store import open_existing, read_unit

    lab = labels_from_store(store)
    one = next(iter(lab.values()))
    loc = open_existing(store)
    manifest = read_unit(loc, "dataset")[1]  # type: ignore[index]
    keys = sorted(manifest["files"]["object"]["recordings"])
    base = SyntheticPredictions({keys[0]: one}, Noise(false_per_frame=60.0, false_frames=3, miss_rate=0.1))
    frames0, boxes0 = base.frames(keys[0]), base.boxes(keys[0])

    class Replay(SyntheticPredictions):
        """Every recording gets the boxes of the first one (making them is the synthetic generator's cost, not the importer's),
        but its own key, so every recording is a separate object on disk."""

        def recordings(self) -> list[str]:
            return keys

        def frames(self, recording_key: str):
            return frames0

        def boxes(self, recording_key: str):
            return boxes0

        def fingerprint(self, recording_key: str) -> str:
            return recording_key[-32:]

    src = Replay({keys[0]: one}, Noise(false_per_frame=60.0, false_frames=3, miss_rate=0.1))
    t0 = time.perf_counter()
    res, _ = ar.add_run(_store_for(store), src, run_name="bench")
    dt = time.perf_counter() - t0
    print(f"add-run: {res['recordings']} recordings, {res['predictions']} boxes ({res['predictions'] / res['evaluated_frames']:.0f} per frame) "
          f"in {dt:.1f} s; peak {peak_mb():.0f} MB")


def match(store: str, workers: int, path_score_min: float | None = None) -> None:
    from sensor_state.runs import commands

    t0 = time.perf_counter()
    res, problems = commands.match(store=store, run=None, dataset_version=None, rules_file=None, workers=workers, path_score_min=path_score_min)
    dt = time.perf_counter() - t0
    print(f"match: {res['recordings']} recordings, workers={workers}, path_score_min={path_score_min}, {dt:.1f} s, results {res['results']}, problems {len(problems)}; "
          f"peak {peak_mb():.0f} MB (this process)")


if __name__ == "__main__":
    {"prepare": lambda a: prepare(a[0], int(a[1])), "addrun": lambda a: addrun(a[0]),
     "match": lambda a: match(a[0], int(a[1]), float(a[2]) if len(a) > 2 else None)}[sys.argv[1]](sys.argv[2:])
