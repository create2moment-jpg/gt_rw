"""Stands in for the project's evaluate.py in tests: same arguments, writes a saver folder in the saver's format
(``write_saver_folder`` of the sensor_state tests) from the labels of the dataset, so that facts and predictions link.
Test switches (environment): FAKE_STATE (marker folder), FAKE_CRASH / FAKE_DROP / FAKE_OOM (hash prefixes, first attempt only),
FAKE_DEAD (every start ends with this line and exit 1),
FAKE_FOREIGN (add a frame of a recording nobody asked for),
FAKE_TWICE (hash prefix: its frames also come from a second recording, as another task of the config would give them),
FAKE_LATE (hash prefix: exit 1 after the folder is written), FAKE_MISSING_KEYS (that many weights are not in the checkpoint),
FAKE_RANGE (the lines of map_detection_ranges in the resolved settings; empty = it has none),
FAKE_GRID (x_min x_max y_min y_max of the box label loader in them; empty = it has none),
FAKE_TAIL (hash prefixes that lose their last 2 frames when batch > 1), FAKE_SHORT (the same, whatever the batch),
FAKE_SLOW (it says when it begins to read the data, as the real one does, and predicts for so many seconds),
FAKE_FILL (ends with an error when it shall fill up the last batches),
FAKE_METRICS (a file: the metrics.csv its own metrics would leave),
FAKE_PROFILE (what it does with the profiler on: "ok" = writes what the profiler would write, "crash" = ends with an error)."""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys
import time
from pathlib import Path


def options(argv: list[str]) -> argparse.Namespace:
    """The command line as xtorch_common/config/config_manager.py (get_arg_parser) takes it: a value it would refuse ends with exit 2 here too."""
    p = argparse.ArgumentParser(prog="evaluate.py")
    p.add_argument("--config_name", required=True)
    p.add_argument("--run_mode", choices=["short", "medium", "long"])
    p.add_argument("--environment", choices=["LOCAL", "AZURE", "DT_FLOW", "KUBERNETES"])
    p.add_argument("--input_folder", type=Path)
    p.add_argument("--output_folder", type=Path)
    p.add_argument("--overrides", action="append", nargs="*")
    return p.parse_args(argv)


def main() -> int:
    argv = sys.argv[1:]
    ov = [x for part in options(argv).overrides for x in part]
    kv = dict(x.split("=", 1) for x in ov)
    if os.environ.get("FAKE_DEAD"):
        print("loading\n" + os.environ["FAKE_DEAD"])
        return 1
    if os.environ.get("FAKE_PROFILE") and os.environ.get("GTWB_PART_PROFILE"):
        if os.environ["FAKE_PROFILE"] == "crash":
            print("RuntimeError: it does not like the profiler")
            return 1
        Path(os.environ["GTWB_PART_PROFILE"]).write_text(json.dumps({
            "schema": 1, "batches": 60, "counted": 40, "batch_ms": 200.0, "stages_ms": {"[_PredictionLoop].predict_next": 122.0, "[model]": 60.0}, "trainer_s": 40.0,
            "ready_s": 70.0, "model_found": True, "block_batches": 10, "blocks_ms": {"encoder": 50.0, "head": None}}), encoding="utf-8")
    Path("outputs").mkdir(exist_ok=True)
    ranges = os.environ.get("FAKE_RANGE", "PassengerCar=500,Pedestrian=500")  # far: by default every label counts
    grid = os.environ.get("FAKE_GRID", "-500 500 -500 500").split()
    loader = ("loomy_data_config:\n  task_stream_configs:\n    sparse_detection:\n    - batch_key: boxes\n      data_loader_config:\n        bev_layout:\n"
              + "".join(f"          {k}: {v}\n" for k, v in zip(("x_min", "x_max", "y_min", "y_max"), grid, strict=True)) + "        max_box_count: 250\n") if grid else ""
    Path("outputs/composed_config.yaml").write_text(loader + "runtime_environment: LOCAL\nbev_layout:\n  x_min: -32.0\n  x_max: 96.0\n" + (
        "task_configs:\n  sparse_detection:\n    metric_configs:\n      detection_kpis:\n        map_detection_ranges:\n"
        + "".join(f"          {x.replace('=', ': ')}\n" for x in ranges.split(",")) if ranges else ""), encoding="utf-8")
    if os.environ.get("FAKE_CONFIG"):
        Path("outputs/composed_config.yaml").write_text(Path(os.environ["FAKE_CONFIG"]).read_text(encoding="utf-8"), encoding="utf-8")
    Path("argv.json").write_text(json.dumps(argv), encoding="utf-8")
    hashes = re.findall(r'"([0-9a-f]{64})"', kv["loomy_data_config.recordings"])
    state = Path(os.environ.get("FAKE_STATE", ".")) / "marks"
    state.mkdir(parents=True, exist_ok=True)

    def first_time(tag: str, wanted: str) -> bool:
        if not any(h.startswith(p) for h in hashes for p in wanted.split(",") if p):
            return False
        mark = state / tag
        if mark.exists():
            return False
        mark.write_text("x")
        return True

    batch = int(kv["loomy_data_config.batch_size_val"])
    if os.environ.get("FAKE_OOM") and batch > 1 and any(h.startswith(os.environ["FAKE_OOM"]) for h in hashes):
        print("torch.OutOfMemoryError: CUDA out of memory.")
        return 1
    if first_time("crash", os.environ.get("FAKE_CRASH", "")):
        print("Traceback: boom")
        return 1
    lost = int(os.environ.get("FAKE_MISSING_KEYS", "0"))
    if lost:  # the line of xtorch/training/checkpoint/loading.py
        print("2026-01-01 00:00:00 xtorch.training.checkpoint.loading[1][MainThread] INFO Missing key(s) in state_dict: "
              + ", ".join(f'"_model.head.{i}.weight"' for i in range(lost)) + ". ")
    if os.environ.get("FAKE_SLOW"):  # loomy/dataset.py says it once for a summary and once for the predictions
        print("WARNING Starting new iterator\nsummary\nWARNING Starting new iterator", flush=True)
        time.sleep(float(os.environ["FAKE_SLOW"]))
        if os.environ.get("FAKE_FILL") and kv.get("loomy_data_config.drop_last") == "false":
            print("RuntimeError: no fill frame for this sensor")
            return 1
    dropped = os.environ.get("FAKE_DROP", "")
    drop = first_time("drop", dropped)
    from run_sources import pbox, write_saver_folder
    from sensor_state.core.spec import LinkConfig
    from sensor_state_loomy import Params
    from sensor_state_loomy.reader import LoomyReader

    p = Params()
    # as the project reads them: the recordings always under TEST, the split from predict_usage, the version under that split
    assert kv["loomy_data_config.recordings"].startswith("{Usage.TEST: ["), kv["loomy_data_config.recordings"]
    split = kv.get("loomy_data_config.predict_usage", "TEST")
    version_text = kv["loomy_data_config.local_dataset_version"]
    m = re.search(rf"Usage\.{split}: (\d+)", version_text)
    assert m is not None, version_text
    version = int(m.group(1))
    folder = {"TRAINING": "train", "TEST": "test"}.get(split, split.lower())
    rd = LoomyReader(kv["loomy_data_config.local_dataset_basepath"], folder, LinkConfig(), p.label_stream, p.task, "",
                     kv["loomy_data_config.local_dataset_name"], version, "", "")
    seqs: dict[str, list] = {}
    for h in hashes:
        if drop and h.startswith(dropped.split(",")[0]):
            continue
        if os.environ.get("FAKE_LEAVE") and h.startswith(os.environ["FAKE_LEAVE"]):   # left out always, as a recording without the task
            continue
        listing = []
        for fr in rd.frames(h):
            boxes = []
            for i, b in enumerate(rd.labels(h, fr.index)):
                if b.kind != "object":
                    continue
                boxes.append(pbox(b.center[0], b.center[1], 0.9, yaw_deg=math.degrees(b.yaw_rad), track=i + 1,
                                  cls=b.label_class or "PassengerCar", length=b.size[0], width=b.size[1], z=b.center[2]))
            listing.append((fr.frame_time_ns, boxes))
        tail = os.environ.get("FAKE_TAIL", "")
        short = os.environ.get("FAKE_SHORT", "")
        if (tail and batch > 1 and h.startswith(tail)) or (short and h.startswith(short)):
            listing = listing[:-2]
        seqs[h + "_rec1"] = listing
        twice = os.environ.get("FAKE_TWICE", "")
        if twice and h.startswith(twice):
            seqs[h + "_rec2"] = listing
    if os.environ.get("FAKE_FOREIGN"):
        seqs["f" * 64 + "_x"] = [(1, [])]
    dump = kv["task_configs.sparse_detection.prediction_saver_callback_config.dump_dir"]
    write_saver_folder(Path(dump), seqs, threshold=float(kv["task_configs.sparse_detection.prediction_saver_callback_config.confidence_threshold"]))
    if os.environ.get("FAKE_METRICS"):
        folder = Path("outputs/csv/monitoring/version_0")
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "metrics.csv").write_text(Path(os.environ["FAKE_METRICS"]).read_text(encoding="utf-8"), encoding="utf-8")
    late = os.environ.get("FAKE_LATE", "")
    if late and any(h.startswith(late) for h in hashes):
        print("Traceback: the metrics of the project failed")
        return 1
    print("fake evaluation done", len(seqs))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
