"""Stands in for the project's evaluate.py in tests: same arguments, writes a saver folder in the saver's format
(``write_saver_folder`` of the sensor_state tests) from the labels of the dataset, so that facts and predictions link.
Test switches (environment): FAKE_STATE (marker folder), FAKE_CRASH / FAKE_DROP / FAKE_OOM (hash prefixes, first attempt only),
FAKE_FOREIGN (add a frame of a recording nobody asked for),
FAKE_TAIL (hash prefixes that lose their last 2 frames when batch > 1), FAKE_SHORT (the same, whatever the batch)."""

from __future__ import annotations

import json
import math
import os
import re
import sys
from pathlib import Path


def main() -> int:
    argv = sys.argv[1:]
    ov = argv[argv.index("--overrides") + 1:]
    kv = dict(x.split("=", 1) for x in ov)
    Path("outputs").mkdir(exist_ok=True)
    Path("outputs/composed_config.yaml").write_text("runtime_environment: LOCAL\nbev_layout:\n  x_min: -32.0\n  x_max: 96.0\n", encoding="utf-8")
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
    dropped = os.environ.get("FAKE_DROP", "")
    drop = first_time("drop", dropped)
    from run_sources import pbox, write_saver_folder
    from sensor_state.core.spec import LinkConfig
    from sensor_state_loomy import Params
    from sensor_state_loomy.reader import LoomyReader

    p = Params()
    version_text = kv["loomy_data_config.local_dataset_version"]
    m = re.search(r"Usage\.(\w+): (\d+)", version_text)
    assert m is not None, version_text
    split, version = m.group(1), int(m.group(2))
    folder = {"TRAINING": "train", "TEST": "test"}.get(split, split.lower())
    rd = LoomyReader(kv["loomy_data_config.local_dataset_basepath"], folder, LinkConfig(), p.label_stream, p.task, "",
                     kv["loomy_data_config.local_dataset_name"], version, "", "")
    seqs: dict[str, list] = {}
    for h in hashes:
        if drop and h.startswith(dropped.split(",")[0]):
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
    if os.environ.get("FAKE_FOREIGN"):
        seqs["f" * 64 + "_x"] = [(1, [])]
    dump = kv["task_configs.sparse_detection.prediction_saver_callback_config.dump_dir"]
    write_saver_folder(Path(dump), seqs, threshold=float(kv["task_configs.sparse_detection.prediction_saver_callback_config.confidence_threshold"]))
    print("fake evaluation done", len(seqs))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
