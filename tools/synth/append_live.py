"""Replay a finished run into a new run directory frame by frame, like a capture that is still running (W22 live tail).

    py -3.13 -I -B tools\\synth\\append_live.py --src artifacts/runs/synthetic_recorder --out artifacts/runs/_live_demo
    py -3.13 -I -B tools\\synth\\append_live.py --src ... --out ... --interval 0.5 --flush-every 10 --start 40

Per frame, in the source's write order (frames.jsonl when present, else sequence / index order): copy the images and
tensor bundle, then the frame JSON (a frame JSON that exists is complete, as in the capture), append the frame to
frames.jsonl, append the events fired at that frame to events.jsonl, update progress.json; every ``--flush-every``
frames rewrite manifest.json with the frames written so far (windows only in the final manifest, as the capture).
The workbench's Flight Recorder tab with "follow live" shows the frames and events arriving. Directories starting
with "_" are hidden from the run list; use a normal name (e.g. synthetic_recorder_live) to open it in the workbench.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
WS = os.path.dirname(os.path.dirname(HERE))
sys.dont_write_bytecode = True
sys.path.insert(0, os.path.join(WS, "backend"))

from gtdebug_backend import writer  # noqa: E402


def write_json(path: str, obj, indent=None) -> None:
    """writer.write_json, retried: on Windows os.replace fails while a reader (the backend) has the target open."""
    for k in range(100):
        try:
            writer.write_json(path, obj, indent=indent)
            return
        except PermissionError:
            if k == 99:
                raise
            time.sleep(0.02)


def _replace(src: str, dst: str) -> None:
    for k in range(100):
        try:
            os.replace(src, dst)
            return
        except PermissionError:
            if k == 99:
                raise
            time.sleep(0.02)


def _order(src: str, manifest: dict) -> list[tuple[str, int, str | None]]:
    fj = os.path.join(src, "frames.jsonl")
    if os.path.isfile(fj):
        with open(fj, encoding="utf-8") as f:
            rows = [json.loads(line) for line in f if line.strip()]
        return [(r["seq_id"], int(r["index"]), r.get("level")) for r in rows]
    return [(s["id"], int(f["index"]), None) for s in manifest["sequences"] for f in sorted(s["frames"], key=lambda f: f["index"])]


def _append(path: str, obj: dict) -> None:
    with open(path, "a", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(obj, separators=(",", ":")) + "\n")
        f.flush()


class LiveReplay:
    def __init__(self, src: str, out: str, flush_every: int = 10):
        self.src, self.out = os.path.abspath(src), os.path.abspath(out)
        with open(os.path.join(self.src, "manifest.json"), encoding="utf-8") as f:
            self.manifest = json.load(f)
        self.order = _order(self.src, self.manifest)
        self.events_by_frame: dict[tuple[str, int], list[dict]] = {}
        ep = os.path.join(self.src, "events.jsonl")
        if os.path.isfile(ep):
            with open(ep, encoding="utf-8") as f:
                for line in f:
                    if line.strip():
                        e = json.loads(line)
                        self.events_by_frame.setdefault((e["seq_id"], e["index"]), []).append(e)
        self.flush_every = max(1, int(flush_every))
        self.n = 0
        self.n_events = 0
        self.written: dict[str, list[dict]] = {}
        ts = {(s["id"], f["index"]): f.get("timestamp_ns", 0) for s in self.manifest["sequences"] for f in s["frames"]}
        self.ts = ts

    def start(self) -> None:
        if os.path.isdir(self.out):
            mp = os.path.join(self.out, "manifest.json")
            if os.path.isfile(mp):
                with open(mp, encoding="utf-8") as f:
                    if (json.load(f).get("source") or {}).get("kind") != "synthetic":
                        raise SystemExit(f"refusing to overwrite non-synthetic run at {self.out}")
            shutil.rmtree(self.out)
        os.makedirs(self.out)
        for name in ("frames.jsonl", "events.jsonl"):
            with open(os.path.join(self.out, name), "w"):
                pass
        self.flush_manifest(final=False)
        self.progress("running")

    def manifest_now(self, final: bool) -> dict:
        m = json.loads(json.dumps(self.manifest))
        m["run_id"] = os.path.basename(self.out)
        m["sequences"] = [dict(s, frames=sorted(self.written.get(s["id"], []), key=lambda f: f["index"]))
                          for s in self.manifest["sequences"] if s["id"] in self.written]
        rec = (m.get("source") or {}).get("recorder")
        if isinstance(rec, dict) and not final:
            rec["windows"] = []          # the capture writes the windows with the final manifest
            rec["num_events"] = self.n_events
        m.setdefault("source", {})["notes"] = (m["source"].get("notes") or "") + "; replayed live by tools/synth/append_live.py"
        return m

    def flush_manifest(self, final: bool) -> None:
        write_json(os.path.join(self.out, "manifest.json"), self.manifest_now(final), indent=1)

    def progress(self, state: str) -> None:
        last = None
        if self.n:
            s, i, _ = self.order[self.n - 1]
            last = {"seq_id": s, "index": i}
        write_json(os.path.join(self.out, "progress.json"), {"schema": "gtdebug.progress", "state": state,
                                                            "frames_written": self.n, "events": self.n_events,
                                                            "last": last, "updated": time.strftime("%Y-%m-%dT%H:%M:%S")})

    def step(self) -> bool:
        """Write the next frame; False when everything has been written."""
        if self.n >= len(self.order):
            return False
        seq, idx, level = self.order[self.n]
        fid = f"{idx:06d}"
        with open(os.path.join(self.src, "frames", seq, fid + ".json"), encoding="utf-8") as f:
            frame = json.load(f)
        for c in frame.get("cameras") or []:
            if c.get("image"):
                dst = os.path.join(self.out, *c["image"].split("/"))
                os.makedirs(os.path.dirname(dst), exist_ok=True)
                shutil.copyfile(os.path.join(self.src, *c["image"].split("/")), dst)
        if frame.get("tensors"):
            rel = frame["tensors"]
            for suffix in (".bin", ".idx.json"):
                a = os.path.join(self.src, *rel.split("/"))[:-4] + suffix
                if os.path.isfile(a):
                    b = os.path.join(self.out, *rel.split("/"))[:-4] + suffix
                    os.makedirs(os.path.dirname(b), exist_ok=True)
                    shutil.copyfile(a, b + ".part")
                    _replace(b + ".part", b)
        write_json(os.path.join(self.out, "frames", seq, fid + ".json"), frame)   # last: the frame is complete
        self.written.setdefault(seq, []).append({"index": idx, "timestamp_ns": self.ts.get((seq, idx), 0)})
        _append(os.path.join(self.out, "frames.jsonl"), {"n": self.n, "seq_id": seq, "index": idx,
                                                         "level": level or (frame.get("recorder") or {}).get("level"),
                                                         "t": round(time.time(), 3)})
        for e in self.events_by_frame.get((seq, idx), []):
            _append(os.path.join(self.out, "events.jsonl"), e)
            self.n_events += 1
        self.n += 1
        if self.n % self.flush_every == 0:
            self.flush_manifest(final=False)
        self.progress("running")
        return True

    def finish(self) -> None:
        self.flush_manifest(final=True)
        self.progress("finished")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--src", required=True, help="finished run to replay")
    ap.add_argument("--out", required=True, help="run directory to write (replaced if it is a synthetic run)")
    ap.add_argument("--interval", type=float, default=0.5, help="seconds between frames")
    ap.add_argument("--flush-every", type=int, default=10, help="rewrite manifest.json every N frames (as the capture)")
    ap.add_argument("--start", type=int, default=0, help="frames written immediately before pacing starts")
    ap.add_argument("--max-frames", type=int, default=None, help="stop after N frames (no final manifest)")
    a = ap.parse_args(argv)
    r = LiveReplay(a.src, a.out, a.flush_every)
    r.start()
    total = len(r.order) if a.max_frames is None else min(len(r.order), a.max_frames)
    print(f"replaying {total} frames of {a.src} into {r.out}", flush=True)
    while r.n < total and r.step():
        if r.n > a.start:
            time.sleep(max(0.0, a.interval))
    if a.max_frames is None or r.n >= len(r.order):
        r.finish()
    print(f"done: {r.n} frames, {r.n_events} events", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
