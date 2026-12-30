"""Read-ahead of a night: while the GPU computes one part, the files of the next part are read into the free memory (the page cache of Linux). Speed only: the
evaluator opens the same files as always and finds them there. Plan, review and limits: worklog/read_ahead.md.

Two halves. ``ReadAhead`` (standard library) is what the driver uses; whatever goes wrong switches it off with one line, the night goes on::

    ahead = ReadAhead(cmd, env, folder, say=n.say, debug=n.debug)
    ahead.ask("c000", config, now=[...], then=[...])   # part c000 begins; read what is left of it, then the recordings of the next one
    ahead.finish()

``main`` is the helper: one process for the whole night, because it reads the index of the dataset only once. Requests come as JSON lines on stdin, events go as
JSON lines to stdout. It ends when stdin ends, so it cannot outlive the driver."""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import queue
import re
import shutil
import subprocess
import sys
import threading
import time
from collections.abc import Callable, Iterable, Sequence
from pathlib import Path
from typing import Any

import debug_text as DT  # pyrefly: ignore[missing-import]
import load_meter as LM  # pyrefly: ignore[missing-import]

RESERVE_GB = 30.0  # of the free memory, left alone
LEAST_GB = 5.0  # with less room it is not worth it
BLOCK = 4 << 20
END_S = 5.0
FOUND = 0.95  # share of the files that must be in the data lake: else the dataset is built in another way than this expects

# The project's names for a stream -> the stream that is read (xtorch_common/datasets/loomy/definitions.py, TRIFOCAL_V03_MAPPING). None: nothing is read for it.
ALIAS: dict[str, str | None] = {
    "image_fc1": "image_fc1_l1_wide_v03_a", "image_tv_left": "image_tv_left_l0_label_v01_a", "image_tv_right": "image_tv_right_l0_label_v01_a",
    "image_tv_front": "image_tv_front_l0_label_v01_a", "image_tv_rear": "image_tv_rear_l0_label_v01_a", "lidar_velodyne_emc": "lidar_motion_compensated_ref_center",
    "input_cam_sys_calib": None, "label_multiview_vehicle": None}
RADARS = ("radar_combined_gen5", "radar_combined_gen7")  # the radar loader names no stream: it takes the one that is there (multimodal_dataset.py, _radar_handler)

_KEY = re.compile(r"^([^\s#:'\"\-][^:]*?)\s*:(?:\s+(.*))?$")


class NotPossible(RuntimeError):
    """The reason is for the reader of the log: no paths, no names of recordings."""


# ------------------------------------------------------------------------------------------------ which streams the evaluator reads
def streams_of(config: str) -> list[str]:
    """Names of the streams in the settings the evaluator resolved (``composed_config.yaml``), as the project looks them up. No yaml library."""
    above: list[tuple[int, str]] = []
    found: dict[str, None] = {}
    for line in config.splitlines():
        text = line.strip()
        depth = len(line) - len(line.lstrip())
        item = False
        while text.startswith("- "):
            text, depth, item = text[2:].lstrip(), depth + 2, True
        m = _KEY.match(text)
        while above and above[-1][0] >= depth:
            above.pop()
        path = [name for _d, name in above]
        if m:
            path.append(m[1])
            above.append((depth, m[1]))
        elif not item:
            continue
        if path[:1] != ["loomy_data_config"]:
            continue
        value = ((m[2] or "") if m else text).strip().strip("'\"").lower()
        if path[1:2] == ["input_stream_configs"]:
            if not m and path[-1] == "input_columns":
                name = ALIAS.get(value, value)
                if name:
                    found[name] = None
            elif m and m[1] == "batch_key" and value.rsplit(".", 1)[-1] in ("radar", "radar_pointcloud"):
                found.update(dict.fromkeys(RADARS))
        elif path[1:2] == ["task_stream_configs"] and m and m[1] == "input_stream_name" and value:
            found[value] = None
    return list(found)


class Index:
    """Which files a recording needs. ``files`` are in the order of their place on the disk; a recording is a set of places in this list."""

    def __init__(self, data: str, split: str, name: str, version: int, streams: Sequence[str]) -> None:
        from sensor_state_loomy.catalog import Catalog  # pyrefly: ignore[missing-import]

        catalog = Catalog(data, split, name, version)
        self.files = LM.files_of(data, split) or []
        place = {Path(f).stem: i for i, f in enumerate(self.files)}
        self.parts: dict[str, set[int]] = {}
        self.streams: dict[str, int] = {}  # stream -> files
        asked = missing = 0
        for r in catalog.recordings():
            mine = self.parts.setdefault(str(r.get("split_hash")), set())
            for s in streams:
                stream = catalog.stream(r, s)
                for d in catalog.sample_digests(stream) if stream else ():
                    asked += 1
                    if d in place:
                        mine.add(place[d])
                        self.streams[s] = self.streams.get(s, 0) + 1
                    else:
                        missing += 1
        if unknown := [s for s in streams if s.startswith(("image", "lidar")) and s not in self.streams]:
            raise NotPossible(f"the evaluator reads {', '.join(unknown)}, which this dataset does not list")
        if not self.streams or missing > (1 - FOUND) * asked:
            raise NotPossible(f"{missing} of {asked} files are not in the data lake of the dataset")

    def of(self, recordings: Iterable[str]) -> list[int]:
        return sorted(set().union(*(self.parts.get(r, set()) for r in recordings)))


# ------------------------------------------------------------------------------------------------ the helper
class Reader:
    """Reads parts into the memory and lets go of old ones. ``busy()`` True = a new request is there: stop after this file."""

    def __init__(self, files: Sequence[str], room: float, busy: Callable[[], bool], tell: Callable[..., None], clock: Callable[[], float] = time.monotonic) -> None:
        self.files, self.room, self.busy, self.tell, self.clock = files, room, busy, tell, clock
        self.size: dict[int, int] = {}  # what is in the memory because of us, in the order it was read

    def share(self, want: Sequence[int]) -> float:
        return sum(i in self.size for i in want) / len(want) if want else 1.0

    def _make_room(self, keep: set[int], bytes_next: float) -> bool:
        """Oldest first, never what this part or the next one needs. False = there is no more room."""
        held = sum(self.size.values())
        for i in [i for i in self.size if i not in keep]:
            if held + bytes_next <= self.room:
                break
            LM.forget_files([self.files[i]])
            held -= self.size.pop(i)
        return held + bytes_next <= self.room

    def read(self, part: str, want: Sequence[int], keep: set[int]) -> bool:
        """True = all of it is in the memory."""
        todo = [i for i in want if i not in self.size]
        t0, got, held = self.clock(), 0, sum(self.size.values())
        for i in todo:
            if self.busy():
                break
            if held > self.room:
                if not self._make_room(keep, 0.02 * self.room):  # a little more than needed: not again for every file
                    self.tell("full", part=part)
                    break
                held = sum(self.size.values())
            n = 0
            with contextlib.suppress(OSError):  # the evaluator will say what is wrong with it
                fd = os.open(self.files[i], os.O_RDONLY)
                try:
                    while block := os.read(fd, BLOCK):
                        n += len(block)
                finally:
                    os.close(fd)
            self.size[i] = n
            got, held = got + n, held + n
        share = self.share(want)
        if todo:
            self.tell("read", part=part, files=len(want), bytes=got, seconds=round(self.clock() - t0, 1), share=round(share, 3))
        return share == 1.0


def main() -> int:
    ap = argparse.ArgumentParser(description="Reads the files of coming parts into the free memory. Started by overnight.py")
    for name in ("--data", "--split", "--name"):
        ap.add_argument(name, required=True)
    ap.add_argument("--version", type=int, default=0)
    a = ap.parse_args()
    asked: queue.Queue[dict[str, Any]] = queue.Queue()

    def listen() -> None:
        with contextlib.suppress(ValueError, OSError):
            for line in sys.stdin:
                asked.put(json.loads(line))
        os._exit(0)  # the driver is gone or has finished: also in the middle of a file

    def tell(event: str, **what: Any) -> None:
        print(json.dumps({"event": event, **what}), flush=True)

    threading.Thread(target=listen, daemon=True).start()
    try:
        serve(a, asked, tell)
    except NotPossible as exc:
        tell("error", why=str(exc))
    except Exception as exc:
        tell("error", why=type(exc).__name__)  # its text may hold paths
    return 0


def serve(a: argparse.Namespace, asked: queue.Queue[dict[str, Any]], tell: Callable[..., None]) -> None:
    free = LM.free_ram_gb()
    reserve = float(os.environ.get("READ_AHEAD_RESERVE_GB") or RESERVE_GB)
    room = ((free or 0) - reserve) * 1e9
    if room < LEAST_GB * 1e9:
        raise NotPossible(f"{'not known how much' if free is None else f'only {free:.0f} GB'} memory is free, {reserve + LEAST_GB:.0f} GB are needed")
    index: Index | None = None
    reader: Reader | None = None
    ask = asked.get()
    while True:
        if index is None or reader is None:
            streams = wait_for_streams(Path(ask["config"]), lambda: not asked.empty())
            if streams is None:
                ask = asked.get()
                continue
            t = time.monotonic()
            index = Index(a.data, a.split, a.name, a.version, streams)
            reader = Reader(index.files, room, lambda: not asked.empty(), tell)
            tell("index", streams=index.streams, seconds=round(time.monotonic() - t, 1), room_gb=round(room / 1e9))
        now, then = index.of(ask["now"]), index.of(ask["then"])
        share, keep = reader.share(now), {*now, *then}
        if ask.get("expected"):
            tell("needed", part=ask["part"], share=round(share, 3))
        # what is left of the part that runs comes first: else the evaluator and this program want different places of the disk. A part nobody began is left alone
        if share == 0 or reader.read(ask["part"], now, keep):
            reader.read(ask["next"], then, keep)
        ask = asked.get()


def wait_for_streams(config: Path, other: Callable[[], bool]) -> list[str] | None:
    """The evaluator writes its settings before it predicts. None = another request came first."""
    before = ""
    while not other():
        with contextlib.suppress(OSError, UnicodeDecodeError):
            text = config.read_text(encoding="utf-8")
            if text and text == before:  # written to its end
                if streams := streams_of(text):
                    return streams
                raise NotPossible("the settings of the evaluator name no streams")
            before = text
        time.sleep(1.0)
    return None


# ------------------------------------------------------------------------------------------------ the side of the driver
def command(python: str, data: str, split: str, name: str, version: str) -> list[str]:
    """The helper with the lowest priority for processor and disk."""
    first = [*(["nice", "-n", "19"] if shutil.which("nice") else []), *(["ionice", "-c", "3"] if shutil.which("ionice") else [])]
    return [*first, python, "-B", str(Path(__file__).resolve()), "--data", data, "--split", split, "--name", name, "--version", version if version.isdigit() else "0"]


class ReadAhead:
    def __init__(self, cmd: Sequence[str], env: dict[str, str], folder: Path, *, say: Callable[..., None], debug: Callable[[Sequence[str]], None]) -> None:
        self.say, self.debug = say, debug
        self.out = folder / "read_ahead.jsonl"
        self.proc: subprocess.Popen[bytes] | None = None
        self._next = ""
        self._pos = 0
        self._sums = {"bytes": 0, "seconds": 0.0}
        self._shares: list[float] = []
        try:
            folder.mkdir(parents=True, exist_ok=True)
            with self.out.open("wb") as out, (folder / "read_ahead.log").open("wb") as err:
                self.proc = subprocess.Popen([*cmd], stdin=subprocess.PIPE, stdout=out, stderr=err, env=env)  # in the group of the driver: ended with it
        except OSError as exc:
            self._off(f"it could not be started ({type(exc).__name__})")

    def _off(self, why: str) -> None:
        self.say(f"read ahead: off, {why}. The run goes on without it")
        self._end()

    def _end(self) -> None:
        proc, self.proc = self.proc, None
        if proc is None:
            return
        with contextlib.suppress(OSError):
            if proc.stdin:
                proc.stdin.close()
        try:
            proc.wait(timeout=END_S)
        except subprocess.TimeoutExpired:
            proc.kill()
            with contextlib.suppress(subprocess.TimeoutExpired):  # it hangs in the disk: it ends when the disk answers
                proc.wait(timeout=END_S)

    def ask(self, part: str, config: Path, now: Sequence[str], then_part: str, then: Sequence[str]) -> None:
        """Part ``part`` begins now; ``then_part`` comes after it ("" = none)."""
        self.look()
        if self.proc is None or self.proc.stdin is None:
            return
        line = json.dumps({"part": part, "config": str(config), "now": [*now], "next": then_part, "then": [*then], "expected": self._next == part})
        self._next = then_part
        try:
            self.proc.stdin.write(line.encode() + b"\n")
            self.proc.stdin.flush()
        except (OSError, ValueError):
            self.look()
            if self.proc is not None:
                self._off("its program ended (see logs/read_ahead.log)")

    def look(self) -> None:
        """Say what the helper has written since the last look."""
        with contextlib.suppress(OSError):
            with self.out.open("rb") as fh:
                fh.seek(self._pos)
                text = fh.read()
            lines = text[:text.rfind(b"\n") + 1]
            self._pos += len(lines)
            for line in lines.splitlines():
                with contextlib.suppress(ValueError, KeyError, TypeError):
                    self._event(json.loads(line))

    def _event(self, e: dict[str, Any]) -> None:
        kind = e["event"]
        if kind == "error":
            self._off(e["why"])
        elif kind == "index":
            self.debug(DT.block("READ AHEAD", [("room", f"{e['room_gb']} GB", "of the free memory"), ("index read in", f"{e['seconds']:.0f} s"),
                                               *(("files", n, s) for s, n in e["streams"].items())], end=True))
        elif kind == "read":
            self._sums["bytes"] += e["bytes"]
            self._sums["seconds"] += e["seconds"]
            speed = f" ({e['bytes'] / 1e6 / e['seconds']:.0f} MB/s)" if e["seconds"] >= 1 else ""
            self.say(f"read ahead: {e['part']}: {e['bytes'] / 1e9:.1f} GB in {e['seconds']:.0f} s{speed}, {100 * e['share']:.0f} % of its files are in the memory")
        elif kind == "needed":
            self._shares.append(e["share"])
            if e["share"] < 1:
                self.say(f"read ahead: {e['part']} began with {100 * e['share']:.0f} % of its files in the memory: the disk is slower than the GPU here")
        elif kind == "full":
            self.say(f"read ahead: {e['part']} is larger than the free memory: the rest is read as always")

    def finish(self) -> None:
        """End the helper and say what it brought. More than one call is fine."""
        if self.proc is None:
            return
        self._end()
        self.look()
        if self._sums["bytes"] and self._sums["seconds"]:
            ready = f"; on average {100 * sum(self._shares) / len(self._shares):.0f} % of a part was in the memory when it began" if self._shares else ""
            self.say(f"read ahead: {self._sums['bytes'] / 1e9:.0f} GB in all, {self._sums['bytes'] / 1e6 / self._sums['seconds']:.0f} MB/s{ready}")


if __name__ == "__main__":
    raise SystemExit(main())
