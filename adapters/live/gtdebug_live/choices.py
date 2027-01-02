"""Is the tracking worth it? One captured run again with tracked queries, own motion and their number changed, as one table.

    python -m gtdebug_live.choices --from-run <run with head_inputs/> --runs artifacts/runs --out artifacts/head_choices

Every variant is a head-only re-run (``gtdebug_live.head_replay``) in a process of its own and stays as a run that can be
opened in Compare. A finished variant is not repeated, so the same call goes on after a stop. Standard library only.

Exit codes: 0 all variants in the table; 1 some failed (the table holds the rest); 2 the settings are not usable.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

from . import choices_table as T


def variants(slots: int, keep: list[int] | None = None) -> list[dict[str, Any]]:
    """What is run. ``slots`` = queries the model carries to the next frame."""
    out: list[dict[str, Any]] = [{"key": "as_trained", "title": "As trained", "preset": "none"},
           {"key": "no_tracked", "title": "No tracked queries", "preset": "no_memory"},
           {"key": "ego_off", "title": "Own motion off", "preset": "ego_off"},
           {"key": "ego_no_yaw", "title": "Own turning off", "preset": "ego_no_yaw"},
           {"key": "ego_no_travel", "title": "Own travel off", "preset": "ego_no_translation"}]
    for n in keep if keep is not None else [slots // 2, slots // 4, slots // 8]:
        if not 0 < n < slots:
            raise SystemExit(f"tracked queries kept must be between 1 and {slots - 1}, got {n}")
        out.append({"key": f"tracked_{n}", "title": f"{n} of {slots} tracked", "preset": "fewer_tracked", "keep": n})
    return out


def read(path: Path) -> dict | None:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


def finished(run: Path, frames: dict[str, list[int]]) -> bool:
    """A re-run is only used when it holds every frame that is asked for."""
    m = read(run / "manifest.json")
    return bool(m) and T.frames_of(m) == frames and all((run / "frames" / s / f"{i:06d}.json").is_file()
                                                        for s, idx in frames.items() for i in idx)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--from-run", required=True)
    p.add_argument("--runs", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--python", default=sys.executable)
    p.add_argument("--keep", default="", help="numbers of tracked queries to try, with commas (default: half, a quarter, an eighth)")
    p.add_argument("--seq", default="")
    p.add_argument("--checkpoint", default="")
    a = p.parse_args(argv)

    src = a.runs / a.from_run
    model = read(src / "manifest.json")
    saved = read(src / "head_inputs" / "head_inputs.json")
    if model is None or saved is None:
        print(f"{a.from_run} has no saved head inputs: evaluate the checkpoint again with 'Save head inputs' ticked", file=sys.stderr)
        return 2
    slots = T.memory_slots(model)
    if not slots:
        print("this model carries no queries from frame to frame, so there is nothing to compare", file=sys.stderr)
        return 2
    try:
        keep = [int(x) for x in a.keep.split(",") if x.strip()] or None
    except ValueError:
        print(f"tracked queries to try must be numbers with commas, got {a.keep!r}", file=sys.stderr)
        return 2
    want = {s.strip() for s in a.seq.split(",") if s.strip()}
    frames = {s: i for s, i in T.saved_frames(src).items() if not want or s in want}
    if not frames:
        print("no saved frames for these sequences", file=sys.stderr)
        return 2
    todo = variants(slots, keep)
    print(f"{len(todo)} variants, {len(frames)} recordings, {sum(map(len, frames.values()))} frames each", flush=True)

    tag = T.selection_tag(frames)
    rows: list[dict] = []
    failed: list[str] = []
    for n, v in enumerate(todo, 1):
        base = f"{a.from_run}__{v['key']}_{tag}"
        have = [r for r in sorted(a.runs.glob(base + "*")) if finished(r, frames)]
        if have:
            print(f"[{n}/{len(todo)}] {v['title']}: already there", flush=True)
            rows.append(dict(v, run=have[-1].name))
            continue
        run_id = base if not (a.runs / base).exists() else f"{base}_{time.strftime('%m%d_%H%M%S')}"
        cmd = [a.python, "-B", "-m", "gtdebug_live.head_replay", "--from-run", a.from_run, "--preset", v["preset"], "--run_id", run_id]
        cmd += ["--keep", str(v["keep"])] if "keep" in v else []
        cmd += ["--seq", ",".join(frames)] if want else []
        cmd += ["--checkpoint", a.checkpoint] if a.checkpoint else []
        print(f"[{n}/{len(todo)}] {v['title']}: starts", flush=True)
        code = subprocess.run(cmd, check=False).returncode
        if code == 0 and finished(a.runs / run_id, frames):
            rows.append(dict(v, run=run_id))
            continue
        failed.append(v["title"])
        print(f"[{n}/{len(todo)}] {v['title']}: FAILED (exit {code}), its own message is above", flush=True)
        if v["key"] == "as_trained":      # everything is compared with it
            print("without the unchanged run there is nothing to compare with, so the series ends here", file=sys.stderr)
            return 1

    result = T.build(a.runs, model, rows, frames)
    result["failed"] = failed
    out = a.out / f"{a.from_run}_{tag}"
    out.mkdir(parents=True, exist_ok=True)
    (out / "table.json").write_text(json.dumps(result, indent=1), encoding="utf-8")
    text = T.render(result)
    (out / "table.md").write_text(text, encoding="utf-8")
    print("\n" + text + f"\nSaved in {out}", flush=True)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
