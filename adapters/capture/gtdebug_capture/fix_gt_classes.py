"""Repair GT / detection class ids in an existing bundle (stdlib only; no torch, no reference access).

Bundles written before the capture normalised GT classes can hold Loomy's ignore class (-1) and subclass ids beyond
``model.classes``; the workbench then rejects those frames (HTTP 422 ``gt[i].cls: expected integer in [0, n)``).
This applies the same rule as the capture now does (``convert.normalise_gt_classes`` / ``cover_classes``):

- a negative class id becomes ``cls 0`` + ``ignore: true``; the original id is kept in ``cls_raw``;
- ``model.classes`` is extended with ``id_<k>`` names to cover every class id that occurs, in the GT and in the
  model's detections (raw label ids: subclass ids such as Van exceed the parent classes; the workbench then says
  ``detections[i].cls: expected integer in [0, n)``).

Usage (from the workspace root)::

    python -B adapters/capture/gtdebug_capture/fix_gt_classes.py artifacts/runs/<run id> [--dry-run]

Frame files are rewritten atomically (temp file + rename); a note is appended to the manifest.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

if __package__ in (None, ""):  # run as a script: import the package (its __init__ imports nothing heavy)
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from gtdebug_capture.convert import cover_classes, max_detection_class, normalise_gt_classes
else:
    from .convert import cover_classes, max_detection_class, normalise_gt_classes


def _write_json(path: Path, doc: dict) -> None:
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(doc, fh, separators=(",", ":"))
    os.replace(tmp, path)


def fix_bundle(run_dir: Path, dry_run: bool = False) -> dict:
    manifest_path = run_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    frames_changed = boxes_ignored = 0
    max_id = -1
    for frame_path in sorted((run_dir / "frames").glob("*/*.json")):
        frame = json.loads(frame_path.read_text(encoding="utf-8"))
        gt = frame.get("gt") or []
        before = [(g.get("cls"), g.get("ignore")) for g in gt]
        n_neg = sum(1 for g in gt if int(g.get("cls", 0)) < 0)
        max_id = max(max_id, normalise_gt_classes(gt), max_detection_class(frame.get("detections") or []))
        if [(g.get("cls"), g.get("ignore")) for g in gt] != before:
            frames_changed += 1
            boxes_ignored += n_neg
            if not dry_run:
                _write_json(frame_path, frame)
    model = manifest.setdefault("model", {})
    old_classes = list(model.get("classes") or [])
    new_classes = cover_classes(old_classes, max_id)
    added = new_classes[len(old_classes):]
    report = {"run_dir": str(run_dir), "frames_changed": frames_changed, "ignore_boxes_fixed": boxes_ignored,
              "max_class_id": max_id, "classes_added": added, "dry_run": dry_run}
    if not dry_run and (frames_changed or added):
        model["classes"] = new_classes
        src = manifest.setdefault("source", {})
        src["notes"] = (str(src.get("notes") or "") + "\n" +
                        f"fix_gt_classes: {frames_changed} frames, {boxes_ignored} ignore boxes (cls -1 -> 0 + ignore, "
                        f"cls_raw kept), classes added {added}").strip()
        _write_json(manifest_path, manifest)
    return report


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="fix_gt_classes", description=__doc__.split("\n\n")[0])
    ap.add_argument("run_dir")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args(argv)
    run_dir = Path(a.run_dir)
    if not (run_dir / "manifest.json").is_file():
        print(f"not a bundle (no manifest.json): {run_dir}", file=sys.stderr)
        return 2
    print(json.dumps(fix_bundle(run_dir, a.dry_run), indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
