"""Check a capture bundle against the workbench's schema rules (every frame), grouped by rule.

    python tools/validate/bundle_check.py <bundle dir> [<bundle dir> ...] [--max-frames N] [--json] [--save DIR]

Use it when the workbench (or validation S2 ``open_cap_*``) says ``SchemaError``: it prints which rule fails, in how
many frames, with one example each. Stdlib + the backend package; no torch, no GPU. Exit 1 when a bundle violates.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from gpuval import bundles as B  # noqa: E402  # pyrefly: ignore[missing-import]


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="bundle_check", description=__doc__.split("\n")[0])
    p.add_argument("bundles", nargs="+", help="bundle directories (contain manifest.json)")
    p.add_argument("--max-frames", type=int, default=None, help="check only the first N frames")
    p.add_argument("--json", action="store_true", help="print the scan as JSON")
    p.add_argument("--save", default="", help="also write bundle_check.json and the start of each bundle's first "
                                              "failing frame (frame JSON only, no images / tensors) into DIR")
    a = p.parse_args(argv)
    bad = 0
    saved: list[dict] = []
    for d in a.bundles:
        scan = B.schema_scan(d, max_frames=a.max_frames)
        scan["path"] = os.path.abspath(d)
        saved.append(scan)
        if a.save:
            _save_frame_head(d, scan, a.save)
        failed = bool(scan["manifest_problems"] or scan["bad_frames"])
        bad += failed
        if a.json:
            print(json.dumps(scan, indent=1))
        else:
            print(f"{'FAIL' if failed else 'ok  '} {d}: " + (B.scan_text(scan) if failed else
                                                            f"{scan['frames']} frames valid"))
    if a.save:
        os.makedirs(a.save, exist_ok=True)
        with open(os.path.join(a.save, "bundle_check.json"), "w", encoding="utf-8") as fh:
            json.dump(saved, fh, indent=1)
        print(f"saved: {os.path.join(a.save, 'bundle_check.json')} (+ *_frame_head.txt)")
    return 1 if bad else 0


def _save_frame_head(d: str, scan: dict, out: str, nbytes: int = 4000) -> None:
    """``<bundle>_frame_head.txt``: the first ``nbytes`` of the first failing frame file (else the first frame)."""
    frames = os.path.join(d, "frames")
    path = ""
    for g in scan.get("rules") or []:
        m = g.get("example", "").split(": ", 1)[0]
        tail = "/".join(m.split("/")[-1:])                      # 000012.json (the sequence id is shortened)
        for root, _dirs, fns in os.walk(frames):
            if tail in fns:
                path = os.path.join(root, tail)
                break
        if path:
            break
    if not path:
        for root, _dirs, fns in os.walk(frames):
            js = sorted(f for f in fns if f.endswith(".json"))
            if js:
                path = os.path.join(root, js[0])
                break
    if not path:
        return
    os.makedirs(out, exist_ok=True)
    with open(path, encoding="utf-8", errors="replace") as fh:
        head = fh.read(nbytes)
    name = os.path.basename(os.path.normpath(d))
    with open(os.path.join(out, f"{name}_frame_head.txt"), "w", encoding="utf-8") as fh:
        fh.write(f"# {path}\n{head}\n")


if __name__ == "__main__":
    sys.exit(main())
