"""Check a capture bundle against the workbench's schema rules (every frame), grouped by rule.

    python tools/validate/bundle_check.py <bundle dir> [<bundle dir> ...] [--max-frames N] [--json]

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
    a = p.parse_args(argv)
    bad = 0
    for d in a.bundles:
        scan = B.schema_scan(d, max_frames=a.max_frames)
        failed = bool(scan["manifest_problems"] or scan["bad_frames"])
        bad += failed
        if a.json:
            print(json.dumps(scan, indent=1))
        else:
            print(f"{'FAIL' if failed else 'ok  '} {d}: " + (B.scan_text(scan) if failed else
                                                            f"{scan['frames']} frames valid"))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
