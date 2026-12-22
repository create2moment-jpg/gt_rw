"""Source hash of every fact group (DR-14). ``python tests/fact_sources.py`` rewrites ``fact_sources.json``; doing so is
the deliberate act that says "I know this fact's code changed, and I bumped its version if its results change"."""

from __future__ import annotations

import hashlib
import inspect
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
RECORD = HERE / "fact_sources.json"
SRC = HERE.parent / "src" / "sensor_state"
SHARED = (SRC / "core" / "common.py", SRC / "facts" / "_geometry.py")
# helpers only some groups use: their source counts for those groups
EXTRA = {"frame_scene": ("_scene.py",), "object_path": ("_path.py",), "object_camera": ("_camera.py",), "object_visibility": ("_camera.py",),
         "object_camera_part": ("_camera.py",), "object_radar_point": ("_radar.py", "object_radar.py"), "recording_sensors": ("_camera.py", "_radar.py"), "frame_radar": ("_radar.py",)}


def current() -> dict[str, dict[str, object]]:
    sys.path.insert(0, str(HERE.parent / "src"))
    from sensor_state import facts
    from sensor_state.core import spine

    out: dict[str, dict[str, object]] = {}
    for name, spec in sorted({**facts.discover(), **spine.SPECS}.items()):
        extra = [SRC / "facts" / f for f in EXTRA.get(name, ())]
        files = [Path(inspect.getsourcefile(spec.compute) or ""), *SHARED, *extra]  # the fact's module and its helpers
        digest = hashlib.sha256()
        for f in files:
            digest.update(f.read_bytes().replace(b"\r\n", b"\n"))
        out[name] = {"version": spec.version, "source_sha256": digest.hexdigest()[:16]}
    return out


if __name__ == "__main__":
    RECORD.write_text(json.dumps(current(), indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"wrote {RECORD.name}")
