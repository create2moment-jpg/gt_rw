"""W28 / W29 measured values -> ``hardware.measured.json`` (schema ``gtwb.hardware.measured/1``).

The hardware policy (``backend/gtdebug_backend/hardware/policy.py`` ``apply_measured``) reads the file next to
``config/hardware.toml`` and replaces its ``[estimates]`` placeholders with ``estimates`` below; the rest of the
document (per config, per precision, per batch size) is the evidence behind those numbers.

``estimates`` (the policy's keys, conservative = the largest measured config):
- ``head_input_mb_per_frame``: cached FusionHeadInput + memory state of one frame as the live server keeps it
  (fp32 tensors; the VRAM-per-resident-frame measurement when present, it includes allocator rounding);
- ``replay_mb_per_row``: peak activation memory of one replay row at the reduced precision (bf16 / fp16), from the
  largest batch that ran (``(peak - base) / rows``). The policy doubles it for fp32 itself.
"""
from __future__ import annotations

import json
import math
import os
import time
from pathlib import Path
from typing import Any

SCHEMA = "gtwb.hardware.measured/1"
FILE_NAME = "hardware.measured.json"


def _num(x: Any) -> float | None:
    return float(x) if isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(float(x)) else None


def build(per_config: dict[str, dict], *, gpu: dict | None = None, torch_info: dict | None = None,
          workspace_commit: str | None = None) -> dict:
    """``per_config[name]`` is the measure probe's JSON (``head_input``, ``vram_per_frame_mb``, ``replay``)."""
    head: list[float] = []
    row: list[float] = []
    for m in per_config.values():
        v = _num((m.get("vram_per_frame_mb") or {}).get("mean")) or _num((m.get("head_input") or {}).get("fp32_mb"))
        if v:
            head.append(v)
        for prec in ("bf16", "fp16"):
            r = _num(((m.get("replay") or {}).get(prec) or {}).get("mb_per_row"))
            if r:
                row.append(r)
    est: dict[str, float] = {}
    if head:
        est["head_input_mb_per_frame"] = round(max(head), 2)
    if row:
        est["replay_mb_per_row"] = round(max(row), 2)
    return {"schema": SCHEMA, "measured_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "source": "tools/validate/validate_gpu.py stage S6 (W28/W29)", "workspace_commit": workspace_commit,
            "gpu": gpu or {}, "torch": torch_info or {}, "estimates": est, "per_config": per_config}


def write(doc: dict, path: str | os.PathLike) -> str:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + ".tmp")
    tmp.write_text(json.dumps(doc, indent=1, sort_keys=False), encoding="utf-8")
    os.replace(tmp, p)
    return str(p)
