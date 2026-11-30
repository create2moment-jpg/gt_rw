"""``python -m gtdebug_backend.hardware [--json] [--refresh] [--tier NAME]``: profile, tier and recommendations."""
from __future__ import annotations

import argparse
import json
import os
import sys

from . import hardware_report


def _gb(b: int | None) -> str:
    return "?" if b is None else f"{b / 1024 ** 3:.1f} GB"


def render(rep: dict) -> str:
    p = rep["profile"]
    o, c, r, d = p["os"], p["cpu"], p["ram"], p["disk"]
    lines = [f"OS        {o['name']} {o['release']}" + (f"  (WSL {o.get('wsl_distro') or ''})" if o["wsl"] else "")
             + ("  container" if o["container"] else ""),
             f"CPU       {c.get('model') or '?'}: {c['logical']} logical, {c.get('physical') or '?'} physical, "
             f"effective {c['effective']}" + (f" ({', '.join(c['limits'])})" if c["limits"] else ""),
             f"RAM       {_gb(r['total_bytes'])} total, {_gb(r['available_bytes'])} available ({r['source']})",
             f"Disk      {d['cache_root']}: {_gb(d['free_bytes'])} free, {d['speed_class']} ({d['speed_reason']})"]
    for label, x in (d.get("paths") or {}).items():
        lines.append(f"          {label} {x['path']}: {x['speed_class']}")
    if p["gpus"]:
        for g in p["gpus"]:
            lines.append(f"GPU {g['index']}     {g['name']}: {g['memory_total_mb']} MiB, {g['memory_free_mb']} free, "
                         f"cc {g['compute_cap'] if g['compute_cap'] is not None else '?'}, driver {g['driver_version']}")
    else:
        lines.append(f"GPU       none ({p.get('gpu_error')})")
    lines += ["", f"Tier      {rep['tier']}  ({rep['tier_reason']})", "", "Recommendations"]
    w = max(len(k) for k in rep["recommendations"])
    for k, v in rep["recommendations"].items():
        lines.append(f"  {k:<{w}}  {v['value']!s:>8} {v.get('unit', ''):<8} {v['reason']}")
    for x in rep["warnings"]:
        lines.append(f"warning: {x}")
    if not rep["enabled"]:
        lines.append("note: hardware layer disabled (config/hardware.toml [apply] enabled / GTWB_HARDWARE)")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m gtdebug_backend.hardware")
    ap.add_argument("--json", action="store_true", help="print the report as JSON")
    ap.add_argument("--refresh", action="store_true", help="ignore the profile cache")
    ap.add_argument("--tier", default=None, help="force a tier (same as GTWB_HARDWARE_TIER)")
    a = ap.parse_args(argv)
    if a.tier:
        os.environ["GTWB_HARDWARE_TIER"] = a.tier
    rep = hardware_report(refresh=a.refresh)
    print(json.dumps(rep, indent=2, default=str) if a.json else render(rep))
    return 0


if __name__ == "__main__":
    sys.exit(main())
