"""Hardware plan of the model server (W29): VRAM tier sizes, replay batch, autocast precision, timeouts.

The detector and policy are the backend's ``gtdebug_backend.hardware`` package (pure stdlib, no other backend
import). The model server runs with ``PYTHONPATH=adapters/capture:adapters/live`` only, so the package is loaded by
file path (``backend/gtdebug_backend/hardware``) as ``gtwb_hardware``: one implementation, no copy
(tests/live/test_hardware_live.py asserts both import routes give identical recommendations).
"""
from __future__ import annotations

import contextlib
import importlib.util
import sys
from pathlib import Path
from types import ModuleType
from typing import Any

WS = Path(__file__).resolve().parents[3]
HW_DIR = WS / "backend" / "gtdebug_backend" / "hardware"
MB = 1024 ** 2


def load_hardware() -> ModuleType:
    """``gtdebug_backend.hardware`` when importable, else the same package loaded by path as ``gtwb_hardware``."""
    with contextlib.suppress(ImportError):
        import gtdebug_backend.hardware as H  # pyrefly: ignore
        return H
    name = "gtwb_hardware"
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, HW_DIR / "__init__.py",
                                                  submodule_search_locations=[str(HW_DIR)])
    if spec is None or spec.loader is None:
        raise ImportError(f"hardware package not found at {HW_DIR}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    try:
        spec.loader.exec_module(mod)
    except BaseException:
        sys.modules.pop(name, None)
        raise
    return mod


def plan(profile: dict | None = None, policy: dict | None = None) -> dict:
    """{vram_budget_bytes, host_budget_bytes, min_free_vram_bytes, replay_batch, precision, torch_compile, streams,
    request_timeout_s, cuda_sync_timeout_s, tier, reasons}. ``profile`` / ``policy`` injectable for tests."""
    H = load_hardware()
    pol = policy or H.get_policy()
    prof = profile or H.profile()
    rep = H.recommend_for(prof, pol)
    r = rep["recommendations"]
    lv = pol.get("live") or {}

    def v(k: str, d: Any) -> Any:
        return r[k]["value"] if k in r else d

    return {"tier": rep["tier"], "vram_budget_bytes": int(v("gpu.vram_budget_mb", 0)) * MB,
            "host_budget_bytes": int(v("gpu.pinned_host_mb", 0)) * MB,
            "min_free_vram_bytes": int(lv.get("min_free_vram_mb", 1536)) * MB,
            "replay_batch": int(v("gpu.replay_batch", 1)), "precision": str(v("gpu.precision", "fp32")),
            "torch_compile": bool(v("gpu.torch_compile", False)), "streams": int(v("gpu.streams", 1)),
            "device": int(v("gpu.device", -1)), "compute_cap": (rep.get("gpu") or {}).get("compute_cap"),
            "request_timeout_s": float(lv.get("request_timeout_s", 120)),
            "cuda_sync_timeout_s": float(lv.get("cuda_sync_timeout_s", 30)),
            "reasons": {k: r[k]["reason"] for k in ("gpu.vram_budget_mb", "gpu.pinned_host_mb", "gpu.replay_batch",
                                                    "gpu.precision", "gpu.torch_compile") if k in r}}


def clamp_precision(config_precision: str, compute_cap: float | None) -> tuple[str, str]:
    return load_hardware().clamp_precision(config_precision, compute_cap)


def autocast_for(precision: str, device: str) -> Any:
    """torch.autocast for bf16 / fp16 on CUDA, nullcontext for fp32 / CPU (torch imported lazily)."""
    if precision == "fp32" or not str(device).startswith("cuda"):
        return contextlib.nullcontext()
    import torch
    return torch.autocast("cuda", dtype=torch.bfloat16 if precision == "bf16" else torch.float16)
