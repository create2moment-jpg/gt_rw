"""Settings without a single owner module in this backend (W25 catalogue): GPU work and the guard.

GPU keys are targets of the hardware (auto) layer (gtdebug_backend.hardware recommendations,
e.g. an A6000 48 GB gets a large VRAM budget and bf16, a mini PC without CUDA gets small values); consumed by the
GPU work of the live replay / probes (adapters/live, trainprobe) when it runs on the model machine."""
from __future__ import annotations

GUARD_OWNER = "backend/gtdebug_backend/guard (adaptive controller; reads guard.* through the settings registry)"
OWNER = "backend/gtdebug_backend/settings/catalog.py (consumers: adapters/live replay, training probe)"
SETTINGS: list[dict] = [
    {"key": "gpu.vram_budget_mb", "type": "int", "default": 4096, "min": 0, "max": 1_048_576, "unit": "MB",
     "label": "VRAM budget", "description": "GPU memory the workbench may use for replay / probe work (0 = no GPU).",
     "apply": "restart", "owner": OWNER},
    {"key": "gpu.replay_batch", "type": "int", "default": 1, "min": 1, "max": 256, "unit": "frames",
     "label": "Replay batch", "description": "Frames per batch in a live what-if replay.", "owner": OWNER},
    {"key": "gpu.precision", "type": "enum", "default": "auto", "choices": ["auto", "bf16", "fp16", "fp32"],
     "label": "Precision", "description": "Inference precision (auto: bf16 where supported, else fp16 / fp32).",
     "owner": OWNER},
    {"key": "gpu.torch_compile", "type": "bool", "default": False, "label": "torch.compile",
     "description": "Compile the model with torch.compile (slower start, faster steady state).", "apply": "restart",
     "owner": OWNER},
    {"key": "guard.mode", "type": "enum", "default": "auto", "choices": ["advise", "auto", "auto_aggressive"],
     "label": "Guard mode", "description": "advise: only suggest remedies; auto: apply non-destructive remedies "
     "(fewer points, smaller caches, lower prefetch) and restore them when pressure ends; auto_aggressive: act earlier. "
     "The browser applies the same mode to its own frame buffer and drawn points.", "owner": GUARD_OWNER},
    {"key": "guard.pinned", "type": "list", "items": "str", "default": [], "label": "Never auto-adjust",
     "description": "Setting keys the guard must not change automatically (Pin / Don't auto-adjust in the advisory tray).",
     "owner": GUARD_OWNER},
    # ---- further targets of the hardware (auto) layer (gtdebug_backend.hardware.recommendations); consumers are the
    # guard / worker pools / warm-up / synth tools, which read them through the registry
    {"key": "gpu.device", "type": "int", "default": -1, "min": -1, "max": 64, "label": "GPU device",
     "description": "CUDA device index (-1 = CPU).", "apply": "restart", "owner": OWNER},
    {"key": "gpu.resident_frames", "type": "int", "default": 0, "min": 0, "max": 100000, "unit": "frames",
     "label": "GPU resident frames", "description": "Frames kept on the GPU between replays.", "owner": OWNER},
    {"key": "gpu.pinned_host_mb", "type": "int", "default": 0, "min": 0, "max": 1_048_576, "unit": "MB",
     "label": "Pinned host memory", "description": "Page-locked host buffers for GPU transfers.", "apply": "restart", "owner": OWNER},
    {"key": "gpu.streams", "type": "int", "default": 0, "min": 0, "max": 64, "label": "CUDA streams",
     "description": "Concurrent CUDA streams (0 = default stream only).", "apply": "restart", "owner": OWNER},
    {"key": "live.request_timeout_s", "type": "float", "default": 120.0, "min": 1.0, "max": 3600.0, "unit": "s",
     "group": "gpu", "label": "Live replay timeout", "description": "Timeout of one live model-server request.",
     "owner": "backend/gtdebug_backend/live (proxy)"},
    {"key": "live.min_free_vram_mb", "type": "int", "default": 1536, "min": 0, "max": 1_048_576, "unit": "MB",
     "group": "gpu", "label": "Min free VRAM", "description": "Refuse a live replay when less VRAM is free.",
     "owner": "backend/gtdebug_backend/live (proxy)"},
    {"key": "server.process_workers", "type": "int", "default": 1, "min": 1, "max": 256, "unit": "processes",
     "apply": "restart", "label": "Process workers", "description": "Worker processes for CPU-bound jobs.",
     "owner": GUARD_OWNER},
    {"key": "server.offload_cpu", "type": "bool", "default": True, "group": "server",
     "label": "CPU work in worker processes", "description": "Run the CPU-bound batch work of a request (studies, "
     "evidence extraction, FP signatures, training probe) in worker processes, also with one process worker, so "
     "the server stays responsive while it runs (results are the same).", "owner": "backend/gtdebug_backend/parallel.py"},
    {"key": "studies.workers", "type": "int", "default": 1, "min": 1, "max": 64, "group": "server",
     "label": "Study workers", "description": "Parallel study runs (Insights).", "owner": "backend/gtdebug_backend/studies"},
    {"key": "evidence.workers", "type": "int", "default": 1, "min": 1, "max": 64, "group": "server",
     "label": "Evidence workers", "description": "Parallel evidence materialisation.", "owner": "backend/gtdebug_backend/evidence"},
    {"key": "player.warm.depth", "locked": True, "type": "int", "default": 1, "min": 0, "max": 16, "unit": "frames", "group": "plot",
     "label": "Server warm-up depth", "description": "Frames the backend pre-computes (point context) around the "
     "current one.", "owner": "backend/gtdebug_backend/sensors/warm.py"},
    {"key": "resources.io.prefer_mmap", "type": "bool", "default": False, "label": "Prefer mmap",
     "description": "Memory-map bundle blobs instead of reading them (fast disks, much RAM).", "apply": "restart",
     "owner": "backend/gtdebug_backend/store.py"},
    {"key": "resources.sources.cache_local_sources", "type": "bool", "default": True, "label": "Cache local sources",
     "description": "Copy local / mounted sources into the disk cache (off when the source is already a fast local disk).",
     "apply": "restart", "owner": "backend/gtdebug_backend/resources/sources.py"},
    {"key": "synth.default_scale", "locked": True, "type": "str", "default": "small", "group": "advanced", "label": "Synthetic run scale",
     "description": "Default size of generated synthetic runs (tiny / small / ...; tools/synth).", "owner": "tools/synth"},
    {"key": "synth.workers", "locked": True, "type": "int", "default": 1, "min": 1, "max": 64, "group": "advanced",
     "label": "Synthetic generator workers", "description": "Parallel workers of the synthetic run generator.",
     "owner": "tools/synth"},
]
