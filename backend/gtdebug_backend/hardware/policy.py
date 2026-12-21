"""Hardware policy (W29): detected profile + config/hardware.toml -> tier -> recommendations {key: {value, reason}}.

Pure stdlib, shared with the model server (no import outside this package). Every recommendation carries the reason
it was computed from, e.g. ``"48 GB VRAM, 45 GB free -> budget 36 GB (80 %)"``. Keys follow the Settings registry
(W25) naming; keys without a declared setting there are still reported (GET /api/hardware) and read by their
consumers through :func:`gtdebug_backend.hardware.effective`.
"""
from __future__ import annotations

import copy
import math
import os
import tomllib
from collections.abc import Mapping
from pathlib import Path
from typing import Any

WS = Path(__file__).resolve().parents[3]
DEFAULT_POLICY_FILE = WS / "config" / "hardware.toml"
# the copy an installed ``gtwb`` ships next to the package (a path rule relative to this file: this package is also loaded
# by file path, so it imports nothing from the rest of the backend)
PACKAGED_POLICY_FILE = Path(__file__).resolve().parents[2] / "gtwb_data" / "config" / "hardware.toml"
_default_file: Path | None = None


def set_default_file(path: str | os.PathLike | None) -> None:
    """The caller (the server) names the policy file of its workspace; None goes back to the rule of ``default_policy_file``."""
    global _default_file
    _default_file = Path(path) if path else None


def default_policy_file() -> Path:
    """The file named by ``set_default_file``, else the checkout's, else the packaged one, else the checkout's (missing)."""
    if _default_file is not None:
        return _default_file
    if DEFAULT_POLICY_FILE.is_file() or not PACKAGED_POLICY_FILE.is_file():
        return DEFAULT_POLICY_FILE
    return PACKAGED_POLICY_FILE


MiB = 1024 ** 2
GiB = 1024 ** 3

# Built-in fallback (used when config/hardware.toml is missing): conservative, everything scaled for small machines.
BUILTIN: dict[str, Any] = {
    "apply": {"enabled": True, "force_tier": ""},
    "detect": {"ttl_s": 10, "nvidia_smi_timeout_s": 5},
    "estimates": {"head_input_mb_per_frame": 96, "replay_mb_per_row": 768, "frame_points_mb": 48},
    "tiers": {
        "order": ["workstation_gpu", "laptop_gpu", "light", "cpu_only"],
        "workstation_gpu": {"min_vram_gb": 40, "min_ram_gb": 64, "ram_fraction": 0.5, "ram_headroom_gb": 8,
                            "ram_cap_mb": 65536, "cpu_reserve": 4, "max_workers": 24, "max_process_workers": 12,
                            "prefetch_ahead": 8, "prefetch_behind": 3, "prefetch_workers": 4, "warm_depth": 2,
                            "studies_workers": 8, "synth_scale": "real", "vram_fraction": 0.8,
                            "pinned_host_fraction": 0.15, "pinned_host_cap_mb": 24576, "max_replay_batch": 32,
                            "model_streams": 2},
        "laptop_gpu": {"min_vram_gb": 8, "ram_fraction": 0.35, "ram_headroom_gb": 4, "ram_cap_mb": 16384,
                       "cpu_reserve": 2, "max_workers": 8, "max_process_workers": 4, "prefetch_ahead": 4,
                       "prefetch_behind": 2, "prefetch_workers": 2, "warm_depth": 2, "studies_workers": 4,
                       "synth_scale": "dev", "vram_fraction": 0.7, "pinned_host_fraction": 0.08,
                       "pinned_host_cap_mb": 4096, "max_replay_batch": 8, "model_streams": 1},
        "light": {"max_ram_gb": 16, "max_cpus": 4, "ram_fraction": 0.2, "ram_headroom_gb": 1, "ram_cap_mb": 3072,
                  "cpu_reserve": 1, "max_workers": 2, "max_process_workers": 1, "prefetch_ahead": 2,
                  "prefetch_behind": 1, "prefetch_workers": 1, "warm_depth": 1, "studies_workers": 1,
                  "synth_scale": "tiny", "vram_fraction": 0.5, "pinned_host_fraction": 0.0, "pinned_host_cap_mb": 0,
                  "max_replay_batch": 2, "model_streams": 1},
        "cpu_only": {"ram_fraction": 0.35, "ram_headroom_gb": 2, "ram_cap_mb": 16384, "cpu_reserve": 2,
                     "max_workers": 8, "max_process_workers": 4, "prefetch_ahead": 3, "prefetch_behind": 1,
                     "prefetch_workers": 2, "warm_depth": 1, "studies_workers": 4, "synth_scale": "dev",
                     "vram_fraction": 0.0, "pinned_host_fraction": 0.0, "pinned_host_cap_mb": 0,
                     "max_replay_batch": 1, "model_streams": 0},
    },
    "rules": {"min_ram_budget_mb": 256, "min_free_ram_fraction": 0.05, "gpu_min_vram_gb": 4,
              "slow_disk_prefetch_workers": 1, "small_budget_mb": 1024},
    "disk": {"ssd_prefetch_ahead": 2, "ssd_prefetch_behind": 1, "ssd_read_workers": 4, "nvme_read_workers": 8,
             "ssd_prefer_mmap": True, "ssd_cache_local_sources": False},
    "synth": {"scales": {"tiny": {"sequences": 1, "frames": 10}, "dev": {"sequences": 2, "frames": 40},
                         "real": {"sequences": 4, "frames": 450}}},
    "live": {"request_timeout_s": 120, "cuda_sync_timeout_s": 30, "min_free_vram_mb": 1536},
}


def _merge(base: dict, over: Mapping) -> dict:
    out = copy.deepcopy(base)
    for k, v in (over or {}).items():
        if isinstance(v, Mapping) and isinstance(out.get(k), dict):
            out[k] = _merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def load_policy(path: str | os.PathLike | None = None, *, measured: bool = True) -> dict:
    """config/hardware.toml merged over the built-in fallback; ``policy["_file"]`` / ``["_error"]`` say what was read.
    Measured values (``hardware.measured.json`` next to the TOML, written by the GPU validation, W28) then replace
    the ``[estimates]`` placeholders; ``policy["_measured"]`` says which. ``measured=False`` or
    ``GTWB_HARDWARE_MEASURED=off`` ignores that file (tests with fixed expectations); another value of the variable
    names the file."""
    p = Path(path) if path else Path(os.environ.get("GTWB_HARDWARE_CONFIG") or default_policy_file())
    pol = copy.deepcopy(BUILTIN)
    pol["_file"] = None
    if p.is_file():
        try:
            with open(p, "rb") as f:
                pol = _merge(pol, tomllib.load(f))
            pol["_file"] = str(p)
        except (OSError, tomllib.TOMLDecodeError) as e:
            pol["_error"] = f"{p}: {e}"
    mv = os.environ.get("GTWB_HARDWARE_MEASURED") or ""
    if measured and mv.lower() not in ("off", "0", "none", "false"):
        apply_measured(pol, mv or p.with_name(MEASURED_FILE))
    return pol


MEASURED_FILE = "hardware.measured.json"
MEASURED_SCHEMA = "gtwb.hardware.measured/1"


def apply_measured(pol: dict, path: str | os.PathLike) -> dict:
    """Overlay ``estimates`` of a measured-values JSON (tools/validate S6) onto ``pol["estimates"]``: only the keys
    already in ``[estimates]``, only finite numbers in (0, 1e6]; anything else is ignored and reported in
    ``pol["_measured"]`` (``{file, measured_at, keys, ignored, error}``). Missing file: no change, no entry."""
    import json

    p = Path(path)
    if not p.is_file():
        return pol
    info: dict[str, Any] = {"file": str(p), "keys": [], "ignored": [], "measured_at": None, "error": None}
    pol["_measured"] = info
    try:
        doc = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, ValueError) as e:
        info["error"] = f"{type(e).__name__}: {e}"
        return pol
    if not isinstance(doc, dict) or doc.get("schema") != MEASURED_SCHEMA or not isinstance(doc.get("estimates"), dict):
        info["error"] = f"not a {MEASURED_SCHEMA} document with an 'estimates' object"
        return pol
    info["measured_at"] = doc.get("measured_at")
    for k, v in doc["estimates"].items():
        ok = (k in pol["estimates"] and isinstance(v, (int, float)) and not isinstance(v, bool)
              and math.isfinite(float(v)) and 0 < float(v) <= 1e6)
        if ok:
            pol["estimates"][k] = float(v)
            info["keys"].append(k)
        else:
            info["ignored"].append(k)
    return pol


def _est_source(policy: Mapping, key: str) -> str:
    m = policy.get("_measured") or {}
    if key in (m.get("keys") or []):
        return f"measured {str(m.get('measured_at') or '')[:10]}".strip()
    return "placeholder until W28 measures it"


# ---------------------------------------------------------------------------------------------------- helpers


def _gb(b: float | None) -> str:
    return "?" if b is None else f"{b / GiB:.1f} GB" if b < 10 * GiB else f"{b / GiB:.0f} GB"


def _mb_gb(mb: float) -> str:
    return f"{mb / 1024:.1f} GB" if mb < 10240 else f"{mb / 1024:.0f} GB"


def best_gpu(profile: Mapping, policy: Mapping) -> dict | None:
    """The visible GPU with the most free memory (ties: total) that is large enough to be used."""
    min_gb = float(policy["rules"].get("gpu_min_vram_gb", 4))
    cands = [g for g in profile.get("gpus") or [] if (g.get("memory_total_mb") or 0) >= min_gb * 1024]
    if not cands:
        return None
    return max(cands, key=lambda g: ((g.get("memory_free_mb") or 0), g.get("memory_total_mb") or 0))


def select_tier(profile: Mapping, policy: Mapping, env: Mapping[str, str] | None = None) -> tuple[str, str]:
    """(tier name, reason). First match of ``tiers.order``; env GTWB_HARDWARE_TIER / ``apply.force_tier`` force one."""
    env = os.environ if env is None else env
    tiers = policy["tiers"]
    order = [t for t in tiers.get("order", []) if isinstance(tiers.get(t), Mapping)]
    forced = (env.get("GTWB_HARDWARE_TIER") or policy["apply"].get("force_tier") or "").strip()
    if forced:
        if forced in order:
            return forced, f"forced ({'GTWB_HARDWARE_TIER' if env.get('GTWB_HARDWARE_TIER') else 'apply.force_tier'})"
        order_note = f"unknown forced tier {forced!r} ignored; "
    else:
        order_note = ""
    g = best_gpu(profile, policy)
    vram_gb = (g["memory_total_mb"] / 1024) if g else 0.0
    ram_b = (profile.get("ram") or {}).get("total_bytes")
    ram_gb = ram_b / GiB if ram_b else 0.0
    cpus = (profile.get("cpu") or {}).get("effective") or 1
    for name in order:
        t = tiers[name]
        why = []
        if "min_vram_gb" in t:
            if vram_gb < float(t["min_vram_gb"]):
                continue
            why.append(f"{vram_gb:.0f} GB VRAM ({g['name'] if g else '-'}) >= {t['min_vram_gb']} GB")
        if "min_ram_gb" in t:
            if ram_gb < float(t["min_ram_gb"]):
                continue
            why.append(f"{ram_gb:.0f} GB RAM >= {t['min_ram_gb']} GB")
        if "max_ram_gb" in t or "max_cpus" in t:
            small_ram = "max_ram_gb" in t and ram_gb <= float(t["max_ram_gb"]) + 0.5
            few_cpus = "max_cpus" in t and cpus <= int(t["max_cpus"])
            if not (small_ram or few_cpus):
                continue
            if small_ram:
                why.append(f"{ram_gb:.1f} GB RAM <= {t['max_ram_gb']} GB")
            if few_cpus:
                why.append(f"{cpus} usable CPUs <= {t['max_cpus']}")
        if not why:
            why.append("no usable GPU" if g is None else f"GPU {g['name']} below the GPU tiers")
        return name, order_note + "; ".join(why)
    return (order[-1] if order else "cpu_only"), order_note + "no tier matched: last tier"


def precision_for(cc: float | None) -> tuple[str, str]:
    if cc is None:
        return "fp32", "compute capability unknown -> fp32 (safe)"
    if cc >= 8.0:
        return "bf16", f"compute capability {cc:g} >= 8.0 -> bf16"
    if cc >= 7.0:
        return "fp16", f"compute capability {cc:g} >= 7.0 (no bf16) -> fp16"
    return "fp32", f"compute capability {cc:g} < 7.0 (no fast fp16 / bf16) -> fp32"


def clamp_precision(wanted: str, cc: float | None) -> tuple[str, str]:
    """The model config's precision, lowered to what the GPU supports (bf16 -> fp16 -> fp32)."""
    w = str(wanted).lower()
    want = "bf16" if "bf16" in w else "fp16" if w.startswith("16") or w in ("fp16", "half", "16-mixed") else "fp32"
    best, why = precision_for(cc)
    rank = {"fp32": 0, "fp16": 1, "bf16": 2}
    if want == "fp32" or rank[want] <= rank[best]:
        if want == "bf16" and best == "bf16":
            return "bf16", f"config {wanted} kept ({why})"
        if want == "fp16" and best in ("fp16", "bf16"):
            return "fp16", f"config {wanted} kept"
        if want == "fp32":
            return "fp32", f"config {wanted} kept"
    if want == "bf16" and best == "fp16":
        return "fp16", f"config {wanted} lowered: {why}"
    return "fp32", f"config {wanted} lowered: {why}"


# ---------------------------------------------------------------------------------------------------- rules


def recommend(profile: Mapping, policy: Mapping | None = None, env: Mapping[str, str] | None = None) -> dict:
    """{"tier", "tier_reason", "gpu", "recommendations": {key: {"value", "reason"}}, "warnings": [...]}."""
    policy = policy or load_policy()
    tier, tier_reason = select_tier(profile, policy, env)
    t = policy["tiers"][tier]
    rules, est, dpol = policy["rules"], policy["estimates"], policy.get("disk") or {}
    recs: dict[str, dict] = {}
    warnings: list[str] = []

    def put(key: str, value: Any, reason: str, unit: str = "") -> None:
        recs[key] = {"value": value, "reason": reason, **({"unit": unit} if unit else {})}

    # ---- RAM
    ram = profile.get("ram") or {}
    total, avail = ram.get("total_bytes"), ram.get("available_bytes")
    cg = " (cgroup limit)" if ram.get("cgroup_limit_bytes") else ""
    if total:
        frac = float(t["ram_fraction"])
        by_total = total * frac / MiB
        head_mb = float(t["ram_headroom_gb"]) * 1024
        by_avail = (avail / MiB - head_mb) if avail is not None else by_total
        mb = min(by_total, by_avail, float(t["ram_cap_mb"]))
        mb = int(max(float(rules["min_ram_budget_mb"]), mb // 64 * 64))   # 64 MB steps: less churn
        lim = ("cap" if mb == int(t["ram_cap_mb"]) else
               f"available {_gb(avail)} - {t['ram_headroom_gb']} GB headroom" if by_avail < by_total else
               f"{frac:.0%} of total")
        put("resources.ram.max_mb", mb, f"{_gb(total)} RAM{cg}, {_gb(avail)} available -> budget {_mb_gb(mb)} "
            f"({lim}; tier {tier})", "MB")
        mf = int(min(4096, max(512, total * float(rules["min_free_ram_fraction"]) / MiB)))
        put("resources.ram.min_free_mb", mf, f"max(512 MB, {float(rules['min_free_ram_fraction']):.0%} of "
            f"{_gb(total)}) -> shed RAM caches below {mf} MB free", "MB")
    else:
        mb = 1024
        put("resources.ram.max_mb", mb, "RAM size unknown -> 1 GB (safe)", "MB")
    ram_budget_mb = recs["resources.ram.max_mb"]["value"]

    # ---- CPU
    cpu = profile.get("cpu") or {}
    eff = int(cpu.get("effective") or 1)
    lim = f" ({', '.join(cpu['limits'])})" if cpu.get("limits") else ""
    workers = max(1, min(int(t["max_workers"]), eff - int(t["cpu_reserve"])))
    put("server.workers", workers, f"{eff} usable CPUs{lim} - {t['cpu_reserve']} reserved -> {workers} worker "
        f"threads (cap {t['max_workers']})", "threads")
    phys = int(cpu.get("physical") or max(1, eff // 2))
    phys = min(phys, eff)
    pw = max(1, min(int(t["max_process_workers"]), phys - int(t["cpu_reserve"]) // 2))
    put("server.process_workers", pw, f"{phys} physical cores -> {pw} worker processes for CPU-heavy work "
        f"(cap {t['max_process_workers']})", "processes")
    sw = max(1, min(int(t["studies_workers"]), workers))
    put("studies.workers", sw, f"min(tier {t['studies_workers']}, {workers} workers)", "threads")
    put("evidence.workers", sw, f"as studies.workers ({sw})", "threads")

    # ---- disk / prefetch
    disk = profile.get("disk") or {}
    dcls = disk.get("speed_class") or "unknown"
    ahead, behind, pf_workers = int(t["prefetch_ahead"]), int(t["prefetch_behind"]), int(t["prefetch_workers"])
    why_pf = [f"tier {tier}: ahead {ahead}, behind {behind}, {pf_workers} workers"]
    fast = dcls in ("ssd", "nvme")
    if fast:
        ahead = min(ahead, int(dpol.get("ssd_prefetch_ahead", 2)))
        behind = min(behind, int(dpol.get("ssd_prefetch_behind", 1)))
        rw = int(dpol.get("nvme_read_workers" if dcls == "nvme" else "ssd_read_workers", 4))
        pf_workers = max(1, min(rw, eff))
        why_pf.append(f"cache root on {dcls}: shallow RAM read-ahead (ahead {ahead}, behind {behind}), "
                      f"{pf_workers} parallel read workers")
    elif dcls in ("hdd", "network"):
        pf_workers = min(pf_workers, int(rules["slow_disk_prefetch_workers"]))
        why_pf.append(f"cache root on {dcls}: {pf_workers} read-ahead worker (parallel reads thrash)")
    if ram_budget_mb < float(rules["small_budget_mb"]):
        ahead = min(ahead, 2)
        why_pf.append(f"RAM budget {ram_budget_mb} MB < {rules['small_budget_mb']} MB: ahead <= 2")
    why = "; ".join(why_pf)
    put("resources.prefetch.frames_ahead", ahead, why, "frames")
    put("resources.prefetch.frames_behind", behind, why, "frames")
    put("resources.prefetch.workers", pf_workers, why, "threads")
    put("player.warm.depth", int(t["warm_depth"]), f"tier {tier}: sensor-player warm-up +-{t['warm_depth']} frames",
        "frames")
    put("resources.io.prefer_mmap", bool(fast and dpol.get("ssd_prefer_mmap", True)),
        f"cache root on {dcls}: " + ("read bundle blobs through mmap, no copy into RAM caches" if fast else
                                     "copy into RAM caches (reads are slow / unknown)"))
    put("resources.sources.cache_local_sources", bool(dpol.get("ssd_cache_local_sources", False)) if fast else True,
        f"cache root on {dcls}: " + ("local sources are read straight from the SSD (no copy into raw/)" if fast
                                     else "copy local sources into the cache"))
    def _ssd_warning(label: str, path: Any, cls: str, why: Any) -> str:
        what = "could not be confirmed to be on an SSD" if cls == "unknown" else f"is not on an SSD ({cls})"
        return f"{label} {path} {what}: {why}; read-ahead stays deep, keep data and cache on a local SSD"

    if not fast:
        warnings.append(_ssd_warning("cache root", disk.get("cache_root"), dcls, disk.get("speed_reason")))
    for label, d in (disk.get("paths") or {}).items():
        if d.get("speed_class") not in ("ssd", "nvme"):
            warnings.append(_ssd_warning(label, d.get("path"), d.get("speed_class") or "unknown", d.get("speed_reason")))

    # ---- synthetic generator
    scale = str(t["synth_scale"])
    sz = (policy.get("synth") or {}).get("scales", {}).get(scale, {})
    put("synth.default_scale", scale, f"tier {tier} -> {scale} ({sz.get('sequences', '?')} sequences x "
        f"{sz.get('frames', '?')} frames)")
    put("synth.workers", pw, f"as server.process_workers ({pw})", "processes")

    # ---- GPU
    g = best_gpu(profile, policy)
    if g is None or float(t.get("vram_fraction", 0)) <= 0:
        reason = (profile.get("gpu_error") or "no usable NVIDIA GPU") if g is None else f"tier {tier}: GPU not used"
        put("gpu.device", -1, reason)
        put("gpu.vram_budget_mb", 0, reason, "MB")
        put("gpu.resident_frames", 0, reason, "frames")
        put("gpu.pinned_host_mb", 0, reason, "MB")
        put("gpu.replay_batch", 1, reason + " -> CPU replay, batch 1", "rows")
        put("gpu.precision", "fp32", reason + " -> fp32")
        put("gpu.torch_compile", False, reason)
        put("gpu.streams", 0, reason, "streams")
        gpu_out = None
    else:
        total_mb, free_mb = int(g["memory_total_mb"]), int(g.get("memory_free_mb") or g["memory_total_mb"])
        vf = float(t["vram_fraction"])
        budget = int(free_mb * vf)
        put("gpu.device", int(g.get("cuda_index", g["index"])), f"{g['name']} (most free VRAM of "
            f"{len(profile.get('gpus') or [])} visible)")
        put("gpu.vram_budget_mb", budget, f"{_mb_gb(total_mb)} VRAM, {_mb_gb(free_mb)} free -> budget "
            f"{_mb_gb(budget)} ({vf:.0%})", "MB")
        per = float(est["head_input_mb_per_frame"])
        prec, prec_why = precision_for(g.get("compute_cap"))
        if g.get("compute_cap_source") == "name":
            prec_why += " (compute capability inferred from the name)"
        put("gpu.precision", prec, prec_why)
        row = float(est["replay_mb_per_row"]) * (2 if prec == "fp32" else 1)
        batch = int(max(1, min(int(t["max_replay_batch"]), budget // max(1.0, row))))
        put("gpu.replay_batch", batch, f"budget {_mb_gb(budget)} / {row:.0f} MB per replay row (estimate"
            f"{', fp32 x2' if prec == 'fp32' else ''}) -> {batch} (cap {t['max_replay_batch']})", "rows")
        resident = int(max(0, (budget - batch * row) // per))
        put("gpu.resident_frames", resident, f"(budget {_mb_gb(budget)} - {batch} x {row:.0f} MB replay) / "
            f"{per:.0f} MB per cached frame ({_est_source(policy, 'head_input_mb_per_frame')}) -> {resident} frames",
            "frames")
        pin = int(min(float(t["pinned_host_cap_mb"]), (total or 0) * float(t["pinned_host_fraction"]) / MiB))
        put("gpu.pinned_host_mb", pin, f"{float(t['pinned_host_fraction']):.0%} of {_gb(total)} RAM (cap "
            f"{_mb_gb(float(t['pinned_host_cap_mb']))}) -> pinned host tier {_mb_gb(pin)} "
            f"({int(pin // per)} frames)", "MB")
        cc = g.get("compute_cap")
        osd = profile.get("os") or {}
        linux = osd.get("name") == "linux"
        comp = bool(cc is not None and cc >= 7.0 and linux)
        put("gpu.torch_compile", comp, f"compute capability {cc if cc is not None else '?'}, "
            f"{'Linux' + (' (WSL2)' if osd.get('wsl') else '') if linux else osd.get('name')} -> "
            f"{'allowed' if comp else 'off (needs cc >= 7.0 and Linux)'}")
        put("gpu.streams", int(t["model_streams"]), f"tier {tier}: {t['model_streams']} model-server worker stream(s)",
            "streams")
        gpu_out = {"index": g["index"], "name": g["name"], "compute_cap": cc}
        if cc is not None and cc < 7.0:
            warnings.append(f"{g['name']} (cc {cc:g}) has no fast fp16 / bf16: replay runs in fp32")
    if profile.get("gpu_problems"):
        warnings.extend(f"nvidia-smi: {p}" for p in profile["gpu_problems"][:5])
    lv = policy.get("live") or {}
    put("live.request_timeout_s", float(lv.get("request_timeout_s", 120)), "config/hardware.toml [live]", "s")
    put("live.min_free_vram_mb", int(lv.get("min_free_vram_mb", 1536)), "VRAM kept free for activations", "MB")
    return {"tier": tier, "tier_reason": tier_reason, "gpu": gpu_out, "recommendations": recs, "warnings": warnings,
            "policy_file": policy.get("_file"), "policy_error": policy.get("_error"),
            "measured": policy.get("_measured"),
            "estimates": dict(est), "disk_class": dcls}


def resident_frames(vram_budget_mb: float, bytes_per_frame: float | None, policy: Mapping | None = None) -> int:
    """Frames that fit in the VRAM budget once W28 measured the real bytes per frame (else the placeholder)."""
    if not bytes_per_frame:
        bytes_per_frame = float((policy or BUILTIN)["estimates"]["head_input_mb_per_frame"]) * MiB
    return int(max(0, math.floor(vram_budget_mb * MiB / bytes_per_frame)))
