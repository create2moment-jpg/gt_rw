"""S0 environment and the final stage (integrity / checkpoint unchanged after the run). Stdlib only."""
from __future__ import annotations

import os
import re
import sys
from pathlib import Path
from typing import Any

from ..core import FAIL, INFO, PASS, SKIP, WARN, Runner, StageCtx
from ..env import PROBES, WS, git_commit, reference_config, sha256_file
from .common import opt, probe_out, py, read_json

INTEGRITY = WS / "tools" / "integrity" / "integrity.py"


def _backend_path() -> None:
    p = str(WS / "backend")
    if p not in sys.path:
        sys.path.insert(0, p)


def hardware_report() -> dict:
    _backend_path()
    from gtdebug_backend import hardware  # pyrefly: ignore[missing-import]

    return hardware.hardware_report(refresh=True)


def disk_class(path: str) -> str:
    _backend_path()
    from gtdebug_backend import hardware  # pyrefly: ignore[missing-import]

    p = Path(path)
    while not p.exists() and p.parent != p:
        p = p.parent
    return hardware.disk_class(str(p))


def integrity_root(r: Runner) -> Path:
    return Path(r.out_dir) / "integrity"


def integrity_cmd(r: Runner, *args: str) -> list[str]:
    ref = r.shared.get("integrity_reference")      # tests only: a fake reference tree
    return [sys.executable, "-I", "-B", str(INTEGRITY), *(["--reference", str(ref)] if ref else []),
            "--out-root", str(integrity_root(r)), *args]


def parse_integrity(text: str) -> dict:
    m = re.search(r"status=(\w+) added=(\d+) removed=(\d+) modified=(\d+) mtime_only=(\d+)", text)
    if not m:
        return {"status": None}
    return {"status": m.group(1), "added": int(m.group(2)), "removed": int(m.group(3)),
            "modified": int(m.group(4)), "mtime_only": int(m.group(5)),
            "lines": [ln for ln in text.splitlines() if ln.strip().startswith(("ADDED", "REMOVED", "MODIFIED"))][:20]}


def repo_baseline() -> Path | None:
    c = sorted((WS / "integrity" / "manifests").glob("baseline_*.tsv.gz"))
    return c[-1] if c else None


def _itimeout(r: Runner) -> float:
    """Per integrity scan (seconds). Native ext4 / NVMe: seconds; a reference on a 9p / drvfs mount (WSL /mnt/c)
    or a network share can take tens of minutes for ~95k files."""
    return float(opt(r, "integrity_timeout_min") or 30) * 60.0


def integrity_snapshot(sc: StageCtx) -> Path | None:
    """A run-local structure baseline of the reference (no hashing, written under <out>/integrity)."""
    r = sc.runner
    res = sc.run("integrity_snapshot", integrity_cmd(r, "manifest", "--no-hash"), timeout_s=_itimeout(r), cwd=str(WS))
    snaps = sorted((integrity_root(r) / "integrity" / "manifests").glob("baseline_*.tsv.gz"))
    if not res.ok or not snaps:
        return None
    return snaps[-1]


def integrity_verify(sc: StageCtx, name: str, baseline: Path) -> dict:
    res = sc.run(name, integrity_cmd(sc.runner, "verify", "--quick", "--baseline", str(baseline)),
                 timeout_s=_itimeout(sc.runner), cwd=str(WS))
    out = parse_integrity(res.text())
    out["returncode"] = res.returncode
    return out


# ------------------------------------------------------------------------------------------------ S0
def s0_environment(sc: StageCtx) -> None:
    r = sc.runner
    dry = r.dry_run
    # hardware (backend/gtdebug_backend/hardware): profile, tier, recommendations
    hw: dict[str, Any]
    try:
        hw = hardware_report()
    except Exception as e:
        hw = {"error": f"{type(e).__name__}: {e}"}
    probe_out(r, "s0_hardware").write_text(__import__("json").dumps(hw, indent=1, default=str), encoding="utf-8")
    prof = hw.get("profile") or {}
    gpus = prof.get("gpus") or []
    r.shared["hardware"] = {"tier": hw.get("tier"), "gpus": gpus, "recommendations": hw.get("recommendations")}
    ram = (prof.get("ram") or {}).get("total_bytes")
    sc.number("tier", hw.get("tier"))
    sc.number("gpu", ", ".join(f"{g.get('name')} {g.get('memory_total_mb')} MiB" for g in gpus) or "none")
    sc.number("ram_gb", round(ram / 2**30, 1) if ram else None)
    sc.number("cpu_effective", (prof.get("cpu") or {}).get("effective"))
    sc.check("hardware_report", "hardware profile + policy (backend/gtdebug_backend/hardware)",
             FAIL if "error" in hw else INFO, hw.get("tier") or hw.get("error"),
             detail="; ".join(hw.get("warnings") or [])[:800], data={"tier_reason": hw.get("tier_reason")})
    sc.check("gpu_visible", "an NVIDIA GPU is visible (nvidia-smi)", PASS if gpus else (WARN if dry else FAIL),
             len(gpus), ">= 1 GPU", detail=prof.get("gpu_error") or "", blocks=not dry)
    if gpus:
        free = max(int(g.get("memory_free_mb") or 0) for g in gpus)
        sc.number("vram_free_mb", free)
        sc.check("vram_free", "free VRAM on the best GPU", PASS if free >= 20000 else WARN, f"{free} MiB",
                 ">= 20 GB free (other jobs on the GPU slow / break the run)")
    # model environment (torch / CUDA / cuDNN / lightning / scipy / hungarian_cuda / reference packages)
    me_path = probe_out(r, "s0_model_env")
    res = sc.run("model_env", [py(r), "-B", str(PROBES / "model_env.py"), "--json_out", str(me_path)], timeout_s=300,
                 cwd=str(r.shared["work_dir"]))
    me = read_json(me_path) or {}
    r.shared["model_env"] = me
    torch_ok = bool((me.get("torch") or {}).get("ok"))
    cuda = me.get("cuda") or {}
    sc.number("python", me.get("python"))
    sc.number("torch", (me.get("torch") or {}).get("version"))
    sc.number("cuda", cuda.get("version"))
    sc.number("cudnn", cuda.get("cudnn"))
    sc.check("torch", "torch importable in the model environment", PASS if torch_ok else (WARN if dry else FAIL),
             (me.get("torch") or {}).get("version") or (me.get("torch") or {}).get("error") or res.tail(3),
             detail="expected on the dev box (no torch)" if dry and not torch_ok else "", blocks=not dry)
    if torch_ok:
        sc.check("cuda", "CUDA available to torch", PASS if cuda.get("available") else FAIL,
                 f"cuda {cuda.get('version')}, cudnn {cuda.get('cudnn')}, {cuda.get('device_count')} device(s)",
                 blocks=True, data=cuda.get("devices"))
    for mod, why in (("scipy", "loss matcher (E0)"), ("hungarian_cuda", "loss matcher (E0)"),
                     ("pytorch_lightning", "training probe (S7)")):
        ok = bool((me.get(mod) or {}).get("ok"))
        if mod == "pytorch_lightning" and not ok:
            ok = bool((me.get("lightning") or {}).get("ok"))
        sc.check(f"import_{mod}", f"{mod} importable ({why})", PASS if ok else (SKIP if not torch_ok else WARN),
                 (me.get(mod) or {}).get("version") or (me.get(mod) or {}).get("error"))
    # reference checkout (read-only): configured, exists, its packages resolve on the children's PYTHONPATH
    ref = reference_config(WS)
    r.shared["reference"] = ref["path"] if ref["exists"] else None
    sc.number("reference", ref["path"])
    sc.check("reference_path", "reference checkout configured and present", PASS if ref["exists"] else FAIL,
             f"{ref['path']} ({ref['source']})", "config/reference_project.local.toml or $GTDEBUG_REFERENCE_PATH",
             "; ".join(ref["problems"]), blocks=True)
    ref_pkgs = all((me.get(f"spec_{p}") or {}).get("ok") for p in ("xtorch", "xtorch_usecases", "xcontract"))
    sc.check("reference_packages", "reference packages resolve (xtorch, xtorch_usecases, xcontract)",
             PASS if ref_pkgs else (WARN if dry else FAIL), ref_pkgs, blocks=not dry)
    xh = bool((me.get("spec_xhelpers") or {}).get("ok"))
    sc.check("xhelpers", "xhelpers importable (not in the reference; needed by xtorch inference_module)",
             PASS if xh else (SKIP if dry else WARN), xh)
    # integrity: a run-local snapshot (structure, size, mtime) compared again at the end (final stage)
    if ref["exists"]:
        snap = integrity_snapshot(sc)
        r.shared["integrity_snapshot"] = str(snap) if snap else None
        if snap:
            v = integrity_verify(sc, "integrity_before", snap)
            sc.check("integrity_before", "reference unchanged vs the run-local snapshot (verify --quick)",
                     PASS if v.get("status") == "UNCHANGED" else FAIL, v.get("status"), "UNCHANGED", blocks=True)
        else:
            sc.check("integrity_before", "run-local integrity snapshot of the reference", FAIL, None,
                     detail="integrity.py manifest --no-hash failed (see logs)", blocks=True)
        rb = repo_baseline()
        if rb is not None:
            v = integrity_verify(sc, "integrity_repo_baseline", rb)
            r.shared["integrity_repo_before"] = v.get("status")
            st = PASS if v.get("status") == "UNCHANGED" else WARN
            sc.check("integrity_repo_baseline", f"reference vs the workspace baseline {rb.name} (verify --quick)", st,
                     f"{v.get('status')} (+{v.get('added')} -{v.get('removed')} ~{v.get('modified')} "
                     f"mtime {v.get('mtime_only')})", "UNCHANGED",
                     "" if st == PASS else "the committed baseline was made on another checkout; on a new machine run "
                     "`python -I -B tools/integrity/integrity.py manifest` once (owner) - the run-local snapshot above "
                     "is what guards this run")
    # disks, git, inputs
    if ref["exists"]:
        rcls = disk_class(ref["path"])
        sc.number("disk_reference", rcls)
        if rcls in ("network", "hdd", "unknown"):
            sc.check("disk_reference", "disk class of the reference (integrity scans walk all of it)", WARN, rcls,
                     "nvme / ssd", "slow integrity scans; raise --integrity-timeout-min if S0 / S9 run out of time")
    for label, path in (("out", r.out_dir), ("work", str(r.shared["work_dir"]))):
        cls = disk_class(path)
        sc.number(f"disk_{label}", cls)
        sc.check(f"disk_{label}", f"disk class of the {label} root ({path})",
                 INFO if cls in ("nvme", "ssd") else WARN, cls, "nvme / ssd")
    g = git_commit(WS)
    r.shared["git"] = g
    sc.number("git_commit", (g.get("commit") or "")[:12])
    sc.check("git", "workspace commit", INFO if not g.get("dirty") else WARN,
             f"{(g.get('commit') or '?')[:12]} on {g.get('branch')}{' (dirty)' if g.get('dirty') else ''}",
             detail="; ".join(g.get("dirty_files") or [])[:600])
    _inputs(sc)
    _caps(r, me, ref)


def _inputs(sc: StageCtx) -> None:
    r = sc.runner
    ck = opt(r, "checkpoint")
    if ck:
        ok = Path(ck).is_file()
        sc.check("checkpoint", "checkpoint file exists", PASS if ok else FAIL, ck, blocks=True)
        if ok and not r.dry_run:
            try:
                r.shared["checkpoint_sha256"] = sha256_file(ck)
                sc.number("checkpoint_sha256", r.shared["checkpoint_sha256"][:16])
                sc.number("checkpoint_gb", round(os.path.getsize(ck) / 2**30, 2))
            except OSError as e:
                sc.check("checkpoint_read", "checkpoint readable", FAIL, str(e), blocks=True)
    else:
        sc.check("checkpoint", "checkpoint given (--checkpoint)", SKIP if r.dry_run else FAIL, None,
                 detail="S2-S6 need it", blocks=not r.dry_run)
    dr = opt(r, "data_root")
    if dr:
        sc.check("data_root", "Loomy data root exists", PASS if Path(dr).is_dir() else FAIL, dr, blocks=True)
    else:
        sc.check("data_root", "Loomy data root", INFO, "the config's local_dataset_base_path (no --data-root)")
    one = (opt(r, "config_1v5r"), opt(r, "checkpoint_1v5r"))
    if any(one):
        ok = bool(one[0] and one[1] and Path(one[1]).is_file())
        sc.check("model_1v5r", "1v5r config + checkpoint (E4, R3, S6 1v5r)", PASS if ok else WARN, f"{one[0]} {one[1]}")
    gt = (opt(r, "config_gt"), opt(r, "checkpoint_gt"))
    if any(gt):
        ok = bool(gt[0] and gt[1] and Path(gt[1]).is_file())
        sc.check("model_gt", "lidar GT config + checkpoint (F-58, GT explain, S6 largest config)", PASS if ok else WARN,
                 f"{gt[0]} {gt[1]}")


def _caps(r: Runner, me: dict, ref: dict) -> None:
    torch_ok = bool((me.get("torch") or {}).get("ok"))
    cuda = me.get("cuda") or {}
    ck = opt(r, "checkpoint")
    dr = opt(r, "data_root")
    lt = bool((me.get("pytorch_lightning") or {}).get("ok") or (me.get("lightning") or {}).get("ok"))
    ref_ok = bool(ref["exists"]) and all((me.get(f"spec_{p}") or {}).get("ok") for p in ("xtorch", "xtorch_usecases"))
    caps: dict[str, Any] = {
        "torch": torch_ok, "torch_why": "torch not importable with --python " + py(r),
        "cuda": bool(cuda.get("available")), "cuda_why": "no CUDA device visible to torch",
        "gpus2": int(cuda.get("device_count") or 0) >= 2, "gpus2_why": "fewer than 2 CUDA devices",
        "checkpoint": bool(ck and Path(ck).is_file()), "checkpoint_why": "no --checkpoint file",
        "data": (not dr) or Path(dr).is_dir(), "data_why": f"--data-root {dr} missing",
        "reference": ref_ok, "reference_why": "reference checkout / packages not available",
        "lightning": lt, "lightning_why": "pytorch_lightning not importable",
    }
    r.caps.update(caps)


# ------------------------------------------------------------------------------------------------ final
def s9_final(sc: StageCtx) -> None:
    """After everything (also after Ctrl-C): the reference is byte-for-byte where it was (structure, size, mtime),
    the checkpoint file is unchanged, the workspace baseline status did not change."""
    r = sc.runner
    snap = r.shared.get("integrity_snapshot")
    if snap and Path(snap).is_file():
        v = integrity_verify(sc, "integrity_after", Path(snap))
        sc.check("integrity_after", "reference unchanged by the whole run (verify --quick vs the S0 snapshot)",
                 PASS if v.get("status") == "UNCHANGED" else FAIL, v.get("status"), "UNCHANGED",
                 "\n".join(v.get("lines") or []), blocks=True)
        rb = repo_baseline()
        before = r.shared.get("integrity_repo_before")
        if rb is not None and before:
            v2 = integrity_verify(sc, "integrity_repo_after", rb)
            sc.check("integrity_repo_same", "workspace-baseline status the same before and after",
                     PASS if v2.get("status") == before else FAIL, f"{before} -> {v2.get('status')}", blocks=True)
    else:
        sc.check("integrity_after", "reference integrity after the run", SKIP, None,
                 detail="no S0 snapshot (S0 not run or the reference is not configured)")
    sha = r.shared.get("checkpoint_sha256")
    ck = opt(r, "checkpoint")
    if sha and ck:
        now = sha256_file(ck)
        sc.check("checkpoint_unchanged", "checkpoint file unchanged (sha256)", PASS if now == sha else FAIL,
                 now[:16], f"== {sha[:16]}", blocks=True)
