"""S2 capture equivalence, S3 explain (E0-E7), S4 recorder / patches / ego (R0-R6, P0-P5).

Every command is an existing adapter CLI (adapters/capture/README.md, EXPLAIN_VALIDATION.md); this module only runs
them under the stage time box and turns their reports into checks. Bundles go to ``<work>/<name>`` (inside the
workspace: the capture safety layer refuses anything else) and are opened through the backend store API.
"""
from __future__ import annotations

import contextlib
import json
import os
import signal
from pathlib import Path
from typing import Any

from .. import bundles as B
from ..core import FAIL, INFO, MANUAL, PASS, SKIP, WARN, Runner, StageCtx
from ..env import WS
from .common import (
    bundle_or_none,
    capture_cmd,
    equiv_cmd,
    explain_report,
    fmt_worst,
    frames,
    model_1v5r,
    probe_cmd,
    probe_out,
    py,
    read_json,
    remember_bundle,
    seqs,
    work,
)

EXPLAIN_KEYS = ["topk_score_max_abs_diff", "matching_rel_cost_gap_vs_scipy", "box_split_max_abs_diff",
                "contrib.reconstruct_rel", "contrib.full_vs_proj_input_max_abs", "dn_clean_vs_main_logits_max_abs",
                "attrib_base_vs_main_score_max_abs", "attrib_batched_probe_max_abs"]


def _capture(sc: StageCtx, name: str, *extra: str, config: str | None = None, checkpoint: Any = True,
             watch: Any = None, timeout_s: float | None = None) -> tuple[Path, Any]:
    out = work(sc.runner) / name
    res = sc.run(f"capture_{name}", capture_cmd(sc.runner, out, *extra, config=config, checkpoint=checkpoint),
                 cwd=str(work(sc.runner)), watch=watch, timeout_s=timeout_s)
    remember_bundle(sc.runner, name, out)
    return out, res


def _equiv(sc: StageCtx, name: str, *extra: str) -> dict | None:
    out = work(sc.runner) / f"_equiv_{name}"
    sc.run(f"equiv_{name}", equiv_cmd(sc.runner, out, *extra), cwd=str(work(sc.runner)))
    rep = read_json(out / "equivalence_report.json")
    if rep is not None:
        probe_out(sc.runner, f"equiv_{name}").write_text(json.dumps({k: v for k, v in rep.items()
                                                                     if k != "capture_checks"}, indent=1,
                                                                    default=str)[:2_000_000], encoding="utf-8")
    return rep


def _v_checks(sc: StageCtx, tag: str, rep: dict | None, *, v3: bool) -> None:
    if rep is None:
        sc.check(f"{tag}_report", f"equivalence report ({tag})", FAIL, None, detail="no equivalence_report.json",
                 blocks=True)
        return
    v1 = (rep.get("V1_hooks_off_vs_on") or {}).get("ok")
    v1b = (rep.get("V1_off_vs_off_after_remove") or {}).get("ok")
    sc.ok(f"{tag}_V1", f"{tag}: hooks on/off bit-identical (outputs, boxes, memory state)", v1, value=v1,
          criterion="ok", blocks=True, detail=json.dumps(rep.get("V1_hooks_off_vs_on"), default=str)[:800])
    sc.ok(f"{tag}_V1_removed", f"{tag}: off vs off after hook removal bit-identical", v1b, value=v1b, blocks=True)
    v2 = (rep.get("V2_shapes") or {}).get("ok")
    sc.ok(f"{tag}_V2", f"{tag}: captured tensor shapes as expected", v2, value=v2, blocks=True)
    if v3:
        v3ok = (rep.get("V3_projection") or {}).get("ok")
        sc.ok(f"{tag}_V3", f"{tag}: projection vs grid_sample input (<= 1e-4 normalised)", v3ok, value=v3ok,
              blocks=True)


def _open(sc: StageCtx, name: str, path: Path, blocks: bool = True) -> dict:
    o = B.open_with_store(path) if (path / "manifest.json").is_file() else {"ok": False, "problems": ["no bundle"]}
    detail = ""
    if not o["ok"] and (path / "manifest.json").is_file():
        try:  # which schema rules fail, over all frames (one line per rule)
            o["scan"] = B.schema_scan(path)
            detail = B.scan_text(o["scan"])
        except Exception as e:  # the scan is diagnostics only
            detail = f"schema scan failed: {type(e).__name__}: {e}"
    sc.check(f"open_{name}", f"bundle {name} opens through the backend store API", PASS if o["ok"] else FAIL,
             f"{o.get('frames')} frames, {o.get('sequences')} seq" if o["ok"] else "; ".join(o["problems"])[:400],
             detail=detail, blocks=blocks, data=o.get("read") if o["ok"] else o.get("scan"))
    return o


def _secs_per_frame(res: Any, path: Path) -> float | None:
    try:
        n = len(B.frame_refs(B.manifest(path)))
    except (OSError, ValueError):
        return None
    return round(res.duration_s / n, 2) if n else None


# ------------------------------------------------------------------------------------------------ S2
def s2_capture(sc: StageCtx) -> None:
    r = sc.runner
    n_eq = frames(r, cap=8, quick=4)
    n = frames(r, quick=8)
    for level in ("standard", "detailed"):
        rep = _equiv(sc, level, "--level", level, "--frames", str(n_eq), "--deterministic")
        _v_checks(sc, f"equiv_{level}", rep, v3=level == "detailed")
    for level, extra in (("standard", ()), ("detailed", ("--deterministic",))):
        name = f"cap_{level}"
        path, res = _capture(sc, name, "--level", level, "--sequences", seqs(r), "--max_frames", str(n), *extra)
        sc.check(f"capture_{level}", f"run_capture --level {level} ({n} frames)", PASS if res.ok else FAIL,
                 f"rc={res.returncode}, {res.duration_s:.0f} s", blocks=True)
        sc.number(f"s_per_frame_{level}", _secs_per_frame(res, path))
        if res.ok:
            _open(sc, name, path)
            rep = explain_report(sc, path, name)
            sc.ok(f"report_{level}", f"bundle checks of {name} (explain.report incl. schema 1.4)",
                  bool(rep and rep.get("ok")), value=(rep or {}).get("ok"),
                  detail="; ".join(((rep or {}).get("bundle_problems") or [])[:5]
                                   + ((rep or {}).get("schema_1_4") or {}).get("problems", [])[:5]))
            bpf = B.bytes_per_frame(path)
            sc.number(f"bytes_per_frame_{level}", bpf["bytes_per_frame"])


def plan_s2(r: Runner) -> list[str]:
    return ["python -B -m gtdebug_capture.equivalence --level standard --frames 8 --deterministic",
            "python -B -m gtdebug_capture.equivalence --level detailed --frames 8 --deterministic",
            "python -B -m gtdebug_capture.run_capture --level standard --sequences S --max_frames N",
            "python -B -m gtdebug_capture.run_capture --level detailed --sequences S --max_frames N --deterministic",
            "open both bundles with gtdebug_backend.store.Store; explain.report on both"]


# ------------------------------------------------------------------------------------------------ S3
def s3_explain(sc: StageCtx) -> None:
    r = sc.runner
    me = r.shared.get("model_env") or {}
    for mod in ("scipy", "hungarian_cuda"):
        ok = bool((me.get(mod) or {}).get("ok"))
        sc.ok(f"E0_{mod}", f"E0: {mod} imports (loss matcher)", ok, value=(me.get(mod) or {}).get("version"),
              blocks=True)
    res = sc.run("E0_capture_tests", [py(r), "-B", "-I", "tests/capture/run_tests.py"], timeout_s=900, cwd=str(WS))
    sc.check("E0_unit_tests", "E0: tests/capture/run_tests.py (stdlib suite) in the model environment",
             PASS if res.ok else FAIL, f"rc={res.returncode}", detail=res.tail(5) if not res.ok else "")
    # E1: side-effect freedom with every explain replay, fp32, bit-identical; matching == the loss assignment
    n_eq = frames(r, cap=8, quick=4)
    rep = _equiv(sc, "explain_fp32", "--level", "explain", "--frames", str(n_eq), "--deterministic", "--no_autocast")
    _v_checks(sc, "E1", rep, v3=False)
    if rep is not None:
        ex = rep.get("explain") or {}
        sc.ok("E1_explain", "E1: explain checks (fp32 tolerances) in the equivalence run", ex.get("ok"),
              value=ex.get("ok"), blocks=True, detail="; ".join((ex.get("failures") or [])[:8]))
        mel = [f.get("matching_equals_loss_forward") for f in ex.get("per_frame") or []]
        if any(v is not None for v in mel):
            good = all(v is True for v in mel if v is not None)
            sc.ok("E1_matching_vs_loss", "E1: matching assignment == FusionHeadLoss.forward assignment", good,
                  value=f"{sum(1 for v in mel if v is True)}/{sum(1 for v in mel if v is not None)} frames",
                  blocks=True)
        else:
            sc.check("E1_matching_vs_loss", "E1: matching vs the loss assignment", WARN, "no frame had GT",
                     detail="E6.1: the predict split may not run the sparse-detection GT converter (owner decision)")
    # E2: explain capture fp32 + bundle report
    n = frames(r, cap=10, quick=5)
    p32, res32 = _capture(sc, "explain_fp32", "--level", "explain", "--sequences", seqs(r), "--max_frames", str(n),
                          "--no_autocast", "--deterministic")
    r.shared["s_per_frame_explain"] = _secs_per_frame(res32, p32)
    sc.number("s_per_frame_explain_fp32", r.shared["s_per_frame_explain"])
    sc.ok("E2_capture", f"E2: explain capture fp32 ({n} frames)", res32.ok, value=f"rc={res32.returncode}",
          blocks=True)
    if res32.ok:
        _explain_checks(sc, "E2", p32, autocast=False)
        _open(sc, "explain_fp32", p32)
    # E3: production precision (bf16 autocast)
    p16, res16 = _capture(sc, "explain_bf16", "--level", "explain", "--sequences", seqs(r), "--max_frames", str(n))
    sc.ok("E3_capture", "E3: explain capture with the config precision (autocast)", res16.ok,
          value=f"rc={res16.returncode}", blocks=True)
    if res16.ok:
        _explain_checks(sc, "E3", p16, autocast=True)
    # E4: another config (decision 0002)
    one = model_1v5r(r)
    if one:
        p1, res1 = _capture(sc, "explain_1v5r", "--level", "explain", "--sequences", "1", "--max_frames",
                            str(min(n, 5)), "--no_autocast", config=one[0], checkpoint=one[1])
        sc.ok("E4_capture", f"E4: explain capture on {one[0]}", res1.ok, value=f"rc={res1.returncode}")
        if res1.ok:
            _explain_checks(sc, "E4", p1, autocast=False, blocks=False)
            groups = [g.get("kind") for g in (B.manifest(p1).get("model") or {}).get("slot_groups") or []]
            sc.check("E4_slot_groups", "E4: slot groups [radar | learned | memory]",
                     PASS if groups[:1] == ["radar"] and "memory" in groups else WARN, groups)
    else:
        sc.check("E4_capture", "E4: other config (1v5r)", SKIP, None, detail="main config is not 1v5r and no --config-1v5r/--checkpoint-1v5r")
    # E5: re-implemented pieces
    js = probe_out(r, "E5_rollout")
    sc.run("E5_rollout", probe_cmd(r, "rollout_probe.py", js), timeout_s=300, cwd=str(work(r)))
    ro = read_json(js) or {}
    sc.ok("E5_rollout", "E5: torch attention rollout == the stdlib reference", ro.get("ok"),
          value=ro.get("max_abs_weight_diff"), criterion="top-k equal, weights < 1e-5",
          detail="; ".join(ro.get("problems") or []) or ro.get("error") or "")
    if not r.quick:
        pb, resb = _capture(sc, "_explain_boost", "--level", "explain", "--sequences", "1", "--max_frames", "3",
                            "--no_autocast", "--overrides",
                            "task_configs.sparse_detection.head_config.fusion_head_params.prioritise_tracks=True")
        vals = _frame_check_values(pb, "mem_boost_verified") if resb.ok else []
        sc.check("E5_boost", "E5: boosted memory score re-implementation (prioritise_tracks override, 3 frames)",
                 PASS if vals and all(v is True for v in vals) else WARN if resb.ok else FAIL,
                 vals or f"rc={resb.returncode}", "mem_boost_verified true on every frame",
                 "the override changes the memory policy: the bundle is for this check only")
    else:
        sc.check("E5_boost", "E5: boosted memory score (prioritise_tracks)", SKIP, None, detail="--quick")
    # E6: open points to record
    if res32.ok:
        man = B.manifest(p32)
        caps = {k: v for k, v in ((man.get("model") or {}).get("capabilities") or {}).items() if k.startswith("explain_")}
        fb = _frame_check_values(p32, "attrib_batched_fallback")
        sc.check("E6_capabilities", "E6: explain capabilities (matching / DN false = no GT at predict time)",
                 PASS if caps and all(caps.values()) else WARN, caps)
        sc.check("E6_batched_replays", "E6: batched attribution replays (no attrib_batched_fallback)",
                 PASS if not any(fb) else WARN, [x for x in fb if x][:2] or "no fallback")
        sc.check("E7_workbench", "E7: look at explain_fp32 in the workbench (Explain / Sparse internals tabs)", MANUAL,
                 str(p32), detail=f"backend --runs-dir {p32.parent} (S8 opens it over HTTP automatically)")


def _frame_check_values(run_dir: Path, key: str) -> list:
    out = []
    with contextlib.suppress(OSError, ValueError):
        for seq, i in B.frame_refs(B.manifest(run_dir)):
            fr = B.read_frame(run_dir, seq, i)
            v = ((fr.get("capture_checks") or {}).get("explain") or {}).get(key)
            if v is not None:
                out.append(v)
    return out


def _explain_checks(sc: StageCtx, tag: str, path: Path, *, autocast: bool, blocks: bool = True) -> None:
    rep = explain_report(sc, path, path.name, autocast=autocast)
    ok = bool(rep and rep.get("ok"))
    cc = (rep or {}).get("capture_checks") or {}
    sc.ok(f"{tag}_report", f"{tag}: explain.report ok ({'autocast' if autocast else 'fp32'} tolerances)", ok,
          value=ok, blocks=blocks, detail="; ".join((cc.get("failures") or [])[:6]
                                                    + ((rep or {}).get("bundle_problems") or [])[:4]))
    worst = fmt_worst(rep, EXPLAIN_KEYS)
    for k, v in worst.items():
        if v is not None:
            sc.number(f"{tag}.{k}", v)
    if autocast or rep is None:
        return
    # the spec's named items, each its own row (fp32 thresholds from explain/report.py TOLERANCES)
    fails = " ".join(cc.get("failures") or [])
    for cid, title, key, tol in (
            ("scores_topk", "recomputed top-k scores == decoder output", "topk_score_max_abs_diff", 1e-6),
            ("contrib_reconstruct", "contributions reconstruct the projection output", "contrib.reconstruct_rel", 1e-4),
            ("dn_unchanged", "DN replay leaves clean outputs unchanged", "dn_clean_vs_main_logits_max_abs", 1e-3),
            ("attrib_base", "attribution baseline == capture (unchanged weights)", "attrib_base_vs_main_score_max_abs",
             1e-5)):
        v = worst.get(key)
        sc.check(f"{tag}_{cid}", f"{tag}: {title}", SKIP if v is None else PASS if v <= tol else FAIL, v,
                 f"<= {tol:g}", blocks=blocks)
    state = [k for k in ("memory_state_unchanged", "grads_written", "head_module_state", "weights") if k in fails]
    sc.check(f"{tag}_guards", f"{tag}: weights / memory state / gradients / eval mode guards", FAIL if state else PASS,
             state or "no guard failure", blocks=blocks)


def plan_s3(r: Runner) -> list[str]:
    return ["E0 imports (scipy, hungarian_cuda) + python -B -I tests/capture/run_tests.py",
            "E1 equivalence --level explain --frames 8 --deterministic --no_autocast",
            "E2 run_capture --level explain --max_frames 10 --no_autocast --deterministic + explain.report",
            "E3 run_capture --level explain --max_frames 10 (config precision) + explain.report --autocast",
            "E4 (with --config-1v5r) explain capture on the 1v5r config",
            "E5 rollout probe; boosted score with prioritise_tracks=True (3 frames, not --quick)",
            "E6 capabilities / batched replay notes; E7 manual look in the workbench"]


# ------------------------------------------------------------------------------------------------ S4
class _Follower:
    """R5: follow a running capture (progress.json, frames.jsonl, every listed frame JSON) while it runs."""

    def __init__(self, run_dir: Path, sigint_after: int | None = None) -> None:
        self.run_dir = run_dir
        self.states: list[str] = []
        self.read = 0
        self.errors: list[str] = []
        self.listed: set[tuple[str, int]] = set()
        self.sigint_after = sigint_after
        self.sent = False

    def __call__(self, p: Any) -> None:
        pj = self.run_dir / "progress.json"
        if pj.is_file():
            try:
                st = json.loads(pj.read_text(encoding="utf-8")).get("state")
                if not self.states or self.states[-1] != st:
                    self.states.append(st)
            except (OSError, ValueError) as e:
                self.errors.append(f"progress.json: {type(e).__name__}")
        fj = self.run_dir / "frames.jsonl"
        if fj.is_file():
            lines = fj.read_text(encoding="utf-8").splitlines()
            for ln in lines:
                if not ln.strip() or not ln.endswith("}"):
                    continue          # a line being written
                try:
                    row = json.loads(ln)
                except ValueError:
                    continue
                key = (str(row.get("seq_id")), int(row.get("index", -1)))
                if key in self.listed:
                    continue
                self.listed.add(key)
                try:
                    B.read_frame(self.run_dir, key[0], key[1])
                    self.read += 1
                except (OSError, ValueError) as e:
                    self.errors.append(f"{key}: {type(e).__name__}: {e}"[:200])
            if self.sigint_after is not None and not self.sent and len(self.listed) >= self.sigint_after:
                self.sent = True
                with contextlib.suppress(OSError):
                    if os.name == "posix":
                        getattr(os, "killpg")(p.pid, signal.SIGINT)  # noqa: B009 - POSIX only
                    else:
                        os.kill(p.pid, signal.CTRL_BREAK_EVENT)  # pyrefly: ignore[missing-attribute]


def s4_recorder(sc: StageCtx) -> None:
    r = sc.runner
    n = frames(r, quick=10)
    std = bundle_or_none(r, "cap_standard")
    if std is None:
        std, res = _capture(sc, "r0_standard", "--level", "standard", "--sequences", seqs(r), "--max_frames", str(n))
        if not res.ok:
            sc.check("R0", "R0: plain capture for the R0/R1 checks", FAIL, f"rc={res.returncode}", blocks=True)
            std = None
    if std is not None:
        off = B.recorder_off(std)
        sc.ok("R0_off_by_default", "R0: no recorder / patches / live files without the flags", off["ok"],
              value=f"{off['frames_checked']} frames", detail="; ".join(off["problems"]), blocks=True)
        eg = B.ego_summary(std)
        all_loomy = eg["ego_motion_source"].get("loomy_odometry") == eg["frames"]
        all_model = eg["rel_ego_source"].get("model_input") == eg["frames"]
        sc.ok("R1_sources", "R1: ego_motion.source == loomy_odometry, rel_ego.source == model_input on every frame",
              all_loomy and all_model, value={"ego_motion": eg["ego_motion_source"], "rel_ego": eg["rel_ego_source"]},
              fail_status=WARN, detail="; ".join(eg["notes"]))
        sc.ok("ego_consistency", "ego consistency vs the model's rel_odometry (1 mm, 0.01 deg, 1 ms)",
              not eg["problems"] if eg["worst"] else None, value=eg["worst"], detail="; ".join(eg["problems"]))
        yd = eg["yaw_rate_diff_deg_s"]
        sc.ok("R1_yaw_rate", "R1: ego_motion.yaw_rate vs -yaw(rel_ego)/dt (median)",
              None if yd["median"] is None else yd["median"] <= 1.0, value=yd, criterion="<= 1 deg/s",
              fail_status=WARN)
    nm, resn = _capture(sc, "r1_nomodel", "--no-model", "--sequences", seqs(r), "--max_frames", str(min(n, 10)),
                        checkpoint=False)
    if resn.ok:
        en = B.ego_summary(nm)
        sc.ok("R1_no_model", "R1 --no-model: first frame identity, later ego_pose not identity",
              bool(en["first_frame_identity"]) and en["non_identity_later_frames"] > 0,
              value=f"first identity {en['first_frame_identity']}, moving frames {en['non_identity_later_frames']}",
              fail_status=WARN)
    else:
        sc.check("R1_no_model", "R1 --no-model sensor export", FAIL, f"rc={resn.returncode}")
    # R2 + R5: recorder with every default trigger, followed while it runs
    nr = 40 if r.quick else 200
    rec_dir = work(r) / "recorder"
    fol = _Follower(rec_dir)
    rec, resr = _capture(sc, "recorder", "--level", "explain", "--recorder", "--recorder-pre", "5",
                         "--recorder-post", "3", "--sequences", "1", "--max_frames", str(nr), watch=fol)
    sc.ok("R2_capture", f"R2: explain + recorder capture ({nr} frames)", resr.ok, value=f"rc={resr.returncode}",
          blocks=True)
    if resr.ok:
        man = B.manifest(rec)
        rs = (man.get("source") or {}).get("recorder") or {}
        stats = rs.get("stats") or {}
        sc.ok("R2_triggers", "R2: every trigger had its inputs (unavailable_triggers empty)",
              not rs.get("unavailable_triggers"), value=rs.get("unavailable_triggers") or [], fail_status=WARN)
        seen = stats.get("frames_seen")
        sc.ok("R2_counts", "R2: frames_full + frames_background == frames_seen",
              None if seen is None else stats.get("frames_full", 0) + stats.get("frames_background", 0) == seen,
              value=stats)
        rep = explain_report(sc, rec, "recorder", autocast=True)
        sc.ok("R2_report", "R2: explain.report ok (recorder windows, events.jsonl)", bool(rep and rep.get("ok")),
              value=(rep or {}).get("ok"), detail="; ".join(((rep or {}).get("schema_1_4") or {}).get("problems", [])[:5]))
        sc.number("recorder_events", rs.get("num_events"))
        sc.check("R2_events_by_eye", "R2: open three events of different triggers in the Recorder tab", MANUAL,
                 str(rec), detail="the summary must match the frame (e.g. fp_burst value = FP count at the same "
                 "thresholds)")
        final_state = (read_json(rec / "progress.json") or {}).get("state")
        sc.ok("R5_follow", "R5: following the running capture (progress.json, frames.jsonl, frame files)",
              not fol.errors and final_state == "finished" and fol.read > 0,
              value=f"states {fol.states}, frames read while running {fol.read}, final {final_state}",
              detail="; ".join(fol.errors[:5]) + "; ".join(resr.watch_errors[:3]))
        spf = _secs_per_frame(resr, rec)
        sc.number("s_per_frame_recorder", spf)
        sc.check("R6_speed", "R6: seconds / frame with the recorder (vs E2 without)", INFO,
                 f"{spf} s/frame vs {r.shared.get('s_per_frame_explain')} s/frame")
    if not r.quick:
        _r4_r5_kill(sc, n)
    else:
        sc.check("R4_memory_cap", "R4: recorder memory cap", SKIP, None, detail="--quick")
    one = model_1v5r(r)
    if one:
        _p3, res3 = _capture(sc, "recorder_1v5r", "--level", "detailed", "--recorder", "--trigger", "unsupported_birth",
                            "--trigger", "score_spike", "--trigger", "ego_yaw_spike", "--trigger", "fp_burst",
                            "--trigger", "track_flicker:w_s=0.7", "--sequences", "1", "--max_frames", "60",
                            config=one[0], checkpoint=one[1])
        sc.ok("R3_1v5r", "R3: 1v5r recorder without GT / 15 Hz (no exception)", res3.ok, value=f"rc={res3.returncode}")
    else:
        sc.check("R3_1v5r", "R3: 1v5r recorder", SKIP, None,
                 detail="main config is not 1v5r and no --config-1v5r/--checkpoint-1v5r")
    _patches(sc)


def _r4_r5_kill(sc: StageCtx, n: int) -> None:
    r = sc.runner
    p4, res4 = _capture(sc, "recorder_cap", "--level", "full", "--recorder", "--recorder-pre", "50",
                        "--recorder-max-mb", "50", "--sequences", "1", "--max_frames", str(max(n, 80)))
    if res4.ok:
        stats = ((B.manifest(p4).get("source") or {}).get("recorder") or {}).get("stats") or {}
        one_frame = B.bytes_per_frame(p4)["bytes_per_frame"]
        mb = stats.get("max_buffer_bytes")
        ok = mb is not None and mb <= 50 * 2**20 + 2 * one_frame and stats.get("pre_truncated", 0) > 0
        sc.ok("R4_memory_cap", "R4: ring buffer <= 50 MB + one frame, pre-window truncated", ok,
              value=f"max_buffer {mb}, pre_truncated {stats.get('pre_truncated')}, child max RSS {res4.max_rss_mb} MB",
              fail_status=WARN)
    else:
        sc.check("R4_memory_cap", "R4: --level full recorder capture", FAIL, f"rc={res4.returncode}")
    # R5 Ctrl-C: interrupt a running capture after 2 frames: state failed, manifest still readable
    kd = work(r) / "r5_killed"
    fol = _Follower(kd, sigint_after=2)
    _p, resk = _capture(sc, "r5_killed", "--level", "standard", "--live-progress", "--sequences", "1",
                        "--max_frames", "60", watch=fol, timeout_s=1200)
    st = (read_json(kd / "progress.json") or {}).get("state")
    man_ok = read_json(kd / "manifest.json") is not None
    sc.ok("R5_ctrl_c", "R5: Ctrl-C on a running capture -> progress state failed, manifest readable",
          fol.sent and st == "failed" and man_ok, value=f"sigint sent {fol.sent}, state {st}, manifest {man_ok}, "
          f"rc {resk.returncode}", fail_status=WARN)


def _patches(sc: StageCtx) -> None:
    r = sc.runner
    pp, resp = _capture(sc, "patches", "--level", "detailed", "--patches", "--sequences", "1", "--max_frames", "5")
    sc.ok("P0_capture", "P0: detailed + patches capture (5 frames)", resp.ok, value=f"rc={resp.returncode}",
          blocks=True)
    if not resp.ok:
        return
    rep = explain_report(sc, pp, "patches")
    s14 = (rep or {}).get("schema_1_4") or {}
    sc.ok("P0_report", "P0: report ok, patches.frames_checked == frames", bool(rep and rep.get("ok"))
          and (s14.get("patches") or {}).get("frames_checked") == (rep or {}).get("frames"),
          value=s14.get("patches"), detail="; ".join(s14.get("problems", [])[:5]), blocks=True)
    pm = (B.manifest(pp).get("model") or {}).get("patches") or {}
    conv = str(pm.get("rgb_conversion") or "")
    sc.ok("P0_image", "P0: image_type / rgb_conversion (reference Yuv2Rgb) / image_source",
          conv.startswith("reference Yuv2Rgb") and bool(pm.get("image_source")),
          value={"image_type": pm.get("image_type"), "rgb_conversion": conv[:60], "image_source": pm.get("image_source")},
          fail_status=WARN, detail="BT.601 fallback = colours approximate; RGB configs report rgb/8")
    sheet = Path(r.out_dir) / "contact_sheet_patches.png"
    cs = B.contact_sheet(pp, sheet)
    sc.check("P1_P2_contact_sheet", "P1/P2: crops by eye (natural colours; the car at the crosshair in the right "
             "camera)", MANUAL if cs.get("ok") else WARN, cs.get("png") or cs.get("reason"),
             detail=f"open {cs.get('png')} with its legend {cs.get('legend')}: no green/magenta cast, not washed out; "
             "each tile = slot x camera, red cross = projected sampling point; a car in the wrong camera's crop = "
             "the camera order assumption in patches/torch_glue.py is wrong" if cs.get("ok") else "")
    if cs.get("ok"):
        r.shared.setdefault("images", []).append(cs["png"])
    pc = B.patch_correlation(pp)
    sc.ok("P3_fm_cells", "P3: Spearman(p.fm.center_val, q.layer.sensor_norm) per map", None
          if pc["min_spearman"] is None else pc["min_spearman"] > 0.9, value=pc["min_spearman"], criterion="> 0.9",
          fail_status=WARN, data=pc["per_map"])
    sc.check("P4_bev", "P4: BEV windows by eye (p.bev.lidar around the centre cell for a TP slot)", MANUAL, str(pp),
             detail="Detections tab patch strip of the patches bundle")
    bp = B.bytes_per_frame(pp)
    det = bundle_or_none(r, "cap_detailed")
    base = B.bytes_per_frame(det)["bytes_per_frame"] if det else None
    bound = bp["patch_bound_per_frame"]
    ok = None if base is None or bound is None else bp["bytes_per_frame"] <= base + bound
    sc.ok("P5_size", "P5: bundle bytes / frame <= max_bytes_per_frame + the detailed level", ok,
          value=f"{bp['bytes_per_frame']} B (detailed {base}, bound {bound})", fail_status=WARN)
    sc.number("s_per_frame_patches", _secs_per_frame(resp, pp))


def plan_s4(r: Runner) -> list[str]:
    return ["R0/R1 on the S2 standard bundle (off by default, ego sources, consistency, yaw rate)",
            "run_capture --no-model --max_frames 10 (R1 ego_pose)",
            "run_capture --level explain --recorder --recorder-pre 5 --recorder-post 3 --max_frames 200 "
            "(R2, followed live: R5)",
            "run_capture --level full --recorder --recorder-pre 50 --recorder-max-mb 50 (R4, not --quick)",
            "run_capture --live-progress + SIGINT after 2 frames (R5 Ctrl-C, not --quick)",
            "(with --config-1v5r) R3 recorder on the 1v5r config",
            "run_capture --level detailed --patches --max_frames 5 (P0, P3, P5) + contact sheet PNG (P1/P2 MANUAL)"]

