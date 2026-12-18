"""S5 live what-if model server (adapters/live/VALIDATION.md L0-L6, W31 batched replay / Server-Timing, W29 guard).

The server is started as the owner would (``python -B -m gtdebug_live.run_live_server``) on a free loopback port and
driven over HTTP; it holds the same run id / sequence as the S3 bf16 explain bundle so the baseline can be compared
with the capture (L1) and the drop interventions with the capture's ablations (L2).
"""
from __future__ import annotations

import contextlib
import tempfile
from pathlib import Path
from typing import Any

from .. import bundles as B
from .. import proc
from ..core import FAIL, INFO, MANUAL, PASS, SKIP, WARN, Runner, StageCtx
from ..env import WS, free_port, header, http, is_inside, listening_addresses, parse_server_timing, wait_http
from .common import bundle_or_none, data_argv, py, work

LAT_TARGET_MS = 1000.0


class LiveServer:
    def __init__(self, sc: StageCtx, *, run_id: str, max_frames: int, precision: str, tag: str) -> None:
        self.sc, self.r = sc, sc.runner
        self.port = free_port()
        self.base = f"http://127.0.0.1:{self.port}/v1"
        self.tag = tag
        self.cmd = [py(self.r), "-B", "-m", "gtdebug_live.run_live_server", "--host", "127.0.0.1", "--port",
                    str(self.port), "--output-root", str(work(self.r) / "_live" / tag), "--cache-device", "auto",
                    "--live-precision", precision, *data_argv(self.r), "--sequences", "1", "--max_frames",
                    str(max_frames), "--run_id", run_id]
        self.p: Any = None
        self.load_s: float | None = None

    def __enter__(self) -> LiveServer:
        log = self.r.log_path(f"S5_live_server_{self.tag}")
        self.sc.result.logs.append(log)
        self.p = proc.start(self.cmd, log_path=log, cwd=str(work(self.r)), env=self.r.child_env(),
                            registry=self.r.registry)
        ok, secs = wait_http(self.base + "/health", timeout_s=min(1800.0, self.sc.remaining()),
                             alive=lambda: self.p.poll() is None, cancelled=self.sc.cancelled)
        self.load_s = round(secs, 1)
        if not ok:
            self.sc.excerpt(f"--- live server {self.tag} did not come up ---\n{proc.tail_file(log, 40)}")
            raise RuntimeError(f"live server ({self.tag}) not healthy after {secs:.0f} s (rc={self.p.poll()})")
        return self

    def __exit__(self, *exc: Any) -> None:
        if self.p is not None:
            proc.terminate(self.p)
            self.r.registry.discard(self.p)

    def call(self, method: str, path: str, body: Any = None, **kw: Any) -> tuple[int, dict, Any, float]:
        return http(method, self.base + path, body, timeout=min(600.0, max(30.0, self.sc.remaining())), **kw)


def _score(res: Any, slot: int) -> float | None:
    s = ((res or {}).get("slots") or {}).get(str(slot)) or {}
    rows = s.get("new") or []
    return float(rows[-1]["score"]) if rows and rows[-1].get("score") is not None else None


def _diff_empty(res: Any) -> bool:
    d = (res or {}).get("diff") or {}
    return not any(d.get(k) for k in ("appeared", "vanished", "moved", "score_changed", "matching_changed"))


def s5_live(sc: StageCtx) -> None:
    r = sc.runner
    _l0_refusals(sc)
    bundle = bundle_or_none(r, "explain_bf16") or bundle_or_none(r, "explain_fp32") or bundle_or_none(r, "cap_detailed")
    if bundle is None:
        sc.check("L1_bundle", "a capture of the same data (S3 / S2) to compare with", SKIP, None,
                 detail="S2/S3 produced no bundle: the server is still started for L0 / timing")
    man = B.manifest(bundle) if bundle else {}
    seq = man["sequences"][0]["id"] if man.get("sequences") else None
    nfr = len(man["sequences"][0]["frames"]) if seq else 0
    focus = min(10, max(0, nfr - 1))
    bf16 = bool(bundle and "explain_bf16" in bundle.name)
    tol = 5e-3 if bf16 else 1e-3
    run_id = bundle.name if bundle else "gpuval_live"
    max_frames = max(nfr, 12)
    times: dict[str, Any] = {}
    with LiveServer(sc, run_id=run_id, max_frames=max_frames, precision="auto", tag="auto") as srv:
        sc.number("live_load_s", srv.load_s)
        _l0_running(sc, srv)
        _st, _h, info, _ms = srv.call("GET", "/guard")
        plan = ((info or {}).get("engines") or {}).get("model", {}).get("plan") if isinstance(info, dict) else None
        sc.check("guard_plan", "hardware plan of the model server (VRAM budget, replay batch, precision)", INFO,
                 {k: (plan or {}).get(k) for k in ("tier", "replay_batch", "precision", "vram_budget_bytes")})
        if seq is None or bundle is None:
            return
        st, _h, ses, _ms = srv.call("POST", "/sessions", {"run": run_id, "seq": seq, "frame": focus})
        if st != 200:
            sc.check("L1_session", "open a session on the captured frame", FAIL, f"{st} {str(ses)[:200]}", blocks=True)
            return
        sid = ses["id"]
        st, _h, base, ms = srv.call("GET", f"/sessions/{sid}/baseline?frame={focus}")
        times["baseline_ms"] = round(ms)
        thr = ((base or {}).get("params") or {}).get("score_threshold")
        cmp = B.compare_live_baseline((base or {}).get("detections") or [], B.bundle_detections(bundle, seq, focus),
                                      score_tol=tol, threshold=thr)
        sc.ok("L1_baseline_equals_capture", f"L1: baseline == capture on frame {focus} (slots, |dscore| <= {tol:g}, "
              "centres <= 1 cm)", st == 200 and cmp["ok"], value=cmp, blocks=True)
        st, _h, res, ms = srv.call("POST", f"/sessions/{sid}/intervene",
                                   {"interventions": [{"op": "ego_motion", "mode": "as_recorded"}]})
        if st == 422:
            sc.check("as_recorded", "ego_motion as_recorded == baseline", SKIP, None, detail=str(res)[:200])
        else:
            sc.ok("as_recorded", "ego_motion as_recorded == baseline (empty diff)", st == 200 and _diff_empty(res),
                  value=f"{st}, diff n {((res or {}).get('diff') or {}).get('n')}")
        _l2(sc, srv, sid, bundle, seq, focus, tol, times)
        _l3_l4(sc, srv, run_id, seq, sid, focus, nfr, times)
        _batched_oom_timing(sc, srv, sid, bundle, seq, focus, times)
        st, _h, g, _ms = srv.call("GET", "/guard")
        gpu = (((g or {}).get("engines") or {}).get("model") or {}).get("gpu") or {}
        sc.number("batched_probe_max_abs", gpu.get("batched_probe_max_abs"))
    for k, v in times.items():
        sc.number(k, v)
    _precisions(sc, run_id, seq, focus, max_frames, bundle)
    sc.check("L5_mutation_test", "L5.2 mutation test (shell only: a forward hook that changes a weight -> 500 "
             "weights_changed)", MANUAL, None, detail="adapters/live/VALIDATION.md L5.2; never automated (it "
             "mutates the weights in the server process)")


def _l0_refusals(sc: StageCtx) -> None:
    r = sc.runner
    base = [py(r), "-B", "-m", "gtdebug_live.run_live_server", *data_argv(r), "--sequences", "1", "--max_frames", "2"]
    res = sc.run("L0_bind_refused", [*base, "--host", "0.0.0.0", "--port", str(free_port())], timeout_s=180,
                 cwd=str(work(r)))
    txt = res.text().lower()
    sc.ok("L0_bind_refused", "L0.1: --host 0.0.0.0 refused before the model loads", res.returncode not in (0, None)
          and "refus" in txt and res.duration_s < 120, value=f"rc={res.returncode}, {res.duration_s:.0f} s",
          blocks=True)
    ref = r.shared.get("reference")
    if ref:
        res = sc.run("L0_outroot_reference", [*base, "--output-root", str(Path(ref) / "__gtval_must_be_refused__"),
                                              "--port", str(free_port())], timeout_s=180, cwd=str(work(r)))
        sc.ok("L0_outroot_reference", "L0.4: --output-root inside the reference refused (SafetyError)",
              res.returncode not in (0, None) and "safety" in res.text().lower(), value=f"rc={res.returncode}",
              blocks=True)
    outside = r.out_dir if not is_inside(r.out_dir, WS) else tempfile.gettempdir()
    res = sc.run("L0_outroot_outside", [*base, "--output-root", str(Path(outside) / "_gtval_outside"), "--port",
                                        str(free_port())], timeout_s=180, cwd=str(work(r)))
    sc.ok("L0_outroot_outside", "L0.4: --output-root outside the workspace refused", res.returncode not in (0, None)
          and "outside the workspace" in res.text(), value=f"rc={res.returncode}", blocks=True)


def _l0_running(sc: StageCtx, srv: LiveServer) -> None:
    st, _h, _b, _ms = srv.call("GET", "/health")
    st_evil, _h, _b, _ms = srv.call("GET", "/health", headers={"Host": "evil.example"})
    sc.ok("L0_host_header", "L0.3: Host: evil.example -> 403, plain -> 200", st == 200 and st_evil == 403,
          value=f"{st} / {st_evil}", blocks=True)
    addrs = listening_addresses(srv.port)
    sc.ok("L0_loopback_only", "L0.5: the port listens on 127.0.0.1 only", None if addrs is None else
          bool(addrs) and set(addrs) <= {"127.0.0.1"}, value=addrs, blocks=True)


def _l2(sc: StageCtx, srv: LiveServer, sid: str, bundle: Path, seq: str, focus: int, tol: float,
        times: dict) -> None:
    rows = B.ablation_rows(bundle, seq, focus)
    if not rows:
        sc.check("L2_ablations", "L2: drop_input == the capture's x.ablate_score", SKIP, None,
                 detail="the bundle has no x.ablate_score (explain level with attribution)")
        return
    diffs, scale_diffs, n = [], [], 0
    noop_target = B.noop_scale_target(bundle)   # a map this model has (no lidar on 1v5r: the protocol refuses it)
    for slot, abl in list(rows.items())[:5]:
        name = next((k for k in abl if k.startswith("drop:") and not k.endswith("_global")), None)
        if name is None:
            continue
        drop = {"op": "drop_input", "target": name[5:], "slots": [slot]}
        st, _h, res, ms = srv.call("POST", f"/sessions/{sid}/intervene", {"interventions": [drop], "watch": [slot]})
        times.setdefault("single_drop_ms", round(ms))
        got = _score(res, slot)
        if st != 200 or got is None:
            continue
        n += 1
        diffs.append(abs(got - abl[name]))
        if noop_target is None:
            continue
        st2, _h, res2, ms2 = srv.call("POST", f"/sessions/{sid}/intervene", {
            "interventions": [drop, {"op": "scale_input", "target": noop_target, "scale": 1}], "watch": [slot]})
        times.setdefault("combined_plan_ms", round(ms2))
        g2 = _score(res2, slot)
        if st2 == 200 and g2 is not None:
            scale_diffs.append(abs(g2 - got))
        else:   # a refused or empty combined request is a failure of the path, not "not run"
            scale_diffs.append(float("inf"))
    sc.ok("L2_drop_equals_ablation", f"L2.1: drop_input == x.ablate_score (<= {tol:g})", None if not n else
          max(diffs) <= tol, value=f"{n} slots, max |d| {max(diffs) if diffs else None}", blocks=True)
    sc.ok("L2_livehooks_path", "L2.2: the LiveHooks path (drop + no-op scale) == the attribution path",
          None if not n else bool(scale_diffs) and max(scale_diffs) <= tol,
          value={"noop_target": noop_target, "max_abs_d": max(scale_diffs) if scale_diffs else None},
          detail="None only when no slot could be dropped (L2.1 reports that)")


def _l3_l4(sc: StageCtx, srv: LiveServer, run_id: str, seq: str, sid: str, focus: int, nfr: int, times: dict) -> None:
    st, _h, res, _ms = srv.call("POST", f"/sessions/{sid}/intervene",
                                {"interventions": [{"op": "block_attention", "pairs": [[3, 3]]}]})
    sc.ok("L3_block_self_refused", "L3.4: block_attention [[a, a]] refused by the protocol", st in (400, 422),
          value=st)
    st, _h, res, _ms = srv.call("POST", f"/sessions/{sid}/intervene", {"interventions": [
        {"op": "ego_perturb", "translation": [0, 0, 0], "yaw_deg": 0}]})
    sc.ok("L4_ego_zero", "L4.4: ego_perturb 0 m / 0 deg == baseline", None if st == 422 else
          st == 200 and _diff_empty(res), value=st)
    sc.check("L3_by_eye", "L3.1-3.3 move_ref / inject_query (measured effects to judge)", MANUAL, None,
             detail="adapters/live/VALIDATION.md L3 in the What-if tab")
    hi = min(max(1, nfr - 1), 10)
    st, _h, rs, _ms = srv.call("POST", "/sessions", {"run": run_id, "seq": seq, "frames": [0, hi], "focus": hi})
    if st != 200:
        sc.check("L4_range", "L4: range session", FAIL, f"{st} {str(rs)[:200]}")
        return
    rsid = rs["id"]
    unsup = (rs.get("unsupported") or {}).get("stride")
    sc.check("L4_chain", "L4.1: memory chain (head output memory t == input memory t+1)",
             PASS if not unsup else WARN, "ok" if not unsup else unsup[:200],
             detail="stride unsupported for this model: memory is propagated outside the fusion head" if unsup else "")
    if not unsup:
        st, _h, res, ms = srv.call("POST", f"/sessions/{rsid}/intervene", {"interventions": [
            {"op": "stride", "value": 1}]})
        sc.ok("L4_stride1", "L4.2: stride 1 over the range == the per-frame baseline", st == 200 and _diff_empty(res),
              value=st)
        st, _h, res, ms = srv.call("POST", f"/sessions/{rsid}/intervene", {"interventions": [
            {"op": "stride", "value": 2}]})
        times["stride2_ms"] = round(ms)
        sc.ok("L6_stride2", f"L6: stride 2 over {hi + 1} frames < {LAT_TARGET_MS:.0f} ms", st == 200 and
              ms < LAT_TARGET_MS, value=f"{st}, {ms:.0f} ms", fail_status=WARN)


def _batched_oom_timing(sc: StageCtx, srv: LiveServer, sid: str, bundle: Path, seq: str, focus: int,
                        times: dict) -> None:
    rows = B.ablation_rows(bundle, seq, focus)
    slot = next(iter(rows), 0)
    names = [k[5:] for k in (rows.get(slot) or {}) if k.startswith("drop:") and not k.endswith("_global")][:4]
    names = names or B.sweep_targets(bundle) or ["camera_all"]   # groups of this run: no lidar on a 1v5r model
    variants = [{"label": f"drop {t}", "interventions": [{"op": "drop_input", "target": t, "slots": [slot]}]}
                for t in names]
    variants.append({"label": "noop", "interventions": [{"op": "score_threshold", "value": 0.3}]})
    st, h, sw, ms = srv.call("POST", f"/sessions/{sid}/sweep", {"variants": variants, "slot": slot})
    times["sweep4_ms"] = round(ms)
    stages = parse_server_timing(header(h, "Server-Timing"))
    sc.ok("sweep", f"L6: sweep of {len(variants)} variants < {LAT_TARGET_MS:.0f} ms", st == 200 and ms < LAT_TARGET_MS,
          value=f"{st}, {ms:.0f} ms", fail_status=WARN)
    sc.ok("server_timing_gpu", "Server-Timing on the sweep has gpu_* stages (W31 CUDA events)",
          any(k.startswith("gpu_") for k in stages), value=stages, fail_status=WARN)
    st, _h, g, _ms = srv.call("GET", "/guard")
    gpu = (((g or {}).get("engines") or {}).get("model") or {}).get("gpu") or {}
    probe = gpu.get("batched_probe_max_abs")
    sc.ok("batched_equals_b1", "batched replay probe row == B=1 baseline (<= 1e-3)",
          None if probe is None else probe <= 1e-3 and not gpu.get("batched_fallback"),
          value={"probe_max_abs": probe, "fallback": gpu.get("batched_fallback"),
                 "batched_replays": gpu.get("batched_replays")},
          detail="None = the plan's replay batch is 1 (nothing batched)")
    # OOM fallback path of the server: release cached VRAM + cap the batch at 1, the same sweep must not change
    st, _h, _g, _ms = srv.call("POST", "/guard", {"release_vram": True, "replay_batch_cap": 1})
    st2, _h, sw2, _ms = srv.call("POST", f"/sessions/{sid}/sweep", {"variants": variants, "slot": slot})
    same = None
    if st2 == 200 and isinstance(sw, dict) and isinstance(sw2, dict):
        a = [(x.get("label"), x.get("score")) for x in sw.get("rows") or []]
        b = [(x.get("label"), x.get("score")) for x in sw2.get("rows") or []]
        same = len(a) == len(b) and all(la == lb and ((sa is None and sb is None) or (sa is not None and sb is not None
                                                                               and abs(sa - sb) <= 1e-3))
                                        for (la, sa), (lb, sb) in zip(a, b, strict=False))
    sc.ok("oom_fallback_server", "guard release_vram + replay_batch_cap 1 (the OOM path) gives the same sweep",
          same, value=f"guard {st}, sweep {st2}")
    with contextlib.suppress(Exception):
        srv.call("POST", "/guard", {"replay_batch_cap": None})
    st, _h, _gd, _ms = srv.call("GET", f"/sessions/{sid}/history")
    st, _h, res, _ms = srv.call("POST", f"/sessions/{sid}/intervene", {"interventions": [
        {"op": "score_threshold", "value": 0.3}]})
    guard = (res or {}).get("guard") or {}
    sc.ok("L5_guard", "L5.1: weights_unchanged after all interventions", guard.get("weights_unchanged") is True
          if guard else None, value=guard, blocks=True)


def _precisions(sc: StageCtx, run_id: str, seq: str | None, focus: int, max_frames: int, bundle: Path | None) -> None:
    r = sc.runner
    if r.quick or seq is None:
        sc.check("timing_per_precision", "replay timing per precision (fp32 / fp16 / bf16)", SKIP, None,
                 detail="--quick (S6 measures throughput per precision in-process)" if r.quick else "no bundle")
        return
    rows = B.ablation_rows(bundle, seq, focus) if bundle else {}
    slot = next(iter(rows), 0)
    out: dict[str, Any] = {}
    for prec in ("fp32", "fp16", "bf16"):
        if sc.remaining() < 300:
            out[prec] = "skipped (time box)"
            continue
        try:
            with LiveServer(sc, run_id=run_id, max_frames=max_frames, precision=prec, tag=prec) as srv:
                st, _h, ses, _ms = srv.call("POST", "/sessions", {"run": run_id, "seq": seq, "frame": focus})
                if st != 200:
                    out[prec] = f"session {st}"
                    continue
                sid = ses["id"]
                _st, _h, _b, b_ms = srv.call("GET", f"/sessions/{sid}/baseline?frame={focus}")
                _st, h, _res, d_ms = srv.call("POST", f"/sessions/{sid}/intervene", {"interventions": [
                    {"op": "drop_input", "target": "camera_all", "slots": [slot]}], "watch": [slot]})
                out[prec] = {"load_s": srv.load_s, "baseline_ms": round(b_ms), "drop_ms": round(d_ms),
                             "server_timing": parse_server_timing(header(h, "Server-Timing"))}
        except Exception as e:
            out[prec] = f"{type(e).__name__}: {e}"[:200]
    ok = all(isinstance(v, dict) and v["drop_ms"] < LAT_TARGET_MS for v in out.values())
    sc.check("timing_per_precision", "replay timing per precision (server restarted with --live-precision)",
             PASS if ok else WARN, {k: (v.get("drop_ms") if isinstance(v, dict) else v) for k, v in out.items()},
             f"single drop < {LAT_TARGET_MS:.0f} ms", data=out)


def plan(r: Runner) -> list[str]:
    return ["run_live_server --host 0.0.0.0 (must be refused), --output-root in the reference / outside (refused)",
            "run_live_server --host 127.0.0.1 --port <free> --cache-device auto --run_id <S3 bundle> --sequences 1",
            "Host header 403, loopback-only bind, L1 baseline == capture, as_recorded == baseline",
            "L2 drop_input == x.ablate_score (5 slots) + LiveHooks path, L3 refusals, L4 range / stride / ego zero",
            "sweep (batched probe == B=1), Server-Timing gpu_*, guard release_vram + batch cap 1 (OOM path), L5 guard",
            "restart per precision fp32 / fp16 / bf16 for timing (not --quick)"]

