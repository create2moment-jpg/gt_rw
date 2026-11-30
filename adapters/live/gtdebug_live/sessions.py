"""Engine-agnostic what-if sessions (``gtdebug.live/1``): baseline cache, intervention history, undo, compare, sweep,
export. Used by the model server (``server.py``) and by the backend synthetic engine (``ext/live.py``).

An *engine* provides::

    name: str                                   "synthetic" | "model"
    describe() -> dict                          engine info (supported ops in general, notes)
    open(spec) -> ctx                           spec = {run, seq, frames: [indices], focus}; ctx has .info (protocol
                                                model info), .unsupported ({op: reason}), .notes ([str]) and
                                                optionally .ego (recorded ego motion: {focus, strip, ...}, ego.py)
    evaluate(ctx, frame, norm, params) -> state one frame (norm = [] -> baseline); see protocol module docstring
    close(ctx)                                  optional
"""
from __future__ import annotations

import contextlib
import copy
import secrets
import threading
import time
from collections import OrderedDict
from collections.abc import Iterator, Sequence
from typing import Any

from . import protocol as P

LOCK_TIMEOUT_S = 120.0     # hang guard: a request never waits forever for a session another request holds
MAX_SESSIONS = 16
MAX_HISTORY = 100
MAX_RANGE = 64


class SessionError(Exception):
    status = 400
    code = "bad_request"

    def __init__(self, message: str, status: int = 400, code: str = "bad_request"):
        super().__init__(message)
        self.message = message
        self.status = status
        self.code = code


def _need_int(v: Any, what: str) -> int:
    if isinstance(v, bool) or not isinstance(v, int):
        raise SessionError(f"{what} must be an integer, got {v!r}")
    return v


def parse_spec(body: dict, available_frames: list[int] | None = None) -> dict:
    """Session spec from a request body: {run, seq, frame} or {run, seq, frames: [a, b], focus?}."""
    if not isinstance(body, dict):
        raise SessionError("body must be a JSON object")
    run, seq = body.get("run"), body.get("seq")
    if not isinstance(run, str) or not run or not isinstance(seq, str) or not seq:
        raise SessionError("run and seq (strings) are required")
    if body.get("frames") is not None:
        fr = body["frames"]
        if not isinstance(fr, list) or len(fr) != 2:
            raise SessionError("frames must be [first, last]")
        a, b = (_need_int(x, "frames[i]") for x in fr)
        if b < a:
            raise SessionError("frames: last < first")
        focus = _need_int(body.get("focus", b), "focus")
        if not a <= focus <= b:
            raise SessionError(f"focus {focus} is outside the frame range [{a}, {b}]")
    else:
        focus = _need_int(body.get("frame"), "frame")
        a = b = focus
    frames = [i for i in (available_frames if available_frames is not None else range(a, b + 1)) if a <= i <= b]
    if focus not in frames:
        raise SessionError(f"sequence {seq!r} has no frame {focus}", 404, "not_found")
    if len(frames) > MAX_RANGE:
        raise SessionError(f"frame range too long ({len(frames)} frames, max {MAX_RANGE})")
    return {"run": run, "seq": seq, "frames": frames, "range": [a, b], "focus": focus}


@contextlib.contextmanager
def _hold(s: Session, timeout: float | None = None) -> Iterator[None]:
    """The session lock with a timeout; an unhealthy session (a request on it timed out / the GPU got stuck) is
    refused instead of queueing behind a hung replay."""
    if s.unhealthy:
        raise SessionError(f"session {s.id} is unhealthy ({s.unhealthy}); delete it and open a new session", 503,
                           "session_unhealthy")
    if not s.lock.acquire(timeout=LOCK_TIMEOUT_S if timeout is None else timeout):
        raise SessionError(f"session {s.id} is busy with another request for more than "
                           f"{LOCK_TIMEOUT_S if timeout is None else timeout:g} s", 503, "session_busy")
    try:
        yield
    finally:
        s.lock.release()


class Session:
    def __init__(self, sid: str, engine: Any, ctx: Any, spec: dict):
        self.id = sid
        self.engine = engine
        self.ctx = ctx
        self.spec = spec
        self.created = time.time()
        self.history: list[dict] = []
        self.counter = 0
        self.baselines: dict[int, dict] = {}
        self.lock = threading.Lock()
        self.unhealthy: str | None = None

    def public(self) -> dict:
        return {"id": self.id, "api_version": P.API_VERSION, "engine": self.engine.name, **self.spec,
                "model": self.ctx.info, "unsupported": dict(self.ctx.unsupported), "notes": list(self.ctx.notes),
                "ego": getattr(self.ctx, "ego", None),
                "history": [_hist_row(h) for h in self.history], "created": self.created,
                **({"unhealthy": self.unhealthy} if self.unhealthy else {})}


def _hist_row(h: dict) -> dict:
    r = h["result"]
    return {"id": h["id"], "label": h["label"], "frame": h["frame"], "interventions": h["interventions"],
            "counts": r["counts"], "diff_n": r["diff"]["n"], "timing_ms": r["timing_ms"], "created": h["created"]}


class SessionStore:
    def __init__(self, engines: dict[str, Any]):
        self.engines = engines
        self.sessions: OrderedDict[str, Session] = OrderedDict()
        self.lock = threading.Lock()

    # ------------------------------------------------------------------ lifecycle
    def create(self, body: dict, engine_name: str | None = None, frames_of=None) -> dict:
        name = engine_name or (body.get("engine") if isinstance(body, dict) else None) or next(iter(self.engines))
        eng = self.engines.get(name)
        if eng is None:
            raise SessionError(f"unknown engine {name!r} (available: {sorted(self.engines)})")
        spec = parse_spec(body, frames_of(body.get("run"), body.get("seq")) if frames_of else None)
        ctx = eng.open(spec)
        sid = "s" + secrets.token_hex(5)
        s = Session(sid, eng, ctx, spec)
        with self.lock:
            self.sessions[sid] = s
            while len(self.sessions) > MAX_SESSIONS:
                _, old = self.sessions.popitem(last=False)
                close = getattr(old.engine, "close", None)
                if close:
                    close(old.ctx)
        return s.public()

    def get(self, sid: str) -> Session:
        with self.lock:
            s = self.sessions.get(sid)
            if s is not None:
                self.sessions.move_to_end(sid)
        if s is None:
            raise SessionError(f"unknown session {sid!r}", 404, "not_found")
        return s

    def list(self) -> list[dict]:
        with self.lock:
            return [{"id": s.id, "engine": s.engine.name, **s.spec, "history": len(s.history)} for s in self.sessions.values()]

    def mark_unhealthy(self, sid: str, reason: str) -> None:
        with self.lock:
            s = self.sessions.get(sid)
        if s is not None:
            s.unhealthy = reason

    def delete(self, sid: str) -> dict:
        s = self.get(sid)
        with self.lock:
            self.sessions.pop(sid, None)
        close = getattr(s.engine, "close", None)
        if close:
            close(s.ctx)
        return {"deleted": sid}

    # ------------------------------------------------------------------ evaluation
    def _frame(self, s: Session, frame: Any) -> int:
        if frame is None:
            return s.spec["focus"]
        f = _need_int(frame, "frame")
        if f not in s.spec["frames"]:
            raise SessionError(f"frame {f} is not in this session's frames {s.spec['range']}")
        return f

    def _baseline(self, s: Session, frame: int) -> dict:
        b = s.baselines.get(frame)
        if b is None:
            params = P.post_params([], s.ctx.info)
            state = s.engine.evaluate(s.ctx, frame, [], params)
            b = {"state": state, "summary": P.summarize(state, s.ctx.info, params), "params": params}
            s.baselines[frame] = b
        return b

    def _dist(self, body: dict) -> float:
        d = body.get("dist_thr", 2.0)
        if isinstance(d, bool) or not isinstance(d, (int, float)) or not 0 < float(d) <= 20:
            raise SessionError("dist_thr must be a number in (0, 20]")
        return float(d)

    def _plan(self, s: Session, body: dict) -> tuple[int, Any, float, Any, bool]:
        """(frame, normalized interventions, dist_thr, post params, needs an engine replay)."""
        frame = self._frame(s, body.get("frame"))
        norm = P.normalize(body.get("interventions") or [], s.ctx.info, s.ctx.unsupported,
                           has_range=len(s.spec["frames"]) > 1)
        dist = self._dist(body)
        params = P.post_params(norm, s.ctx.info, dist_thr=dist)
        replay = bool(P.replay_ops(norm) or params["memory_size"] != s.ctx.info["memory_size"]
                      or not params["memory_boost"])
        return frame, norm, dist, params, replay

    def evaluate(self, s: Session, body: dict, state: dict | None = None) -> dict:
        """One what-if evaluation. ``state``: the engine state when it was already computed (batched sweep)."""
        t0 = time.perf_counter()
        frame = self._frame(s, body.get("frame"))
        norm = P.normalize(body.get("interventions") or [], s.ctx.info, s.ctx.unsupported,
                           has_range=len(s.spec["frames"]) > 1)
        dist = self._dist(body)
        base = self._baseline(s, frame)
        params = P.post_params(norm, s.ctx.info, dist_thr=dist)
        base_sum = base["summary"] if dist == 2.0 else P.summarize(base["state"], s.ctx.info, dict(base["params"], dist_thr=dist))
        if state is not None:
            pass
        elif P.replay_ops(norm) or params["memory_size"] != s.ctx.info["memory_size"] or not params["memory_boost"]:
            state = s.engine.evaluate(s.ctx, frame, norm, params)
        else:
            state = dict(base["state"], notes=list(base["state"].get("notes") or []) +
                         (["post-processing only: the head output is the baseline's (no replay)"] if norm else []))
        new_sum = P.summarize(state, s.ctx.info, params)
        d = P.diff(base_sum, new_sum)
        watch = body.get("watch") or []
        if not isinstance(watch, list):
            raise SessionError("watch must be a list of slots")
        watch = [_need_int(w, "watch[i]") for w in watch][:16]
        records = state.get("records") or []
        slots = {}
        for sl in P.watch_slots([w for w in watch if 0 <= w < s.ctx.info["num_slots"]], d, records):
            slots[str(sl)] = {"slot": sl, "kind": P.slot_kind(s.ctx.info, sl),
                              "base": P.slot_layers(base["state"], sl), "new": P.slot_layers(state, sl),
                              "kept_base": _kept(base_sum, sl), "kept_new": _kept(new_sum, sl)}
        res = {"api_version": P.API_VERSION, "engine": s.engine.name, "session": s.id,
               "frame": {"seq": s.spec["seq"], "index": frame}, "interventions": norm,
               "described": [P.describe(n) for n in norm], "records": records, "params": params,
               "detections": new_sum["detections"], "gt": new_sum["gt"], "counts": new_sum["counts"],
               "funnel": new_sum["funnel"], "memory": _mem_public(new_sum["memory"]),
               "baseline": {"detections": base_sum["detections"], "counts": base_sum["counts"],
                            "funnel": base_sum["funnel"], "memory": _mem_public(base_sum["memory"])},
               "diff": d, "slots": slots, "sequence": state.get("sequence") or [],
               "ego": state.get("ego") or base["state"].get("ego"), "memory_shift": state.get("memory_shift"),
               "notes": list(state.get("notes") or []), "guard": state.get("guard"),
               "timing_ms": round((time.perf_counter() - t0) * 1000, 1)}
        return res

    def baseline(self, sid: str, body: dict) -> dict:
        s = self.get(sid)
        with _hold(s):
            return self.evaluate(s, dict(body, interventions=[]))

    def intervene(self, sid: str, body: dict) -> dict:
        s = self.get(sid)
        if not isinstance(body, dict):
            raise SessionError("body must be a JSON object")
        with _hold(s):
            res = self.evaluate(s, body)
            s.counter += 1
            hid = f"h{s.counter}"
            label = body.get("label") if isinstance(body.get("label"), str) else "; ".join(res["described"]) or "baseline"
            res["history_id"] = hid
            s.history.append({"id": hid, "label": label[:160], "frame": res["frame"]["index"],
                              "interventions": res["interventions"], "result": res, "created": time.time()})
            if len(s.history) > MAX_HISTORY:
                s.history.pop(0)
            return res

    def sweep(self, sid: str, body: dict) -> dict:
        """Several variants for one slot (e.g. drop each sensor for this detection); not stored in the history."""
        s = self.get(sid)
        variants = body.get("variants") if isinstance(body, dict) else None
        if not isinstance(variants, list) or not variants or len(variants) > 24:
            raise SessionError("variants must be a non-empty list (<= 24) of {label, interventions}")
        slot = body.get("slot")
        slot = None if slot is None else _need_int(slot, "slot")
        rows = []
        for v in variants:
            if not isinstance(v, dict):
                raise SessionError("each variant must be an object")
        bodies = [{"frame": body.get("frame"), "interventions": v.get("interventions") or [],
                   "watch": [slot] if slot is not None else [], "dist_thr": body.get("dist_thr", 2.0)} for v in variants]
        with _hold(s):
            pre = self._batched_states(s, bodies)
            for k, v in enumerate(variants):
                r = self.evaluate(s, bodies[k], state=pre.get(k))
                row = {"label": str(v.get("label") or "; ".join(r["described"]))[:80], "interventions": r["interventions"],
                       "counts": r["counts"], "diff_n": r["diff"]["n"], "timing_ms": r["timing_ms"]}
                if slot is not None:
                    det = next((d for d in r["detections"] if d["slot"] == slot), None)
                    base = next((d for d in r["baseline"]["detections"] if d["slot"] == slot), None)
                    lay = r["slots"].get(str(slot))
                    row["slot"] = {"score_base": base["score"] if base else (lay["base"][-1]["score"] if lay else None),
                                   "score_new": det["score"] if det else (lay["new"][-1]["score"] if lay else None),
                                   "status_base": base["status"] if base else None, "status_new": det["status"] if det else None,
                                   "center_new": det["center"] if det else None}
                rows.append(row)
        return {"session": s.id, "frame": self._frame(s, body.get("frame")), "slot": slot, "rows": rows}

    def _batched_states(self, s: Session, bodies: Sequence[Any]) -> Any:
        """Batched ablation replay (W31): engines with ``evaluate_many`` replay all variants of the sweep that need
        a replay in one call (one forward for all variants of a detection, ``replay_batch`` rows per forward);
        others (the synthetic engine) evaluate variant by variant as before. {variant index: engine state}."""
        many = getattr(s.engine, "evaluate_many", None)
        if many is None:
            return {}
        idx, norms, params, frame = [], [], [], None
        for k, b in enumerate(bodies):
            try:
                f, norm, _dist, prm, replay = self._plan(s, b)
            except Exception:   # the variant's own evaluate() raises the same error, in order
                continue
            if not replay:
                continue
            frame = f
            self._baseline(s, f)     # base scores first, exactly as the sequential path
            idx.append(k)
            norms.append(norm)
            params.append(prm)
        if len(idx) < 2 or frame is None:
            return {}
        states = many(s.ctx, frame, norms, params)
        return dict(zip(idx, states, strict=True))

    def history(self, sid: str) -> dict:
        s = self.get(sid)
        return {"session": s.id, "history": [_hist_row(h) for h in s.history]}

    def entry(self, sid: str, hid: str) -> dict:
        s = self.get(sid)
        for h in s.history:
            if h["id"] == hid:
                return h["result"]
        raise SessionError(f"unknown history entry {hid!r}", 404, "not_found")

    def undo(self, sid: str) -> dict:
        s = self.get(sid)
        with _hold(s):
            if not s.history:
                raise SessionError("history is empty", 409, "conflict")
            gone = s.history.pop()
        return {"session": s.id, "undone": gone["id"], "history": [_hist_row(h) for h in s.history]}

    def compare(self, sid: str, a: str, b: str) -> dict:
        """Diff of history entry b against entry a (same frame required)."""
        ra, rb = self.entry(sid, a), self.entry(sid, b)
        if ra["frame"] != rb["frame"]:
            raise SessionError(f"entries {a} and {b} are on different frames ({ra['frame']['index']} vs {rb['frame']['index']})")
        sa = {"detections": ra["detections"], "gt": ra["gt"], "counts": ra["counts"], "memory": None}
        sb = {"detections": rb["detections"], "gt": rb["gt"], "counts": rb["counts"], "memory": None}
        return {"session": sid, "a": a, "b": b, "frame": ra["frame"], "a_described": ra["described"],
                "b_described": rb["described"], "diff": P.diff(sa, sb)}

    def export(self, sid: str) -> dict:
        s = self.get(sid)
        with _hold(s):
            return {"api_version": P.API_VERSION, "kind": "gtdebug.live.session", "exported": time.time(),
                    "session": {k: v for k, v in s.public().items() if k != "history"},
                    "history": [copy.deepcopy({k: v for k, v in h.items()}) for h in s.history]}


def _kept(summary: dict, slot: int) -> bool | None:
    m = summary.get("memory")
    return None if not m else slot in set(m["keep"])


def _mem_public(m: dict | None) -> dict | None:
    if not m:
        return None
    return {k: v for k, v in m.items() if k != "keep"}
