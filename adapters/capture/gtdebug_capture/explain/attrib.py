"""Attribution for selected detections (schema 1.3 §2.5): ablations, gradient x input, attention rollout.

Head-only replay: the ``FusionHeadInput`` and the (pre-forward, cloned) memory state of the frame are cached by a
pre-hook on ``FusionHead`` (``SD/fusion_head.py:879-1166``); encoders and the data hook are not re-run. Replays call
``FusionHead`` (eval mode, all capture hooks suspended) with *temporary* intervention hooks that exist only for the
replay and are removed in ``finally``:

- ``drop:<map_id>`` / ``drop:<group>``: forward hook on every layer's ``_cross_attn`` subtracts the exact per-map
  contribution ``c_m = W·R(f_m)`` (``contrib.py``) of the slot from the layer output (:612-613).
- ``no_self_attn``: forward hook on ``_hybrid_attn`` replaces the slot's output by its skip-connection input
  (``xtorch/nn/blocks/skip_attention.py``: ``out = dropout(attn) + identity``, identity = query).
- ``no_memory_input``: forward pre-hook (kwargs) on ``_hybrid_attn`` passes a boolean ``attn_mask`` (True = blocked,
  ``(B*H, Tq, Tk)`` b-major, ``SD/denoising.py:364-380``, ``sliced_multihead_attention.py:149-162``) that blocks the
  slot's attention to the memory slots and older memory frames (keys ``[num_new, Tk)`` except itself).
- ``no_prev_query``: forward pre-hook (kwargs) on ``_transformer_decoder`` zeroes the slot's input content, i.e. a
  memory slot restarts with a learned query's content (zeros, ``fusion_head.py:926``); its positional encoding (the
  propagated reference point) is kept. Not applicable (NaN) to non-memory slots.
- ``*_global``: the same drop applied to all slots (one replay row per ablation, read for every selected slot).

Ablation semantics otherwise as the design: applied to slot s only, everything else identical, measured.
Several ablation rows are batched by expanding the cached inputs along the batch axis (rows are independent:
attention never crosses batch elements); the first batch carries an un-ablated row that must reproduce the
B = 1 baseline, else the engine falls back to one row per replay.

Gradient x input: one replay with grad enabled (main capture loop runs under ``no_grad`` instead of
``inference_mode`` when attribution is on); zero-valued leaves are added to each layer's cross-attention output and
to the decoder's input content / positional encoding; ``torch.autograd.grad`` (never ``.backward()``, so no
parameter ``.grad`` is written) of the slot's final max (parent) logit gives ``g_l = ∂logit/∂out_l[s]``; since
``out_l`` is linear in every ``c_m`` with unit Jacobian, ``grad_contrib[s, l, m] = ⟨g_l, c_{l,m}[s]⟩``.

Attention rollout: from the main pass's head-averaged self-attention (needs the tracer, ``need_weights``,
``SD/transformer.py:174``): keys restricted to the N current slots and row-renormalized, ``Â = ½(A + I)``,
``R = Â_{L-1} ··· Â_0``; ``x.rollout_*`` = top-16 of R's row s.

Safety: model parameters/buffers are fingerprinted before and after (``param_fingerprint``) and the run aborts
if they changed; no optimizer exists; no module mode is changed.
"""

from __future__ import annotations

import copy
import hashlib
import math
from typing import Any, Iterable, Sequence

NAN = float("nan")


# ------------------------------------------------------------------------------------------------ pure helpers
def select_slots(detections: Sequence[dict], gt: Sequence[dict], *, score_thr: float = 0.3, dist_thr: float = 2.0,
                 max_fp: int = 64, max_tp: int = 16) -> list[tuple[int, str]]:
    """Selected ``(slot, status)``: FPs (≤ max_fp, by score) then TPs (≤ max_tp). Greedy same-class BEV-distance
    matching of detections above ``score_thr`` (backend defaults); without GT every detection counts as "unlabelled"
    and the top ``max_fp`` by score are selected."""
    dets = sorted((d for d in detections if float(d["score"]) >= score_thr), key=lambda d: -float(d["score"]))
    valid_gt = [g for g in gt if not g.get("ignore")]
    if not valid_gt:
        return [(int(d["query"]), "unlabelled") for d in dets[:max_fp]]
    used: set[int] = set()
    fps, tps = [], []
    for d in dets:
        best, best_d = None, dist_thr
        for g in valid_gt:
            if g["id"] in used or int(g["cls"]) != int(d["cls"]):
                continue
            dd = math.dist([float(d["center"][0]), float(d["center"][1])],
                           [float(g["center"][0]), float(g["center"][1])])
            if dd <= best_d:
                best, best_d = g["id"], dd
        if best is None:
            fps.append(int(d["query"]))
        else:
            used.add(best)
            tps.append(int(d["query"]))
    return [(s, "fp") for s in fps[:max_fp]] + [(s, "tp") for s in tps[:max_tp]]


def ablation_specs(feature_maps: Sequence[dict], *, has_memory: bool, self_attention: bool = True) -> list[dict]:
    """Ablation list (``manifest.model.explain.attrib.ablate_names`` order). Each spec:
    ``{"name", "maps": [map idx], "no_self_attn", "no_memory_input", "no_prev_query", "global", "memory_only"}``."""
    from .contrib import map_groups

    def spec(name: str, maps: Iterable[int] = (), **kw: bool) -> dict:
        s = {"name": name, "maps": list(maps), "no_self_attn": False, "no_memory_input": False,
             "no_prev_query": False, "global": False, "memory_only": False}
        s.update(kw)
        return s

    out = [spec(f"drop:{fm['id']}", [i]) for i, fm in enumerate(feature_maps)]
    by_name = {s["name"]: s for s in out}
    groups = map_groups(feature_maps)
    for g in ("camera_all", "lidar", "radar"):
        if g not in groups:
            continue
        name = f"drop:{g}"
        if name in by_name:  # a map id equals the group name (e.g. the single "radar" map)
            if by_name[name]["maps"] == groups[g]:
                continue
            name = f"drop:{g}_all"
        out.append(spec(name, groups[g]))
    if self_attention:
        out.append(spec("no_self_attn", no_self_attn=True))
    if has_memory:
        out.append(spec("no_memory_input", no_memory_input=True))
        out.append(spec("no_prev_query", no_prev_query=True, memory_only=True))
    for g in ("camera_all", "lidar", "radar"):
        if g in groups:
            out.append(spec(f"drop:{g}_global", groups[g], **{"global": True}))
    return out


def plan_rows(slots: Sequence[int], specs: Sequence[dict], memory_slots: set[int]) -> dict:
    """Replay plan: ``local`` = [(slot_idx, ablation_idx)] (one row each), ``global`` = [ablation_idx] (one row
    each, read for all slots), ``na`` = [(slot_idx, ablation_idx)] not applicable (NaN)."""
    local, glob, na = [], [], []
    for a, sp in enumerate(specs):
        if sp["global"]:
            glob.append(a)
            continue
        for si, s in enumerate(slots):
            if sp["memory_only"] and s not in memory_slots:
                na.append((si, a))
            else:
                local.append((si, a))
    return {"local": local, "global": glob, "na": na}


def chunks(items: Sequence[Any], size: int) -> list[list[Any]]:
    size = max(1, int(size))
    return [list(items[i:i + size]) for i in range(0, len(items), size)]


def empty_results(num_slots: int, num_ablations: int) -> tuple[list, list]:
    return ([[NAN] * num_ablations for _ in range(num_slots)],
            [[[NAN, NAN, NAN] for _ in range(num_ablations)] for _ in range(num_slots)])


def replay_rows(slots: Sequence[int], specs: Sequence[dict], plan: dict) -> list[dict]:
    """Replay rows from a plan: local rows target one slot, global rows (slot None) apply to all slots."""
    rows = [{"slot": int(slots[si]), "spec": specs[a], "si": si, "a": a} for si, a in plan["local"]]
    rows += [{"slot": None, "spec": specs[a], "si": None, "a": a} for a in plan["global"]]
    return rows


def scatter_results(score: list, center: list, rows: Sequence[dict], row_scores: Sequence[Sequence[float]],
                    row_centers: Sequence[Sequence[Sequence[float]]], slots: Sequence[int]) -> None:
    """Write one replay batch into ``x.ablate_score`` [S][A] / ``x.ablate_center`` [S][A][3].

    ``row_scores[r][slot]`` / ``row_centers[r][slot]`` are the final score / centre of every slot in replay row r.
    A local row fills (its slot, its ablation); a global row fills its ablation for every selected slot."""
    for r, row in enumerate(rows):
        targets = [(row["si"], row["slot"])] if row["si"] is not None else list(enumerate(slots))
        for si, s in targets:
            score[si][row["a"]] = float(row_scores[r][s])
            center[si][row["a"]] = [float(v) for v in row_centers[r][s]]


def rollout_py(attn: Sequence[Sequence[Sequence[float]]], n: int, residual: float = 0.5) -> list[list[float]]:
    """Attention rollout ``R = Â_{L-1} ··· Â_0`` with ``Â = residual·I + (1−residual)·rownorm(A[:, :n])``."""
    def norm_layer(a):
        out = []
        for i in range(n):
            row = [float(x) for x in a[i][:n]]
            s = sum(row)
            row = [x / s for x in row] if s > 0 else [0.0] * n
            out.append([(1 - residual) * row[j] + (residual if i == j else 0.0) for j in range(n)])
        return out

    r = [[1.0 if i == j else 0.0 for j in range(n)] for i in range(n)]
    for a in reversed(list(attn)):  # R = Â_{L-1} @ ... @ Â_0 applied from the output side
        ah = norm_layer(a)
        r = [[sum(r[i][k] * ah[k][j] for k in range(n)) for j in range(n)] for i in range(n)]
    return r


def topk_sparse(row: Sequence[float], k: int = 16) -> tuple[list[int], list[float]]:
    """Top-k (idx, weight) of a rollout row, padded with (−1, 0)."""
    order = sorted(range(len(row)), key=lambda j: (-float(row[j]), j))[:k]
    idx = order + [-1] * (k - len(order))
    return idx, [float(row[j]) if j >= 0 else 0.0 for j in idx]


def hash_named_bytes(items: Iterable[tuple[str, bytes]]) -> str:
    """sha256 over (name, bytes) pairs in the given order (parameter/buffer guard)."""
    h = hashlib.sha256()
    for name, data in items:
        h.update(name.encode("utf-8"))
        h.update(len(data).to_bytes(8, "little"))
        h.update(data)
    return h.hexdigest()


def changed_entries(before: dict[str, Any], after: dict[str, Any]) -> list[str]:
    """Names whose fingerprint differs (or that appeared / disappeared)."""
    return sorted(k for k in set(before) | set(after) if before.get(k) != after.get(k))


class ParameterChangedError(RuntimeError):
    """Model parameters or buffers changed during explain work (must never happen)."""


def assert_unchanged(before: dict[str, Any], after: dict[str, Any], what: str = "parameters") -> None:
    diff = changed_entries(before, after)
    if diff:
        raise ParameterChangedError(f"{what} changed during explain capture: {diff[:10]}")


# ------------------------------------------------------------------------------------------------ torch glue
def param_fingerprint(module: Any) -> dict[str, tuple[float, float]]:
    """Cheap per-tensor fingerprint (float64 sum, abs-sum) of all parameters and buffers (one host sync)."""
    import torch

    names, vals = [], []
    for name, t in module.state_dict(keep_vars=True).items():
        if not isinstance(t, torch.Tensor) or t.numel() == 0:
            continue
        td = t.detach().double()
        names.append(name)
        vals.append(torch.stack([td.sum(), td.abs().sum()]))
    if not vals:
        return {}
    host = torch.stack(vals).cpu().tolist()
    return {n: (float(a), float(b)) for n, (a, b) in zip(names, host)}


def param_sha256(module: Any) -> str:
    """Exact sha256 of every parameter / buffer (bytes) of ``module`` (start and end of the run)."""
    import torch

    def items():
        for name, t in module.state_dict().items():
            if isinstance(t, torch.Tensor):
                yield name, t.detach().reshape(-1).contiguous().cpu().view(torch.uint8).numpy().tobytes()

    return hash_named_bytes(items())


def grads_written(module: Any) -> list[str]:
    return [n for n, p in module.named_parameters() if p.grad is not None]


def tree_expand(x: Any, k: int, *, copy_tensors: bool = False) -> Any:
    """Expand every tensor with leading dim 1 to ``k`` rows (NamedTuples, dataclasses, lists, dicts, plain objects).

    ``copy_tensors`` uses ``repeat`` (needed where the reference writes in place, e.g. the memory state)."""
    import dataclasses

    import torch

    if k == 1:
        return x
    if isinstance(x, torch.Tensor):
        if x.dim() >= 1 and x.shape[0] == 1:
            return x.repeat(k, *([1] * (x.dim() - 1))) if copy_tensors else x.expand(k, *x.shape[1:])
        return x
    if isinstance(x, tuple) and hasattr(x, "_fields"):
        return type(x)(*(tree_expand(v, k, copy_tensors=copy_tensors) for v in x))
    if isinstance(x, (list, tuple)):
        return type(x)(tree_expand(v, k, copy_tensors=copy_tensors) for v in x)
    if isinstance(x, dict):
        return {kk: tree_expand(v, k, copy_tensors=copy_tensors) for kk, v in x.items()}
    if dataclasses.is_dataclass(x) and not isinstance(x, type):
        kw = {f.name: tree_expand(getattr(x, f.name), k, copy_tensors=copy_tensors)
              for f in dataclasses.fields(x) if f.init}
        return dataclasses.replace(x, **kw)
    if callable(x) or not hasattr(x, "__dict__") or isinstance(x, torch.nn.Module):
        return x
    attrs = {a: v for a, v in vars(x).items() if isinstance(v, torch.Tensor) and v.dim() >= 1 and v.shape[0] == 1}
    if not attrs:
        return x
    y = copy.copy(x)
    for a, v in attrs.items():
        object.__setattr__(y, a, tree_expand(v, k, copy_tensors=copy_tensors))
    return y


class _Interventions:
    """Temporary replay hooks; ``rows[r]`` = ``{"slot": s or None (all), "spec": ablation spec or None}``."""

    def __init__(self, fh: Any, rows: list[dict], *, grad: bool = False, num_slots: int) -> None:
        self.fh = fh
        self.rows = rows
        self.grad = grad
        self.n = num_slots
        self.handles: list[Any] = []
        self.z_layers: list[Any] = []     # grad leaves per layer
        self.c_layers: list[Any] = []     # detached contributions per layer [M, Lq, C] (batch row 0)
        self.z_init: list[Any] = []

    def _any(self, key: str) -> bool:
        return any(r["spec"] is not None and r["spec"].get(key) for r in self.rows)

    def _any_drop(self) -> bool:
        return any(r["spec"] is not None and r["spec"]["maps"] for r in self.rows)

    def __enter__(self) -> "_Interventions":
        dec = self.fh._transformer_decoder
        num_layers = len(dec._layers) - dec._drop_last_decoder_layers
        if self._any("no_prev_query") or self.grad:
            self.handles.append(dec.register_forward_pre_hook(self._decoder_pre, with_kwargs=True))
        for i in range(num_layers):
            layer = dec._layers[i]
            if self._any_drop() or self.grad:
                self.handles.append(layer._cross_attn.register_forward_hook(self._xattn_hook, with_kwargs=True))
            if self._any("no_self_attn"):
                self.handles.append(layer._hybrid_attn.register_forward_hook(self._sattn_hook))
            if self._any("no_memory_input"):
                self.handles.append(layer._hybrid_attn.register_forward_pre_hook(self._sattn_pre, with_kwargs=True))
        return self

    def __exit__(self, *exc: Any) -> None:
        for h in self.handles:
            h.remove()
        self.handles.clear()

    def _slot_rows(self, key: str):
        for r, row in enumerate(self.rows):
            sp = row["spec"]
            if sp is not None and sp.get(key):
                yield r, row["slot"]

    def _decoder_pre(self, module: Any, args: tuple, kwargs: dict):
        import torch

        q = kwargs["query"]
        changed = False
        rows = list(self._slot_rows("no_prev_query"))
        if rows:
            q = q.clone()
            off = q.shape[1] - self.n  # DN prefix (0 in attribution replays)
            for r, s in rows:
                if s is None:
                    q[r, off + self.n - int(self.fh._num_memory_tokens):] = 0
                else:
                    q[r, off + s] = 0
            changed = True
        if self.grad:
            zq = torch.zeros_like(q, requires_grad=True)
            zp = torch.zeros_like(kwargs["query_pos"], requires_grad=True)
            self.z_init = [zq, zp, q.detach(), kwargs["query_pos"].detach()]
            q = q + zq
            kwargs = dict(kwargs, query_pos=kwargs["query_pos"] + zp)
            changed = True
        if not changed:
            return None
        return args, dict(kwargs, query=q)

    def _xattn_hook(self, module: Any, args: tuple, kwargs: dict, output: Any):
        import torch

        from .contrib import contribution_vectors, per_map_reductions, sample_maps

        query = args[0] if args else kwargs["query"]
        B, L, C = query.shape
        off = L - self.n  # DN prefix (none in attribution replays)
        with torch.no_grad():
            sm = sample_maps(module, query, kwargs["query_pos"], kwargs["reference_points"], kwargs["inputs"])
            parts, _ = per_map_reductions(module, sm, kwargs["inputs"], B, L, C)
            c, _bias = contribution_vectors(module, parts)  # [B, M, L, C] float32
        out = output[0]
        new = out
        for r, row in enumerate(self.rows):
            sp = row["spec"]
            if sp is None or not sp["maps"]:
                continue
            if new is out:
                new = out.clone()
            d = c[r, sp["maps"]].sum(0)  # [L, C]
            if row["slot"] is None:
                new[r] = new[r] - d.to(new.dtype)
            else:
                s = row["slot"] + off
                new[r, s] = new[r, s] - d[s].to(new.dtype)
        if self.grad:
            z = torch.zeros_like(new, requires_grad=True)
            self.z_layers.append(z)
            self.c_layers.append(c[0].detach())  # [M, Lq, C]
            new = new + z
        if new is out:
            return None
        return (new, *output[1:])

    def _sattn_hook(self, module: Any, args: tuple, output: Any):
        rows = list(self._slot_rows("no_self_attn"))
        if not rows:
            return None
        q = args[0]
        out = output[0].clone()
        off = q.shape[1] - self.n
        for r, s in rows:
            out[r, s + off] = q[r, s + off]
        return (out, *output[1:])

    def _sattn_pre(self, module: Any, args: tuple, kwargs: dict):
        import torch

        rows = list(self._slot_rows("no_memory_input"))
        if not rows:
            return None
        q = args[0]
        key = kwargs.get("key", args[1] if len(args) > 1 else q)
        B, tq = q.shape[0], q.shape[1]
        tk = key.shape[1]
        h = int(self.fh._hybrid_attn_num_heads)
        off = tq - self.n
        num_new = off + self.n - int(self.fh._num_memory_tokens)
        mask = torch.zeros(B * h, tq, tk, dtype=torch.bool, device=q.device)
        for r, s in rows:
            mask[r * h:(r + 1) * h, s + off, num_new:] = True
            mask[r * h:(r + 1) * h, s + off, s + off] = False  # keep its own key (never an all-masked row)
        old = kwargs.get("attn_mask")
        if old is not None:
            mask = mask | old.bool()
        return args, dict(kwargs, attn_mask=mask)


def _final(fh: Any, fho: Any) -> tuple[Any, Any]:
    """(final score [B, N], final centre [B, N, 3]) like the memory/tracker score (fusion_head.py:1094)."""
    last = fho.box_logits[-1]
    return fh._compute_max_scores(last[..., : fh._num_parent_classes]).float(), fho.box_position[-1].float()


def run_attribution(fh: Any, hooks: Any, fh_input: Any, memory_state: Any, *, slots: Sequence[int],
                    specs: Sequence[dict], memory_slots: set[int], num_slots: int, chunk: int,
                    main_fho: Any | None = None, attn_layers: Sequence[Any] | None = None,
                    want_grad: bool = True) -> tuple[dict, dict]:
    """All §2.5 tensors for one frame. ``memory_state`` must be the pre-forward clone (cloned again per replay)."""
    import torch

    from .dn import tree_clone

    checks: dict[str, Any] = {"attrib_num_slots": len(slots), "attrib_num_ablations": len(specs)}
    S, A = len(slots), len(specs)
    tensors: dict[str, tuple] = {"x.slots": ("i32", list(slots))}
    if S == 0:
        return tensors, checks
    sl = torch.as_tensor(list(slots), dtype=torch.long)

    def replay(rows: list[dict], *, grad: bool = False):
        k = len(rows)
        inp = tree_expand(fh_input, k)
        mem = tree_expand(tree_clone(memory_state), k, copy_tensors=True) if memory_state is not None else None
        with hooks.suspended(), _Interventions(fh, rows, grad=grad, num_slots=num_slots) as iv:
            out = fh(inp, mem)
        return out[0], iv

    # ---- baseline (+ gradient x input per selected slot)
    with torch.no_grad():
        base_fho, _ = replay([{"slot": None, "spec": None}])
    base_score, base_center = _final(fh, base_fho)
    tensors["x.base_score"] = ("f32", base_score[0, sl.to(base_score.device)].cpu().numpy())
    tensors["x.base_center"] = ("f32", base_center[0, sl.to(base_center.device)].cpu().numpy())
    if main_fho is not None:
        ms, _ = _final(fh, main_fho)
        checks["attrib_base_vs_main_score_max_abs"] = float((ms[0] - base_score[0]).abs().max())
    if want_grad:
        gc, gq = [], []
        try:
            with torch.enable_grad():  # one forward, one backward per slot (retain_graph); never .backward()
                fho_g, iv = replay([{"slot": None, "spec": None}], grad=True)
                leaves = iv.z_layers + iv.z_init[:2]
                last = fho_g.box_logits[-1]
                for k, s in enumerate(slots):
                    logit = last[0, last.shape[1] - num_slots + s, : fh._num_parent_classes].max()
                    grads = torch.autograd.grad(logit, leaves, allow_unused=True, retain_graph=k + 1 < len(slots))
                    per_layer = []
                    for g, c in zip(grads[: len(iv.z_layers)], iv.c_layers):  # c: [M, Lq, C]
                        idx = c.shape[1] - num_slots + s
                        per_layer.append((c[:, idx].float() @ g[0, idx].float()).tolist() if g is not None
                                         else [0.0] * int(c.shape[0]))
                    gc.append(per_layer)
                    gq_s = []
                    for g, x in zip(grads[len(iv.z_layers):], iv.z_init[2:]):
                        idx = x.shape[1] - num_slots + s
                        gq_s.append(float((g[0, idx].float() * x[0, idx].float()).sum()) if g is not None else 0.0)
                    gq.append(gq_s)
                del fho_g, iv, grads, logit, leaves, last
            tensors["x.grad_contrib"] = ("f32", gc)
            tensors["x.grad_query_init"] = ("f32", gq)
        except RuntimeError as e:  # e.g. inference tensors in the cache: reported, ablations still run
            checks["attrib_grad_error"] = str(e)[:300]

    # ---- ablations
    plan = plan_rows(list(slots), list(specs), memory_slots)
    score, center = empty_results(S, A)
    rows_all = replay_rows(list(slots), list(specs), plan)
    batched = chunk > 1
    first = True
    with torch.no_grad():
        pending = chunks(rows_all, chunk if batched else 1)
        i = 0
        while i < len(pending):
            rows = pending[i]
            probe = batched and first
            run_rows = ([{"slot": None, "spec": None, "si": None, "a": None}] + rows) if probe else rows
            try:
                fho_a, _ = replay(run_rows)
                sc, ce = _final(fh, fho_a)
                if probe:
                    diff = float((sc[0] - base_score[0]).abs().max())
                    checks["attrib_batched_probe_max_abs"] = diff
                    if not diff <= 1e-3:
                        raise RuntimeError(f"batched replay differs from the B=1 baseline by {diff}")
                    sc, ce = sc[1:], ce[1:]
            except RuntimeError as e:
                if not batched:
                    raise
                checks["attrib_batched_fallback"] = str(e)[:300]
                batched = False
                pending = chunks([r for p in pending[i:] for r in p], 1)
                i = 0
                continue
            first = False
            scatter_results(score, center, rows, sc.cpu().tolist(), ce.cpu().tolist(), slots)
            i += 1
    tensors["x.ablate_score"] = ("f32", score)
    tensors["x.ablate_center"] = ("f32", center)
    checks["attrib_replays_batched"] = batched

    # ---- rollout (main pass attention)
    if attn_layers:
        idx_all, w_all = rollout_rows(attn_layers, list(slots), num_slots)
        tensors["x.rollout_idx"] = ("i32", idx_all)
        tensors["x.rollout_w"] = ("f32", w_all)
    return tensors, checks


def rollout_rows(attn_layers: Sequence[Any], slots: Sequence[int], n: int, k: int = 16,
                 residual: float = 0.5) -> tuple[list, list]:
    """Torch rollout for the selected rows (same formula as :func:`rollout_py`)."""
    import torch

    mats = []
    for a in attn_layers:
        # [Tq, Tk] head-averaged (sliced_multihead_attention.py:470-473); main pass: no DN, so rows = the N slots and
        # keys = cat([current N slots, older memory frames]) (transformer.py:153-160) -> keep the N x N block
        a = a[-n:, :n].float()
        a = a / a.sum(-1, keepdim=True).clamp_min(1e-30)
        mats.append((1 - residual) * a + residual * torch.eye(n, device=a.device, dtype=a.dtype))
    sel = torch.as_tensor(list(slots), dtype=torch.long, device=mats[0].device)
    r = torch.eye(n, device=mats[0].device)[sel]  # [S, n]
    for m in reversed(mats):
        r = r @ m
    kk = min(k, n)
    vals, idx = r.topk(kk, dim=-1)
    idx_l = [row + [-1] * (k - kk) for row in idx.tolist()]
    w_l = [row + [0.0] * (k - kk) for row in vals.tolist()]
    return idx_l, w_l
