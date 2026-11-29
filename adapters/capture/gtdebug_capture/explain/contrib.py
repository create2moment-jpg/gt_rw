"""Exact per-feature-map contributions to the cross-attention update (schema 1.3 §2.3).

Code facts (``SD/deformable_cross_attention.py``):
- ``forward`` (:553-614): sampled vectors of all M maps are concatenated on the channel axis (:601), then either
  (a) no weights (``compute_weights=False``, GT config): reshaped to ``[B, P*M*C, 1, L]`` and reduced by
  ``ReduceConv1x1`` (:606-610; ``xtorch/nn/blocks/reduce_conv.py``: a bias-free 1x1 conv, fixed SUM/AVG or learnable,
  i.e. *linear*), or (b) weights: ``_weight_and_sum_up_features`` (:616-649), a weighted sum over the P*M sampled
  vectors (linear in the features for fixed query-dependent weights). Then ``_output_proj`` (``nn.Linear`` with bias,
  :534, :612), dropout (identity in eval) and the residual ``+ query`` (:613).
- So the cross-attention update is ``u = output − query = W · Σ_m R(f_m) + b`` exactly, with R the reduction applied
  to map m alone (the other maps' channel blocks zeroed). Per-map contribution ``c_m = W · R(f_m)`` (no bias),
  ``Σ_m c_m + b = u``. Share ``s_m = ⟨c_m, u⟩ / ‖u‖²`` and bias share ``s_b = ⟨b, u⟩ / ‖u‖²`` give
  ``Σ_m s_m = 1 − s_b`` (the decomposition is exact; neither weights (a/b) nor the bias change that, the bias is
  reported separately as ``q.layer.contrib_bias``). Note: W is *not* split per map — the reduction happens before
  ``_output_proj``; masking the map's channel block before the reduction is the exact equivalent.

The recomputation calls the reference submodules' ``forward`` (bypassing hooks), the reference staticmethod
``_sample_features`` and the reference reduction (``_reducer`` / ``_weight_and_sum_up_features``) on masked
features. The only re-implemented lines are the reshapes :601-610; a per-layer check compares the sum of the
per-map reductions with the actual ``_output_proj`` input (pre-hook) and ``W·Σ + b`` with ``output − query``.
"""

from __future__ import annotations

import math
from typing import Any, Sequence


# ------------------------------------------------------------------------------------------------ pure helpers
def _dot(a: Sequence[float], b: Sequence[float]) -> float:
    return sum(float(x) * float(y) for x, y in zip(a, b))


def shares_from_vectors(vectors: Sequence[Sequence[float]], bias: Sequence[float]) -> dict:
    """Shares of the update ``u = Σ_m c_m + b``: ``{"share": [M], "norm": [M], "bias_share", "u_norm"}``.

    ``Σ share + bias_share == 1`` whenever ``u != 0`` (shares 0 when ``u == 0``)."""
    c = len(bias)
    u = [sum(float(v[i]) for v in vectors) + float(bias[i]) for i in range(c)]
    uu = _dot(u, u)
    norms = [math.sqrt(_dot(v, v)) for v in vectors]
    if uu <= 0.0:
        return {"share": [0.0] * len(vectors), "norm": norms, "bias_share": 0.0, "u_norm": 0.0}
    return {"share": [_dot(v, u) / uu for v in vectors], "norm": norms, "bias_share": _dot(bias, u) / uu,
            "u_norm": math.sqrt(uu)}


def oob_count(points_norm: Sequence[Sequence[float]]) -> int:
    """Number of sampling points (normalized grid_sample coords) outside [-1, 1] in x or y (zero padding,
    ``padding_mode="zeros"``, :689-695)."""
    return sum(1 for p in points_norm if abs(float(p[0])) > 1.0 or abs(float(p[1])) > 1.0)


def feat_stats(values: Sequence[float]) -> tuple[float, float, float]:
    """(mean, std (population), max-abs) of a sampled raw vector (all points of the map, all channels)."""
    n = len(values)
    if n == 0:
        return 0.0, 0.0, 0.0
    mean = sum(float(v) for v in values) / n
    var = sum((float(v) - mean) ** 2 for v in values) / n
    return mean, math.sqrt(var), max(abs(float(v)) for v in values)


def delta_ratio(before: Sequence[float], after: Sequence[float]) -> float:
    """‖after − before‖ / ‖before‖ (inf if ‖before‖ == 0 and the update is non-zero, 0 if both are 0)."""
    d = math.sqrt(sum((float(a) - float(b)) ** 2 for a, b in zip(after, before)))
    nb = math.sqrt(sum(float(b) ** 2 for b in before))
    if nb == 0.0:
        return 0.0 if d == 0.0 else math.inf
    return d / nb


def map_groups(feature_maps: Sequence[dict]) -> dict[str, list[int]]:
    """Feature-map indices per sensor group: ``camera_all``, ``lidar``, ``radar`` (only non-empty groups)."""
    groups: dict[str, list[int]] = {"camera_all": [], "lidar": [], "radar": []}
    for i, fm in enumerate(feature_maps):
        if fm.get("kind") == "camera":
            groups["camera_all"].append(i)
        elif "lidar" in str(fm.get("sensor", fm.get("id", ""))):
            groups["lidar"].append(i)
        elif "radar" in str(fm.get("sensor", fm.get("id", ""))):
            groups["radar"].append(i)
    return {k: v for k, v in groups.items() if v}


# ------------------------------------------------------------------------------------------------ torch glue
def sample_maps(module: Any, query: Any, query_pos: Any, reference_points: Any, inputs: Any) -> dict:
    """Recompute the sampled features of one cross-attention call exactly as :579-599 (hooks bypassed via
    ``.forward``). Returns ``{"query_and_pos", "sampled" (M x [B,C,1,L*P]), "positions" (M x [B,1,L*P,2])}``."""
    query_and_pos = query + query_pos                                                     # :580
    positions = module._position_predictor.forward(query=query_and_pos, reference_points=reference_points)  # :581
    sampling_positions = module._position_projector.forward(                             # :582-587
        positions,
        camera_inputs=inputs.camera_inputs,
        radar_det_range=inputs.radar_input.detection_range if inputs.radar_input else None,
        lidar_det_range=inputs.lidar_input.detection_range if inputs.lidar_input else None,
    )
    sampled = module._sample_features(                                                    # :588-599
        sampling_positions_per_sensor=sampling_positions,
        camera_features=[(el.features, el.feature_embedder) for el in inputs.camera_inputs]
        if bool(inputs.camera_inputs) else None,
        radar_features=(inputs.radar_input.features, inputs.radar_input.radar_embedder) if inputs.radar_input else None,
        lidar_features=(inputs.lidar_input.features, inputs.lidar_input.lidar_embedder) if inputs.lidar_input else None,
    )
    # per-map positions: the same sensor -> maps nesting as _sample_features (:674-701)
    maps_per_sensor = []
    if bool(inputs.camera_inputs):
        maps_per_sensor += [el.features for el in inputs.camera_inputs]
    if inputs.radar_input:
        maps_per_sensor.append(inputs.radar_input.features)
    if inputs.lidar_input:
        maps_per_sensor.append(inputs.lidar_input.features)
    pos_per_map = [pos for pos, maps in zip(sampling_positions, maps_per_sensor, strict=True) for _ in maps]
    return {"query_and_pos": query_and_pos, "sampled": list(sampled), "positions": pos_per_map}


def _reduce(module: Any, query_and_pos: Any, inputs: Any, features_cat: Any, B: int, L: int, C: int) -> Any:
    """:602-610 on a (possibly masked) concatenated feature tensor ``[B, M*C, 1, L*P]`` -> ``[B, L, C]``."""
    features = features_cat.permute(0, 2, 3, 1)  # B, 1, L*P, M*C
    if module._compute_weights or inputs.attention is not None:
        features = features.reshape(B, L, -1, C)
        return module._weight_and_sum_up_features(query_and_pos, inputs, features)
    features = features.reshape(B, 1, L, -1).permute(0, 3, 1, 2)  # B, P*M*C, 1, L
    features = module._reducer(features)
    return features.permute(0, 2, 3, 1).squeeze(1)


def per_map_reductions(module: Any, sm: dict, inputs: Any, B: int, L: int, C: int) -> tuple[list, Any]:
    """R(f_m) for every map (other channel blocks zeroed) and R(all maps); each ``[B, L, C]``."""
    import torch

    cat = torch.cat(sm["sampled"], dim=1)  # :601
    full = _reduce(module, sm["query_and_pos"], inputs, cat, B, L, C)
    parts = []
    for m in range(len(sm["sampled"])):
        masked = torch.zeros_like(cat)
        masked[:, m * C:(m + 1) * C] = cat[:, m * C:(m + 1) * C]
        parts.append(_reduce(module, sm["query_and_pos"], inputs, masked, B, L, C))
    return parts, full


def contribution_vectors(module: Any, parts: Sequence[Any]) -> tuple[Any, Any]:
    """``c_m = W R(f_m)`` in float32 with autocast off: ``[B, M, L, C]`` and the bias ``[C]``."""
    import torch
    import torch.nn.functional as F

    w = module._output_proj.weight
    bias = module._output_proj.bias
    dev = w.device.type
    with torch.autocast(device_type=dev, enabled=False):
        c = torch.stack([F.linear(p.float(), w.float()) for p in parts], dim=1)
        b = bias.float() if bias is not None else torch.zeros(w.shape[0], device=w.device)
    return c, b


def layer_explain(module: Any, query: Any, query_pos: Any, reference_points: Any, inputs: Any, output: Any,
                  proj_input: Any | None, *, b: int = 0, num_slots: int | None = None) -> dict:
    """Per-layer §2.3 tensors (CPU) for batch element ``b``; keeps the last ``num_slots`` rows (DN prefix off)."""
    import torch

    B, L, C = query.shape
    sm = sample_maps(module, query, query_pos, reference_points, inputs)
    parts, full = per_map_reductions(module, sm, inputs, B, L, C)
    c, bias = contribution_vectors(module, parts)          # [B, M, L, C], [C]
    u = c.sum(1) + bias                                    # [B, L, C] (= W·full + b)
    uu = (u * u).sum(-1).clamp_min(1e-30)                  # [B, L]
    share = (c * u[:, None]).sum(-1) / uu[:, None]         # [B, M, L]
    bias_share = (u * bias).sum(-1) / uu                   # [B, L]
    norm = c.norm(dim=-1)                                  # [B, M, L]
    upd = (output[0] if isinstance(output, tuple) else output).float() - query.float()
    xdelta = upd.norm(dim=-1) / query.float().norm(dim=-1).clamp_min(1e-30)
    p = int(module._num_pts)
    oob, stats = [], []
    for pos, feat in zip(sm["positions"], sm["sampled"]):
        pq = pos[:, 0].reshape(B, L, p, 2).float()
        oob.append(((pq.abs() > 1.0).any(-1)).sum(-1))     # [B, L]
        f = feat[:, :, 0].float().reshape(B, C, L, p).permute(0, 2, 1, 3).reshape(B, L, C * p)
        stats.append(torch.stack([f.mean(-1), f.std(-1, unbiased=False), f.abs().amax(-1)], dim=-1))  # [B, L, 3]
    checks = {
        "sum_parts_vs_full_max_abs": float((torch.stack(parts).sum(0).float() - full.float()).abs().max()),
        "reconstruct_max_abs": float((u - upd).abs().max()),
        "reconstruct_rel": float((u - upd).norm() / upd.norm().clamp_min(1e-30)),
        "num_maps": len(parts),
    }
    if proj_input is not None:
        checks["full_vs_proj_input_max_abs"] = float((full.float() - proj_input.float()).abs().max())
    sl = slice(L - num_slots, L) if num_slots is not None and num_slots < L else slice(0, L)
    return {
        "contrib": share[b][:, sl].transpose(0, 1).cpu(),        # [N, M]
        "contrib_norm": norm[b][:, sl].transpose(0, 1).cpu(),    # [N, M]
        "contrib_bias": bias_share[b][sl].cpu(),                 # [N]
        "xattn_delta": xdelta[b][sl].cpu(),                      # [N]
        "sample_oob": torch.stack(oob, -1)[b][sl].to(torch.uint8).cpu(),        # [N, M]
        "sample_feat_stats": torch.stack(stats, 2)[b][sl].cpu(),               # [N, M, 3]
        "checks": checks,
    }


def self_attn_delta(args: tuple, output: Any, *, b: int = 0, num_slots: int | None = None) -> Any:
    """‖hybrid-attn output − input query‖ / ‖input query‖ per slot (transformer.py:163-179, skip connection)."""
    q = args[0].float()
    out = output[0].float()
    d = (out - q).norm(dim=-1) / q.norm(dim=-1).clamp_min(1e-30)
    row = d[b]
    if num_slots is not None and row.shape[0] > num_slots:
        row = row[-num_slots:]
    return row.cpu()
