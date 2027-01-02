"""What the head did in one training step, as plain functions on tensors (design HR-2).

Every function returns ``{name: (sum, count)}`` with 0-dim tensors on the device of its input. Value = sum / count; a
count of 0 means "nothing to measure". Sums can be added over steps, so an average over many steps weighs every label
the same. Nothing here calls ``.item()``, draws random numbers or keeps a graph: the recorder brings all values to the
host in one transfer.

Shapes: B frames, L decoder layers, Q queries of the normal part (learned or proposal first, tracked last), S labels of
all frames together, M feature maps, C channels. Distances in metres, in the ground plane, angles in degrees.
Boxes are in the coding of the loss: x y z, log l w h, sin cos of the heading, ...
"""
from __future__ import annotations

import math
from typing import Any

LEARNED, PROPOSAL, TRACKED, CANDIDATE = 0, 1, 2, 3        # candidate: a memory slot from which no track has started
KINDS = ("learned", "proposal", "tracked", "candidate")
NEAR_M = 2.0          # found: a box of the right class this close; known: a tracked query this close before the head
CAP_M = 20.0          # a distance counts at most this much, so that single far winners do not hide the rest
Pair = tuple[Any, Any]


def share(hit: Any, of: Any | None = None) -> Pair:
    """Share of True in ``hit``, among ``of``."""
    if of is not None:
        hit = hit & of
        return hit.sum().double(), of.sum().double()
    return hit.sum().double(), hit.sum().double() * 0 + hit.numel()


def mean(x: Any, of: Any | None = None) -> Pair:
    """Mean of the finite values of ``x``, among ``of``."""
    x = x.double()
    ok = x.isfinite()
    if of is not None:
        ok = ok & of
    return x.masked_fill(~ok, 0.0).sum(), ok.sum().double()


def dist(a: Any, b: Any) -> Any:
    return (a[..., :2].float() - b[..., :2].float()).norm(dim=-1)


def heading_error(a: Any, b: Any) -> Any:
    """Degrees between two boxes, 0 to 180."""
    a, b = a.float(), b.float()
    d = a[..., 6].atan2(a[..., 7]) - b[..., 6].atan2(b[..., 7])
    return d.sin().atan2(d.cos()).abs() * (180.0 / math.pi)


def size_error(a: Any, b: Any) -> Any:
    """Mean relative error of length, width, height."""
    return ((a[..., 3:6].float() - b[..., 3:6].float()).exp() - 1).abs().mean(-1)


def winners(*, pred: Any, pred_free: Any | None, frame: Any, labels: Any, boxes: Any, scores: list[Any],
            outs: list[Any], start: Any, kind: Any, first: Any, limit: float) -> tuple[dict[str, Pair], dict[str, Any]]:
    """Who got the labels, and how good is the result.

    pred [L, S] query that won label s in each layer; pred_free [S] the same for the last layer without the advantage
    of the memory (None: not calculated); frame [S]; labels [S]; boxes [S, D]; scores L x [B, Q, K]; outs L x [B, Q, D'];
    start [B, Q, 3] where each query started; kind [B, Q]; first [B] True: memory empty.
    """
    out: dict[str, Pair] = {}
    last = pred[-1]
    s_last, b_last = scores[-1], outs[-1]
    won = b_last[frame, last]
    score = s_last[frame, last, labels]
    off = dist(won, boxes)
    found = (score >= limit) & (off <= NEAR_M)
    k = kind[frame, last]
    is_first = first[frame]
    later = ~is_first
    tracked = kind == TRACKED
    near = (dist(start[frame], boxes[:, None]) <= NEAR_M) & tracked[frame]     # [S, Q]
    known = near.any(-1) & later
    new = ~known & later
    for i, name in enumerate(KINDS):
        if name == "proposal" and not bool((kind == PROPOSAL).any()):
            continue
        mine = k == i
        out[f"who/{name}"] = share(mine, later)
        out[f"start_m/{name}"] = mean(dist(start[frame, last], boxes).clamp(max=CAP_M), mine)
        out[f"found_by/{name}"] = share(found & mine)
    out["who_new/tracked"] = share(k == TRACKED, new)
    out["who_known/tracked"] = share(k == TRACKED, known)
    if pred_free is not None:
        kf = kind[frame, pred_free]
        out["who_free/tracked"] = share(kf == TRACKED, later)
        out["who_free_new/tracked"] = share(kf == TRACKED, new)
    out["found/all"], out["found/new"] = share(found), share(found, new)
    out["found/known"], out["found/first"] = share(found, known), share(found, is_first)
    for i in range(pred.shape[0]):
        won_i = outs[i][frame, pred[i]]
        out[f"error_m/layer{i}"] = mean(dist(won_i, boxes).clamp(max=CAP_M))
        out[f"same_winner/layer{i}"] = share(pred[i] == last)
    out["heading_deg"] = mean(heading_error(won, boxes), found)
    out["size_rel"] = mean(size_error(won, boxes), found)
    # everything over the limit that no label explains, and labels with a box of both kinds
    top, cls = s_last.max(-1)
    free = s_last.new_ones(s_last.shape[:2], dtype=pred.dtype).bool()
    free[frame, last] = False
    b = s_last.shape[0]
    out["score/winner"] = mean(score)
    out["score/rest"] = mean(top, free)
    loud = (top >= limit) & free
    for i, name in ((LEARNED, "learned"), (TRACKED, "tracked"), (CANDIDATE, "candidate")):
        out[f"unexplained/{name}"] = ((loud & (kind == i)).sum().double(), s_last.new_tensor(b).double())
    hit = (dist(b_last[frame], boxes[:, None]) <= NEAR_M) & (top[frame] >= limit) & (cls[frame] == labels[:, None])
    out["both"] = share((hit & tracked[frame]).any(-1) & (hit & (kind == LEARNED)[frame]).any(-1), later)
    return out, {"found": found, "last": last, "heading": heading_error(won, boxes), "size": size_error(won, boxes)}


def memory(*, used: Any, misses: Any, pred_last: Any, frame: Any, first: Any, n_queries: int) -> dict[str, Pair]:
    """used / misses [B, T]: does the slot hold a running track, and how many frames without support."""
    b, t = used.shape
    later = (~first)[:, None].expand(b, t)
    wins = used.new_zeros((b, n_queries)).bool()
    wins[frame, pred_last] = True
    wins = wins[:, n_queries - t:]
    live = used & later
    return {"memory/used": share(used, later), "memory/wins": share(wins, live),
            "memory/without_support": share(misses > 0, live)}


def denoising(*, start: Any, target: Any, label: Any, background: int, preds: Any, logits: Any,
              normal: dict[str, Any] | None = None) -> dict[str, Pair]:
    """start [N, 3] noisy start; target [N, D]; label [N]; preds [L, N, D']; logits [L, N, K]."""
    real = label != background
    out = {"denoise_m/start": mean(dist(start, target), real)}
    for i in range(preds.shape[0]):
        out[f"denoise_m/layer{i}"] = mean(dist(preds[i], target).clamp(max=CAP_M), real)
    top = logits[-1].float().sigmoid()
    safe = label.clamp(max=logits.shape[-1] - 1)
    own = top.gather(-1, safe[:, None])[:, 0]
    out["denoise_score/object"] = mean(own, real)
    out["denoise_score/background"] = mean(top.max(-1).values, ~real)
    out["denoise_heading_deg"] = mean(heading_error(preds[-1], target), real)
    out["denoise_size_rel"] = mean(size_error(preds[-1], target), real)
    if normal is not None:
        out["normal_heading_deg"], out["normal_size_rel"] = mean(normal["heading"]), mean(normal["size"])
    return out


def inside(point: Any, box: Any, margin: float = 0.5) -> Any:
    """point [..., 2+] inside the box seen from above, widened by ``margin``."""
    d = point[..., :2].float() - box[..., :2].float()
    s, c = box[..., 6].float(), box[..., 7].float()
    a = (d[..., 0] * c + d[..., 1] * s).abs()
    w = (-d[..., 0] * s + d[..., 1] * c).abs()
    lw = box[..., 3:5].float().exp() / 2 + margin
    return (a <= lw[..., 0]) & (w <= lw[..., 1])


def sensor_parts(maps: Any, weight: Any, update: Any, query: Any) -> dict[str, Any]:
    """Per query, for one layer: how much of the change comes from which feature map. Needs no labels, so that no
    feature has to be kept until the loss.

    maps [B, Q, M, C] what each map gave, reduced to C channels; weight [C', C] the output projection; update [B, Q, C']
    what the cross attention adds; query [B, Q, C'] before it. share [B, Q, M]: the part of a map along the sum of all
    parts (adds up to 1, can be negative: one sensor works against the others).
    """
    parts = maps.float() @ weight.float().T
    total = parts.sum(-2)
    along = (parts * total[..., None, :]).sum(-1) / total.pow(2).sum(-1, keepdim=True).clamp(min=1e-12)
    return {"share": along, "size": update.float().norm(dim=-1) / query.float().norm(dim=-1).clamp(min=1e-6)}


def cross_attention(*, layer: int, points: Any, boxes: Any, names: list[str], covered: Any, share_of_map: Any,
                    size: Any | None, weights: bool) -> dict[str, Pair]:
    """One layer, only the queries that won a label: points [S, P, 3], covered [S, M], share_of_map [S, M], size [S].

    ``weights``: the shares are attention weights, not parts of the change (heads that weight their samples).
    """
    out = {f"on_object/layer{layer}": share(inside(points, boxes[:, None]).any(-1))}
    if size is not None:
        out[f"cross_size/layer{layer}"] = mean(size)
    groups: dict[str, list[int]] = {}
    for i, n in enumerate(names):
        groups.setdefault(n, []).append(i)
    for n, idx in groups.items():
        out[f"{'weight' if weights else 'sensor'}/{n}/layer{layer}"] = mean(share_of_map[:, idx].sum(-1))
        if layer == 0 or weights:
            out[f"outside/{n}/layer{layer}"] = share(~covered[:, idx].any(-1))
    return out


def points(now: Any, start: Any | None, low: Any, high: Any) -> dict[str, Pair]:
    """Learned reference points [N, 3] as stored: 0 to 1 over the range."""
    span = (high - low).float()
    p = now.detach().float()
    m = p * span + low
    edge = (p[:, :2] * span[:2]).minimum((1 - p[:, :2]) * span[:2]).min(-1).values
    out = {"points/outside": share(((p < 0) | (p > 1)).any(-1)), "points/near_edge": share((edge < 2.0) & (edge >= 0))}
    gap = (m[:, None, :2] - m[None, :, :2]).norm(dim=-1)
    gap.fill_diagonal_(float("inf"))
    out["points/neighbour_m"] = mean(gap.min(-1).values)
    if start is not None:
        moved = ((p - start.float()) * span)[:, :2].norm(dim=-1)
        out["points/moved_m"] = mean(moved)
        out["points/moved_over_1m"] = share(moved > 1.0)
    return out
