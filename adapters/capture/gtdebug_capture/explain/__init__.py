"""Schema 1.3 "explain" capture: internals of the sparse-detection head (docs/architecture/EXPLAIN_DESIGN.md §2).

Pure-stdlib modules (unit-tested in tests/capture without torch): this package's ``__init__`` (flags, capability
flags, tensor specs), and the bookkeeping halves of ``scoring``, ``matching``, ``contrib``, ``dn``, ``attrib``.
Every module keeps its torch code in functions that import torch lazily (GPU machine only); ``runtime`` wires
them into ``run_capture`` (hooks + per-frame finishing).

Capability flags (``manifest.model.capabilities``): explain_logits, explain_topk, explain_matching, explain_dn,
explain_contrib, explain_attrib. Capture level ``explain`` = ``detailed`` + all flags.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

EXPLAIN_LEVEL = "explain"
EXPLAIN_BASE_LEVEL = "detailed"
SCHEMA_VERSION_EXPLAIN = "1.3.0"
FLAG_NAMES = ("logits", "topk", "matching", "dn", "contrib", "attrib")

# name -> (dtype, symbolic shape, flag). Symbols: L layers, N slots, K classes, Qd quality channels, M feature maps,
# G loss GT rows, T weighted cost terms, R sparse GT columns, D DN queries, S selected slots, A ablations.
TENSOR_SPECS: dict[str, tuple[str, tuple[str, ...], str]] = {
    # 2.1 scoring / top-k / memory / tracks
    "q.layer.logits": ("f16", ("L", "N", "K"), "logits"),
    "q.layer.quality": ("f16", ("L", "N", "Qd"), "logits"),
    "post.rank": ("i32", ("N",), "topk"),
    "post.topk_keep": ("u8", ("N",), "topk"),
    "post.out_index": ("i32", ("N",), "topk"),
    "post.score_thr_keep": ("u8", ("N",), "topk"),
    "mem.boosted_score": ("f32", ("N",), "topk"),
    "mem.keep": ("u8", ("N",), "topk"),
    "mem.kept_by_boost": ("u8", ("N",), "topk"),
    "trk.decision": ("u8", ("N",), "topk"),
    # 2.2 Hungarian matching
    "m.assign": ("i32", ("L", "N"), "matching"),
    "m.cost": ("f16", ("L", "T+1", "N", "G|R"), "matching"),
    "m.cost_sparse_idx": ("i32", ("N", "R"), "matching"),
    "m.bias": ("f32", ("N",), "matching"),
    "m.gt_rows": ("i32", ("G",), "matching"),
    # 2.3 contributions / sampling
    "q.layer.contrib": ("f32", ("L", "N", "M"), "contrib"),
    "q.layer.contrib_norm": ("f32", ("L", "N", "M"), "contrib"),
    "q.layer.contrib_bias": ("f32", ("L", "N"), "contrib"),
    "q.layer.xattn_delta": ("f32", ("L", "N"), "contrib"),
    "q.layer.sattn_delta": ("f32", ("L", "N"), "contrib"),
    "q.layer.sample_oob": ("u8", ("L", "N", "M"), "contrib"),
    "q.layer.sample_feat_stats": ("f16", ("L", "N", "M", "3"), "contrib"),
    # 2.4 DN replay
    "dn.gt_row": ("i32", ("D",), "dn"),
    "dn.group": ("i32", ("D",), "dn"),
    "dn.is_negative": ("u8", ("D",), "dn"),
    "dn.noisy_center": ("f32", ("D", "3"), "dn"),
    "dn.noisy_label": ("i32", ("D",), "dn"),
    "dn.layer.center": ("f32", ("L", "D", "3"), "dn"),
    "dn.layer.size": ("f32", ("L", "D", "3"), "dn"),
    "dn.layer.yaw": ("f32", ("L", "D"), "dn"),
    "dn.layer.score": ("f32", ("L", "D"), "dn"),
    "dn.layer.cls": ("i32", ("L", "D"), "dn"),
    # 2.5 attribution
    "x.slots": ("i32", ("S",), "attrib"),
    "x.base_score": ("f32", ("S",), "attrib"),
    "x.base_center": ("f32", ("S", "3"), "attrib"),
    "x.ablate_score": ("f32", ("S", "A"), "attrib"),
    "x.ablate_center": ("f32", ("S", "A", "3"), "attrib"),
    "x.grad_contrib": ("f32", ("S", "L", "M"), "attrib"),
    "x.grad_query_init": ("f32", ("S", "2"), "attrib"),
    "x.rollout_idx": ("i32", ("S", "16"), "attrib"),
    "x.rollout_w": ("f32", ("S", "16"), "attrib"),
}


@dataclass
class ExplainFlags:
    logits: bool = False
    topk: bool = False
    matching: bool = False
    dn: bool = False
    contrib: bool = False
    attrib: bool = False
    top_fp: int = 64           # --explain-top K: FP slots attributed (TPs: max(1, K // 4))
    top_tp: int = 16
    chunk: int = 8             # ablation rows per batched head replay
    cost_budget: int = 4_000_000  # max elements of a dense m.cost before switching to R nearest GTs
    sparse_r: int = 8
    dist_thr: float = 2.0      # slot selection (TP/FP) like the backend defaults
    score_thr: float = 0.3
    dn_seed: int = 0

    def any(self) -> bool:
        return any(getattr(self, f) for f in FLAG_NAMES)

    def capabilities(self) -> dict[str, bool]:
        return {f"explain_{f}": bool(getattr(self, f)) for f in FLAG_NAMES}

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


def flags_from_args(args: Any) -> ExplainFlags:
    """Flags from parsed CLI args (``--level explain`` turns everything on; individual ``--explain-*`` flags add)."""
    everything = getattr(args, "level", None) == EXPLAIN_LEVEL
    top = int(getattr(args, "explain_top", 64) or 64)
    f = ExplainFlags(
        logits=everything or bool(getattr(args, "explain_logits", False)),
        topk=everything or bool(getattr(args, "explain_logits", False)),
        matching=everything or bool(getattr(args, "explain_matching", False)),
        dn=everything or bool(getattr(args, "explain_dn", False)),
        contrib=everything or bool(getattr(args, "explain_contrib", False)),
        attrib=everything or bool(getattr(args, "explain_attrib", False)),
        top_fp=top,
        top_tp=max(1, top // 4),
        chunk=max(1, int(getattr(args, "explain_chunk", 8) or 8)),
    )
    if f.attrib:  # attribution uses the logits / contributions machinery
        f.logits = f.topk = True
    return f


def effective_level(level: str) -> str:
    """Capture level used by the 1.x hooks: ``explain`` runs the ``detailed`` hooks."""
    return EXPLAIN_BASE_LEVEL if level == EXPLAIN_LEVEL else level


def resolve_shape(symbols: tuple[str, ...], dims: dict[str, int]) -> list[int]:
    out = []
    for s in symbols:
        if s.isdigit():
            out.append(int(s))
        elif s == "T+1":
            out.append(dims["T"] + 1)
        elif s == "G|R":
            out.append(dims["R"] if dims.get("R") else dims["G"])
        else:
            out.append(dims[s])
    return out


def expected_explain_shapes(dims: dict[str, int], flags: ExplainFlags) -> dict[str, list[int]]:
    """Expected shapes of the explain tensors enabled by ``flags`` (``m.cost_sparse_idx`` only when R is set)."""
    out = {}
    for name, (_, sym, flag) in TENSOR_SPECS.items():
        if not getattr(flags, flag):
            continue
        if name == "m.cost_sparse_idx" and not dims.get("R"):
            continue
        if name == "q.layer.quality" and not dims.get("Qd"):
            continue
        try:
            out[name] = resolve_shape(sym, dims)
        except KeyError:
            continue
    return out


def filter_tensors(tensors: dict[str, tuple], flags: ExplainFlags) -> dict[str, tuple]:
    """Drop explain tensors whose flag is off (disabled flags emit nothing); unknown names pass through."""
    keep = {}
    for name, spec in tensors.items():
        meta = TENSOR_SPECS.get(name)
        if meta is not None and not getattr(flags, meta[2]):
            continue
        keep[name] = spec
    return keep


def check_dtypes(tensors: dict[str, tuple]) -> list[str]:
    """Names whose dtype differs from :data:`TENSOR_SPECS` (empty = ok)."""
    return [n for n, spec in tensors.items() if n in TENSOR_SPECS and spec[0] != TENSOR_SPECS[n][0]]


__all__ = ["EXPLAIN_LEVEL", "ExplainFlags", "FLAG_NAMES", "TENSOR_SPECS", "check_dtypes", "effective_level",
           "expected_explain_shapes", "filter_tensors", "flags_from_args", "resolve_shape"]
