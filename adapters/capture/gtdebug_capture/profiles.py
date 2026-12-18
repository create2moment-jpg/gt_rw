"""Config-agnostic capture helpers (decision 0002, schema 1.1). Pure stdlib, unit-tested without torch.

- Capture profiles (``adapters/capture/profiles.toml``): model-specific notes keyed by fnmatch config-name patterns.
- Slot groups and capabilities derived from the instantiated head's parameters (``SparseDetectionHeadParams`` /
  ``FusionHeadParams``, read with ``getattr`` so a fake object works in tests).
- Task selection, bundle directory naming and the generic per-task geometry guard (F-33).

Reference facts used (xtorch_usecases/src/xtorch_usecases/multimodal/tasks/sparse_detection/, "SD/"):
- slot order of the fusion head outputs is ``[radar R | learned Q | memory TR]``: radar queries are prepended
  (``SD/fusion_head.py:842-844``), memory tokens appended (``:1327-1332``); DN queries (training only) come first and
  are sliced off (``:1049-1062``).
- ``FusionHead._num_memory_tokens = memory_num_tokens if temporal_mode else 0`` (``:676``); the number of radar
  queries is the runtime size of the dynamic queries (``:841``), configured by ``num_radar_queries`` /
  ``use_radar_queries`` (``SD/sparse_detection_parameters.py``) and only used with a radar input.
- sampling points ``decoder_params.layer_params.cross_attn_num_points``; weights
  ``decoder_params.layer_params.cross_attn_compute_weights`` (``SD/deformable_cross_attention.py:540-550``).
- camera focal heads: ``SparseDetectionHeadParams.num_camera_heads`` (``SD/head.py:161-163``); subclasses:
  ``FusionHeadParams.predict_subclasses``.
"""
from __future__ import annotations

import fnmatch
import math
import re
from pathlib import Path
from typing import Any, Iterable, Sequence

DEFAULT_PROFILE = "default"
HEAD_TYPE = "sparse_fusion"
PROFILES_FILE = Path(__file__).resolve().parents[1] / "profiles.toml"


# ---------------------------------------------------------------------------------------------------- profiles
def load_profiles(path: Path | str | None = None) -> list[dict]:
    """Profiles in file order: ``[{"name", "patterns": [...], "notes": [...]}]``.

    TOML layout::

        [[profile]]
        name = "ground_truth"
        patterns = ["sparse_detection_temporal_ground_truth*"]
        [[profile.notes]]
        id = "F-12"
        level = "info"
        text = "..."
        ref = "docs/ground_truth/11_findings.md#f-12"
    """
    import tomllib

    p = Path(path) if path is not None else PROFILES_FILE
    if not p.is_file():
        return []
    with open(p, "rb") as fh:
        data = tomllib.load(fh)
    out = []
    for i, prof in enumerate(data.get("profile", [])):
        name = prof.get("name")
        pats = prof.get("patterns", [])
        if not isinstance(name, str) or not name:
            raise ValueError(f"{p}: profile[{i}] needs a name")
        if isinstance(pats, str):
            pats = [pats]
        if not isinstance(pats, list) or not all(isinstance(x, str) for x in pats):
            raise ValueError(f"{p}: profile {name!r}: patterns must be a list of strings")
        notes = []
        for n in prof.get("notes", []):
            if not isinstance(n, dict) or not isinstance(n.get("text"), str):
                raise ValueError(f"{p}: profile {name!r}: every note needs a text")
            notes.append({k: n[k] for k in ("id", "level", "text", "ref") if k in n})
        out.append({"name": name, "patterns": list(pats), "notes": notes})
    return out


def match_profile(config_name: str | None, profiles: Sequence[dict]) -> tuple[str, list[dict]]:
    """(profile name, notes) of the first profile with a pattern matching ``config_name`` (case-sensitive
    fnmatch); ``("default", [])`` when none matches."""
    if config_name:
        for prof in profiles:
            if any(fnmatch.fnmatchcase(config_name, pat) for pat in prof["patterns"]):
                return prof["name"], [dict(n) for n in prof["notes"]]
    return DEFAULT_PROFILE, []


# ---------------------------------------------------------------------------------------------------- slots
def slot_groups(num_radar: int, num_learned: int, num_memory: int) -> list[dict]:
    """Contiguous groups in the model's slot order ``[radar | learned | memory]`` (empty groups omitted)."""
    groups, pos = [], 0
    for gid, count in (("radar", num_radar), ("learned", num_learned), ("memory", num_memory)):
        if count < 0:
            raise ValueError(f"negative {gid} slot count {count}")
        if count:
            groups.append({"id": gid, "kind": gid, "start": pos, "count": int(count)})
            pos += count
    return groups


def slot_type_codes(groups: Iterable[dict]) -> list[int]:
    """``q.slot_type`` values (0 learned, 1 memory, 2 radar, 3 other) for the groups."""
    code = {"learned": 0, "memory": 1, "radar": 2}
    out: list[int] = []
    for g in groups:
        out += [code.get(g["kind"], 3)] * int(g["count"])
    return out


def _get(obj: Any, path: str, default: Any = None) -> Any:
    for part in path.split("."):
        if obj is None:
            return default
        obj = getattr(obj, part, None)
    return default if obj is None else obj


def model_info_from_params(head_params: Any, *, radar_input: bool, runtime_num_slots: int | None = None,
                           self_attention: bool = False) -> dict:
    """Slot groups, capabilities, layers and embed dim from ``SparseDetectionHeadParams``-like params.

    ``radar_input``: whether the task feeds radar to the head (radar queries need it). When ``runtime_num_slots``
    (the fusion head's output N without DN) is given, the radar count is taken as ``N - Q - TR`` and must be
    consistent with the configuration (ValueError otherwise).
    """
    fh = _get(head_params, "fusion_head_params")
    if fh is None:
        raise ValueError("head params have no fusion_head_params")
    q = int(_get(fh, "num_queries", 0))
    temporal = bool(_get(fh, "temporal_mode", False))
    tr = int(_get(fh, "memory_num_tokens", 0)) if temporal else 0
    use_radar = bool(_get(fh, "use_radar_queries", False)) and radar_input
    r_cfg = int(_get(fh, "num_radar_queries", 0)) if use_radar else 0
    r = r_cfg
    if runtime_num_slots is not None:
        r = int(runtime_num_slots) - q - tr
        if r < 0 or (not use_radar and r != 0) or r > max(r_cfg, 0):
            raise ValueError(f"runtime slots {runtime_num_slots} do not fit Q={q} + TR={tr} + radar<= {r_cfg} "
                             f"(use_radar_queries={use_radar})")
    dec = _get(fh, "decoder_params")
    layers = int(_get(dec, "num_layers", 0)) - int(_get(dec, "drop_last_decoder_layers", 0) or 0)
    points = int(_get(dec, "layer_params.cross_attn_num_points", 1) or 1)
    weights = bool(_get(dec, "layer_params.cross_attn_compute_weights", False))
    cam_heads = int(_get(head_params, "num_camera_heads", 0) or 0) > 0
    groups = slot_groups(r, q, tr)
    return {
        "num_learned_queries": q,
        "num_memory_tokens": tr,
        "num_layers": layers,
        "embed_dim": int(_get(fh, "embed_dim", 0)),
        "head_type": HEAD_TYPE,
        "slot_groups": groups,
        "capabilities": {
            "temporal_memory": tr > 0,
            "memory_size": tr,
            "cross_attn_weights": weights,
            "num_sampling_points": points,
            "radar_queries": r > 0,
            "camera_heads": cam_heads,
            "subclasses": bool(_get(fh, "predict_subclasses", False)),
            "self_attention": bool(self_attention),
        },
        "max_detections": _get(head_params, "max_detections"),
    }


# ---------------------------------------------------------------------------------------------------- tasks
def select_tasks(sparse_task_ids: Sequence[str], requested: Sequence[str] | None) -> list[str]:
    """Task ids to capture: all sparse-detection tasks by default, else the requested ones (in model order)."""
    if not sparse_task_ids:
        raise ValueError("the model has no SparseDetectionHead")
    if not requested:
        return list(sparse_task_ids)
    unknown = [t for t in requested if t not in sparse_task_ids]
    if unknown:
        raise ValueError(f"--task {unknown} not among the sparse-detection tasks {list(sparse_task_ids)}")
    return [t for t in sparse_task_ids if t in requested]


def bundle_dir(out: Path | str, task_id: str, multiple: bool) -> Path:
    """``<out>`` for a single task, ``<out>__<task_id>`` when more than one task is captured."""
    out = Path(out)
    return out.with_name(f"{out.name}__{task_id}") if multiple else out


def unsupported_tasks(all_heads: Sequence[tuple[str, str]], sparse_task_ids: Iterable[str]) -> list[dict]:
    """``manifest.source.unsupported_tasks`` from ``[(task_id, head class name)]``."""
    sparse = set(sparse_task_ids)
    return [{"task_id": t, "reason": f"head type {cls} is not supported (detection heads only, decision 0002)"}
            for t, cls in all_heads if t not in sparse]


# ---------------------------------------------------------------------------------------------------- radar-aware manifest fields
def fov_ranges_from_task_config(task_cfg: Any) -> dict[str, list[float]] | None:
    """``manifest.model.fov_metric_ranges_deg`` from ``task_config.fov_metric_ranges_deg`` (the reference's per-sector
    metrics, ``SD/task.py:241``, 1v5r ``model.py:400-403``): ``{name: [from_deg, to_deg]}`` of the valid entries
    (counter-clockwise from..to, finite, in [-180, 180]); None when the config declares none."""
    raw = getattr(task_cfg, "fov_metric_ranges_deg", None)
    if not isinstance(raw, dict) or not raw:
        return None
    out: dict[str, list[float]] = {}
    for name, v in raw.items():
        try:
            a, b = float(v[0]), float(v[1])
        except (TypeError, ValueError, IndexError, KeyError):
            continue
        if len(v) == 2 and all(math.isfinite(x) and abs(x) <= 180.0 for x in (a, b)):
            out[str(name)] = [a, b]
    return out or None


def fov_sector_cameras(sectors: Sequence[str], camera_ids: Sequence[str]) -> dict[str, list[str]]:
    """``manifest.model.fov_sector_cameras`` = ``{sector: [camera ids]}``: the model cameras each metric FOV sector
    belongs to. The reference names a sector after the camera NAME (``fc1``), the capture ids are ``<sensor>_<index>``
    (``camera_fc1_0``): a sector matches a camera id when its name is a whole ``_``-token run of the id (``fc10`` does not
    match ``fc1``). Radar sectors (name starting with ``radar``) and sectors without a camera are left out."""
    def toks(x: str) -> list[str]:
        return [t for t in re.split(r"[^a-z0-9]+", str(x).lower()) if t]

    out: dict[str, list[str]] = {}
    for name in sectors:
        s = toks(name)
        if not s or str(name).lower().startswith("radar"):
            continue
        cams = [str(c) for c in camera_ids
                if len(toks(c)) >= len(s) and any(toks(c)[i:i + len(s)] == s for i in range(len(toks(c)) - len(s) + 1))]
        if cams:
            out[str(name)] = cams
    return out


def label_stream_from_streams(streams: Any) -> str | None:
    """The Loomy stream the ground truth boxes are read from: the ``input_stream_name`` of the BEV-box label loader in
    ``config.loomy_data_config.input_stream_configs`` (``LoomyLoaderConfig.data_loader_config``; the GT config reads
    ``StreamName.LABEL_DYO``, the 1v5r config the same stream, ``TC/task_config.py:117``). None when not found."""
    for entry in streams or ():
        dl = getattr(entry, "data_loader_config", entry)
        name = getattr(dl, "input_stream_name", None)
        if name is not None and hasattr(dl, "label_definition"):
            return str(getattr(name, "value", name))
    return None


def radar_range_from_detection_range(det_range: Sequence[float], radar_input: bool) -> list[list[float]] | None:
    """``manifest.model.radar_detection_range`` = ``[[x_min, x_max], [y_min, y_max]]``. The radar features are sampled
    with the HEAD's detection range (``SD/head.py:480-483``: ``DefAttRadarInput(detection_range=self._detection_range)``),
    the same range as the lidar / BEV one while the F-33 guard holds; recorded explicitly so no reader has to assume it."""
    if not radar_input:
        return None
    d = [float(v) for v in det_range]
    return [[d[0], d[3]], [d[1], d[4]]]


# ---------------------------------------------------------------------------------------------------- geometry
def layout_xy(layout: Any) -> tuple[float, float, float, float]:
    return (float(layout.x_min), float(layout.y_min), float(layout.x_max), float(layout.y_max))


def range_xy(det_range_tuple: Sequence[float]) -> tuple[float, float, float, float]:
    d = [float(v) for v in det_range_tuple]
    return (d[0], d[1], d[3], d[4])


def geometry_problem(task_id: str, bev_xy: Sequence[float], det_xy: Sequence[float], tol: float = 1e-6) -> str | None:
    """F-33 guard for one task: its BEV layout must equal its head detection range in xy (message or None)."""
    if any(abs(a - b) > tol for a, b in zip(bev_xy, det_xy)):
        return (f"task {task_id}: bev layout xy {tuple(bev_xy)} != head detection_range xy {tuple(det_xy)} "
                "(finding F-33: lidar/radar sampling normalizes with the detection range, SD/head.py:520-523, "
                "SD/deformable_cross_attention.py:346-359)")
    return None
