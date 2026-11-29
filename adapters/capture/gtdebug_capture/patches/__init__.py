"""Feature patches at the sampled locations (W23, schema 1.4; contract docs/architecture/RECORDER_PATCHES_DESIGN.md §2).

For selected slots S and every layer l (and feature map m / camera c) the capture stores what the query actually
saw around its sampling point: a camera crop, the channel-norm neighbourhood of every feature map, the lidar BEV
occupancy and the radar points in a metric window. ``extract`` is pure stdlib (tested in tests/capture), ``torch_glue``
taps the input images and native-resolution feature maps on the GPU machine.

Off by default (``--patches``); needs the sampling points, i.e. capture level ``detailed`` or above.
"""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import asdict, dataclass
from typing import Any

SCHEMA_VERSION_14 = "1.4.0"

# name -> (dtype, symbolic shape). S slots, L layers, C cameras, M feature maps, R crop px, r patch cells,
# K radar points, F radar fields.
TENSOR_SPECS: dict[str, tuple[str, tuple[str, ...]]] = {
    "p.slots": ("i32", ("S",)),
    "p.cam.rgb": ("u8", ("S", "L", "C", "R", "R", "3")),
    "p.cam.valid": ("u8", ("S", "L", "C")),
    "p.cam.box": ("f32", ("S", "L", "C", "4")),
    "p.fm.norm": ("u8", ("S", "L", "M", "r", "r")),
    "p.fm.scale": ("f32", ("S", "L", "M", "2")),
    "p.fm.center_val": ("f16", ("S", "L", "M")),
    "p.fm.valid": ("u8", ("S", "L", "M")),
    "p.bev.lidar": ("u8", ("S", "L", "r", "r")),
    "p.bev.radar": ("f32", ("S", "L", "K", "F")),
    "p.bev.radar_n": ("i32", ("S", "L")),
}


@dataclass
class PatchConfig:
    enabled: bool = False
    max_slots: int = 16      # --patch-max-slots: total S per frame (explain-selected slots first, then by score)
    cam_px: int = 96         # --patch-cam-px: side of the crop in original image pixels
    R: int = 48              # --patch-R: stored crop side (bilinear resample of the cam_px crop)
    r: int = 9               # --patch-r: feature-map / BEV patch side in cells (odd)
    bev_m: float = 8.0       # --patch-bev-m: metric side of the lidar / radar window
    radar_k: int = 32        # --patch-radar-k: max radar points per window
    score_thr: float | None = None  # default: manifest.model.score_threshold or 0.3

    def validate(self) -> PatchConfig:
        if self.max_slots < 0 or self.cam_px < 1 or self.R < 1 or self.r < 1 or self.bev_m <= 0 or self.radar_k < 0:
            raise ValueError("invalid --patch-* values")
        if self.r % 2 == 0:
            raise ValueError("--patch-r must be odd (the sample cell is the centre)")
        return self

    def manifest(self, *, radar_fields: Sequence[str] = (), lidar_sensors: Sequence[str] = (),
                 radar_sensors: Sequence[str] = (), rgb_conversion: str | None = None,
                 point_index: int = 0) -> dict:
        d = {k: v for k, v in asdict(self).items() if k not in ("enabled",)}
        d.update({"fields": list(radar_fields), "lidar_sensors": list(lidar_sensors),
                  "radar_sensors": list(radar_sensors), "rgb_conversion": rgb_conversion,
                  "sampling_point_index": point_index,
                  "orientation": {"cam": "image rows/cols (v down, u right)",
                                  "fm": "native feature-map rows/cols (BEV maps: row = +x, col = +y ascending)",
                                  "bev": "row i: x in [x0 - bev_m/2 + i*c, +c), col j: y in [y0 - bev_m/2 + j*c, +c)"},
                  "max_bytes_per_frame": None})
        return d


def add_cli(p: Any) -> None:
    g = p.add_argument_group("feature patches (schema 1.4, docs/architecture/RECORDER_PATCHES_DESIGN.md §2)")
    g.add_argument("--patches", action="store_true",
                   help="store camera crops / feature-map / lidar / radar patches at the sampling points (needs "
                        "--level detailed or above)")
    g.add_argument("--patch-max-slots", dest="patch_max_slots", type=int, default=16)
    g.add_argument("--patch-cam-px", dest="patch_cam_px", type=int, default=96)
    g.add_argument("--patch-R", dest="patch_R", type=int, default=48)
    g.add_argument("--patch-r", dest="patch_r", type=int, default=9)
    g.add_argument("--patch-bev-m", dest="patch_bev_m", type=float, default=8.0)
    g.add_argument("--patch-radar-k", dest="patch_radar_k", type=int, default=32)


def config_from_args(args: Any) -> PatchConfig:
    return PatchConfig(enabled=bool(getattr(args, "patches", False)),
                       max_slots=int(getattr(args, "patch_max_slots", 16)), cam_px=int(getattr(args, "patch_cam_px", 96)),
                       R=int(getattr(args, "patch_R", 48)), r=int(getattr(args, "patch_r", 9)),
                       bev_m=float(getattr(args, "patch_bev_m", 8.0)),
                       radar_k=int(getattr(args, "patch_radar_k", 32))).validate()


def resolve_shape(sym: Sequence[str], dims: dict[str, int]) -> list[int]:
    return [int(s) if s.isdigit() else int(dims[s]) for s in sym]


def expected_shapes(dims: dict[str, int]) -> dict[str, list[int]]:
    return {n: resolve_shape(sym, dims) for n, (_, sym) in TENSOR_SPECS.items()}


def bytes_per_frame(cfg: PatchConfig, L: int, C: int, M: int, F: int, S: int | None = None) -> int:
    """Upper bound of the patch tensors per frame (payload bytes, before 8-byte alignment)."""
    S = cfg.max_slots if S is None else S
    item = {"u8": 1, "i32": 4, "f16": 2, "f32": 4}
    dims = {"S": S, "L": L, "C": C, "M": M, "R": cfg.R, "r": cfg.r, "K": cfg.radar_k, "F": F}
    total = 0
    for _n, (dt, sym) in TENSOR_SPECS.items():
        n_el = 1
        for v in resolve_shape(sym, dims):
            n_el *= v
        total += n_el * item[dt]
    return total


def select_slots(detections: Sequence[dict], *, score_thr: float, max_slots: int,
                 priority: Sequence[int] = (), num_slots: int | None = None) -> list[int]:
    """Explain-selected slots first, then output detections with score >= thr by descending score; unique, at most
    ``max_slots``, returned in ascending slot order."""
    out: list[int] = []
    for s in priority:
        s = int(s)
        if s not in out and (num_slots is None or 0 <= s < num_slots):
            out.append(s)
    for d in sorted(detections, key=lambda d: -float(d["score"])):
        if float(d["score"]) < score_thr:
            break
        s = int(d["query"])
        if s not in out and (num_slots is None or 0 <= s < num_slots):
            out.append(s)
    return sorted(out[:max_slots])


__all__ = [
    "SCHEMA_VERSION_14",
    "TENSOR_SPECS",
    "PatchConfig",
    "add_cli",
    "bytes_per_frame",
    "config_from_args",
    "expected_shapes",
    "select_slots",
]
