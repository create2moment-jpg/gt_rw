"""A deterministic stand-in detector with the module layout, hook points and tensor shapes the capture reads.

Class and attribute names follow the reference (xtorch_usecases ... /sparse_detection/: head.py, fusion_head.py,
memory_manager.py, transformer.py, deformable_cross_attention.py) as far as hooks.py and run_capture.py use them. The
arithmetic is simple and seeded by (sequence name, frame index), so two runs give the same numbers; the numbers mean
nothing. Slot layout of the queries: [radar R | learned Q | memory TR] (fusion_head.py:842-844, 1327-1332).
"""

from __future__ import annotations

import os
import zlib
from dataclasses import dataclass
from enum import Enum, IntEnum
from typing import Any, NamedTuple

import fake_torch as torch
import fake_trace as T
import numpy as np
from fake_torch import Module, ModuleDict, ModuleList, Tensor, _t

D, K, C_MAP, HEADS = 8, 4, 4, 2  # embed dim, classes, feature channels per map, attention heads
DET_MIN, DET_MAX = (-20.0, -10.0, -3.0), (40.0, 10.0, 3.0)  # detection range (x, y, z) min / max
RADAR_COLS = 8  # RadarPointFeatureIndex: x y z vr_og rcs delta_t sensor_id sensor_generation


# ---- definitions (xcontract / xtorch) ----------------------------------------------------------------------------
class InputDataId(str, Enum):  # noqa: UP042
    CAMERA_TV = "camera_tv"
    CAMERA_FC1 = "camera_fc1"
    CAMERA_SCF = "camera_scf"
    CAMERA_RCW = "camera_rcw"
    RADAR = "radar_pointcloud"
    LIDAR = "ref_lidar_pointcloud"
    ODOM = "odometry"
    REL_ODOM = "relative_odometry"
    FRAME_META = "frame_meta"
    CAMERA_FC1_TRIFOCAL_CNN_FAR = "camera_fc1_trifocal_cnn_far"
    CAMERA_FC1_TRIFOCAL_CNN_MID = "camera_fc1_trifocal_cnn_mid"
    CAMERA_FC1_TRIFOCAL_CNN_WIDE = "camera_fc1_trifocal_cnn_wide"


class ValueKey(str, Enum):  # noqa: UP042
    DATA = "DATA"
    VALID = "VALID"
    IDENTIFIER = "IDENTIFIER"


class Usage(IntEnum):
    TRAINING = 1
    VALIDATION = 2
    TEST = 3
    TINY_VAL = 6


class ModuleState(str, Enum):  # noqa: UP042
    TRAINING = "training"
    INFERENCE = "inference"
    EVALUATION = "evaluation"


class Stride(Enum):
    STRIDE_8 = 8
    STRIDE_16 = 16


class RadarPointFeatureIndex(IntEnum):
    X = 0
    Y = 1
    Z = 2
    RADIAL_VELOCITY_OVER_GROUND = 3
    RCS = 4
    DELTA_T = 5
    SENSOR_ID = 6
    SENSOR_GENERATION = 7
    NUMBER_OF_FEATURES = 8


class DyoLabelClasses:
    """The class-id offset helpers the hooks call (offset 1: id 0 of the logits is raw label 1)."""

    @staticmethod
    def num_parent_classes() -> int:
        return K

    @staticmethod
    def get_parent_to_subclass_indices_offset_removed() -> list:
        return []

    @staticmethod
    def revert_label_class_offset_removal(x: Any) -> Any:
        return x + 1


class Meta(NamedTuple):
    sequence_name: list
    frame_idx: Any
    first_frame_in_sequence: Any = None


class EgoMotionData(NamedTuple):
    ego_poses: Any
    ego_pose_timestamps_ns: Any
    ego_velocities: Any
    ego_angular_rates: Any


class RelativeEgoMotionData(NamedTuple):
    relative_ego_poses: Any
    relative_ego_pose_timestamps_s: Any


class BoxGT(NamedTuple):
    source_labels: list
    box_class_ids: Any
    box_center: Any
    box_dimension: Any
    box_rotations: Any
    box_mask: Any
    per_sequence_track_id: Any
    box_velocity_xy: Any
    timestamp_ns: Any


class RadarData(NamedTuple):
    """The radar input of a batch: (point_cloud [B, N, 3], point_features [B, N, 5])."""

    point_cloud: Any
    point_features: Any


class CameraBackboneOutput(NamedTuple):
    image_features: dict


class HeadInput(NamedTuple):
    camera_backbone_outputs: Any
    radar_backbone_output: Any
    lidar_backbone_output: Any
    rel_odometry: Any
    gt: Any = None


class FusionHeadOutput(NamedTuple):
    box_logits: list
    box_position: list
    box_dimension: list
    box_orientation: list
    track_indices: Any


class HeadOutput(NamedTuple):
    fusion_head_output: Any
    camera_head_outputs: tuple
    radar_head_output: Any
    denoising_data: Any = None


class MemoryState(NamedTuple):
    reference_points: Any
    track_indices: Any
    num_misses: Any
    max_track_id: Any


class Decoding(NamedTuple):
    center: Any
    objectness: Any


class RadarTrainOut(NamedTuple):
    objectness: Any


class FocalHeadOutput(NamedTuple):
    class_logits: Any
    centerness_logits: Any
    bboxes: Any


class Box3d(NamedTuple):
    center: Any
    dimension: Any
    quaternion: Any
    objectness: Any
    labels: Any


class TrackedDecoding(NamedTuple):
    box3d: Any
    velocity_xy: Any
    track_id: Any


class Extrinsics(NamedTuple):
    r_xx: Any
    r_xy: Any
    r_xz: Any
    r_yx: Any
    r_yy: Any
    r_yz: Any
    r_zx: Any
    r_zy: Any
    r_zz: Any
    t_x: Any
    t_y: Any
    t_z: Any


class Intrinsics(NamedTuple):
    fu: Any
    fv: Any
    u0: Any
    v0: Any


class ImageSize(NamedTuple):
    width: int
    height: int


class CylindricalCameraModel:
    def __init__(self, size: ImageSize) -> None:
        self.image_size = size


class CameraIn(NamedTuple):
    extrinsics: Any
    intrinsics: Any
    camera_model: Any


class DetRange:
    def as_tuple(self) -> tuple[float, ...]:
        return (*DET_MIN, *DET_MAX)


class LidarIn(NamedTuple):
    detection_range: Any


class DefAttInput(NamedTuple):
    camera_inputs: list
    lidar_input: Any


class FusionInput(NamedTuple):
    cross_attn_input: Any
    rel_odometry: Any
    radar_queries: Any = None


@dataclass
class ModelSpec:
    """What the fake model builds (the config says: radar / lidar, number of camera views, ...)."""

    radar: bool = True
    lidar: bool = False
    views: int = 2
    layers: int = 2
    num_pts: int = 2
    compute_weights: bool = False
    camera_head: bool = True
    num_query: int = 6
    num_memory: int = 3
    num_radar: int = 4
    max_det: int = 5


def frame_rng(name: str, idx: int, salt: int = 0) -> np.random.Generator:
    return np.random.default_rng([zlib.crc32(name.encode()), int(idx) + 1, salt])


# ---- memory selection helpers (memory_manager.py:260-358) -------------------------------------------------------
def reorder_topk_indices_keep_slots(idx: Any, n_init: int) -> Tensor:
    """Old tokens (index >= n_init) keep their own slot; the new ones fill the free slots in score order."""
    a = np.asarray(idx)
    out = np.full_like(a, -1)
    for r in range(a.shape[0]):
        row = list(a[r])
        for v in row:
            if v >= n_init:
                out[r, min(max(v - n_init, 0), a.shape[1] - 1)] = v
        fresh = iter(v for v in row if v < n_init)
        for s in range(a.shape[1]):
            if out[r, s] == -1:
                out[r, s] = next(fresh, 0)
    return _t(out)


def topk_gather(features: Any, topk_indices: Any, ndim: int) -> Tensor:
    f, i = np.asarray(features), np.asarray(topk_indices)
    return _t(np.take_along_axis(f, i.reshape(*i.shape, *([1] * (ndim - 2))), axis=1))


def compute_scores_indices_labels_keep_slot(
    logits: Any,
    max_num_detections: int,
    *,
    reorder_topk: bool,
    num_memory_tokens: int,
    predict_subclasses: bool = False,
) -> tuple:
    max_logits, class_ids = logits.max(dim=-1)
    box_logits, box_ids = max_logits.topk(max_num_detections, dim=-1)
    if reorder_topk and (max_num_detections >= num_memory_tokens > 0):
        box_ids = reorder_topk_indices_keep_slots(box_ids, max_logits.shape[-1] - num_memory_tokens)
        box_logits = torch.gather(max_logits, 1, box_ids)
    return box_logits.sigmoid(), box_ids, torch.gather(class_ids, -1, box_ids)


_PERTURBED: list[bool] = []


def perturb_logit(logits: list) -> None:
    """Test switch ``GTDEBUG_FAKE_PERTURB=1``: add 0.5 to the top-class logit of one query of the first forward (the diff must notice)."""
    if os.environ.get("GTDEBUG_FAKE_PERTURB") != "1" or _PERTURBED:
        return
    _PERTURBED.append(True)
    np.asarray(logits[-1])[0, 0, -1] += 0.5


class Ns:
    """A plain attribute bag."""

    def __init__(self, **kw: Any) -> None:
        self.__dict__.update(kw)


def head_params(spec: ModelSpec) -> Ns:
    """SparseDetectionHeadParams as the capture reads it (profiles.model_info_from_params)."""
    layer = Ns(cross_attn_num_points=spec.num_pts, cross_attn_compute_weights=spec.compute_weights)
    dec = Ns(num_layers=spec.layers + 1, drop_last_decoder_layers=1, layer_params=layer)
    fh = Ns(
        num_queries=spec.num_query,
        temporal_mode=True,
        memory_num_tokens=spec.num_memory,
        use_radar_queries=spec.radar,
        num_radar_queries=spec.num_radar,
        decoder_params=dec,
        embed_dim=D,
        predict_subclasses=False,
    )
    return Ns(
        fusion_head_params=fh,
        num_camera_heads=int(spec.camera_head),
        max_detections=spec.max_det,
        camera_strides=[Stride.STRIDE_16],
    )


# ---- leaf modules -------------------------------------------------------------------------------------------------
class ReduceConv1x1(Module):
    def __init__(self, channels: int, tensors: int) -> None:
        super().__init__()
        self._num_channels, self._num_tensors = channels, tensors

    def forward(self, x: Tensor) -> Tensor:  # [B, M*C, 1, L] -> [B, C, 1, L]
        a = np.asarray(x)
        return _t(a.reshape(a.shape[0], self._num_tensors, self._num_channels, 1, a.shape[-1]).mean(axis=1))


class PositionPredictor(Module):
    def __init__(self, num_pts: int) -> None:
        super().__init__()
        self._num_pts = num_pts

    def forward(self, q: Tensor) -> Tensor:  # [B, L, D] -> [B, 1, L*P*3]
        a = np.asarray(q)
        base = np.tanh(a[..., :3]).repeat(self._num_pts, axis=1) * 0.5
        return _t((base + 0.01 * np.arange(base.shape[1])[None, :, None]).reshape(a.shape[0], 1, -1), np.float32)


class PositionProjector(Module):
    def __init__(self, n_grids: int) -> None:
        super().__init__()
        self._n_grids = n_grids

    def forward(self, pts: Tensor) -> tuple:  # cameras first, then radar, then lidar (one grid each)
        a = np.asarray(pts).reshape(pts.shape[0], 1, -1, 3)
        return tuple(_t(np.tanh(a[..., :2] + 0.1 * g), np.float32) for g in range(self._n_grids))


class AttentionPredictor(Module):
    def __init__(self, ptm: int) -> None:
        super().__init__()
        self._ptm = ptm

    def forward(self, q: Tensor) -> Tensor:  # [B, L, D] -> [B, L, P*M, H]
        a = np.asarray(q)
        w = np.abs(a[..., :1, None]) + 0.1 * np.arange(self._ptm)[None, None, :, None] + 0.05 * np.arange(HEADS)
        return _t(np.broadcast_to(w, (a.shape[0], a.shape[1], self._ptm, HEADS)).copy(), np.float32)


class MultiModalAndLevelDeformableAttention(Module):
    def __init__(self, spec: ModelSpec, n_maps: int, n_grids: int) -> None:
        super().__init__()
        self._compute_weights, self._num_pts = spec.compute_weights, spec.num_pts
        self._position_predictor = PositionPredictor(spec.num_pts)
        self._position_projector = PositionProjector(n_grids)
        self._reducer = ReduceConv1x1(C_MAP, spec.num_pts * n_maps)
        self._attention_predictor = AttentionPredictor(spec.num_pts * n_maps)
        self._n_maps = n_maps

    def forward(self, q: Tensor, ref: Tensor, memory: Any, inputs: Any = None) -> Tensor:
        a = np.asarray(q)
        pts = self._position_predictor(q)
        self._position_projector(pts)
        if self._compute_weights:
            w = np.asarray(self._attention_predictor(q)).mean(axis=(2, 3))
            return _t(a + 0.1 * w[..., None], np.float32)
        ptm = self._num_pts * self._n_maps
        x = np.abs(a[..., :1])[:, None, None, :, 0] + 0.1 * np.arange(ptm * C_MAP)[None, :, None, None]
        red = np.asarray(self._reducer(_t(x.astype(np.float32))))  # [B, C, 1, L]
        return _t(a + 0.1 * red.mean(axis=(1, 2))[..., None], np.float32)


class HybridAttn(Module):
    def forward(self, x: Tensor) -> tuple:
        a = np.asarray(x)
        attn = None
        if os.environ.get("INTROSPECTION_TAGS"):  # need_weights=is_tracer_active() (transformer.py:174)
            s = np.exp(a @ a.transpose(0, 2, 1) * 0.1)
            attn = _t((s / s.sum(-1, keepdims=True)).astype(np.float32))
        return _t(a * 0.98 + 0.01, np.float32), attn


class DecoderLayer(Module):
    def __init__(self, spec: ModelSpec, n_maps: int, n_grids: int) -> None:
        super().__init__()
        self._hybrid_attn = HybridAttn()
        self._cross_attn = MultiModalAndLevelDeformableAttention(spec, n_maps, n_grids)


class TransformerDecoder(Module):
    def __init__(self, spec: ModelSpec, n_maps: int, n_grids: int) -> None:
        super().__init__()
        self._layers = ModuleList([DecoderLayer(spec, n_maps, n_grids) for _ in range(spec.layers + 1)])
        self._drop_last_decoder_layers = 1

    def forward(self, q: Tensor, ref: Tensor, inputs: Any) -> tuple:
        outs = []
        for layer in list(self._layers)[: len(self._layers) - self._drop_last_decoder_layers]:
            q, _ = layer._hybrid_attn(q)
            q = layer._cross_attn(q, ref, None, inputs=inputs)
            outs.append(q)
        return outs, None


class PositionRescaler(Module):
    def __init__(self) -> None:
        super().__init__()
        self._det_range_min, self._det_range_max = _t(DET_MIN, np.float32), _t(DET_MAX, np.float32)
        self._det_range = _t(np.asarray(DET_MAX) - np.asarray(DET_MIN), np.float32)

    def forward(self, norm: Tensor) -> Tensor:
        return _t(np.asarray(norm) * np.asarray(self._det_range) + np.asarray(self._det_range_min), np.float32)


class MemoryManager(Module):
    def __init__(self, num_tokens: int) -> None:
        super().__init__()
        self._num_tokens, self._reorder_topk = num_tokens, True

    def forward(
        self,
        memory_state: Any,
        scores: Tensor,
        reference_points: Tensor,
        track_indices: Tensor,
        num_misses: Tensor,
        max_track_id: Tensor,
        selection_indices: Any = None,
    ) -> MemoryState:
        sel = selection_indices
        if sel is None and scores.shape[1] > self._num_tokens:
            sel = scores.topk(self._num_tokens, dim=1).indices
            if self._reorder_topk:
                sel = reorder_topk_indices_keep_slots(sel, scores.shape[-1] - self._num_tokens)
        return MemoryState(
            topk_gather(reference_points, sel, 3),
            topk_gather(track_indices, sel, 2),
            topk_gather(num_misses, sel, 2),
            max_track_id,
        )


class InferenceBoxDecoder(Module):
    def __init__(self, spec: ModelSpec) -> None:
        super().__init__()
        self._max_num_detections, self._reorder_topk = spec.max_det, True
        self._num_memory_tokens, self._predict_subclasses = spec.num_memory, False

    def forward(self, x: FusionHeadOutput, layer_index: int = -1) -> TrackedDecoding:
        T.record("decoder_call", layer_index=layer_index, batch=int(x.track_indices.shape[0]))
        scores, ids, labels = compute_scores_indices_labels_keep_slot(
            x.box_logits[layer_index],
            self._max_num_detections,
            reorder_topk=self._reorder_topk,
            num_memory_tokens=self._num_memory_tokens,
        )
        idx3 = ids.unsqueeze(-1).expand(-1, -1, 3)
        ori = np.asarray(torch.gather(x.box_orientation[layer_index], 1, ids.unsqueeze(-1).expand(-1, -1, 2)))
        half = np.arctan2(ori[..., 0], ori[..., 1]) / 2.0
        quat = np.stack([np.zeros_like(half), np.zeros_like(half), np.sin(half), np.cos(half)], axis=-1)
        center = torch.gather(x.box_position[layer_index], 1, idx3)
        dim = torch.gather(x.box_dimension[layer_index], 1, idx3).exp()
        labels = DyoLabelClasses.revert_label_class_offset_removal(labels)
        box = Box3d(center, dim, _t(quat, np.float32), scores.unsqueeze(-1), labels.unsqueeze(-1))
        vel = _t(np.asarray(center)[..., :2] * 0.1, np.float32)
        return TrackedDecoding(box, vel, torch.gather(x.track_indices, 1, ids).unsqueeze(-1))


class FocalHead(Module):
    def forward(self, x: Tensor) -> FocalHeadOutput:  # [B, N, H, W, *]
        a = np.asarray(x)
        cls = np.broadcast_to(a[..., :1], (*a.shape[:4], K)) * np.arange(1, K + 1) * 0.3
        return FocalHeadOutput(
            _t(cls, np.float32),
            _t(a[..., :1], np.float32),
            _t(np.clip(0.5 + 0.1 * a[..., :1] * np.arange(1, 5), 0, 1), np.float32),
        )


class BevAuxiliaryHead(Module):
    """The radar heatmap head: ``(train_output, (decoding, topk_indices))`` in evaluation mode (head.py:451-470)."""

    def forward(self, feat: Tensor) -> tuple:
        a = np.asarray(feat)
        frac = a.mean(axis=(1, 2, 3))  # [B]: share of radar points the voxelizer kept
        score = frac[:, None] * np.array([0.9, 0.5, 0.004, 0.3])[None]
        center = np.stack([np.array([5.0, -3.0, 0.0]) * (1 + i) * 0.4 for i in range(4)])[None].repeat(a.shape[0], 0)
        dec = Decoding(_t(center, np.float32), _t(score[..., None], np.float32))
        heat = _t(np.broadcast_to(a[:, :1, :, :], (a.shape[0], 1, *a.shape[2:])).copy())
        return RadarTrainOut(heat), (dec, _t(np.arange(4)[None].repeat(a.shape[0], 0)))


class RadarPypillarsVoxelizer(Module):
    """Keeps the k newest radar scans (``_accumulation_num_frames``); the mask is the model's own."""

    def __init__(self) -> None:
        super().__init__()
        self._accumulation_num_frames = 6
        self._latency_seconds_lut = {"front": 0.02}
        self._accumulation_window = type("Window", (), {"min": -0.3, "max": 0.0})()

    def _create_valid_points_mask(self, points: Tensor) -> Tensor:
        a = np.asarray(points)
        age = np.round(-a[:, RadarPointFeatureIndex.DELTA_T] / 0.05)
        return _t(np.isfinite(a).all(axis=-1) & (age < self._accumulation_num_frames))

    def forward(self, points: Tensor) -> Tensor:
        return _t(np.asarray(self._create_valid_points_mask(points)).sum())


# ---- head ---------------------------------------------------------------------------------------------------------
class MultiModalDataHook(Module):
    def __init__(self, spec: ModelSpec) -> None:
        super().__init__()
        self._camera_data_keys = (
            InputDataId.CAMERA_TV,
            InputDataId.CAMERA_FC1,
            InputDataId.CAMERA_SCF,
            InputDataId.CAMERA_RCW,
        )
        self._em_key = InputDataId.REL_ODOM
        self._spec = spec

    def forward(self, backbone_outputs: dict, model_inputs: dict) -> HeadInput:
        cams = tuple(v for k, v in backbone_outputs.items() if k in self._camera_data_keys) or None
        rel = model_inputs[InputDataId.REL_ODOM][ValueKey.DATA]
        return HeadInput(cams, backbone_outputs.get(InputDataId.RADAR), backbone_outputs.get(InputDataId.LIDAR), rel)


class FusionHead(Module):
    def __init__(self, spec: ModelSpec, n_maps: int, n_grids: int) -> None:
        super().__init__()
        self._num_query, self._num_memory_tokens = spec.num_query, spec.num_memory
        self._num_parent_classes, self._predict_subclasses, self._embed_dim = K, False, D
        self._memory_manager = MemoryManager(spec.num_memory)
        self._position_rescaler = PositionRescaler()
        self._transformer_decoder = TransformerDecoder(spec, n_maps, n_grids)
        self._det_range_min, self._det_range_max = (
            self._position_rescaler._det_range_min,
            self._position_rescaler._det_range_max,
        )
        self._spec = spec

    @property
    def memory_manager(self) -> Any:
        return self._memory_manager

    def forward(self, fin: FusionInput, state: list[dict], seeds: list[tuple[str, int]], radar_ref: Any) -> tuple:
        sp = self._spec
        B, R, Q, TR = len(state), (sp.num_radar if radar_ref is not None else 0), sp.num_query, sp.num_memory
        N = R + Q + TR
        ref = np.zeros((B, N, 3))
        emb = np.zeros((B, N, D), np.float32)
        track = np.full((B, N), -1)
        misses = np.zeros((B, N), np.int64)
        for b, (name, idx) in enumerate(seeds):
            g = frame_rng(name, idx)
            ref[b, :R] = radar_ref[b] if R else 0
            ref[b, R : R + Q] = g.uniform(DET_MIN, DET_MAX, (Q, 3)) * 0.5
            st = state[b]
            if st["valid"]:
                ref[b, R + Q :] = st["ref"]
                track[b, R + Q :], misses[b, R + Q :] = st["track"], st["miss"]
            emb[b] = g.normal(0, 1, (N, D))
        norm = (np.clip(ref, DET_MIN, DET_MAX) - DET_MIN) / (np.asarray(DET_MAX) - np.asarray(DET_MIN))
        ref_point = self._position_rescaler(_t(norm, np.float32))
        outs, _ = self._transformer_decoder(_t(emb), ref_point, fin.cross_attn_input)
        logits, pos, dim, ori = [], [], [], []
        for li, q in enumerate(outs):
            a = np.asarray(q)
            lg = a[..., :K] * (1.0 + li) + np.arange(K) * 0.1 - 1.0
            logits.append(_t(lg, np.float32))
            pos.append(_t(np.asarray(ref_point) + 0.2 * (li + 1) * np.tanh(a[..., :3]), np.float32))
            dim.append(_t(0.5 + 0.1 * a[..., 3:6], np.float32))
            ori.append(_t(np.stack([np.sin(a[..., 6]), np.cos(a[..., 6])], -1), np.float32))
        perturb_logit(logits)
        score = np.asarray(logits[-1]).max(-1)
        last = np.full((B, N), -1)
        new_misses = np.where(score > 0.0, 0, misses + 1)
        for b in range(B):  # tracks: a strong slot keeps (memory) or gets (new) an id
            for s in range(N):
                if score[b, s] > 0.0:
                    if track[b, s] < 0:
                        state[b]["max_id"] += 1
                        last[b, s] = state[b]["max_id"]
                    else:
                        last[b, s] = track[b, s]
        extra = {"misses": new_misses, "ids": last}
        fho = FusionHeadOutput(logits, pos, dim, ori, _t(last))
        mem = self._memory_manager(
            None,
            scores=_t(score),
            reference_points=pos[-1],
            track_indices=_t(last),
            num_misses=_t(new_misses),
            max_track_id=_t([s["max_id"] for s in state]),
        )
        for b in range(B):
            state[b].update(
                valid=True,
                ref=np.asarray(mem.reference_points)[b],
                track=np.asarray(mem.track_indices)[b],
                miss=np.asarray(mem.num_misses)[b],
            )
        return fho, extra


class SparseDetectionHead(Module):
    def __init__(self, spec: ModelSpec, task_id: str) -> None:
        super().__init__()
        self.task_id = task_id
        n_cam = spec.views
        self._use_radar_queries = spec.radar
        self._num_radar_queries, self._radar_query_score_threshold = spec.num_radar, 0.01
        self._detection_range = DetRange()
        self._data_hook = MultiModalDataHook(spec)
        n_maps = n_cam + int(spec.radar) + (2 if spec.lidar else 0)
        self._fusion_head = FusionHead(spec, n_maps, n_maps)
        self._decoder = InferenceBoxDecoder(spec)
        if spec.radar:
            self._radar_head = BevAuxiliaryHead()
        self._camera_heads = ModuleList([FocalHead()] if spec.camera_head else [])
        self._spec = spec
        self._state: list[dict] = []
        self._params = head_params(spec)

    @property
    def decoder(self) -> InferenceBoxDecoder:
        return self._decoder

    @property
    def module_state(self) -> ModuleState:
        return ModuleState.TRAINING if self.training else ModuleState.EVALUATION

    def reset_slots(self, mask: list[bool], n: int) -> None:
        while len(self._state) < n:
            self._state.append({"valid": False, "max_id": 0})
        for b, new in enumerate(mask):
            if new:
                self._state[b] = {"valid": False, "max_id": 0}

    def forward(self, backbone_outputs: dict, model_inputs: dict, seeds: list[tuple[str, int]]) -> HeadOutput:
        sp = self._spec
        inp = self._data_hook(backbone_outputs, model_inputs)
        B = len(seeds)
        radar_out, radar_ref = None, None
        if inp.radar_backbone_output is not None and sp.radar and self._use_radar_queries:
            radar_out = self._radar_head(inp.radar_backbone_output)
            dec = radar_out[1][0]
            score = np.asarray(dec.objectness)[..., 0]
            order = np.argsort(-score, axis=1, kind="stable")[:, : sp.num_radar]
            ctr = np.take_along_axis(np.asarray(dec.center), order[..., None], 1)
            parked = np.take_along_axis(score, order, 1) < self._radar_query_score_threshold
            radar_ref = np.where(parked[..., None], 0.0, ctr)
        cams = [
            CameraIn(
                _extrinsics(B, i),
                Intrinsics(*[_t(np.full((B, 1), v), np.float32) for v in (300.0 + i, 300.0 + i, 160.0, 96.0)]),
                CylindricalCameraModel(ImageSize(320 + 32 * i, 192 + 16 * i)),
            )
            for i in range(sp.views)
        ]
        lidar = LidarIn(DetRange()) if sp.lidar else None
        fin = FusionInput(DefAttInput(cams, lidar), inp.rel_odometry)
        fho, _ = self._fusion_head(fin, self._state, seeds, radar_ref)
        cam_out = ()
        if sp.camera_head and inp.camera_backbone_outputs:
            for head in self._camera_heads:
                feats = next(iter(inp.camera_backbone_outputs[0].image_features.values()))
                cam_out += (head(_t(np.stack([np.asarray(f) for f in feats], axis=1)[:, :, 0, :, :, None])),)
        return HeadOutput(fho, cam_out, radar_out)


def _extrinsics(B: int, i: int) -> Extrinsics:
    yaw = 0.3 * i
    c, s = np.cos(yaw), np.sin(yaw)
    vals = [c, -s, 0.0, s, c, 0.0, 0.0, 0.0, 1.0, 1.0 + i, 0.2 * i, 1.5]
    return Extrinsics(*[_t(np.full((B, 1), v), np.float32) for v in vals])


# ---- model, backend, module ---------------------------------------------------------------------------------------
class OccupancyHead(Module):
    """A head of another task type: listed as unsupported in the manifest, never run."""


class TemporalMultiTaskModel(Module):
    def __init__(self, spec: ModelSpec, task_ids: list[str]) -> None:
        super().__init__()
        self._spec = spec
        if spec.radar:
            self.radar_voxelizer = RadarPypillarsVoxelizer()
        heads: dict[str, Module] = {t: SparseDetectionHead(spec, t) for t in task_ids}
        heads["occupancy"] = OccupancyHead()
        self.task_heads = ModuleDict(heads)

    def reset_temporal_state(self, mask: list[bool]) -> None:
        for _, head in self.task_heads.items():
            if isinstance(head, SparseDetectionHead):
                head.reset_slots(mask, len(mask))

    def forward(self, batch: dict) -> dict:
        sp = self._spec
        meta = batch[InputDataId.FRAME_META][ValueKey.DATA]
        seeds = [
            (str(n), int(i)) for n, i in zip(meta.sequence_name, np.asarray(meta.frame_idx).reshape(-1), strict=True)
        ]
        B = len(seeds)
        views = [
            _t(np.stack([frame_rng(n, i, 10 + v).normal(0, 1, (C_MAP, 6, 8)) for n, i in seeds]), np.float32)
            for v in range(sp.views)
        ]
        bo: dict = {InputDataId.CAMERA_FC1: CameraBackboneOutput({Stride.STRIDE_16: views})}
        if sp.radar:
            frac = []
            for b in range(B):
                rd = batch[InputDataId.RADAR][ValueKey.DATA]
                pts = _t(np.concatenate([np.asarray(rd.point_cloud[b]), np.asarray(rd.point_features[b])], axis=-1))
                frac.append(float(self.radar_voxelizer(pts)) / max(1, pts.shape[0]))
            bo[InputDataId.RADAR] = _t(
                np.broadcast_to(np.asarray(frac)[:, None, None, None], (B, C_MAP, 5, 5)).copy(), np.float32
            )
        if sp.lidar:
            bo[InputDataId.LIDAR] = _lidar_maps(seeds)
        out = {}
        for tid, head in self.task_heads.items():
            if isinstance(head, SparseDetectionHead):
                out[tid] = head(bo, batch, seeds)
        return out


def _lidar_maps(seeds: list) -> Any:
    class MultiStrideFeatures(NamedTuple):
        stride_8: Any
        stride_16: Any

    maps = [
        _t(np.stack([frame_rng(n, i, 30 + s).normal(0, 1, (C_MAP, 8, 8)) for n, i in seeds]), np.float32)
        for s in (0, 1)
    ]
    return MultiStrideFeatures(*maps)


class TorchBackend(Module):
    name = "torch"

    def __init__(self, model: TemporalMultiTaskModel) -> None:
        super().__init__()
        self.model = model

    def forward(self, batch: dict) -> dict:
        return self.model(batch)

    def reset_temporal_state(self, mask: list[bool]) -> None:
        self.model.reset_temporal_state(mask)


def state_dict_of_fake() -> dict[str, Tensor]:
    return {"model.backbone.weight": _t(np.ones((2, 2)), np.float32), "model.head.bias": _t(np.zeros(3), np.float32)}
