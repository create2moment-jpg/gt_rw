"""GPU-machine glue for the feature patches (torch imported lazily; not run on the workstation).

What it taps (read-only, returns None, suspension-aware through the ``CaptureHooks`` guard):
- native-resolution channel-L2-norm maps of every feature map, from a second forward hook on the head's
  ``MultiModalDataHook`` (same enumeration as ``CaptureHooks._on_data_hook``: cameras in ``CameraOrder``, then radar,
  then the non-None lidar strides);
- the camera input images. Strategy 1: ``model_inputs[camera_key][ValueKey.DATA]`` seen by the data hook (a tensor
  [B, (N,) C, H, W] or a mapping view -> tensor). Strategy 2 (fallback): forward pre-hooks on the camera backbones
  (``*CameraBackbone`` modules; first argument = mapping view -> tensor [..., C, H, W]) assigned to the camera keys in
  call order. Within a key, cameras are the flattened (view, camera) prefix in mapping order, matching the
  ``<sensor>_<idx>`` ids of ``hooks.meta.cameras``. The strategy used goes to ``manifest.model.patches.image_source``
  and EXPLAIN_VALIDATION.md P2 checks the mapping on the GPU machine.

Image normalisation: the loader's image type is read from the model itself: a ``Yuv420Adapter`` whose first stage is
``ScaleTo8BitRange`` means YUV444 with bit depth b = 8 − log2(scale) (10 bit for ``YUV444Image``); ``Rgb2Yuv`` means
RGB 8 bit (``xtorch_extensions/training/yuv_420_adapter.py``, ``xcontract/data/definitions/image.py:476-488``). The
``ImageNormaliser`` (``use_image_normalization``) runs inside the backbone, after this tap, so the tapped tensor is the
raw loader range. YUV is converted with the reference ``Yuv2Rgb(input_bitdepth=b, output_bitdepth=8)``
(``xtorch_extensions/conversion/image.py:51-80``) when importable, else BT.601 full range (``rgb_conversion`` in the
manifest says which).
"""
from __future__ import annotations

import math
from typing import Any

from .extract import ListMap, crop_sample_coords

CAMERA_BACKBONE_SUFFIX = "CameraBackbone"


class TorchImage:
    """RGB float image [3, H, W] (0..255) with the crop convention of ``extract.ListImage`` (grid_sample, zeros)."""

    def __init__(self, rgb: Any) -> None:
        self.rgb = rgb
        self.height, self.width = int(rgb.shape[-2]), int(rgb.shape[-1])

    def crop(self, rect, R: int, scale=(1.0, 1.0)) -> bytes:
        import torch
        import torch.nn.functional as F

        xs, ys = crop_sample_coords(rect, R)
        gx = torch.tensor([2.0 * x * scale[0] / self.width - 1.0 for x in xs], dtype=torch.float32,
                          device=self.rgb.device)
        gy = torch.tensor([2.0 * y * scale[1] / self.height - 1.0 for y in ys], dtype=torch.float32,
                          device=self.rgb.device)
        grid = torch.stack(torch.meshgrid(gx, gy, indexing="xy"), dim=-1)[None]  # [1, R, R, 2] (x, y)
        out = F.grid_sample(self.rgb[None].float(), grid, mode="bilinear", padding_mode="zeros", align_corners=False)
        return out[0].round().clamp(0, 255).to(torch.uint8).permute(1, 2, 0).contiguous().cpu().numpy().tobytes()


def detect_image_type(model: Any) -> dict:
    """{"color": "yuv444"|"rgb"|"unknown", "bit_depth": b} from the model's Yuv420Adapter."""
    for _, m in model.named_modules():
        if type(m).__name__ != "Yuv420Adapter":
            continue
        for sub in m.modules():
            name = type(sub).__name__
            if name == "ScaleTo8BitRange":
                scale = float(sub._scale)
                return {"color": "yuv444", "bit_depth": round(8 - math.log2(scale))}
            if name == "Rgb2Yuv":
                return {"color": "rgb", "bit_depth": 8}
    return {"color": "unknown", "bit_depth": 8}


def to_rgb8(img: Any, image_type: dict) -> tuple[Any, str]:
    """[3, H, W] loader image -> RGB float 0..255 and the conversion name."""
    import torch

    img = img.float()
    if image_type["color"] == "rgb":
        return img.clamp(0, 255), "rgb8 passthrough"
    if image_type["color"] == "yuv444":
        b = image_type["bit_depth"]
        try:
            from xtorch_extensions.conversion.image import Yuv2Rgb

            conv = Yuv2Rgb(input_bitdepth=b, output_bitdepth=8).to(img.device)
            return conv(img[None])[0], f"reference Yuv2Rgb({b}->8)"
        except Exception:
            y, u, v = (img / 2 ** (b - 8)).unbind(0)
            r = y + 1.402 * (v - 128.0)
            g = y - 0.344136 * (u - 128.0) - 0.714136 * (v - 128.0)
            bl = y + 1.772 * (u - 128.0)
            return torch.stack([r, g, bl]).clamp(0, 255), f"BT.601 full range ({b} bit, fallback)"
    lo, hi = img.min(), img.max()
    return ((img - lo) / (hi - lo).clamp(min=1e-6) * 255.0), "unknown type: min-max scaled"


def _flatten_views(x: Any) -> list:
    """Tensor [B, (N,) C, H, W] (batch element 0) or mapping view -> tensor -> list of [C, H, W]."""
    if hasattr(x, "items"):
        out = []
        for v in x.values():
            v = v[0] if isinstance(v, tuple) else v
            out.extend(_flatten_views(v))
        return out
    if isinstance(x, tuple):
        x = x[0]
    if not hasattr(x, "dim") or x.dim() < 4:
        return []
    x = x[0]  # batch element 0 (batch_size_val = 1)
    return list(x.reshape(-1, *x.shape[-3:]).unbind(0)) if x.dim() > 3 else [x]


class PatchTap:
    def __init__(self, hooks: Any, model: Any, max_fm_cells: int = 4_000_000) -> None:
        self.hooks = hooks
        self.model = model
        self.max_fm_cells = max_fm_cells
        self.image_type = detect_image_type(model)
        self.rgb_conversion: str | None = None
        self.image_source: str | None = None
        self._handles: list = []
        self.reset_frame()

    def reset_frame(self) -> None:
        self.fm: dict[str, Any] = {}
        self.images_by_key: dict[str, list] = {}
        self._backbone_calls: list[list] = []

    def register(self) -> None:
        head = self.hooks.head
        self.hooks._register(head._data_hook, "_data_hook", self._on_data_hook, "head.py:704-745 (patches)",
                             "patches", with_kwargs=False, pre=False)
        for _name, m in self.model.named_modules():
            if type(m).__name__.endswith(CAMERA_BACKBONE_SUFFIX):
                self._handles.append(m.register_forward_pre_hook(self._guarded(self._on_backbone)))

    def remove(self) -> None:
        for h in self._handles:
            h.remove()
        self._handles.clear()

    def _guarded(self, fn):
        def g(*a):
            if self.hooks.is_suspended:
                return None
            fn(*a)
            return None
        return g

    def _on_backbone(self, module: Any, args: tuple) -> None:
        if args:
            self._backbone_calls.append(_flatten_views(args[0]))

    def _on_data_hook(self, module: Any, args: tuple, output: Any) -> None:
        from xtorch_usecases.multimodal.tasks.sparse_detection.definitions import CameraOrder

        b = self.hooks.b
        backbone_outputs = args[0] if args else {}
        model_inputs = args[1] if len(args) > 1 else {}
        cam_keys = [k for k in CameraOrder.camera_ordered_ids
                    if k in backbone_outputs and k in module._camera_data_keys]
        for key in cam_keys:
            sensor = str(getattr(key, "value", key))
            entry = model_inputs.get(key) if hasattr(model_inputs, "get") else None
            data = None
            if isinstance(entry, dict):
                data = next((v for k, v in entry.items() if str(getattr(k, "name", k)).upper() == "DATA"), None)
            imgs = _flatten_views(data) if data is not None else []
            if imgs:
                self.images_by_key[sensor] = imgs
        fms = self.hooks.meta.feature_maps
        tensors = []
        cams = output.camera_backbone_outputs or ()
        strides = list(self.hooks.head._params.camera_strides)
        for _key, stride, cbo in zip(cam_keys, strides, cams, strict=False):
            tensors.extend(cbo.image_features[stride])
        if output.radar_backbone_output is not None:
            tensors.append(output.radar_backbone_output)
        lbo = output.lidar_backbone_output
        if lbo is not None:
            tensors.extend(getattr(lbo, n) for n in lbo._fields if getattr(lbo, n) is not None)
        for fm, t in zip(fms, tensors, strict=False):
            feat = t[b]
            if feat.dim() == 4:
                feat = feat[0]
            norm = feat.detach().float().norm(dim=0)
            if norm.numel() > self.max_fm_cells:
                continue
            self.fm[fm["id"]] = norm.to("cpu")

    def frame_inputs(self, cameras: list[dict]) -> tuple[dict, dict]:
        """({camera_id: TorchImage}, {feature_map_id: ListMap}) for this frame."""
        by_key = dict(self.images_by_key)
        source = "model_inputs" if by_key else None
        if not by_key and self._backbone_calls:
            keys = self.hooks.meta.camera_types
            by_key = {k: imgs for k, imgs in zip(keys, self._backbone_calls, strict=False)}
            source = "camera_backbone_prehook"
        images = {}
        for cam in cameras:
            sensor, _, idx = str(cam["id"]).rpartition("_")
            imgs = by_key.get(sensor)
            if not imgs or not idx.isdigit() or int(idx) >= len(imgs):
                continue
            img = imgs[int(idx)]
            W, H = cam["image_size"]
            h, w = int(img.shape[-2]), int(img.shape[-1])
            if abs(w / float(W) - h / float(H)) > 0.02 * max(w / float(W), 1e-6):
                continue  # aspect differs: not this camera's image (validated in EXPLAIN_VALIDATION.md P2)
            rgb, conv = to_rgb8(img, self.image_type)
            self.rgb_conversion = conv
            images[cam["id"]] = TorchImage(rgb)
        if images:
            self.image_source = source
        fmaps = {k: ListMap(v.tolist()) for k, v in self.fm.items()}
        return images, fmaps
