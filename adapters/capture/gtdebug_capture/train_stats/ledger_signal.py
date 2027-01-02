"""Part "signal" of the training ledger (design HR-5 D): how much each sensor's feature map says in each frame.

``sig`` of a frame entry: ``{"camera": x, "radar": x, "lidar": x}``, only the sensors the model has. Measured on what the
detection head hands to its cross attention, where the sensors are still apart (camera features per camera, radar and
lidar after their embedder): the spatial standard deviation of each channel over every 4th cell each way, averaged over
channels, levels and cameras. An eighth of each side is left out: padded convolutions make the border of even an empty
map differ from its inside.

Exactly 0 means the training switched the sensor off (modality dropout). The head zeroes camera features there, but
radar and lidar BEFORE their embedder, which turns zeros into a constant that need not be 0, so the dropout mask of the
head is read. Without such a mask (another head), 0 is written when every sampled value is 0. Everything else that is
(nearly) constant, as the map of an empty sensor, is at least ``FLOOR``: the workbench counts it as "no signal".

With more than one camera each frame also gets ``cam``, the value of every camera in the order the head has them: the
mean in ``sig`` hides one dead camera among several.
"""
from __future__ import annotations

import math
from typing import Any

import torch

from .ledger_part import Batch, Part

EVERY, BORDER, FLOOR = 4, 8, 1e-12
SENSORS = ("camera", "radar", "lidar")          # the order of the masks of the modality dropout


def spread(features: list[Any], off: Any = None) -> Any:
    """(B,) of maps [B, C, H, W]. ``off``: (B,) bool, where the sensor is switched off, or None when not known."""
    per_map, empty = [], []
    for x in features:
        h, w = x.shape[-2] // BORDER, x.shape[-1] // BORDER
        x = x.detach()[..., h:x.shape[-2] - h:EVERY, w:x.shape[-1] - w:EVERY].float()
        low, high = x.amin((-2, -1)), x.amax((-2, -1))
        per_map.append(torch.where(high == low, 0.0, x.std((-2, -1), correction=0).double()).mean(1))
        empty.append(((low == 0) & (high == 0)).all(1))
    value = torch.stack(per_map).mean(0)
    zero = torch.stack(empty).all(0) if off is None else off
    return torch.where(zero, 0.0, value.clamp(min=FLOOR))          # clamp keeps NaN


class Signal(Part):
    name = "signal"

    def __init__(self) -> None:
        self.now: tuple[list[str], int, Any] | None = None      # sensors, cameras, (B, sensors + cameras)
        self.masks: tuple[Any, ...] | None = None          # of the running batch, as the modality dropout gave them

    def switched_off(self, masks: Any) -> None:
        self.masks = tuple(None if m is None else m.detach() for m in masks)

    def head_inputs(self, inputs: Any) -> None:
        cross = inputs.cross_attn_input
        sensors: dict[str, list[Any]] = {}
        for camera in cross.camera_inputs or []:
            sensors.setdefault("camera", []).extend(camera.features)
        for name, one in (("radar", cross.radar_input), ("lidar", cross.lidar_input)):
            if one is not None:
                sensors[name] = list(one.features)
        masks, self.masks = self.masks, None

        def off_of(name: str, maps: list[Any]) -> Any:
            if masks is None:
                return None
            mask, b = masks[SENSORS.index(name)], maps[0].shape[0]
            return torch.zeros(b, dtype=torch.bool, device=maps[0].device) if mask is None else mask.reshape(b)

        values = [spread(maps, off_of(name, maps)) for name, maps in sensors.items()]
        cameras = cross.camera_inputs or []
        if len(cameras) > 1:
            values += [spread(c.features, off_of("camera", c.features)) for c in cameras]
        self.now = (list(sensors), len(cameras), torch.stack(values, 1)) if values else None

    def close(self, batch: Batch) -> tuple[Any, Any] | None:
        now, self.now = self.now, None
        if now is None or now[2].shape[0] != len(batch.ids):
            return None
        return now[2], now[:2]

    def decode(self, rows: Any, host: Any, batch_ids: list[str]) -> list[dict[str, Any]]:
        names, cameras = host
        out = []
        for row in rows.tolist():
            said = [float(f"{v:.5g}") if math.isfinite(v) else None for v in row]
            entry: dict[str, Any] = {"sig": dict(zip(names, said, strict=False))}
            if cameras > 1:
                entry["cam"] = said[len(names):]
            out.append(entry)
        return out
