"""``integ.ref``: fields only the reference integration writes (plugin ``integ.ref``). Declared, never required or rejected."""
from __future__ import annotations

from gtdebug_backend.api.bundle import Namespace

NAMESPACE = Namespace(
    id="integ.ref", version="1.0.0",
    owns={"manifest": ("model.fov_metric_ranges_deg", "model.fov_sector_cameras", "model.label_stream",
                       "model.radar_detection_range", "model.radar_proposals"),
          "frame": ("loomy",),
          "tensors": ("r.prop.*",)})
