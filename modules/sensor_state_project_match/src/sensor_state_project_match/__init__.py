"""Plug-in of ``sensor_state``: the matcher ``project_detection_metric``, which calls the project's own box matching
function. OFF by default: nothing happens until the plug-in is named (``--plugin project_match``) AND the function is found.
See README.md."""

from __future__ import annotations

from sensor_state_project_match.adapter import ENV, ProjectDetectionMetric, Unavailable

PLUGIN_API = (1, 1)
MATCHER = ProjectDetectionMetric()

__all__ = ["ENV", "MATCHER", "PLUGIN_API", "ProjectDetectionMetric", "Unavailable"]
