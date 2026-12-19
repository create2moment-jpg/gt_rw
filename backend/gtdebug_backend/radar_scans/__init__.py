"""Radar scan analysis: which accumulated radar scan does a point come from, and does the model's input filter keep it?

Leaf package, stdlib only (numpy through ``sensors.vec``, lazily). One-way dependencies: ``sensors/derived.py``,
``sensors/stats.py``, ``sensors/track_history.py``, the box features of the radar attribute analysis and
``settings/registry.py`` import it; it
imports nothing from the backend except ``sensors.vec``. tests/backend/test_radar_scans_isolation.py enforces this.

Modules: ``params`` (the filter constants of the model and the per-run accumulation parameters), ``kernel`` (the two per-point
columns, numpy and pure Python, behaviourally identical), ``boxes`` (per-box summary), ``settings`` (declarations).

Two per-point columns of a radar cloud, both computed from the model-input columns of the points tensor:

``scan_age``   0 = the newest scan of the point's sensor (device_role), 1 = the next older one, ... Scans are the distinct
               ``delta_t`` values of that sensor in this frame (exact float32 equality). The latency cut is ignored: the age
               counts every scan the sensor delivered.
``model_used`` 1 when the point passes the model's radar scan / validity filter (RadarPypillarsVoxelizer._create_valid_points_mask:
               no NaN, per sensor the ``k`` newest scans not newer than the generation's latency, |v_r_og| <= 50 m/s,
               delta_t inside the accumulation window). The grid crop and the per-voxel point caps of the voxelizer are NOT
               replicated: a point with ``model_used`` = 1 can still be dropped later.
"""
from __future__ import annotations

NAME = "radar_scans"
LABEL = "passes the model's radar scan / validity filter (grid crop and voxel caps are not replicated)"
