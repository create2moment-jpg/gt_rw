"""Sensor-point helpers for the sensor player (schema 1.2, ``s0.<sensor>.points``). Stdlib only.

Modules:
    fields   known raw field names (radar/lidar, as loaded by the dataset loader), aliases, derived-quantity catalogue
    points   sensor specs from the manifest, columnar point clouds from the tensor blob
    derived  ego motion, line of sight, expected static Doppler, ground model, box membership
    stats    histograms, 2D binned scatter, per-box point statistics, Doppler consistency
    hints    knowledge/sensor_hints.json loading, validation and rule evaluation
"""
