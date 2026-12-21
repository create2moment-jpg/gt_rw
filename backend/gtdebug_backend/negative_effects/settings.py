"""Setting declarations of the negative-effect report (named in settings/registry.py DECLARING_MODULES). Stdlib only."""
from __future__ import annotations

OWNER = "backend/gtdebug_backend/negative_effects (negative-effect report, MI-T-06)"
_G = "advanced"


def _s(key: str, typ: str, default, label: str, desc: str, **kw) -> dict:
    return {"key": key, "type": typ, "default": default, "label": label, "description": desc, "group": _G, "owner": OWNER, **kw}


SETTINGS: list[dict] = [
    _s("negative_effects.enabled", "bool", True, "Regression check (negative effects)",
       "Switch for the Regression check tab and its routes (/api/x/negative_effects). Off: the routes answer 404 and the tab says so; "
       "nothing else changes.", apply="reload"),
    _s("negative_effects.range_bins", "list", [0.0, 30.0, 50.0, 80.0, 120.0], "Range bins", "Lower edges of the range bins of the "
       "recall table (the last bin is open).", items="float", min=0.0, max=1000.0, unit="m"),
    _s("negative_effects.vehicle_classes", "list", ["car", "truck", "bus", "van", "trailer", "vehicle", "suv", "lorry"],
       "Vehicle classes", "Class names (exact, lower-case) counted as vehicles in the detection priority group 'stopped in-lane "
       "vehicle'. At least one name. Separate from the AEB simulator's vehicle classes (aeb.vehicle_classes).", items="str",
       validate=lambda v, _get=None: None if isinstance(v, (list, tuple)) and v and all(isinstance(x, str) and x.strip() for x in v)
       else "give at least one class name"),
    _s("negative_effects.moving_speed_mps", "float", 0.5, "Moving threshold", "A GT object is moving when its speed is at least "
       "this; boxes without a velocity label are 'unknown'.", min=0.0, max=50.0, unit="m/s"),
    _s("negative_effects.sector_mode", "enum", "manifest", "Sector definition", "manifest = the run's metric FOV sectors "
       "(fov_metric_ranges_deg; one sector 'all' when it declares none); quadrant = front / left / rear / right by azimuth; "
       "none = one sector.", choices=["manifest", "quadrant", "none"]),
    _s("negative_effects.min_n", "int", 30, "Minimum GT per cell", "A recall cell with fewer GT objects (object-frames) than this "
       "is shown as 'too few', never judged.", min=1, max=100000),
    _s("negative_effects.min_sequences", "int", 5, "Minimum sequences for an interval", "The bootstrap resamples whole "
       "sequences: a row gets an interval only when it occurs in at least this many sequences; with fewer common sequences no row "
       "does and the verdict cannot be 'pass'.", min=2, max=1000),
    _s("negative_effects.bootstrap_n", "int", 1000, "Bootstrap resamples", "Sequence resamples of the paired interval of the "
       "recall delta.", min=100, max=20000),
    _s("negative_effects.bootstrap_seed", "int", 12345, "Bootstrap seed", "Fixed seed: the same two runs give the same intervals.",
       min=0, max=2**31 - 1),
    _s("negative_effects.ci_level", "float", 0.95, "Interval level", "Confidence level of the paired bootstrap interval.",
       min=0.5, max=0.999),
    _s("negative_effects.margin", "float", 0.02, "Margin", "A recall row is worse only when the whole interval is below minus this "
       "(a recall difference as a fraction: 0.02 = 2 percentage points), better when it is above plus this.", min=0.0, max=0.5),
    _s("negative_effects.control_min_frames", "int", 3, "Control rule: frames detected in A", "A control-set GT track counts as lost in B "
       "when A detects it in at least this many frames (within the range cap) and B in none.", min=1, max=1000),
    _s("negative_effects.control_keep_share", "float", 0.5, "Control rule: share of A's detections B must keep", "A control-set GT "
       "track counts as degraded (fails the rule) when B detects it in fewer than this share of the frames A detects it in "
       "(within the range cap); 0 switches the check off.", min=0.0, max=1.0),
    _s("negative_effects.later_frames", "int", 5, "Control rule: frames later", "A control-set GT track counts as detected too late "
       "when B detects it first more than this many frames after A.", min=0, max=1000),
    _s("negative_effects.control_max_range_m", "float", 80.0, "Control rule: range cap", "The control rule looks at GT objects within "
       "this range only.", min=1.0, max=1000.0, unit="m"),
    _s("negative_effects.max_dropped_share", "float", 0.2, "Largest share of dropped frames", "More than this share of the frames of "
       "both runs missing in the other run (not common) makes the verdict inconclusive.", min=0.0, max=1.0),
    _s("negative_effects.corridor_half_width_m", "float", 2.0, "In-lane half width", "A GT track counts as in-lane (first "
       "detection priority group) when |y| is below this at its first appearance and it is ahead of the ego.", min=0.5, max=10.0, unit="m"),
    _s("negative_effects.max_list", "int", 500, "Rows in the lists", "Most new-miss / new-hit / late-track rows kept in the "
       "result (the counts are always complete).", min=10, max=100000),
    _s("negative_effects.fp_rel_tol", "float", 0.10, "False positives: relative tolerance", "A class is flagged 'more FP' when B has "
       "more than this share above A (and at least the minimum count more).", min=0.0, max=10.0),
    _s("negative_effects.fp_min_delta", "int", 5, "False positives: minimum increase", "Least number of extra FP (over the "
       "common frames) for the 'more FP' flag.", min=1, max=100000),
]
