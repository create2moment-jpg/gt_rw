"""UW constants per sub-loss: type constant c, task weight w_task, normalised post-UW weight w_bar.

The uncertainty-weighted loss (reference ``xtorch/src/xtorch/losses/multi_task/uncertainty_weighted_task_loss.py``)
computes per emitted sub-loss ``W * (L / (c * exp(2 s) + 1e-10) + s)`` with ``W = w_task * w_bar``
(``:196-200``), ``c = 1`` for classification and ``2`` for regression (``:35-38``) and
``w_bar = post_uw_weight / sum(post_uw_weight over the task's *registered* sub-losses)`` (``:280-306``).

Sources of the constants, in order of precedence (each result says which one was used):
1. ``training_meta.json`` next to the log (``post_uw_weights`` normalised or ``post_uw_raw`` + ``task_weights``,
   ``loss_types``);
2. the config profile (``gt`` / ``1v5r``), which rebuilds the registry of ``SD/task.py:833-913``;
3. derived from the logged columns (``weighted_loss - weighted_loss_no_reg = W s``);
4. name rules (type) / ``1 / n_emitted`` (weight), marked as heuristic.
"""
from __future__ import annotations

import re

CLASSIFICATION, REGRESSION = "classification", "regression"
TYPE_C = {CLASSIFICATION: 1.0, REGRESSION: 2.0}

# Sparse-detection task id in the release/GT configs (inference: SD/task.py uses BOX_3D_RELEASE_TASK_ID
# = "multiviewbox3d_embd", xtorch_common/src/xtorch_common/datasets/alliance/factory.py:65).
SD_TASK_ID = "multiviewbox3d_embd"

_RADAR = (("radar_head_objectness_loss", CLASSIFICATION), ("radar_head_class_loss", CLASSIFICATION),
          ("radar_head_delta_center_xy_loss", REGRESSION), ("radar_head_delta_front_xy_loss", REGRESSION),
          ("radar_head_z_center_loss", REGRESSION), ("radar_head_width_loss", REGRESSION),
          ("radar_head_height_loss", REGRESSION))
_CAMERA = (("class_loss", CLASSIFICATION), ("bbox_l1_loss", REGRESSION), ("bbox_giou_loss", REGRESSION),
           ("centerness_loss", CLASSIFICATION), ("center_loss", REGRESSION))
_FUSION = (("loss_cls", CLASSIFICATION), ("loss_bbox", REGRESSION), ("loss_proj", REGRESSION),
           ("dn_loss_cls", CLASSIFICATION), ("dn_loss_bbox", REGRESSION))


def sd_registry(num_layers: int = 4, fusion_w: float = 1.5, num_camera_heads: int = 0,
                camera_w: float = 0.5) -> dict[str, tuple[str, float]]:
    """Registered SD sub-losses {name: (type, post_uw_weight)}, mirroring SD/task.py:833-913.

    The radar head sub-losses are always registered (``:900-911``), even when the radar head is off.
    """
    reg: dict[str, tuple[str, float]] = {}
    for layer in range(num_layers):
        for n, t in _FUSION:
            reg[f"d{layer}_{n}"] = (t, fusion_w)
    for k in range(num_camera_heads):
        for n, t in _CAMERA:
            reg[f"camera_head_{k}_{n}"] = (t, camera_w)
    for n, t in _RADAR:
        reg[n] = (t, 1.0)
    return reg


# Config profiles. Values cited in docs/research/loss_balancing_study.md section 2.
PROFILES: dict[str, dict] = {
    "gt": {
        "label": "GT (sparse_detection_temporal_ground_truth)",
        "sd": {"task_weight": 1.0, "num_layers": 4, "fusion_w": 1.5, "num_camera_heads": 0, "camera_w": 0.5},
        "other_tasks": {},
        "trainer": {"gradient_clip_val": 1.0, "learning_rate": 1e-3, "weight_decay": 0.01, "log_every_n_steps": 250,
                    "expected_warmup_frac": 0.15, "min_lr_ratio": 0.001, "max_epochs": 8,
                    "warmup_source": "int(0.15 * release epoch length) (F-04)"},
        "refs": ["GT/model.py:374-379", "RT/:1568,1593-1611", "SD/task.py:833-913"],
    },
    "1v5r": {
        "label": "1v5r (release_temporal_1v5r: SD + occupancy)",
        "sd": {"task_weight": 42.0, "num_layers": 4, "fusion_w": 1.5, "num_camera_heads": 1, "camera_w": 0.5},
        # Occupancy sub-loss registry comes from the occupancy config (occupancy/task.py:472-478); the
        # post-UW weights there are not reproduced here: equal weights over the emitted ones (assumption).
        "other_tasks": {"occupancy": {"task_weight": 12.2}},
        "trainer": {"gradient_clip_val": 1.0, "learning_rate": 1e-3, "weight_decay": 0.01, "log_every_n_steps": 1000,
                    "expected_warmup_frac": 0.15, "min_lr_ratio": 0.001, "max_epochs": 8,
                    "warmup_source": "int(0.15 * own epoch length) (R1 builds its own schedule)"},
        "refs": ["R1/:349,382,461-521", "SD/task.py:833-913"],
    },
}

_SD_NAME = re.compile(r"^(d\d+_(dn_)?loss_(cls|bbox|proj)|camera_head_\d+_\w+|radar_head_\w+)$")
_CLS_HINT = re.compile(r"(cls|class|objectness|centerness|semantic|visibility|focal|bce|_ce\b|^ce_|entropy)")


def is_sd_name(name: str) -> bool:
    return bool(_SD_NAME.match(name))


def guess_type(name: str) -> str:
    """Name rule (heuristic): classification-like names -> c = 1, everything else -> regression (c = 2)."""
    return CLASSIFICATION if _CLS_HINT.search(name.lower()) else REGRESSION


def detect_profile(sublosses: dict[str, tuple[str, str]], meta: dict | None = None) -> str:
    """'1v5r' if camera/radar-head sub-losses or a second task (occupancy) are emitted, else 'gt'."""
    if meta and meta.get("profile") in PROFILES:
        return meta["profile"]
    tasks = {t for t, _ in sublosses.values()}
    names = [n for _, n in sublosses.values()]
    if any(n.startswith(("camera_head_", "radar_head_")) for n in names) or any("occ" in t for t in tasks):
        return "1v5r"
    return "gt"


def resolve_constants(sublosses: dict[str, tuple[str, str]], profile: str = "auto", meta: dict | None = None,
                      derived: dict[str, dict] | None = None) -> dict:
    """Constants for every emitted sub-loss id ``task/name``.

    ``derived``: {sid: {"W": float, "c": float}} measured from the logs (``analysis.derive_constants``); used
    when neither meta nor profile defines a value, and reported for the constants check.
    Returns {"profile": name, "label", "per": {sid: {...}}, "tasks": {task: {...}}, "trainer": {...}}.
    """
    meta = meta or {}
    derived = derived or {}
    prof_name = detect_profile(sublosses, meta) if profile in (None, "", "auto") else profile
    if prof_name not in PROFILES:
        prof_name = "gt"
    prof = PROFILES[prof_name]
    meta_types = meta.get("loss_types") or {}
    meta_wbar = meta.get("post_uw_weights") or {}
    meta_tw = meta.get("task_weights") or {}

    by_task: dict[str, list[str]] = {}
    for sid, (task, _name) in sublosses.items():
        by_task.setdefault(task, []).append(sid)

    per: dict[str, dict] = {}
    tasks: dict[str, dict] = {}
    for task, sids in sorted(by_task.items()):
        names = {sid: sublosses[sid][1] for sid in sids}
        sd_like = all(is_sd_name(n) for n in names.values()) or task == SD_TASK_ID
        registry: dict[str, tuple[str, float]] = {}
        if sd_like:
            p = prof["sd"]
            registry = sd_registry(p["num_layers"], p["fusion_w"], p["num_camera_heads"], p["camera_w"])
            tw, tw_src = p["task_weight"], f"profile {prof_name}"
        else:
            other = prof["other_tasks"].get(task) or next(
                (v for k, v in prof["other_tasks"].items() if k in task), None)
            tw, tw_src = (other["task_weight"], f"profile {prof_name}") if other else (1.0, "default 1.0")
        if task in meta_tw:
            tw, tw_src = float(meta_tw[task]), "meta"
        reg_sum = sum(w for _, w in registry.values())
        emitted_mass = 0.0
        for sid in sids:
            name = names[sid]
            row: dict = {"task": task, "name": name}
            # type constant c
            if sid in meta_types:
                row["type"], row["c_source"] = meta_types[sid], "meta"
            elif name in registry:
                row["type"], row["c_source"] = registry[name][0], "SD/task.py:833-913"
            else:
                row["type"], row["c_source"] = guess_type(name), "name rule (heuristic)"
            row["c"] = TYPE_C.get(row["type"], 2.0)
            # normalised post-UW weight
            if sid in meta_wbar:
                row["w_bar"], row["w_bar_source"] = float(meta_wbar[sid]), "meta"
            elif name in registry and reg_sum > 0:
                row["w_bar"], row["w_bar_source"] = registry[name][1] / reg_sum, f"profile {prof_name} registry"
            else:
                row["w_bar"], row["w_bar_source"] = 1.0 / len(sids), "1/n emitted (assumption)"
            row["w_task"], row["w_task_source"] = tw, tw_src
            row["W"] = row["w_task"] * row["w_bar"]
            row["W_source"] = f"{row['w_task_source']} x {row['w_bar_source']}"
            d = derived.get(sid) or {}
            if d.get("W") is not None:
                row["W_derived"] = d["W"]
            if d.get("c") is not None:
                row["c_derived"] = d["c"]
            # fall back to the logs when only heuristics are available
            if row["w_bar_source"].startswith("1/n") and row["w_task_source"].startswith("default") and d.get("W"):
                row["W"], row["W_source"] = d["W"], "derived from logs (weighted - no_reg = W s)"
            if row["c_source"].startswith("name rule") and d.get("c") in (1.0, 2.0):
                row["c"], row["c_source"] = d["c"], "derived from logs"
                row["type"] = CLASSIFICATION if d["c"] == 1.0 else REGRESSION
            emitted_mass += row["w_bar"]
            per[sid] = row
        tasks[task] = {"task_weight": tw, "task_weight_source": tw_src, "sd_like": sd_like,
                       "registered": len(registry) or None, "registered_weight_sum": reg_sum or None,
                       "emitted": len(sids), "emitted_w_bar_mass": emitted_mass}
    trainer = dict(prof["trainer"])
    trainer.update({k: v for k, v in (meta.get("trainer") or {}).items() if v is not None})
    return {"profile": prof_name, "label": prof["label"], "refs": prof["refs"], "per": per, "tasks": tasks,
            "trainer": trainer}
