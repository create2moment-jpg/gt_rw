"""The table of "why": every limit, every cause with its place in the order and the sentence "what to look at next", in ONE readable place.

Nothing here comes from looking at data. The limits follow the sensors of the 1v5r model (a front camera and five radars; the lidar is only a
reference, never an input of the model) and the traffic. Change a value here, or give a TOML file with ``--limits FILE`` (no code change)::

    [limits]
    appear_s = 1.5
    radar_min_points = 4

    [class.Pedestrian]
    doubt_range_m = 12

The order of the causes is the order of the checks: the first check that fits decides, so every missed object (every false box) gets exactly
one cause. The same table is printed in ``docs/WHY.md`` (a test keeps them equal).
"""

from __future__ import annotations

import tomllib
from dataclasses import dataclass
from pathlib import Path

from sensor_state.core.errors import UsageError

# ---- limits (every one can be set with --limits)
LIMITS: dict[str, float] = {
    "radar_min_points": 3,     # radar points in the box (as counted or moved with the object) that count as "the radar sees it"; fewer: hardly any
    "camera_range_m": 100.0,   # beyond this the front camera is taken as not seeing the object (it sees well to about 40 m and little beyond 100 m)
    "blink_max_frames": 1,     # a label whose track has at most this many frames, not at the start or end of the recording: "exists only for a moment"
    "appear_s": 1.0,           # the first seconds of a track: the model needs time to pick an object up
    "start_s": 1.0,            # the first seconds of a recording: no memory yet
    "lost_window_s": 10.0,     # the same track found this long ago or less counts as "lost"; older: not counted as lost
    "class_m": 2.0,            # a box of ANOTHER class this close to a missed object: "wrong class"
    "place_m": 4.0,            # a box of the SAME class this close (but not matched): "wrong place"
    "duplicate_m": 1.5,        # a false box this close to a found box of the same class: "duplicate"
    "neighbour_m": 2.0,        # a false box this close to a label of another class: "neighbour of another class"
    "ghost_window_s": 3.0,     # the same model track was right this long ago or less: "ghost"
    "ghost_speed_m_s": 60.0,   # a ghost must lie within this speed times the time passed (plus place_m) of where its track was right: a model track number is not unique over a recording
    "label_range_m": 100.0,    # false boxes farther than this are outside the labelled range (labels and the evaluation stop there)
    "box_points_min": 3,       # lidar or radar points in a predicted box that show "something real is there" (only when the boxes carry points)
    "examples": 5,
}

# ---- the cameras the model reads (names as in the dataset); "all" for a model that reads every camera (the offline model)
DEFAULT_MODEL_CAMERAS: tuple[str, ...] = ("fc1",)
ALL_CAMERAS = "all"

# ---- facts per class: plausible size of a label box and the range in which "no lidar and no radar point at all" is suspicious
# keys: length_min, length_max, width_min, width_max (m), doubt_range_m. A class that is not listed gets no size check and DEFAULT_DOUBT_M.
CLASS_FACTS: dict[str, dict[str, float]] = {
    "PassengerCar": {"length_min": 2.5, "length_max": 6.5, "width_min": 1.4, "width_max": 2.5, "doubt_range_m": 40},
    "LargeVehicle": {"length_min": 4.0, "length_max": 25.0, "width_min": 1.8, "width_max": 3.2, "doubt_range_m": 40},
    "Truck": {"length_min": 4.0, "length_max": 25.0, "width_min": 1.8, "width_max": 3.2, "doubt_range_m": 40},
    "Bus": {"length_min": 6.0, "length_max": 25.0, "width_min": 2.0, "width_max": 3.2, "doubt_range_m": 40},
    "Motorcycle": {"length_min": 1.2, "length_max": 3.0, "width_min": 0.4, "width_max": 1.4, "doubt_range_m": 25},
    "Bicycle": {"length_min": 1.0, "length_max": 2.6, "width_min": 0.3, "width_max": 1.3, "doubt_range_m": 25},
    "Cyclist": {"length_min": 1.0, "length_max": 2.6, "width_min": 0.3, "width_max": 1.3, "doubt_range_m": 25},
    "Pedestrian": {"length_min": 0.2, "length_max": 1.3, "width_min": 0.2, "width_max": 1.3, "doubt_range_m": 15},
}
DEFAULT_DOUBT_M = 20.0

# ---- who has to act: the four owners of a fix, and "cannot be said"
AREAS: dict[str, tuple[str, str]] = {
    "label": ("Label", "the ground truth may be wrong or missing"),
    "sensor": ("Data / sensor", "the model had nothing (or too little) to see"),
    "model": ("Model", "the model had input and did not use it well"),
    "tracking": ("Tracking", "time: picking an object up, keeping it, letting it go"),
    "unknown": ("Cannot be said", "facts that are needed are missing"),
}
# ---- the four coarse groups of the metrics view ("Why missed"); each cause belongs to one
COARSE: dict[str, str] = {"score": "score too low", "class": "wrong class", "position": "too far off", "nothing": "nothing near"}


@dataclass(frozen=True)
class Cause:
    id: str
    kind: str       # misses | false
    area: str       # key of AREAS
    coarse: str     # key of COARSE (misses only; '' for false boxes)
    title: str
    rule: str       # the check, in plain words
    next: str       # one sentence, worded as a suggestion


# The ORDER of this list is the order of the checks (the first that fits decides). "Step" is the position inside the kind.
CAUSES: tuple[Cause, ...] = (
    # ------------------------------------------------------------------------------------------------------------ missed objects
    Cause("label_doubtful", "misses", "label", "nothing", "label doubtful",
          "No lidar and no radar point in the box although the object is close and not hidden from the camera; or the box has an implausible size for its class; "
          "or the label exists only for one frame in the middle of a recording. A hint, never a proof.",
          "Maybe look at these labels by eye first (label review): the ground truth may be wrong, not the model."),
    Cause("just_appeared", "misses", "tracking", "nothing", "just appeared",
          "In the first seconds of its track, or in the first seconds of the recording: the model needs time (and memory) to pick an object up.",
          "Maybe accept it, or look at the warm-up of the temporal model; keep the first seconds of recordings out of release numbers."),
    Cause("score_low", "misses", "model", "score", "seen, score too low",
          "A box of the right class is close enough (the match rule) but its score is under the limit.",
          "Maybe score calibration: a limit per class or per distance, or loss balance."),
    Cause("wrong_class", "misses", "model", "class", "seen, wrong class",
          "No box of the right class, but a box of another class (at the score limit) within the class distance that is itself not a correct find of another object. A box that found its own object does not count.",
          "Maybe more data of this kind, or look at the class loss: the object is found, but named wrongly."),
    Cause("merged_with_neighbour", "misses", "model", "position", "merged with the neighbour",
          "A box of the right class lies within the wider distance, and that nearest box already belongs to another object.",
          "Maybe more dense scenes in the training data, or look at duplicate suppression and the number of queries."),
    Cause("wrong_place_along", "misses", "model", "position", "wrong place, along the line of sight",
          "A box of the right class lies within the wider distance, not matched to any label, and mostly off along the line of sight (depth).",
          "Maybe look at range estimation: radar range as input, or more far-range examples."),
    Cause("wrong_place_across", "misses", "model", "position", "wrong place, across the line of sight",
          "A box of the right class lies within the wider distance, not matched to any label, and mostly off across the line of sight (sideways).",
          "Maybe check the ego motion and the calibration; sideways errors are rarely a depth problem."),
    Cause("outside_camera", "misses", "sensor", "nothing", "outside the camera, too little radar",
          "Not in the front camera's view (or beyond its range) and the radar has fewer points than the minimum. The model had too little input. Only asked when no box of the model is near it, and not when the same track was found a moment ago.",
          "Maybe a sensor limit: accept it for this sensor set, or ask whether another sensor set (side cameras, more radar coverage) would be worth it."),
    Cause("hidden_from_camera", "misses", "sensor", "nothing", "hidden from the camera, no radar",
          "Hidden behind other traffic for the camera and the radar has fewer points than the minimum. The model had too little input. Only asked when no box of the model is near it, and not when the same track was found a moment ago.",
          "Maybe a sensor limit: accept it, or check whether more radar points or a longer memory could bridge it."),
    Cause("lost_hidden", "misses", "tracking", "nothing", "lost while hidden",
          "The same track was found a moment ago; now neither the camera nor the radar has it.",
          "Maybe tracking memory: keep a track through a short occlusion, with ego motion in memory."),
    Cause("lost_in_view", "misses", "tracking", "nothing", "lost while visible",
          "The same track was found a moment ago; now the camera or the radar still sees it, and there is no box.",
          "Maybe tracking memory or association: the track was dropped although the input still shows it."),
    Cause("lost_unknown_view", "misses", "tracking", "nothing", "lost, view not known",
          "The same track was found a moment ago; whether the sensors still see it is not known.",
          "Maybe tracking memory; build the camera and radar facts to tell hidden from visible."),
    Cause("never_found_camera", "misses", "model", "nothing", "never found, camera sees it",
          "No box near it; the camera sees it and the radar has too few points.",
          "Maybe more data of this kind: an object the image shows but the model does not pick up."),
    Cause("never_found_radar", "misses", "model", "nothing", "never found, only radar sees it",
          "No box near it; the camera does not see it but the radar has points.",
          "Maybe radar-only evidence is not used enough: more data of this kind, or radar queries."),
    Cause("never_found_both", "misses", "model", "nothing", "never found, camera and radar see it",
          "No box near it; the camera sees it and the radar has points.",
          "Maybe more data of this kind, or the loss and the matching in training: the input is there, the model ignores it."),
    Cause("unknown_inputs", "misses", "unknown", "nothing", "cannot be said",
          "No box near it, and the camera view or the radar points of this object are not known.",
          "Build the camera and radar facts for these recordings, then ask again."),
    # ------------------------------------------------------------------------------------------------------------ false boxes
    Cause("duplicate", "false", "model", "", "duplicate of a found object",
          "A second box of the same class very close to a box that found an object.",
          "Maybe duplicate removal: non-maximum suppression, or merging of queries."),
    Cause("neighbour_other_class", "false", "model", "", "box of another class on a labelled object",
          "A box close to a label of another class (the object is there, the class is wrong); a label that was itself found does not count.",
          "Maybe class confusion: more data of this kind, or look at the class loss."),
    Cause("outside_labelled_area", "false", "label", "", "outside the labelled range",
          "Farther than the range in which labels exist. A false box here is a property of the measurement, not of the model.",
          "Maybe cut the evaluation at the labelled range; no training change."),
    Cause("wrong_place", "false", "model", "", "box beside a missed object (wrong place)",
          "A box of the same class within the wider distance of a label of this frame that was missed: the model saw the object, but put the box too far off, so it counts twice (a miss and a false box).",
          "Maybe look at the position of the box: range estimation and calibration; fixing it turns a miss and a false box into one find."),
    Cause("ghost", "false", "tracking", "", "ghost of a track that was right",
          "The same model track number was matched to a label of the same class a moment ago, and this box lies where that object could have moved to in the time passed; now nothing is labelled there (the object left or is hidden). A track number is not unique over a recording, so class and distance are checked.",
          "Maybe tracking memory: let a track end sooner when the input shows nothing."),
    Cause("real_unlabelled", "false", "label", "", "on something real without a label",
          "Lidar or radar points lie inside the box, and no label is there (needs points in the predicted box).",
          "Maybe label review: a real object may be missing in the ground truth."),
    Cause("flicker", "false", "model", "", "single-frame flicker",
          "The model track of this box has one stored frame only (counted over all boxes the run stored for that track, not only those above the score limit).",
          "Maybe score calibration or a minimum track length."),
    Cause("nothing_there", "false", "model", "", "nothing there",
          "No lidar and no radar point inside the box and none of the checks above fits.",
          "Maybe score calibration, or more empty-background examples."),
    Cause("unexplained", "false", "unknown", "", "cannot be said (needs points in the box)",
          "None of the checks above fits, and the points inside the predicted boxes are not stored, so \"real\" or \"nothing there\" cannot be told.",
          "Store the lidar and radar points inside predicted boxes (the place is `box_points` in why_causes.py), then ask again."),
)
BY_ID: dict[str, Cause] = {c.id: c for c in CAUSES}
MISS_IDS = tuple(c.id for c in CAUSES if c.kind == "misses")
FALSE_IDS = tuple(c.id for c in CAUSES if c.kind == "false")


def catalogue() -> list[dict[str, object]]:
    """The causes as plain dictionaries, in the order of the checks, with the step inside their kind."""
    out: list[dict[str, object]] = []
    step: dict[str, int] = {}
    for c in CAUSES:
        step[c.kind] = step.get(c.kind, 0) + 1
        out.append({"id": c.id, "kind": c.kind, "step": step[c.kind], "title": c.title, "area": c.area, "coarse": c.coarse or None, "rule": c.rule, "next": c.next})
    return out


def load_cameras(path: str | None) -> tuple[str, ...] | None:
    """The cameras the model reads: a tuple of names, or None for "all" (a model that reads every camera). ``model_cameras`` in ``[limits]`` of the limits file
    (a name, a list of names or "all"); the default is the front camera."""
    if not path:
        return DEFAULT_MODEL_CAMERAS
    try:
        doc = tomllib.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, tomllib.TOMLDecodeError):
        return DEFAULT_MODEL_CAMERAS             # ``load`` names the problem
    v = doc.get("limits", {}).get("model_cameras", DEFAULT_MODEL_CAMERAS)
    names = [v] if isinstance(v, str) else list(v)
    if any(not isinstance(x, str) or not x for x in names) or not names:
        raise UsageError("--limits: model_cameras is a camera name, a list of names or \"all\"")
    return None if ALL_CAMERAS in names else tuple(names)


def load(path: str | None) -> tuple[dict[str, float], dict[str, dict[str, float]]]:
    """The limits and the facts per class, with the values of a TOML file put over the defaults."""
    limits = dict(LIMITS)
    classes = {k: dict(v) for k, v in CLASS_FACTS.items()}
    if not path:
        return limits, classes
    p = Path(path)
    if not p.is_file():
        raise UsageError(f"--limits: the file '{path}' does not exist")
    try:
        doc = tomllib.loads(p.read_text(encoding="utf-8"))
    except tomllib.TOMLDecodeError as exc:
        raise UsageError(f"--limits: '{path}' is not valid TOML: {exc}") from exc
    for key, val in doc.items():
        if key == "limits":
            for k, v in val.items():
                if k == "model_cameras":
                    continue                       # text, read by ``load_cameras``
                if k not in limits:
                    raise UsageError(f"--limits: unknown limit '{k}'; known: {', '.join(sorted(limits))}")
                if isinstance(v, bool) or not isinstance(v, int | float):
                    raise UsageError(f"--limits: '{k}' must be a number")
                limits[k] = float(v)
        elif key == "class":
            for name, facts in val.items():
                row = classes.setdefault(name, {})
                for k, v in facts.items():
                    if k not in ("length_min", "length_max", "width_min", "width_max", "doubt_range_m"):
                        raise UsageError(f"--limits: unknown class fact '{k}'")
                    if isinstance(v, bool) or not isinstance(v, int | float):
                        raise UsageError(f"--limits: [class.{name}] {k} must be a number")
                    row[k] = float(v)
        else:
            raise UsageError(f"--limits: unknown table [{key}]; known: limits, class")
    return limits, classes
