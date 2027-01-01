"""What a source of result layers offers (docs/architecture/RESULT_LAYERS.md, section 8). A new source (a bundle, a remote store) implements
``ResultLayerProvider``; the route and the browser do not change. Stdlib only."""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable

VERSION = 1
MAX_LAYERS = 8                 # as many colours as the palette can tell apart
BOX_COLUMNS = ("key", "frame", "class", "score", "x", "y", "z", "l", "w", "h", "yaw", "track", "label", "supported")      # in the order they are read


@dataclass(frozen=True)
class LayerInfo:
    """One model result that covers a recording. ``score_floor``: the lowest score that was stored, a limit below it shows nothing new.
    ``release_score``: the limit the run was matched with, one number or one per class. ``model_key``: the same for every result of a model."""
    id: str
    run_id: str
    run_name: str
    model_key: str
    score_floor: float
    release_score: float | dict[str, float]
    distances: tuple[float, ...]
    limits: dict[str, Any]
    evaluated_frames: int
    synthetic: bool = False
    meta: dict[str, Any] = field(default_factory=dict)      # what is recorded about the model (``catalogue.meta_of``)
    family: str = ""            # the layer over time: stays when a run grows, differs for other limits; ``model_key`` is only for the look
    release_base: float = 0.0   # the limit of the classes ``release_score`` does not name
    judged: dict[str, Any] | None = None   # the range it was judged in: {all_m, by_class, grid?}; None = not known


@dataclass
class LayerRecording:
    """The boxes of one layer in columns (``BOX_COLUMNS`` and ``cluster``; metres, yaw in radians, axes of the car at the frame) and what the
    layer could see. ``frame`` and ``label`` are positions in the frames and labels of the recording, ``label`` -1 = no pair.

    Not counted, so neither found nor missed nor false: a box with ``supported`` 0 (outside the range or classes of the model, taken by an ignore
    region, or in a frame without labels), a label with ``label_supported`` 0 or ``ignore`` 1 and the box paired with it, and every label and box of a
    frame with ``evaluated`` 0. The supplier sets these from the stored results; the browser only applies them."""
    evaluated: list[int]
    label_supported: list[int]
    label_why: list[int] = field(default_factory=list)   # why not: 1 class or limits of the model, 2 in an ignore area, 3 outside the range it is judged in; 0 = supported
    boxes: dict[str, list[Any]] = field(default_factory=lambda: {c: [] for c in (*BOX_COLUMNS, "cluster")})


@dataclass
class Merged:
    """Every chosen layer of one recording on the same frames and labels (columns object_key, frame, class, track, ignore and the box: x, y, z, l, w,
    h, yaw, as in ``BOX_COLUMNS``). ``truncated``: later frames were left out (they count as not evaluated)."""
    frames: list[dict[str, Any]]
    labels: dict[str, list[Any]]
    layers: dict[str, LayerRecording]
    truncated: bool = False


@runtime_checkable
class ResultLayerProvider(Protocol):
    def layers(self, recording_key: str) -> tuple[str, list[LayerInfo]]:
        """(dataset version, layers that cover the recording, oldest model first)."""
        ...

    def models(self) -> list[tuple[str, str]]:
        """(model key, run name) of every model the source has, oldest first."""
        ...

    def recording(self, recording_key: str, layer_ids: Sequence[str], distance_m: float) -> Merged:
        """The boxes of the named layers, matched at ``distance_m``. An unknown id is ``NotFound``, a distance that a layer was not matched with
        a 409 that names the layer."""
        ...
