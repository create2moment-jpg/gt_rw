"""Optional surround view of a 1v5r capture: keep the four TV cameras in the data loader and save them as camera views.

Display only (``--surround-cameras``, off by default; scripts ``EVAL_SURROUND=1`` / ``SENSOR_SURROUND=1``). The 1v5r model
uses the FC1 camera and the radars; the reference configs drop the TV streams from the Loomy loader
(``sparse_detection_temporal_1v5r/model.py:215-219`` and ``_remove_topview_input_streams``, ``:406-413``). With the
option on, this module

1. re-adds the reference's own TV loader config after the config is built (:func:`apply`, model environment), and makes
   the TV streams OPTIONAL for every enabled task, so the loader keeps exactly the frames it keeps without the option;
2. takes the TV entries out of the batch BEFORE it is moved to the GPU and before the forward (:func:`split_tv`), so the
   model receives the batch it receives without the option, and puts them back for the camera export only
   (:func:`merge_tv`: ``cameras.py`` then writes ``tv_front|tv_left|tv_right|tv_rear`` like any other camera).

Everything that touches the reference is inside :func:`apply` (imports on demand). The rest is stdlib and unit-tested
(``tests/capture/test_surround.py``). With the option off nothing here runs and the bundle bytes are unchanged.
"""
from __future__ import annotations

import dataclasses
from collections.abc import Iterable, Mapping, MutableMapping
from typing import Any

from .cameras import SURROUND_TV_KEY

#: The added TV loader uses this PRIVATE batch key (not ``InputDataId.CAMERA_TV``): the data module's collate runs
#: ``ada_data_to_sparse_detection_converter`` (``modules/data.py:57-63``), which builds camera models, camera GT and the
#: camera visibility mask for every id of ``CameraOrder.camera_ordered_ids`` found in the batch (``data_converter.py:119``).
#: With the reference key the TV cameras would leak into ``batch["sparse_detection"]`` (explain matching, loss, snapshots).
#: A batch key the converter does not know leaves the task entries exactly as they are without the option.
TV_BATCH_KEY = SURROUND_TV_KEY
#: the loader tolerates this many corrupt samples before it raises (reference default 5, ``input.py:86``): a display-only
#: loader must not take a frame's labels with it (``multimodal_processor`` wraps all loaders in one try, ``:180-189``)
TV_LOADING_ERRORS_THRESHOLD = 1_000_000_000
TV_VIEWS = 4                      # front, left, right, rear (cameras.TV_VIEW_NAMES)
WARN_AFTER_FRAMES = 5             # frames without any TV image before the loud warning


class SurroundError(ValueError):
    """The option cannot be honoured (one clear line; the caller turns it into SystemExit)."""


def add_cli(p: Any) -> None:
    g = p.add_argument_group("surround cameras (features/model_capture.md, Surround view)")
    g.add_argument("--surround-cameras", "--surround_cameras", dest="surround_cameras", action="store_true",
                   help="1v5r: also load the 4 TV cameras and save them as camera views (display only: the model "
                        "input is unchanged, the TV entries are removed from the batch before the forward). Costs "
                        "4 images per frame (1536 px, 1152 px for trifocal); --image-max-px downscales the stored ones")


def enabled(args: Any) -> bool:
    return bool(getattr(args, "surround_cameras", False))


def check_args(args: Any, *, scene: bool) -> None:
    """Conflicts that are known before anything heavy is imported (raises :class:`SurroundError`)."""
    if not enabled(args):
        return
    if scene:
        raise SurroundError("--surround-cameras needs a Loomy dataset (the scene source has no TV streams in the loader)")
    if getattr(args, "images", None) is False:
        raise SurroundError("--surround-cameras saves camera images: remove --no-images")


def camera_options(args: Any, opts: Any) -> Any:
    """The camera options with images forced on (the default is off at --level minimal)."""
    if enabled(args) and not opts.enabled:
        return dataclasses.replace(opts, enabled=True)
    return opts


# ---------------------------------------------------------------------------------------------------------------
# batch seam (pure)
# ---------------------------------------------------------------------------------------------------------------


def is_tv_key(key: Any) -> bool:
    """Only the private surround key: a config that itself loads ``InputDataId.CAMERA_TV`` (ground-truth configs) uses it
    as a MODEL input, which must stay in the batch."""
    return key == TV_BATCH_KEY


def split_tv(batch: Any) -> dict[Any, Any]:
    """Remove the TV entries from ``batch`` in place and return them (empty dict: none in this batch).

    Called right after the loader yields the batch, before the host-to-device transfer: the 4 x 1536 x 1536 images then
    stay on the host and what the model sees is the batch it sees without the option."""
    if not isinstance(batch, MutableMapping):
        raise SurroundError(f"the batch is a {type(batch).__name__}, not a mutable mapping: cannot take the TV entries out")
    return {k: batch.pop(k) for k in [k for k in batch if is_tv_key(k)]}


def merge_tv(batch: Mapping[Any, Any], held: Mapping[Any, Any]) -> Mapping[Any, Any]:
    """The batch as the camera export sees it: ``batch`` plus the held TV entries (a new dict; ``batch`` is untouched)."""
    return {**batch, **held} if held else batch


def tv_view_ids(view_ids: Iterable[str]) -> list[str]:
    return [v for v in view_ids if str(v).startswith("tv_")]


@dataclasses.dataclass
class SurroundStats:
    """How many frames carried TV images (for the [summary] line, a bundle note and the 'no TV streams' warning)."""

    frames: int = 0
    with_tv: int = 0
    all_views: int = 0
    warned: bool = False
    label_seen: bool = False
    label_missing: int = 0

    def observe_label(self, has_label: bool) -> str | None:
        """Count one kept frame's label task entry. A frame without it AFTER labelled frames were seen has lost its GT
        (a failing display-only loader must not do that); returns a one-line warning the first time. A run whose frames
        never have labels (a no-GT dataset) is not flagged."""
        if has_label:
            self.label_seen = True
            return None
        if not self.label_seen:
            return None
        self.label_missing += 1
        if self.label_missing == 1:
            return ("WARNING surround: a kept frame has no label entry although earlier frames had one: the GT of that "
                    "frame is missing (a TV image failed to load?). Compare 'kept' / GT counts with a run without "
                    "--surround-cameras")
        return None

    def observe(self, view_ids: Iterable[str]) -> str | None:
        """Count one frame; returns the one-line warning the first time WARN_AFTER_FRAMES frames had no TV image."""
        n = len(set(tv_view_ids(view_ids)))
        self.frames += 1
        self.with_tv += n > 0
        self.all_views += n >= TV_VIEWS
        if self.with_tv == 0 and self.frames >= WARN_AFTER_FRAMES and not self.warned:
            self.warned = True
            return (f"WARNING surround: none of the first {self.frames} frames has a TV image: this dataset probably has "
                    "no TV streams (image_tv_*) or they are missing in these recordings; the bundle will have no tv_* "
                    "cameras. Stop the run and use a dataset with TV streams")
        return None

    def text(self) -> str:
        if not self.frames:
            return "surround: no frame was read"
        lost = f"; {self.label_missing} frame(s) WITHOUT a label entry (GT lost)" if self.label_missing else ""
        if not self.with_tv:
            return f"surround: NO TV image in any of {self.frames} frames (no tv_* cameras in the bundle){lost}"
        return (f"surround: TV images in {self.with_tv} of {self.frames} frames (all 4 views in {self.all_views}); "
                f"TV streams are optional, kept frames are those of a run without the option{lost}")


# ---------------------------------------------------------------------------------------------------------------
# config seam (model environment; imports the reference on demand)
# ---------------------------------------------------------------------------------------------------------------


def apply(config: Any) -> list[str]:
    """Re-add the TV loader stream and make it optional; returns bundle notes (raises :class:`SurroundError`).

    The stream configs come from the reference's own builder ``get_input_loader_configs`` (xtorch_common
    ``datasets/loomy/config/input.py:553``), the same call the parent configs make: ``CAMERA_TV_REDUCED_RES`` for a
    trifocal config (``release_temporal/model.py:561-570``), ``CAMERA_TV`` otherwise (``:950-956``). The loaders
    (``tv_loader_cfg`` / ``tv_reduced_res_loader_cfg``, ``input.py:66-103``) keep ``ignore_loading_errors_threshold_num=5``.

    Frame set: the Loomy frame acceptor requires every loader of a task unless the task lists its required inputs
    (``multimodal_dataset.py:1233-1281``, ``_is_loader_required_for_task`` ``:1069-1083``; ``required_input_data_ids`` is
    None for the 1v5r sparse-detection task, ``configs/task.py:35``). So the existing loader keys are written into
    ``required_input_data_ids`` before the TV loader is added: a frame without TV samples is then kept (the missing
    views come as the loader's ignore data, flagged invalid, which ``cameras.py`` skips), as without the option. The
    synchronisation policy lists the TV streams too (``policies``, ``:1292``) but its target stream and time windows do
    not depend on them and ``allow_incomplete_frames`` is True (``loomy/core/basic_elements/synchronization.py:93``).
    """
    from xcontract.data.definitions.inputs import CAMERA_FC1_TRIFOCAL_INPUT_IDS, InputDataId
    from xtorch_common.datasets.loomy.config.input import get_input_loader_configs

    ldc = getattr(config, "loomy_data_config", None)
    if ldc is None:
        raise SurroundError("this config has no loomy_data_config (not a Loomy config)")
    existing = list(ldc.input_stream_configs)
    keys = [c.batch_key for c in existing]
    if InputDataId.CAMERA_TV in keys:
        return ["surround: the config already loads the TV cameras (e.g. a ground-truth config); nothing added"]
    trifocal = any(k in CAMERA_FC1_TRIFOCAL_INPUT_IDS for k in keys)
    modality = InputDataId.CAMERA_TV_REDUCED_RES if trifocal else InputDataId.CAMERA_TV
    built = get_input_loader_configs(enabled_modalities=[modality], include_recording_metadata=False)
    if not built:
        raise SurroundError(f"the reference's loader builder returned no stream config for {modality}")
    # private key (see TV_BATCH_KEY) and a tolerant loader (see TV_LOADING_ERRORS_THRESHOLD); the loaders are dataclasses
    added = [dataclasses.replace(
        c, batch_key=TV_BATCH_KEY,
        data_loader_config=dataclasses.replace(c.data_loader_config,
                                               ignore_loading_errors_threshold_num=TV_LOADING_ERRORS_THRESHOLD))
        for c in built]

    frozen: list[str] = []
    explicit: list[str] = []
    # only tasks with task stream configs map to a loomy task id; the data module raises ValueError for a required list on
    # any other task (``data_module.py:383-393``)
    with_streams = set(getattr(ldc, "task_stream_configs", None) or {})
    for task_id, tc in config.multi_task_collection().enabled_task_to_config.items():
        if str(task_id) not in {str(t) for t in with_streams}:
            continue
        if getattr(tc, "required_input_data_ids", None) is None:
            tc.required_input_data_ids = list(keys)
            frozen.append(str(task_id))
        else:
            explicit.append(str(task_id))
    ldc.input_stream_configs = [*existing, *added]

    size = "reduced resolution 1152 px (trifocal config)" if trifocal else "1536 px"
    notes = [f"surround cameras: TV loader re-added from the reference builder ({modality.name}, 4 views, {size}) under the "
             f"private batch key {TV_BATCH_KEY!r} (the data converter and the model never see it; loading errors "
             "tolerated); display only: the TV entries are removed from the batch before the forward"]
    if frozen:
        notes.append("surround cameras: TV streams are OPTIONAL: required_input_data_ids of task(s) "
                     f"{frozen} fixed to the {len(keys)} loaders the config had, so the loader keeps the same frames as "
                     "without the option (frames without TV images are kept; check 'kept' in [summary] against a run "
                     "without --surround-cameras; unverified on real data until the target check, roadmap/BACKLOG.md)")
    if explicit:
        notes.append(f"surround cameras: task(s) {explicit} already list their required inputs; TV is not among them "
                     "(optional)")
    return notes
