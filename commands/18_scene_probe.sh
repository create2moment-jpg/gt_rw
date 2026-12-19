#!/usr/bin/env sh
# NO checkpoint, NO GPU, no output bundle, model environment: what the reference's sequence-runner reader finds in a raw
# recording (gtdebug_capture.scene_source --probe): cameras, radars, lidars, the odometry source, the number of frames and
# the raw radar field names / dtypes of the first frames (which fields MI-T-01 could show beside the model's). Run it on a
# new recording before 25_eval_capture.sh EVAL_DATA=scene. Prints one line "GTDEBUG_SCENE_PROBE {json}"; exit 1 when
# a scene cannot be read (the line says why: e.g. "data_formats (xflow-data-formats) is not installed ...").
#   EVAL_SCENE        required: ABSOLUTE path of one .scene file, or of a YAML scene list
#   EVAL_SCENE_ROOT, EVAL_SCENE_START, EVAL_SCENE_EVERY_N, EVAL_SYSCAL, EVAL_ODOM_SOURCE, EVAL_RADAR_SOURCE,
#   EVAL_MOCK_CALSTORAGE, EVAL_CAMERA_TIMESYNC, EVAL_CAMERA_CONTEXT   as in 25_eval_capture.sh
#   PROBE_FRAMES      frames whose radar keys are listed (default 1)
#   PROBE_STREAMS=1   (or --streams) also list EVERY stream of the scene: destination, file, size, and for .recbin files the
#                     CAN / FlexRay message types, ids (hex), counts, rates and payload samples (is there a vehicle-bus
#                     AEB / brake signal to compare with the surrogate AEB? No decoding: raw ids and bytes only)
#   PROBE_AROUND=T    (or --around T) with streams: T seconds from the first message; per message id, does the payload change
#                     within +-1 s of T (what changed when the AEB / the driver braked at T)
. "$(dirname "$0")/_common.sh"
while [ $# -gt 0 ]; do
  case "$1" in
    --streams) PROBE_STREAMS=1 ;;
    --around) shift; PROBE_AROUND="${1:-}" ;;
    *) echo "$(basename "$0"): unknown argument $1 (use --streams [--around <seconds>])" >&2; exit 2 ;;
  esac
  shift
done
use_model_python
need EVAL_SCENE
_ref="$(reference_path)"
if [ -z "$_ref" ]; then
  echo "$(basename "$0"): set the reference path (config/reference_project.local.toml or GTDEBUG_REFERENCE_PATH)" >&2
  exit 2
fi
_pp="${PYTHONPATH:-}"
for _s in xtorch_usecases/src xtorch/src xtorch_common/src xtorch_extensions/src xcontract/src xusecases/src \
          loomy/src loomy_usecases/src evil/src; do
  if [ -d "$_ref/$_s" ]; then _pp="${_pp:+$_pp:}$_ref/$_s"; fi
done
_pp="$_pp:$WS/adapters/capture"
set -- --probe --scene "$EVAL_SCENE" --probe-frames "${PROBE_FRAMES:-1}"
if [ -n "${EVAL_SCENE_ROOT:-}" ]; then set -- "$@" --scene_root "$EVAL_SCENE_ROOT"; fi
if [ -n "${EVAL_SCENE_START:-}" ]; then set -- "$@" --scene_start "$EVAL_SCENE_START"; fi
if [ -n "${EVAL_SCENE_EVERY_N:-}" ]; then set -- "$@" --scene_every_n "$EVAL_SCENE_EVERY_N"; fi
if [ -n "${EVAL_SYSCAL:-}" ]; then set -- "$@" --syscal "$EVAL_SYSCAL"; fi
if [ -n "${EVAL_ODOM_SOURCE:-}" ]; then set -- "$@" --odometry_source "$EVAL_ODOM_SOURCE"; fi
if [ -n "${EVAL_RADAR_SOURCE:-}" ]; then set -- "$@" --radar_source "$EVAL_RADAR_SOURCE"; fi
if [ "${PROBE_STREAMS:-0}" = "1" ]; then set -- "$@" --streams; fi
if [ -n "${PROBE_AROUND:-}" ]; then set -- "$@" --streams --around "$PROBE_AROUND"; fi
if [ "${EVAL_MOCK_CALSTORAGE:-0}" = "1" ]; then set -- "$@" --mock_calstorage; fi
if [ "${EVAL_CAMERA_TIMESYNC:-0}" = "1" ]; then set -- "$@" --camera_timesync; fi
if [ -n "${EVAL_CAMERA_CONTEXT:-}" ]; then set -- "$@" --camera_context "$EVAL_CAMERA_CONTEXT"; fi
PYTHONPATH="$_pp" GTDEBUG_REFERENCE_PATH="$_ref" PYTHONDONTWRITEBYTECODE=1 \
  "$GTVAL_PYTHON" -B -m gtdebug_capture.scene_source "$@"
