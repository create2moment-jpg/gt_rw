#!/usr/bin/env sh
# GPU, WITH checkpoint: evaluate a checkpoint on chosen data and look at it in the workbench. One capture of the
# model (no validation stages) on N sequences x M frames, written to artifacts/runs/<run id>, which the workbench
# lists right away: Detections, FP / FN Investigation, FP Backtrace, Sparse Internals, Queries, Tracking, ...
#   EVAL_CONFIG       config (default the 1v5r trifocal; *ground_truth* configs use GT_CHECKPOINT_PATH)
#   EVAL_CHECKPOINT_PATH  checkpoint (default TRIFOCAL_CHECKPOINT_PATH / GT_CHECKPOINT_PATH by config)
#   EVAL_DATA         remote (default, the config's dataset_basepath) | local (local_dataset_basepath or LOCAL_DATA_ROOT)
#                     | mirror (a local copy made by 16_mirror_split.sh: MIRROR_DIR, else the newest complete mirror
#                     for this config / split / SPLIT_SHA under MIRROR_ROOT, default artifacts/data_mirror)
#                     | scene (raw Cassandra .scene recordings read by the reference's sequence-runner reader: NO Loomy
#                     dataset, NO ground truth; decision 0005; settings below)
#   EVAL_SPLIT        split (default TEST; local test data: TINY_VAL; not used by scene)
#   EVAL_SEQUENCES    a number (the first N) or comma-separated names (default 1; scene: all scenes of EVAL_SCENE, or
#                     the first N / the named scene ids); EVAL_FRAMES frames each (default 20; -1 = no limit: every frame of
#                     each selected sequence, the run ends when the loader has left the last selected one; sizes and times
#                     grow with the recording length, so try a number first; not with EVAL_WORKERS>0)
#   EVAL_LEVEL        explain (default: everything the FP Backtrace needs; EVAL_DATA=scene: runs as detailed, no GT) | detailed | standard | minimal | full
#                     (scene: default detailed; explain needs ground truth for its matching / DN replays)
#   SPLIT_SHA         only recordings of these Loomy split SHAs (comma-separated; full or >= 7-char prefix)
#   EVAL_AEB_REPORT   1 (default) = after a successful capture print the surrogate AEB report of the run (same as
#                     `sh commands/57_aeb_report.sh <run id>`: AEB_PROFILE / AEB_EXPECT / AEB_GT / AEB_SIDECAR apply). No GPU, a
#                     seconds per run (about 11 s per 60 frames; EVAL_AEB_TIMEOUT_S, default 300, stops it); written to artifacts/aeb/, never into the run; a failure only prints one line (the exit code is
#                     the capture's); skipped without detections / ego motion. 0 = off. Not the review clips (EVAL_AEB_CLIPS below)
#   EVAL_SHUFFLE      none (default: the config's own order, today's behaviour) | recording (random recordings: EVAL_SEQUENCES=5
#                     = 5 random recordings of the seed, each read in order; with EVAL_PARALLEL the recordings are split across the
#                     shards, all with the same seed). Not for EVAL_DATA=scene
#                     With EVAL_DATA=scene and a YAML scene list: recording = random scenes of the list (--scene-shuffle-seed).
#   EVAL_SEED         whole number (0 .. 4294967295): the same seed gives the same recordings. With a shuffle and no seed one is
#                     drawn from the clock, printed and passed; both are written to manifest.source.sampling (with the shard)
#   EVAL_WORKERS      DataLoader workers (default 0; frames are kept in sequence order, needs EVAL_FRAMES)
#   EVAL_PARALLEL     batch size: sequences at once (default auto = the config's eval batch_size_val, e.g. 8; a
#                     number sets it; never more than the sequences asked for). Levels minimal..full run them in
#                     ONE model forward (one sequence per batch slot, as the reference evaluates); explain, patches
#                     and head inputs need one frame per forward, so they run that many captures side by side on
#                     their own share of the recordings (auto there: lowered to free GPU memory / RAM), merged
#                     into one bundle <run id>.
#   EVAL_BATCH_MODE   auto (default, as above) | model (refuse when the level cannot batch) | processes (always
#                     captures side by side)
#   EVAL_VRAM_PER_CAPTURE_MB / EVAL_RAM_PER_CAPTURE_MB   memory per capture for auto (default 3000 / 6000)
#   EVAL_HEAD_INPUTS  1 = also save the fusion-head inputs of every frame (artifacts/runs/<run id>/head_inputs/):
#                     27_head_replay.sh then re-runs only the head with changed settings (large: MBs per frame)
#   EVAL_REFERENCE_METRICS  1 = also run the reference's own DetectionMetric (nuScenes protocol, per FOV sector) on the
#                     captured frames: manifest.reference_metrics, shown in the Overview as "reference evaluator" next to
#                     the workbench's own numbers. Needs ground truth (not for EVAL_DATA=scene); one capture at a time
#                     and one frame per forward: --reference-metrics is a batch blocker (run_capture.batch_blockers), the
#                     evaluator is fed the whole forward batch, which with several slots would include frames not kept
#   EVAL_PROFILE      off | L0 (| L1 | L2, measured as L0 for now): host-side timing + an automatic report in <bundle>/profile/
#                     (report.html, report.md, summary.json). Empty (default) = env GTDEBUG_PROFILE / the setting perf.mode / off
#   EVAL_IDLE_STOP_BATCHES  stop reading data after this many batches in a row without a kept frame, once every selected
#                     recording was read and none is running in a batch slot (default 64; 0 = off; frames with batch 1). Ends the
#                     run when a selected recording is shorter than EVAL_FRAMES (frames dropped from it) instead of reading the
#                     rest of the split for nothing; a bundle note says so. Pieces of a selected recording that come later in the
#                     loader order than this window are not read: raise it, or use 0
#   EVAL_RADAR_FRAMES radar scans per sensor the model's voxelizer keeps, an integer 1..12 (default: empty = the model's
#                     own value, 6 = training). Passes --radar-frames-per-sensor (decision 0008: the voxelizer's instance
#                     attribute is set in process, the reference is not changed). K>6 is outside training; K<6 is a
#                     sensitivity probe; a K above the scans left after the latency cut changes nothing. The run is a
#                     what-if, not a reproduction: the value is recorded in manifest source.radar_accumulation. Not for
#                     a head-only re-run (27_head_replay.sh: the encoders do not run there)
#   EVAL_RADAR_FILTER experimental: drop radar points before the model sees them (decision 0012). Rules
#                     'FIELD OP NUMBER & ... ; ...' (a point is dropped when any rule matches), e.g.
#                     'is_static == 1 & z < -0.3 ; rcs < -20', or presets static_below_ground | static_weak | static_side |
#                     old_scans. Fields: x y z radial_velocity_over_ground rcs delta_t device_role device_model, derived
#                     range_m azimuth_deg abs_vr_og is_static scan_age, abs(FIELD). Passes --radar-point-filter; recorded
#                     with the dropped counts in manifest source.radar_point_filter. A what-if, not a reproduction
#   EVAL_POINTS       1 = also store the lidar / radar point clouds (Sensor Player: queries and detections on the
#                     real points; larger bundle, lidar capped by EVAL_MAX_LIDAR_POINTS, default 120000)
#   EVAL_SURROUND     1 = 360 degree view (1v5r): also load the 4 surround (TV) cameras and save them as camera views tv_front /
#                     tv_left / tv_right / tv_rear next to FC1 (Detections tab: layout "surround"). Display only: the TV entries
#                     are taken out of the batch before the forward, the model input is unchanged; the TV streams are optional,
#                     so the kept frames are those of a run without it (compare 'kept' in [summary]). Costs 4 more images per
#                     frame (1536 px, trifocal 1152 px; more host RAM and time; EVAL_FRAMES small first); a dataset without TV
#                     streams gives no tv_* cameras and a WARNING after 5 frames. Not for EVAL_DATA=scene. features/model_capture.md
#   EVAL_PATCHES      1 = feature patches (camera crops, lidar / radar windows, feature-map patches at the sample
#                     points of the selected slots: FP Backtrace "What it saw", Sampling Microscope)
# EVAL_DATA=scene (run the model on a raw recording; check what the reader finds first: 18_scene_probe.sh):
#   EVAL_SCENE        required: ABSOLUTE path of one .scene file, or of a YAML scene list (scene id -> start_frame_id /
#                     num_frames / every_n_frames, the sequence runner's format)
#   EVAL_SCENE_ROOT   YAML only: absolute folder the scene ids are resolved in (default: the YAML's parent's parent; our own default, the reference derives it from the configured scene_file)
#   EVAL_SCENE_START / EVAL_SCENE_EVERY_N   reader window (start_frame_id, every_n_frames)
#   EVAL_SYSCAL       absolute path of the syscal JSON (camera calibration; without it the recbin calibration is used)
#   EVAL_ODOM_SOURCE  auto | autobox | imu_gt_trajectory | flexray | getk (CAS recordings: getk)
#   EVAL_RADAR_SOURCE hdf5 (default, recordings from 2024-12-03) | getk (CAS recordings)
#   EVAL_MOCK_CALSTORAGE=1  calibration from the syscal JSON instead of CalStorage (CAS recordings)
#   EVAL_CAMERA_TIMESYNC=1  correct camera timestamps with the radar PTP sync messages (CAS CL061)
#   EVAL_CAMERA_CONTEXT     A (default) | B | none
#   EVAL_RADAR_DEBUG  MI-T-01: store the raw radar fields the model does not use (s0.radar.debug; turns EVAL_POINTS on; the
#                     model input is unchanged). Default auto (= 1): every numeric radar field; 0 = off; or a comma-separated
#                     field list. About 1.8 MB per frame (the script prints an estimate). With EVAL_AEB_CLIPS=1 the default
#                     is OFF (the overnight capture would hold point clouds as Python lists in the recorder ring: about
#                     14-34 MB per frame); an explicit EVAL_RADAR_DEBUG=1|auto|list turns it on there, with a warning, and the
#                     recorder then keeps point clouds and debug fields only inside its windows.
#                   Always one capture at a time (EVAL_PARALLEL=1, EVAL_WORKERS=0: the reference reader needs that).
# AEB review clips (commands/58_aeb_overnight.sh sets these; ADR 0007 addendum, features/aeb_simulator.md):
#   EVAL_AEB_CLIPS    1 = flight recorder with the aeb_activation trigger: the surrogate AEB runs online on the detections and the ego
#                     motion; the camera images are kept only around an activation (EVAL_AEB_PRE_S / EVAL_AEB_POST_S seconds before /
#                     after, default 4.0 / 1.5) at low resolution (EVAL_AEB_IMAGE_PX 480, EVAL_AEB_JPEG_Q 60); detections and ego motion
#                     of EVERY frame stay (background level standard). The level defaults to standard instead of explain / detailed.
#   EVAL_AEB_STAGE    fcw (default, a wide net) | partial | full: stage that opens a window
#   EVAL_AEB_FPS      frame rate for the ring buffer size (default 15)
#   EVAL_AEB_PROFILE  AEB profile of the trigger (default: default)
. "$(dirname "$0")/_common.sh"
use_model_python
CONFIG="${EVAL_CONFIG:-sparse_detection_temporal_1v5r_loomy_trifocal}"
case "$CONFIG" in
  *ground_truth*) CK="${EVAL_CHECKPOINT_PATH:-${GT_CHECKPOINT_PATH:-}}" ;;
  *) CK="${EVAL_CHECKPOINT_PATH:-${TRIFOCAL_CHECKPOINT_PATH:-}}" ;;
esac
if [ -z "$CK" ]; then
  echo "$(basename "$0"): set EVAL_CHECKPOINT_PATH (or TRIFOCAL_CHECKPOINT_PATH / GT_CHECKPOINT_PATH) in commands/env.local.sh" >&2
  exit 2
fi
RUN_ID="${EVAL_RUN_ID:-eval_$(date +%Y_%m_%d_%H%M%S)}"
if [ "${EVAL_DATA:-remote}" = scene ]; then _seq="${EVAL_SEQUENCES-}"; else _seq="${EVAL_SEQUENCES:-1}"; fi
_level="${EVAL_LEVEL:-explain}"
if [ "${EVAL_AEB_CLIPS:-0}" = "1" ] && [ -z "${EVAL_LEVEL:-}" ]; then _level=standard; fi
if [ "${EVAL_DATA:-remote}" = scene ] && [ "$_level" = explain ]; then   # explain needs ground truth (matching, DN)
  echo "$(basename "$0"): level explain needs ground truth; a recording run uses detailed" >&2
  _level=detailed
fi
# EVAL_FRAMES=-1: no per-sequence frame limit: --max_frames is not passed (the capture reads each selected recording to its end);
# 0 stays 0 frames, other negatives are refused. The flag goes before "$@" so that a --max_frames of your own wins.
_mf=""
case "${EVAL_FRAMES:-20}" in
  -1) _frames_all=1
    if [ "${EVAL_WORKERS:-0}" != "0" ] && [ "${EVAL_DATA:-remote}" != scene ]; then
      echo "$(basename "$0"): EVAL_FRAMES=-1 (all frames) needs EVAL_WORKERS=0: with data workers a sequence only ends with" \
           "the loader, so the re-ordering buffer would overflow; set a frame number or EVAL_WORKERS=0" >&2
      exit 2
    fi
    echo "frames: no limit per sequence (EVAL_FRAMES=${EVAL_FRAMES}): all frames of each selected sequence" ;;
  -*|*[!0-9]*) echo "$(basename "$0"): EVAL_FRAMES must be a number >= 0 or -1 (all frames); got '${EVAL_FRAMES:-}'" >&2; exit 2 ;;
  *) _frames_all=0; _mf="${EVAL_FRAMES:-20}" ;;
esac
set -- --config_name "$CONFIG" --checkpoint "$CK" --level "$_level" --split "${EVAL_SPLIT:-TEST}" \
  ${_seq:+--sequences "$_seq"} ${_mf:+--max_frames "$_mf"} --run_id "$RUN_ID" "$@"
case "${EVAL_DATA:-remote}" in
  remote) set -- "$@" --overrides loomy_data_config.use_local_dataset=False ;;
  local) if [ -n "${LOCAL_DATA_ROOT:-}" ]; then set -- "$@" --data_root "$LOCAL_DATA_ROOT"; fi ;;
  mirror)  # 16_mirror_split.sh: --data_root / --dataset_name (/ local version) of the mirror, from its manifest
    if [ -n "${MIRROR_DIR:-}" ]; then
      _margs="$(PYTHONPATH="$WS/adapters/capture" "$GTVAL_PYTHON" -B -m gtdebug_capture.mirror \
        --capture-args "$MIRROR_DIR")" || exit 2
    else
      _margs="$(PYTHONPATH="$WS/adapters/capture" "$GTVAL_PYTHON" -B -m gtdebug_capture.mirror --capture-args-for \
        --config_name "$CONFIG" --split "${EVAL_SPLIT:-TEST}" ${SPLIT_SHA:+--split_sha "$SPLIT_SHA"} \
        ${MIRROR_ROOT:+--root "$MIRROR_ROOT"})" || exit 2
    fi
    # one option per line (a path with spaces stays one word; a trailing CR of a Windows python is dropped)
    _cr="$(printf '\r')"
    while IFS= read -r _a; do
      _a="${_a%"$_cr"}"
      if [ -n "$_a" ]; then set -- "$@" "$_a"; fi
    done <<MIRROR_ARGS
$_margs
MIRROR_ARGS
    echo "data: local mirror: $(printf '%s ' "$_margs" | tr '\n' ' ')" ;;
  scene)  # raw recording through the reference's sequence-runner reader (scene_source.py); no Loomy, no GT
    if [ -z "${EVAL_SCENE:-}" ]; then
      echo "$(basename "$0"): EVAL_DATA=scene needs EVAL_SCENE (absolute path of a .scene file or a YAML scene list)" >&2
      exit 2
    fi
    set -- "$@" --source scene --scene "$EVAL_SCENE"
    if [ -n "${EVAL_SCENE_ROOT:-}" ]; then set -- "$@" --scene_root "$EVAL_SCENE_ROOT"; fi
    if [ -n "${EVAL_SCENE_START:-}" ]; then set -- "$@" --scene_start "$EVAL_SCENE_START"; fi
    if [ -n "${EVAL_SCENE_EVERY_N:-}" ]; then set -- "$@" --scene_every_n "$EVAL_SCENE_EVERY_N"; fi
    if [ -n "${EVAL_SYSCAL:-}" ]; then set -- "$@" --syscal "$EVAL_SYSCAL"; fi
    if [ -n "${EVAL_ODOM_SOURCE:-}" ]; then set -- "$@" --odometry_source "$EVAL_ODOM_SOURCE"; fi
    if [ -n "${EVAL_RADAR_SOURCE:-}" ]; then set -- "$@" --radar_source "$EVAL_RADAR_SOURCE"; fi
    if [ "${EVAL_MOCK_CALSTORAGE:-0}" = "1" ]; then set -- "$@" --mock_calstorage; fi
    if [ "${EVAL_CAMERA_TIMESYNC:-0}" = "1" ]; then set -- "$@" --camera_timesync; fi
    if [ -n "${EVAL_CAMERA_CONTEXT:-}" ]; then set -- "$@" --camera_context "$EVAL_CAMERA_CONTEXT"; fi
    # W40: on by default for a raw recording (auto = every numeric radar field the model does not use); 0 switches it off.
    # AEB overnight clips (EVAL_AEB_CLIPS=1): off unless asked for (the recorder ring would hold the point clouds as lists).
    # (no colon in ${..-x}: unset = default, but the Run Control form sends an empty value for "off")
    _rd="${EVAL_RADAR_DEBUG-1}"   # 1 = auto (the form default)
    if [ "${EVAL_AEB_CLIPS:-0}" = "1" ]; then _rd="${EVAL_RADAR_DEBUG-0}"; fi
    case "$_rd" in
      0|"") echo "radar debug fields: off (EVAL_RADAR_DEBUG=0); the Radar attributes tab then has only the model's own fields" ;;
      1|auto) EVAL_POINTS=1; set -- "$@" --radar-debug-fields auto; _dbg=auto ;;
      *) EVAL_POINTS=1; set -- "$@" --radar-debug-fields "$_rd"; _dbg="$_rd" ;;
    esac
    if [ -n "${_dbg:-}" ]; then
      # disk estimate: accumulated radar clouds have 21k-115k points (cap 100k; the radar is not subsampled); points + debug
      # columns are f32. With every auto field (about 16 columns incl. the model's 8) ~1.8 MB per frame typical, ~6.4 MB at the cap;
      # lidar point clouds (EVAL_POINTS with a lidar sensor) come on top. Debug fields are stored with the point clouds only.
      echo "disk estimate (radar debug fields '$_dbg' + point clouds, all auto fields): ~1.8 MB per frame (up to ~6.4 MB at 100k" \
           "radar points, not subsampled; lidar points add more), about" \
           "$( [ "${_frames_all:-0}" = 1 ] && echo "1.8 MB x the number of frames (all frames: unknown up front)" \
               || echo "$(( ${EVAL_FRAMES:-20} * 18 / 10 )) MB per scene for EVAL_FRAMES=${EVAL_FRAMES:-20}" );" \
           "EVAL_RADAR_DEBUG=0 stores none"
      if [ "${EVAL_AEB_CLIPS:-0}" = "1" ]; then
        echo "WARNING: radar debug fields with AEB clips: every frame builds the point clouds and the recorder ring holds them as" \
             "Python lists (about 14-34 MB per frame; the ring can exceed its memory cap and truncate clips). Use it for a short test," \
             "not for the overnight batch. Kept only inside the recorder windows on disk."
      fi
    fi
    if [ "${EVAL_PARALLEL:-auto}" != "1" ] || [ "${EVAL_WORKERS:-0}" != "0" ]; then
      echo "note: EVAL_DATA=scene runs one capture with the reference reader's single worker (EVAL_PARALLEL=1," \
           "EVAL_WORKERS=0); the settings EVAL_PARALLEL=${EVAL_PARALLEL:-auto} / EVAL_WORKERS=${EVAL_WORKERS:-0} are ignored"
    fi
    EVAL_PARALLEL=1
    EVAL_WORKERS=0
    echo "data: raw recording (scene source, no Loomy, no ground truth): $EVAL_SCENE" ;;
  *) echo "$(basename "$0"): EVAL_DATA must be remote, local, mirror or scene" >&2; exit 2 ;;
esac
if [ -n "${SPLIT_SHA:-}" ]; then
  if [ "${EVAL_DATA:-remote}" = scene ]; then
    echo "note: SPLIT_SHA is a Loomy filter and is ignored for EVAL_DATA=scene" >&2
  else
    set -- "$@" --split_sha "$SPLIT_SHA"
  fi
fi
if [ "${EVAL_WORKERS:-0}" != "0" ]; then set -- "$@" --num_workers "$EVAL_WORKERS"; fi
# Loomy shuffle / seed (off = the config's own, today's behaviour): see the header (none | recording)
if [ "${EVAL_DATA:-remote}" != scene ]; then
  if [ "${EVAL_SHUFFLE:-none}" != none ]; then
    # with a shuffle and no seed one is drawn here and passed: every shard of a parallel capture shares it, and it is printed
    if [ -z "${EVAL_SEED:-}" ]; then EVAL_SEED=$(( $(date +%s) % 4294967296 )); echo "EVAL_SEED not set: using $EVAL_SEED"; fi
    set -- "$@" --loomy-shuffle "$EVAL_SHUFFLE"
  fi
  if [ -n "${EVAL_SEED:-}" ]; then set -- "$@" --loomy-seed "$EVAL_SEED"; fi
elif [ "${EVAL_SHUFFLE:-none}" != none ]; then
  # a scene list: random scenes of the seed (EVAL_SEQUENCES=N = N random scenes, each read in order); one .scene file has nothing to shuffle
  if [ -z "${EVAL_SEED:-}" ]; then EVAL_SEED=$(( $(date +%s) % 4294967296 )); echo "EVAL_SEED not set: using $EVAL_SEED"; fi
  set -- "$@" --scene-shuffle-seed "$EVAL_SEED"
fi
if [ "${EVAL_POINTS:-0}" = "1" ]; then set -- "$@" --sensor-points --max_lidar_points "${EVAL_MAX_LIDAR_POINTS:-120000}"; fi
if [ "${EVAL_PATCHES:-0}" = "1" ]; then set -- "$@" --patches; fi
if [ "${EVAL_SURROUND:-0}" = "1" ]; then
  set -- "$@" --surround-cameras
  echo "surround cameras: the 4 TV cameras are saved as views (display only, model input unchanged); 4 extra images per frame," \
       "use a small EVAL_FRAMES first; watch for 'WARNING surround' (dataset without TV streams)"
fi
if [ "${EVAL_HEAD_INPUTS:-0}" = "1" ]; then set -- "$@" --save-head-inputs; fi
case "${EVAL_IDLE_STOP_BATCHES:-}" in
  "") ;;
  *[!0-9]*) echo "$(basename "$0"): EVAL_IDLE_STOP_BATCHES must be a whole number (0 = off; got '$EVAL_IDLE_STOP_BATCHES')" >&2; exit 2 ;;
  *) set -- "$@" --idle-stop-batches "$EVAL_IDLE_STOP_BATCHES" ;;
esac
if [ -n "${EVAL_RADAR_FRAMES:-}" ]; then
  case "$EVAL_RADAR_FRAMES" in
    [1-9]|1[0-2]) ;;
    *) echo "$(basename "$0"): EVAL_RADAR_FRAMES must be an integer 1..12 (got '$EVAL_RADAR_FRAMES')" >&2; exit 2 ;;
  esac
  set -- "$@" --radar-frames-per-sensor "$EVAL_RADAR_FRAMES"
  if [ "$EVAL_RADAR_FRAMES" != "6" ]; then
    echo "WARNING: EVAL_RADAR_FRAMES=$EVAL_RADAR_FRAMES: the radar voxelizer keeps the $EVAL_RADAR_FRAMES newest scans per sensor" \
         "(the model default and the training value is 6). K>6 is outside training, K<6 is a sensitivity probe; a K above the" \
         "scans left after the latency cut changes nothing. The scores are a what-if, not a reproduction."
  fi
fi
if [ -n "${EVAL_RADAR_FILTER:-}" ]; then   # one argv element, never through a shell; run_capture checks the rules
  set -- "$@" --radar-point-filter "$EVAL_RADAR_FILTER"
  echo "WARNING: EVAL_RADAR_FILTER: radar points matching '$EVAL_RADAR_FILTER' are removed before the model; the scores are a what-if"
fi
# profiling (decision 0009, features/profiling.md): EVAL_PROFILE=off|L0 passes --profile; empty = GTDEBUG_PROFILE from the
# environment / the workbench setting perf.mode (exported by the launcher) / off. L0 writes <bundle>/profile/report.html
if [ -n "${EVAL_PROFILE:-}" ]; then set -- "$@" --profile "$EVAL_PROFILE"; fi
if [ "${EVAL_REFERENCE_METRICS:-0}" = "1" ]; then
  set -- "$@" --reference-metrics
  if [ "${EVAL_PARALLEL:-auto}" != "1" ]; then
    echo "note: EVAL_REFERENCE_METRICS=1 runs one capture at a time (EVAL_PARALLEL=1): the reference evaluator needs every" \
         "frame in one process, batch 1; EVAL_PARALLEL=${EVAL_PARALLEL:-auto} is ignored"
    EVAL_PARALLEL=1
  fi
fi
if [ "${EVAL_AEB_CLIPS:-0}" = "1" ]; then   # recorder windows decide where the (low-resolution) camera images are kept
  set -- "$@" --recorder --trigger \
    "aeb_activation:stage=${EVAL_AEB_STAGE:-fcw},pre_s=${EVAL_AEB_PRE_S:-4.0},post_s=${EVAL_AEB_POST_S:-1.5},fps=${EVAL_AEB_FPS:-15},profile=${EVAL_AEB_PROFILE:-default}" \
    --image-max-px "${EVAL_AEB_IMAGE_PX:-480}" --image-jpeg-quality "${EVAL_AEB_JPEG_Q:-60}"
  echo "AEB clips: recorder trigger aeb_activation (stage ${EVAL_AEB_STAGE:-fcw}, ${EVAL_AEB_PRE_S:-4.0} s before / ${EVAL_AEB_POST_S:-1.5} s after), images ${EVAL_AEB_IMAGE_PX:-480} px"
fi
CAPTURE_PARALLEL="${EVAL_PARALLEL:-auto}"
CAPTURE_BATCH_MODE="${EVAL_BATCH_MODE:-auto}"
CAPTURE_VRAM_PER_MB="${EVAL_VRAM_PER_CAPTURE_MB:-}"
CAPTURE_RAM_PER_MB="${EVAL_RAM_PER_CAPTURE_MB:-}"
# set -e: a failed capture must still reach the end of the script with ITS exit code (the AEB report never changes it)
if capture "$@"; then _crc=0; else _crc=$?; fi
if [ "$_crc" = 0 ]; then
  echo "open it: sh commands/60_workbench.sh   then the Detections tab, run $RUN_ID"
  # EVAL_AEB_REPORT (default 1): the surrogate AEB report of the new run, as `sh commands/57_aeb_report.sh $RUN_ID` (honours
  # AEB_PROFILE / AEB_EXPECT / AEB_GT / AEB_SIDECAR); stdlib only, written to artifacts/aeb/, never inside the bundle and never
  # able to fail the eval (one line says so). Skipped for runs without detections or ego motion.
  # unset = on; Run Control sends an empty value for "off", so the test is `-`, not `:-`
  if [ "${EVAL_AEB_REPORT-1}" = "1" ]; then
    # the output goes to the terminal AND into the run's log (Run Control shows it); a time limit of EVAL_AEB_TIMEOUT_S (300 s)
    # applies to the report; nothing here can change the exit code or abort the script (set -e)
    _wpy="$(workspace_python)" || _wpy=""
    {
      if [ -n "$_wpy" ] && EVAL_AEB_TIMEOUT_S="${EVAL_AEB_TIMEOUT_S:-300}" "$_wpy" -I -B "$WS/tools/aeb/aeb_after_capture.py" "$RUN_ID"; then :
      else echo "AEB report: could not run (${_wpy:-no workspace python}); the eval is unaffected"; fi
    } 2>&1 | tee -a "${LOG:-/dev/null}" || true
  fi
fi
exit "$_crc"
