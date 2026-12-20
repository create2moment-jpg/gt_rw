#!/usr/bin/env sh
# No GPU, no torch, no server: simulate an AEB on the model's predictions of exported run(s) and report whether it activates.
# The simulator is a SURROGATE (labelled so in every output), not the production AEB. Works on runs WITHOUT ground truth
# (raw .scene recordings, Loomy runs without labels). On a known-negative drive (a normal labelling drive) use
# AEB_EXPECT=none: every activation is then a false activation, traced to the responsible prediction (evidence card, triage
# category, counterfactuals, minimal suppressor, MI hint). The run folders are only read.
# Writes artifacts/aeb/<run>/<profile>_<key8>/{report.md,report.json,events.csv,sequences.csv,report.html} and prints the
# lines "GTDEBUG_AEB_REPORT {json}".
# SCREENING mode (several runs, or AEB_FOLDER): one aggregate over all runs, tools/aeb/aeb_screen.py: hours and km, the
# false-activation rate per hour / per km of the known-negative sequences with a Poisson interval, counts by triage
# category / class / slot / sector / range / suppressor, and a review queue (full brake first, then lowest TTC) as CSV and as a
# workbench session (open it in the Sessions tab). Writes artifacts/aeb/_screen/screen_<key8>/ and prints "GTDEBUG_AEB_SCREEN {json}".
#   sh commands/57_aeb_report.sh <run id> [<run id> ...]     run = folder in artifacts/runs (or a bundle path)
#   AEB_FOLDER    a folder whose sub-folders are runs: screen all of them (no run id needed)
#   AEB_PROFILE   config/aeb/<name>.toml: default | gated | evaluator_corridor (default: default)
#   AEB_EXPECT    none | unknown | activation | activation:<t0_s>-<t1_s> for every sequence (default: unknown)
#   AEB_SIDECAR   optional CSV path: sequence,expect,t0_s,t1_s,note (wins over AEB_EXPECT)
#   AEB_GT        auto | on | off: also run the surrogate on GT boxes (default auto = when the run has GT)
#   AEB_SANITY_CLIPS=1  sanity check (one run only): also a clip of every sequence WITHOUT an activation, around its lowest TTC
#                 (artifacts/aeb/clips/<run>/<key8>_sanity_<seq>/clip.html). Off by default.
. "$(dirname "$0")/_common.sh"
use_workspace_python
RUNS="$WS/artifacts/runs"
if [ $# -eq 1 ] && [ -z "$1" ]; then shift; fi
if [ $# -eq 0 ] && [ -z "${AEB_FOLDER:-}" ]; then
  echo "usage: sh commands/57_aeb_report.sh <run id> [<run id> ...]   (folders in artifacts/runs) or AEB_FOLDER=<dir of runs>" >&2
  exit 2
fi
_n=$#
_i=0
while [ "$_i" -lt "$_n" ]; do
  _a="$1"
  shift
  _i=$((_i + 1))
  [ -n "$_a" ] || continue
  case "$_a" in
    */*) set -- "$@" "$_a" ;;
    *) set -- "$@" "$RUNS/$_a" ;;
  esac
done
set -- "$@" --profile "${AEB_PROFILE:-default}" --gt "${AEB_GT:-auto}"
if [ -n "${AEB_EXPECT:-}" ]; then set -- "$@" --expect "$AEB_EXPECT"; fi
if [ -n "${AEB_SIDECAR:-}" ]; then set -- "$@" --sidecar "$AEB_SIDECAR"; fi
if [ -n "${AEB_FOLDER:-}" ]; then set -- "$@" --folder "$AEB_FOLDER"; fi
if [ "${AEB_SANITY_CLIPS:-0}" = "1" ] && [ -z "${AEB_FOLDER:-}" ] && [ $_n -le 1 ]; then set -- "$@" --sanity-clips; fi
start_run
if [ -n "${AEB_FOLDER:-}" ] || [ $_n -gt 1 ]; then
  echo "+ python -B tools/aeb/aeb_screen.py $*" | tee -a "$LOG"
  logged "$GTVAL_PYTHON" -I -B "$WS/tools/aeb/aeb_screen.py" "$@"
else
  echo "+ python -B tools/aeb/aeb_report.py $*" | tee -a "$LOG"
  logged "$GTVAL_PYTHON" -I -B "$WS/tools/aeb/aeb_report.py" "$@"
fi
