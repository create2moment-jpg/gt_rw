#!/usr/bin/env sh
# Precision, recall, F1, false boxes and AP of a SELECTION of objects and boxes, from a sensor state store (no GPU, no model).
# The selection is a plain SQL file of commands/queries/ (METRICS_QUERY = its name without .sql; several names separated by
# commas or spaces are joined with AND) or any text of your own after the script's arguments (--where "TEXT").
# Needs SENSOR_STATE_STORE (the store folder) in commands/env.local.sh. Conditions, filters and queries that read match_v / box_v need a run
# and a match set; the stats_*.sql files (complete SELECTs on the facts, METRICS_QUERY=stats_unknown_share) need only a dataset version.
#   METRICS_QUERY=my_lane_highway sh commands/62_metrics.sh         # one example of the folder (or give the name first)
#   METRICS_QUERY=night METRICS_DISTANCE=1 sh commands/62_metrics.sh --relax
#   sh commands/62_metrics.sh --list                                # the examples and their purpose
#   sh commands/62_metrics.sh highway --run model_a --run model_b   # compare two runs (B minus A)
# Without a name the metrics of everything are printed. Everything else is passed on to `sensor_state metrics` (see --help).
. "$(dirname "$0")/_common.sh"
use_workspace_python
QUERIES="$WS/commands/queries"

if [ "${1:-}" = "--list" ]; then
  echo "examples in commands/queries (use the name without .sql):"
  for f in "$QUERIES"/*.sql; do
    n="$(basename "$f" .sql)"
    t="$(sed -n 's/^-- title:[[:space:]]*//p' "$f" | head -1)"
    printf '  %-28s %s\n' "$n" "$t"
  done
  exit 0
fi
need SENSOR_STATE_STORE

# examples named in METRICS_QUERY (comma or space separated) go in front, as NAME parts: a file of commands/queries wins over a
# shipped filter of the same name; an unknown name is refused by the program with the closest names
_names="$(printf '%s' "${METRICS_QUERY:-}" | tr ',' ' ')"
while [ $# -gt 0 ]; do   # leading words are names of examples or filters too
  case "$1" in -*) break ;; esac
  _names="$_names $1"
  shift
done
set -- $_names --store "$SENSOR_STATE_STORE" --filters "$QUERIES" "$@"
if [ -n "${METRICS_RUN:-}" ]; then set -- "$@" --run "$METRICS_RUN"; fi
if [ -n "${METRICS_RUN_B:-}" ]; then set -- "$@" --run "$METRICS_RUN_B"; fi
set -- "$@" --distance "${METRICS_DISTANCE:-2}"
if [ -n "${METRICS_SCORE:-}" ]; then set -- "$@" --score "$METRICS_SCORE"; fi
if [ -n "${METRICS_BY:-}" ]; then set -- "$@" --by "$METRICS_BY"; fi
if [ -n "${METRICS_LIST:-}" ]; then set -- "$@" --list "$METRICS_LIST"; fi
if [ "${METRICS_RELAX:-0}" = "1" ]; then set -- "$@" --relax; fi
if [ "${METRICS_ANY_CLASS:-0}" = "1" ]; then set -- "$@" --any-class; fi
HEARTBEAT_S=0
echo "+ python -m sensor_state metrics $*"
PYTHONPATH="$WS/modules/sensor_state/src${PYTHONPATH:+:$PYTHONPATH}" logged "$GTVAL_PYTHON" -B -m sensor_state metrics "$@"
