#!/usr/bin/env sh
# GPU, WITH checkpoint: ready-made batch-size bench on target, no arguments needed. Runs 28_capture_bench.sh with the
# recommended matrix: batch 1,2,4,8 x DataLoader workers 0,6, 40 frames per sequence, 5 repeats per cell, level minimal,
# local data, profiling L0. Writes artifacts/bench/<tag>/bench.md + bench.html with fps, cost per frame, time per
# forward by stage and a recommended batch size / worker count. Takes a while (16 cells x 5 runs); run it on a quiet GPU.
# `sh commands/29_target_bench.sh --dry-run` lists the cells and the worst-case time first.
# Every value is only a default: set the BENCH_* variable to change it (see 28_capture_bench.sh), e.g.
#   BENCH_BATCH=4,8,16 sh commands/29_target_bench.sh
: "${BENCH_BATCH:=1,2,4,8}" "${BENCH_WORKERS:=0,6}" "${BENCH_FRAMES:=40}" "${BENCH_REPEATS:=5}"
: "${BENCH_LEVEL:=minimal}" "${BENCH_DATA:=local}" "${BENCH_PROFILE:=L0}"
: "${BENCH_TAG:=target_bench_$(date +%Y_%m_%d_%H%M%S)}"
export BENCH_BATCH BENCH_WORKERS BENCH_FRAMES BENCH_REPEATS BENCH_LEVEL BENCH_DATA BENCH_PROFILE BENCH_TAG
echo "target bench: batch=$BENCH_BATCH workers=$BENCH_WORKERS frames=$BENCH_FRAMES repeats=$BENCH_REPEATS" \
     "level=$BENCH_LEVEL data=$BENCH_DATA tag=$BENCH_TAG"
exec sh "$(dirname "$0")/28_capture_bench.sh" "$@"
