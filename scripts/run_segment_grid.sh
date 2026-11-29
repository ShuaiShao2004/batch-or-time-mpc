#!/usr/bin/env bash
# Time the segmented solver over segment lengths, inter-segment modes, (n, N, B) and precision,
# together with the two mpx solvers, on the workloads exported by run_workload_grid.sh.
# Resumable: finished reports are skipped.
#
#   WORKLOADS=/path/to/workloads RUN=runs/segment-grid scripts/run_segment_grid.sh
#
# Progress is appended to $RUN/status.txt; the summary is written to $RUN/summary/ at the end.
set -u
cd "$(dirname "$0")/.."
REPO=$PWD
WORKLOADS=${WORKLOADS:-$REPO/data/workloads}
RUN=${RUN:-$REPO/runs/segment-grid}
LENGTHS=${LENGTHS:-"1 2 4 8 16 32 64 128 256 512"}
mkdir -p "$RUN/logs" "$RUN/grid"
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0} XLA_PYTHON_CLIENT_PREALLOCATE=false
export PYTHONPATH=$REPO/data/upstream/jax_ocp_solvers
PY=$REPO/.venv/bin/python
status() { echo "$(date '+%F %T') $*" >> "$RUN/status.txt"; }
status "start lengths=$LENGTHS workloads=$WORKLOADS"

for N in 16 25 32 64 128 256 512; do
  for robot in quadrotor srbd go2_inv go2 h1; do
    dir=$WORKLOADS/$robot/N$N
    [ -e "$dir/.complete" ] || { status "skip $robot-N$N (no workload)"; continue; }
    for dtype in float64 float32; do
      tag=$robot-N$N-$dtype
      report=$RUN/grid/$tag.json
      [ -e "$report" ] && continue
      status "grid $tag"
      if $PY scripts/benchmark_grid.py "$dir" --dtype $dtype --report "$report.partial" --budget-s 2 \
          --segment-lengths $LENGTHS > "$RUN/logs/$tag.log" 2>&1; then
        mv "$report.partial" "$report"
        status "grid $tag done"
      else
        status "grid $tag failed (see logs/$tag.log)"
      fi
    done
  done
done

$PY scripts/summarize_segments.py "$RUN/grid" --output "$RUN/summary" > "$RUN/logs/summary.log" 2>&1 \
  && status "summary written to $RUN/summary" || status "summary failed (see logs/summary.log)"
status "DONE"
