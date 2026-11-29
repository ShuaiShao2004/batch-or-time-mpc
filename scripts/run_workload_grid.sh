#!/usr/bin/env bash
# Export the LQ workload set and time the mpx baselines over (n, N, B, precision).
# Resumable: finished exports (marker .complete) and finished grid reports are skipped.
#
#   WORKLOADS=/path/for/inputs RUN=runs/workload-grid scripts/run_workload_grid.sh
#
# Progress is appended to $RUN/status.txt; the summary is written to $RUN/summary/ at the end.
set -u
cd "$(dirname "$0")/.."
REPO=$PWD
WORKLOADS=${WORKLOADS:-$REPO/data/workloads}
RUN=${RUN:-$REPO/runs/workload-grid}
PLAN=${PLAN:-$REPO/configs/workloads.toml}
mkdir -p "$WORKLOADS" "$RUN/logs" "$RUN/grid"
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0} XLA_PYTHON_CLIENT_PREALLOCATE=false
export MUJOCO_GL=egl OPENBLAS_NUM_THREADS=8
PY=$REPO/.venv/bin/python
MPX=$REPO/data/upstream/mpx-full
SOLVERS=$REPO/data/upstream/jax_ocp_solvers
status() { echo "$(date '+%F %T') $*" >> "$RUN/status.txt"; }

read -r ROBOTS HORIZONS < <($PY -c "
import tomllib; p = tomllib.load(open('$PLAN', 'rb'))
print(','.join(['quadrotor'] + p['robots']), ','.join(map(str, p['horizons'])))")
status "start robots=$ROBOTS horizons=$HORIZONS workloads=$WORKLOADS"

export_one() {  # robot N dir
  local robot=$1 N=$2 dir=$3 tmp=$3.partial
  [ -e "$tmp" ] && mv "$tmp" "$HOME/.trash/$(basename "$tmp")-$(date +%s)"
  if [ "$robot" = quadrotor ]; then
    mkdir -p "$tmp" && PYTHONPATH= $PY scripts/build_quadcopter.py \
      data/upstream/osqp-mpc-v1.0.0.rst "$tmp/quadrotor-N$N-0000.npz" --horizon "$N"
  else
    PYTHONPATH=$MPX $PY scripts/export_workloads.py "$robot" "$N" "$tmp" --plan "$PLAN" \
      --revisions "$MPX/source-revisions.json"
  fi && mv "$tmp" "$dir"
}

mkdir -p "$HOME/.trash"
for N in ${HORIZONS//,/ }; do
  for robot in ${ROBOTS//,/ }; do
    dir=$WORKLOADS/$robot/N$N
    tag=$robot-N$N
    if [ ! -e "$dir/.complete" ]; then
      status "export $tag"
      ok=0
      for attempt in 1 2; do
        if [ -d "$dir" ]; then mv "$dir" "$HOME/.trash/$tag-$(date +%s)"; fi
        mkdir -p "$(dirname "$dir")"
        if export_one "$robot" "$N" "$dir" > "$RUN/logs/export-$tag.log" 2>&1 \
          && PYTHONPATH=$SOLVERS $PY scripts/workload_stats.py "$dir" >> "$RUN/logs/export-$tag.log" 2>&1; then
          touch "$dir/.complete"; ok=1; break
        fi
        status "export $tag attempt $attempt failed (see logs/export-$tag.log)"
      done
      [ $ok = 1 ] || continue
      status "export $tag done: $(ls "$dir" | grep -c '\.npz$') files, $(du -sh "$dir" | cut -f1)"
    fi
    for dtype in float64 float32; do
      report=$RUN/grid/$tag-$dtype.json
      [ -e "$report" ] && continue
      status "grid $tag $dtype"
      if PYTHONPATH=$SOLVERS $PY scripts/benchmark_grid.py "$dir" --dtype $dtype \
          --report "$report.partial" --budget-s 10 > "$RUN/logs/grid-$tag-$dtype.log" 2>&1; then
        mv "$report.partial" "$report"
        status "grid $tag $dtype done"
      else
        status "grid $tag $dtype failed (see logs/grid-$tag-$dtype.log)"
      fi
    done
  done
done

PYTHONPATH=$SOLVERS $PY scripts/summarize_grid.py "$RUN/grid" --output "$RUN/summary" > "$RUN/logs/summary.log" 2>&1 \
  && status "summary written to $RUN/summary" || status "summary failed (see logs/summary.log)"
status "DONE"
