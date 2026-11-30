#!/usr/bin/env bash
# Regenerate analysis artifacts from saved run reports.
# Example: PYTHON="$HOME/venvs/botm/bin/python" scripts/regenerate.sh /path/to/data-repo analysis-out
set -euo pipefail

if (( $# < 1 || $# > 3 )); then
    echo "Usage: $0 DATA_ROOT [OUT_ROOT [SEGMENTED_DATA_ROOT]]" >&2
    exit 2
fi

checkout=$(cd -- "$(dirname -- "$0")/.." && pwd -P)
data=$(cd -- "$1" && pwd -P)
out=$(realpath -m -- "${2:-analysis-out}")
seg_data=$(cd -- "${3:-$data}" && pwd -P)
runs=$(realpath -m -- "$data/runs")
seg_runs=$(realpath -m -- "$seg_data/runs")
case "$out/" in
    "$runs/"*|"$seg_runs/"*) echo "Output must be outside the input runs directories." >&2; exit 2 ;;
esac

python=${PYTHON:-python3}
python=$(realpath -s -- "$(command -v -- "$python")")
export PYTHONPATH="$checkout/src${PYTHONPATH:+:$PYTHONPATH}"
export CUDA_VISIBLE_DEVICES="" JAX_PLATFORMS=cpu PYTHONDONTWRITEBYTECODE=1 MPLCONFIGDIR="$out/.matplotlib"
mkdir -p -- "$out" "$MPLCONFIGDIR"

analyze() {
    local source=$1 script=$2
    shift 2
    (cd -- "$source" && "$python" "$checkout/scripts/$script" "$@")
}

for gpu in 4090 a100; do
    case $gpu in
        4090) title="RTX 4090"; candidates=("$runs"/grid-4090-refine*-h010) ;;
        a100) title="A100"; candidates=("$runs"/grid-a100-refine*) ;;
    esac
    if [[ -d "$runs/grid-$gpu" ]]; then
        echo "Run: grid-$gpu analysis and figures"
        analyze "$data" analyze_grid.py "$runs/grid-$gpu" --out "$out/grid-$gpu"
        analyze "$data" plot_grid.py "$out/grid-$gpu" --title "$title"
        refinements=()
        for directory in "${candidates[@]}"; do
            [[ -d "$directory" ]] && refinements+=("$directory")
        done
        if (( ${#refinements[@]} )); then
            echo "Run: grid-$gpu merged with ${refinements[*]##*/}"
            analyze "$data" analyze_grid.py "$runs/grid-$gpu" "${refinements[@]}" --out "$out/grid-$gpu-merged"
            analyze "$data" plot_grid.py "$out/grid-$gpu-merged" --title "$title"
            if [[ "$gpu" == 4090 ]]; then
                analyze "$data" compare_bstar.py "$out/grid-4090" "$out/grid-4090-merged" \
                    --out "$out/bstar-4090-comparison.csv"
            fi
        fi
    else
        echo "Skip: grid-$gpu analysis and figures (missing run directory)"
    fi
done

diagnostics="$runs/accuracy/diagnostics.jsonl"
if [[ -d "$runs/grid-4090" && -f "$diagnostics" ]]; then
    echo "Run: accuracy analysis"
    analyze "$data" analyze_accuracy.py "$runs/grid-4090" --diagnostics "$diagnostics" \
        --splits "$checkout/configs/splits.json" --out "$out/accuracy"
else
    echo "Skip: accuracy analysis (missing grid-4090 or accuracy/diagnostics.jsonl)"
fi

if [[ -d "$runs/closed-loop-4090" ]]; then
    echo "Run: closed-loop analysis"
    mkdir -p -- "$out/closed-loop-4090"
    analyze "$data" analyze_closed_loop.py "$runs/closed-loop-4090" --out "$out/closed-loop-4090/summary.json"
else
    echo "Skip: closed-loop analysis (missing run directory)"
fi

seg_dirs=()
for gpu in 4090 a100; do
    for family in "segmented-$gpu" "segmented-apools-$gpu"; do
        found=false
        for name in "$family" "$family-h010"; do
            source=$data
            directory="$runs/$name"
            if [[ ! -d "$directory" ]]; then
                source=$seg_data
                directory="$seg_runs/$name"
            fi
            [[ -d "$directory" ]] || continue
            found=true
            seg_dirs+=("$directory")
            echo "Run: $name segmented analysis"
            analyze "$source" analyze_segmented.py "$directory" --out "$out/$name"
            # Preregistration deviations 8–9 reserve imported pools for descriptive analysis.
            if [[ "$family" == "segmented-$gpu" ]]; then
                echo "Run: $name H2/H3 analysis"
                h1=()
                if [[ -d "$runs/grid-$gpu" ]]; then
                    h1=(--h1 "$out/grid-$gpu/h1.json")
                fi
                analyze "$source" analyze_h2h3.py "$directory" ${h1[@]+"${h1[@]}"} --out "$out/$name/hypotheses.json"
            fi
        done
        if [[ "$found" == false ]]; then
            echo "Skip: $family (missing run directory)"
        fi
    done
done

ledger=()
for directory in "$runs"/{grid-*,bridge-*,baselines-*,closed-loop-4090,hpipm,accuracy,accuracy-sweep*}; do
    if [[ -d "$directory" ]]; then
        ledger+=("$directory")
    fi
done
ledger+=(${seg_dirs[@]+"${seg_dirs[@]}"})
if (( ${#ledger[@]} )); then
    echo "Run: GPU-hour ledger"
    analyze "$data" gpu_hours.py "${ledger[@]}" --out "$out/gpu-hours.csv"
else
    echo "Skip: GPU-hour ledger (no run directories)"
fi
