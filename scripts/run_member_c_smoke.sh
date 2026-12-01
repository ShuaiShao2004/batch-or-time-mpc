#!/usr/bin/env bash
# Small complete test of the B harness, C calibration, freezing and held-out score.
set -euo pipefail

out="${1:?usage: run_member_c_smoke.sh OUT [cpu|gpu]}"
platform="${2:-cpu}"
python="${PYTHON:-.venv/bin/python}"
grid=configs/member-c-smoke.toml
mkdir -- "$out"
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
if [[ "$platform" == cpu ]]; then
    export JAX_PLATFORMS=cpu
elif [[ "$platform" != gpu ]]; then
    echo "expected cpu or gpu" >&2
    exit 2
fi
device=$("$python" -c 'import jax, sys; print(jax.devices(sys.argv[1])[0].device_kind)' "$platform")
for horizon in 5 7; do
    "$python" scripts/build_pools.py synthetic "$out/data/syn-n4-N$horizon" \
        --n 4 --m 2 --horizon "$horizon" --count 6 --seed 210
done

"$python" scripts/member_c.py plan --grid "$grid" --root "$out" --platform "$platform" \
    --device "$device" --heldout configs/member-c-smoke-heldout.json --min-processes 1 --out "$out/plan.json"
"$python" scripts/member_c.py calibrate --plan "$out/plan.json" --out "$out/microbench" \
    --widths 1,2,4,8,16,32 --warmups 2 --repeats 3 --rounds 2
read -r -a solvers <<< "$("$python" -c \
    'import sys,tomllib; print(" ".join(tomllib.load(open(sys.argv[1],"rb"))["slices"][0]["solvers"]))' "$grid")"
for horizon in 5 7; do
    batches=1,3
    if [[ "$horizon" == 5 ]]; then batches=1,2,3,4; fi
    for dtype in float32 float64; do
        "$python" scripts/run_block.py --pool "$out/data/syn-n4-N$horizon" --dtype "$dtype" \
            --platform "$platform" --tile-seed 11 --seed 17 --batches "$batches" --solvers "${solvers[@]}" \
            --warmups 2 --rounds 2 --repeats 4 --kkt-diagnostics \
            --out "$out/blocks/syn-n4-N$horizon-$dtype.json"
    done
done

"$python" scripts/member_c.py extract --plan "$out/plan.json" --split dev \
    --reports "$out/blocks" --root "$out" --out "$out/dev.json"
"$python" scripts/member_c.py freeze --plan "$out/plan.json" --development "$out/dev.json" \
    --microbench "$out"/microbench/*.json --fixed-segment 2 --out "$out/frozen"
"$python" scripts/member_c.py extract --plan "$out/plan.json" --split heldout \
    --reports "$out/blocks" --root "$out" --out "$out/heldout.json"
"$python" scripts/member_c.py score --plan "$out/plan.json" --predictions "$out/frozen/predictions.json" \
    --heldout "$out/heldout.json" --plot --out "$out/score"

"$python" - "$out" <<'PY'
import json, sys
from pathlib import Path
out = Path(sys.argv[1])
checks = []
for p in sorted((out / "blocks").glob("*.json")):
    report = json.loads(p.read_text())
    if not report["valid"]:
        raise SystemExit(f"{p.name}: invalid timing process {report['invalid_reasons']}")
    for point in report["points"]:
        for variant, item in point["variants"].items():
            if item["status"] != "ok" or len(item.get("kkt_diagnostics", [])) != point["B"]:
                raise SystemExit(f"{p.name}, B={point['B']}, {variant}: {item['status']}")
            checks.extend(item["checks"]["per_problem"])
summary = json.loads((out / "score/summary.json").read_text())["metrics"]["all"]
if summary["calibrated"]["valid_selections"] != 6:
    raise SystemExit(f"expected 6 legal held-out decisions, got {summary['calibrated']}")
print(f"Smoke passed: {len(checks)} solver/input checks; 6 held-out decisions")
PY
