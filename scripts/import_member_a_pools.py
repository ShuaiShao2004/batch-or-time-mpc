"""Import member A's workload set (docs/workloads.md) as pools for the timing harness.

Member A's exports use `scenario` for the velocity command (4 values) and `trajectory` for one
simulated run (command x seed). Trajectories are the independent units, so the imported files
carry `scenario = trajectory`; the command is kept as `command`. Arrays are copied unchanged.
Imported pools are named `a_<robot>-n<N>` so they never mix with this branch's own pools: their
scenario generator differs (no pushes, 16 trajectories, only strictly convex subproblems kept).

Example:
    .venv/bin/python scripts/import_member_a_pools.py /ext_workspace/lichenxi/batch-or-time-mpc/workloads \\
        --pools go2_inv:16,25,32,64,128,256,512 go2:256,512 --out data
"""

import argparse
import json
from pathlib import Path

from batch_or_time_mpc.lq import load, save


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("source", type=Path, help="member A workloads directory")
    parser.add_argument("--pools", nargs="+", required=True, help="robot:N1,N2,...")
    parser.add_argument("--out", type=Path, default=Path("data"))
    args = parser.parse_args()
    for spec in args.pools:
        robot, horizons = spec.split(":")
        for N in map(int, horizons.split(",")):
            source = args.source / robot / f"N{N}"
            if not (source / ".complete").exists():
                raise SystemExit(f"{source} is not a complete export")
            target = args.out / f"a_{robot.replace('_', '')}-n{N}"
            files = sorted(source.glob(f"{robot}-N{N}-[0-9][0-9][0-9][0-9].npz"))
            done, trajectories = 0, set()
            for path in files:
                destination = target / path.name
                if destination.exists():
                    trajectories.add(load(destination)[1]["scenario"])
                    done += 1
                    continue
                problem, meta = load(path)
                trajectories.add(meta["trajectory"])
                meta = {**meta, "command": meta["scenario"], "scenario": meta["trajectory"],
                        "imported_from": str(path)}
                save(destination, problem, meta)
                done += 1
            (target / "IMPORTED.json").write_text(json.dumps(
                {"source": str(source), "files": done, "trajectories": len(trajectories)}, indent=1) + "\n")
            print(f"{target}: {done} problems, {len(trajectories)} trajectories", flush=True)


if __name__ == "__main__":
    main()
