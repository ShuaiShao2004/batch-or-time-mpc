"""Freeze the development / held-out scenario split for every pool family.

Scenarios are the independent units. A scenario seed is held out for every horizon of its
family, so no held-out trajectory is seen in development at any N. One third of the seeds of
each family is held out, chosen by a fixed seed. The output lists scenario ids (unique across
families), so run_block.py can filter any pool with `--split configs/splits.json --split-name dev`.

Example:
    .venv/bin/python scripts/make_splits.py data --out configs/splits.json
"""

import argparse
import json
import re
from pathlib import Path

import numpy as np

SPLIT_SEED = 20261127


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("data", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--heldout-fraction", type=float, default=1 / 3)
    args = parser.parse_args()

    families = {}
    for pool in sorted(p for p in args.data.iterdir() if p.is_dir()):
        match = re.fullmatch(r"(go2|srbd|h1)-n\d+|quad-N\d+|(syn-n\d+)-N\d+", pool.name)
        if not match:
            continue
        family = pool.name.split("-n")[0] if match.group(1) else ("quad" if pool.name.startswith("quad") else match.group(2))
        for path in pool.glob("*.npz"):
            if path.name.startswith("reference-"):
                continue
            scenario = re.sub(r"-t\d+$", "", path.stem)
            families.setdefault(family, set()).add(scenario)

    split = {"seed": SPLIT_SEED, "heldout_fraction": args.heldout_fraction, "families": {}, "dev": [], "heldout": []}
    for family, scenarios in sorted(families.items()):
        ordered = sorted(scenarios, key=lambda s: int(s.rsplit("-s", 1)[1]))
        rng = np.random.default_rng([SPLIT_SEED, sum(map(ord, family))])
        count = int(round(len(ordered) * args.heldout_fraction))
        held = set(rng.choice(len(ordered), size=count, replace=False).tolist())
        dev_ids = [s for i, s in enumerate(ordered) if i not in held]
        held_ids = [s for i, s in enumerate(ordered) if i in held]
        split["families"][family] = {"dev": len(dev_ids), "heldout": len(held_ids)}
        split["dev"] += dev_ids
        split["heldout"] += held_ids
    args.out.write_text(json.dumps(split, indent=1) + "\n")
    print(json.dumps(split["families"]))


if __name__ == "__main__":
    main()
