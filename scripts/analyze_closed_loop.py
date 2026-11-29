"""Closed-loop summary (plan P6): episodes are the unit. Tail latencies are computed inside each
episode and then bootstrapped across episodes; backends are compared on the same episode seeds.

Example:
    .venv/bin/python scripts/analyze_closed_loop.py runs/closed-loop-4090 --out runs/closed-loop-4090/summary.json
"""

import argparse
import json
from pathlib import Path

import numpy as np

METRICS = (("latency_ms", "p50"), ("latency_ms", "p99"), ("latency_ms", "jitter_p99_minus_p50"),
           ("deadline_misses", "20ms"), ("deadline_misses", "10ms"),
           ("tracking_rms", "vx"), ("tracking_rms", "vy"), ("tracking_rms", "yaw_rate"),
           ("tracking_rms", "height"), ("tracking_rms", "roll"), ("tracking_rms", "pitch"))


def boot(values, rng, draws=2000):
    values = np.asarray([v for v in values if v is not None], dtype=float)
    if not len(values):
        return None
    means = values[rng.integers(len(values), size=(draws, len(values)))].mean(axis=1)
    return {"mean": float(values.mean()), "ci95": [float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))]}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    rng = np.random.default_rng(0)
    summary = {}
    runs = {}
    for path in sorted((args.directory / "closed").glob("closed-*.json")):
        name = path.stem.removeprefix("closed-")
        episodes = json.loads(path.read_text())["episodes"]
        runs[name] = {e["seed"]: e for e in episodes}
        entry = {"episodes": len(episodes), "falls": sum(e["fell_at_s"] is not None for e in episodes)}
        for group, key in METRICS:
            entry[f"{group}.{key}"] = boot([(e.get(group) or {}).get(key) for e in episodes], rng)
        summary[name] = entry
    # paired differences against mpx_serial on the same seeds and mode
    for name, by_seed in runs.items():
        mode = "-paced" if name.endswith("-paced") else ""
        base = runs.get(f"mpx_serial{mode}")
        if base is None or name == f"mpx_serial{mode}":
            continue
        seeds = sorted(set(by_seed) & set(base))
        for group, key in (("latency_ms", "p50"), ("latency_ms", "p99"), ("tracking_rms", "vx"), ("tracking_rms", "yaw_rate")):
            diffs = [by_seed[s][group][key] - base[s][group][key] for s in seeds
                     if by_seed[s].get(group) and base[s].get(group)
                     and by_seed[s][group].get(key) is not None and base[s][group].get(key) is not None]
            summary[name][f"paired_diff_vs_serial.{group}.{key}"] = boot(diffs, rng)
    replay = args.directory / "replay" / "replay.json"
    if replay.exists():
        summary["replay"] = json.loads(replay.read_text())["summary"]
    args.out.write_text(json.dumps(summary, indent=1) + "\n")
    for name, entry in summary.items():
        if name == "replay":
            continue
        p50, p99 = entry["latency_ms.p50"], entry["latency_ms.p99"]
        print(f"{name}: falls {entry['falls']}/{entry['episodes']}, p50 {p50['mean']:.2f} ms, p99 {p99['mean']:.2f} ms, "
              f"miss20 {entry['deadline_misses.20ms']['mean']:.2f}, vx rms {entry['tracking_rms.vx']['mean']:.3f}")


if __name__ == "__main__":
    main()
