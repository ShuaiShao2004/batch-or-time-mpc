"""Sum completed timing-grid attempts in GPU-hours, including retries and timeouts.

Example:
    .venv/bin/python scripts/gpu_hours.py runs/grid-4090 runs/grid-a100 --out analysis-out/gpu-hours.csv
"""

import argparse
import csv
import json
import math
import tomllib
from fnmatch import fnmatchcase
from pathlib import Path

HOSTS = (
    ("*-h010", "host010", "RTX 4090"),
    ("*-a100*", "server007", "A100"),
    ("*", "server010", "RTX 4090"),
)
COLUMNS = ("run", "host", "gpu_model", "jobs", "successful_jobs", "failed_or_timeout_jobs",
           "gpu_hours", "successful_gpu_hours")


def job_events(path):
    with path.open() as stream:
        for line in stream:
            if not line.strip():
                continue
            try:
                event = json.loads(line)
            except json.JSONDecodeError:
                if not line.endswith("\n"):  # torn last record in an active run
                    break
                raise
            if event.get("kind") == "job":
                yield event


def summarize(directory):
    config = directory / "grid.toml"
    with_config = config.is_file()
    configured = tomllib.loads(config.read_text())["run"]["name"] if with_config else directory.name
    host, model = next((host, model) for pattern, host, model in HOSTS
                       if fnmatchcase(directory.name, pattern) or fnmatchcase(configured, pattern))
    events = directory / "events.jsonl"
    missing = [p.name for p in (events, config) if not p.is_file()]
    if not events.is_file():
        return (directory.name, host, model, None, None, None, None, None), missing
    attempts = list(job_events(events))
    successes = [e for e in attempts if e["code"] == 0 and e["valid"] is True]
    hours = math.fsum(e["seconds"] for e in attempts) / 3600
    successful_hours = math.fsum(e["seconds"] for e in successes) / 3600
    return (directory.name, host, model, len(attempts), len(successes), len(attempts) - len(successes),
            f"{hours:.6f}", f"{successful_hours:.6f}"), missing


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("directory", type=Path, nargs="+")
    parser.add_argument("--out", type=Path, default=Path("analysis-out/gpu-hours.csv"),
                        help="output CSV (default: %(default)s)")
    args = parser.parse_args()
    rows, notes = [], []
    for directory in args.directory:
        if not directory.is_dir():
            parser.error(f"run directory does not exist: {directory}")
        row, missing = summarize(directory)
        rows.append(row)
        if missing:
            notes.append(f"{directory.name}: missing {', '.join(missing)}")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(COLUMNS)
        writer.writerows(rows)
    table = [COLUMNS] + [tuple("n/a" if v is None else str(v) for v in row) for row in rows]
    widths = [max(map(len, column)) for column in zip(*table)]
    for row in table:
        print("  ".join(f"{value:<{width}}" for value, width in zip(row, widths)).rstrip())
    for note in notes:
        print(note)


if __name__ == "__main__":
    main()
