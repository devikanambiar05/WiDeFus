"""
Merge results.csv files from separate runs (one per method or per machine) into one.
Refuses files with other columns than the runner's, and the same row (method, settings,
pipeline, window, round) twice.

    python -m tools.merge_results results/cloud/*/results.csv --out results/results_round1.csv
"""

import argparse
import csv
from pathlib import Path

from benchmark.runner import COLUMNS

KEY = ("method", "params_json", "pipeline", "window_id", "round")


def merge(paths, out):
    rows, seen = [], {}
    for p in paths:
        with open(p, newline="") as fh:
            r = csv.DictReader(fh)
            if r.fieldnames != COLUMNS:
                raise SystemExit(f"{p}: columns are not the runner's")
            for row in r:
                k = tuple(row[c] for c in KEY)
                if k in seen:
                    raise SystemExit(f"{p}: row {k} is also in {seen[k]}")
                seen[k] = p
                rows.append(row)
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=COLUMNS)
        w.writeheader()
        w.writerows(rows)
    return len(rows)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+")
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    files = [f for f in args.files if Path(f).exists()]
    for f in sorted(set(args.files) - set(files)):
        print(f"skipped (missing): {f}")
    if not files:
        raise SystemExit("no results files")
    n = merge(files, args.out)
    print(f"{n} rows from {len(files)} files -> {args.out}")


if __name__ == "__main__":
    main()
