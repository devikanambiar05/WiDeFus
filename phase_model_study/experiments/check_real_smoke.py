"""
Do all methods run on real OPERAnet windows, and how long do they take? No scores.

The ranking rule scores real data only with settings tuned on Devika's simulated windows, so
this check reads nothing that could steer a choice: per method it reports whether every output
has the right shape and is finite, the output/input size (to catch a method that returns its
input unchanged on real data), how many outputs are flat (no change over time, e.g. PCA
keeping no component returns only the column means), and the time per window. Flat outputs
matter for the motion proxy: if a method flattens most still windows of a recording, its
proxy (moving / still energy) becomes a meaningless huge number.
Development persons only: held-out windows are refused.

    python -m experiments.check_real_smoke --windows ~/research/data/operanet_windows/manifest.csv
Settings: each method's starting settings (methods.registry). Prints a table, writes nothing.
"""

import argparse
import csv
import time
from pathlib import Path

import numpy as np

from benchmark.runner import CUTOFF_DEFAULT, load_defaults, load_registry, prepare

REG = "methods.registry"
DEV = ("One", "Two", "Three", "Six")


def pick(manifest, per_person, seed=0):
    with open(manifest) as fh:
        rows = list(csv.DictReader(fh))
    skipped = sum(r.get("split", "dev") != "dev" for r in rows)
    if skipped:
        print(f"note: {skipped} held-out rows in the manifest are skipped")
    rng = np.random.default_rng(seed)
    chosen = []
    for person in DEV:
        mine = [r for r in rows if r.get("person") == person and r.get("split", "dev") == "dev"]
        idx = rng.choice(len(mine), min(per_person, len(mine)), replace=False) if mine else []
        chosen += [mine[i] for i in sorted(idx)]
    base = Path(manifest).parent
    return [(r, Path(r["path"]) if Path(r["path"]).is_absolute() else base / r["path"]) for r in chosen]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--windows", required=True, help="manifest.csv from tools/export_operanet_windows.py")
    ap.add_argument("--per-person", type=int, default=5)
    ap.add_argument("--pipeline", default="conj")
    args = ap.parse_args()

    picked = pick(args.windows, args.per_person)
    if not picked:
        raise SystemExit("no development-person windows found in the manifest")
    inputs = []
    for row, path in picked:
        with np.load(path, allow_pickle=False) as z:
            if not bool(z["is_real"]) or str(z["split"]) != "dev":
                raise SystemExit(f"{path} is not a development real window")
            inputs.append(prepare(z, args.pipeline, CUTOFF_DEFAULT))
    people = sorted({r["person"] for r, _ in picked})
    print(f"{len(inputs)} windows from {', '.join(people)}; input shape {inputs[0][0].shape} at {inputs[0][1]:.0f} Hz\n")

    methods, _ = load_registry(REG)
    defaults = load_defaults(REG)
    print(f"{'method':22s} {'ok':>5s} {'out/in size':>18s} {'flat':>9s} {'ms median':>10s} {'ms max':>8s}")
    for name, cls in methods.items():
        m = cls(**defaults.get(name, {}))
        ok, ratio, ms, flat = 0, [], [], 0
        for theta, fs in inputs:
            t0 = time.perf_counter()
            try:
                est = np.asarray(m.extract_human(theta, fs), dtype=float)
            except Exception as exc:                       # report and go on with the others
                print(f"  {name}: {type(exc).__name__}: {exc}")
                continue
            ms.append((time.perf_counter() - t0) * 1e3)
            if est.shape == theta.shape and np.all(np.isfinite(est)):
                ok += 1
                ratio.append(np.linalg.norm(est) / np.linalg.norm(theta))
                flat += float(np.max(np.ptp(est, axis=0))) <= 1e-12 * float(np.max(np.abs(theta)))
        spread = f"{min(ratio):.2f} to {max(ratio):.2f}" if ratio else "-"
        print(f"{name:22s} {ok:2d}/{len(inputs):<2d} {spread:>18s} {flat:9d} "
              f"{(np.median(ms) if ms else float('nan')):10.1f} {(max(ms) if ms else float('nan')):8.1f}")


if __name__ == "__main__":
    main()
