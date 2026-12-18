"""
Tuner (task T14): random search over a method's settings on validation windows, same budget
for every method, then the chosen settings on all validation windows for the Round 1 table.

Ranking rule: 50 trials per method, the same validation windows and the same seeds for every
method. The score is the main score, mean in-band NMSE (1 to 200 Hz). Lower is better.

How it stays fair:
  - the tuning windows are a fixed subset of the split, picked from the manifest with
    --subset-seed only, so every method is tuned on exactly the same windows
  - windows whose target has no energy in the band (nobody moving) are left out up front, so
    every trial is scored on the same set
  - a trial that crashes or returns non-finite output scores +inf and is kept in the log
  - trials are drawn with --seed, so a rerun gives the same trials

Search space file (YAML or JSON), one entry per setting:
    f_lo:  {type: float, low: 0.5, high: 5, log: true}
    f_hi:  {type: float, low: 20, high: 200}
    order: {type: choice, values: [2, 4, 6]}
    constraints: ["f_lo < f_hi"]            # optional, only "a < b" and "a <= b"
Settings not listed keep the registry's starting setting (Devika's YAML), so a fixed setting such
as overlap can simply be left out. The first trial is the registry's starting settings when it
has them, or --start if given (it counts toward the 50).

Run from phase_model_study/:
    python -m benchmark.tuner --windows path/to/manifest.csv --split val --method bandpass \\
        --space configs/search_spaces/bandpass.yaml --pipeline conj --trials 50 --final
Writes results/tuning/<method>__<pipeline>__trials.csv and __best.json; with --final also
appends the best setting's rows for all windows of the split to results/results.csv (round 1).
"""

import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np

from benchmark.metrics import bandlimit
from benchmark.runner import BAND_DEFAULT, CUTOFF_DEFAULT, list_windows, load_defaults, run, write_rows


def load_space(path):
    path = Path(path)
    text = path.read_text()
    if path.suffix in (".yaml", ".yml"):
        import yaml
        space = yaml.safe_load(text)
    else:
        space = json.loads(text)
    constraints = space.pop("constraints", []) or []
    for name, spec in space.items():
        kind = spec.get("type")
        if kind in ("float", "int"):
            if not spec["low"] < spec["high"]:
                raise ValueError(f"{name}: low must be below high")
            if spec.get("log") and spec["low"] <= 0:
                raise ValueError(f"{name}: log scale needs low > 0")
        elif kind == "choice":
            if not spec.get("values"):
                raise ValueError(f"{name}: choice needs values")
        else:
            raise ValueError(f"{name}: unknown type {kind!r}")
    return space, [parse_constraint(c) for c in constraints]


def parse_constraint(text):
    for op in ("<=", "<"):
        if op in text:
            a, b = (x.strip() for x in text.split(op))
            return a, op, b
    raise ValueError(f"constraint {text!r}: only 'a < b' or 'a <= b'")


def satisfies(params, constraints):
    for a, op, b in constraints:
        if a in params and b in params:
            if op == "<" and not params[a] < params[b]:
                return False
            if op == "<=" and not params[a] <= params[b]:
                return False
    return True


def sample(space, constraints, rng, max_tries=1000):
    for _ in range(max_tries):
        p = {}
        for name, spec in space.items():
            if spec["type"] == "choice":
                p[name] = spec["values"][int(rng.integers(len(spec["values"])))]
            else:
                lo, hi = float(spec["low"]), float(spec["high"])
                v = float(np.exp(rng.uniform(np.log(lo), np.log(hi)))) if spec.get("log") else float(rng.uniform(lo, hi))
                p[name] = int(round(v)) if spec["type"] == "int" else round(v, 6)
        if satisfies(p, constraints):
            return p
    raise RuntimeError("could not draw settings that satisfy the constraints")


def tuning_subset(windows, max_windows, subset_seed=0):
    windows = sorted(windows, key=str)
    if not max_windows or len(windows) <= max_windows:
        return windows
    rng = np.random.default_rng(subset_seed)
    pick = sorted(rng.choice(len(windows), size=max_windows, replace=False))
    return [windows[i] for i in pick]


def scorable(windows, pipeline, band, target="pipeline"):
    """Windows whose target has energy inside the band (the rest have no defined NMSE)."""
    key = f"theta_clean_{pipeline}" if target == "pipeline" else "true_hp_path_delta"
    keep = []
    for p in windows:
        with np.load(p, allow_pickle=False) as z:
            if key not in z.files:
                continue
            fs = float(z["fs"])
            if np.linalg.norm(bandlimit(np.asarray(z[key], dtype=float), fs, *band)) > 1e-12:
                keep.append(p)
    return keep


def score_trial(windows, method, params, pipeline, registry, band, cutoff, fit_windows):
    t0 = time.perf_counter()
    try:
        rows = run(windows, method, params, pipeline, registry, band, "pipeline", 1, fit_windows, cutoff)
        vals = np.array([float(r["nmse_inband"]) for r in rows], dtype=float)
        score = float(vals.mean()) if len(vals) and np.all(np.isfinite(vals)) else float("inf")
        err = "" if np.isfinite(score) else "non-finite score"
    except Exception as e:                       # a crash is a failed trial, not a stop
        score, err = float("inf"), f"{type(e).__name__}: {e}"
    return score, err, (time.perf_counter() - t0)


def tune(windows, method, space, constraints, pipeline="conj", registry="benchmark.reference",
         trials=50, seed=0, start=None, band=BAND_DEFAULT, cutoff=CUTOFF_DEFAULT, fit_windows=(),
         base_params=None):
    """base_params: settings used for anything the space does not list. start: first trial."""
    rng = np.random.default_rng(seed)
    base = dict(base_params or {})
    log = []
    for i in range(trials):
        params = {**base, **start} if (i == 0 and start) else {**base, **sample(space, constraints, rng)}
        score, err, secs = score_trial(windows, method, params, pipeline, registry, band, cutoff, fit_windows)
        log.append(dict(trial=i, params_json=json.dumps(params, sort_keys=True), mean_nmse_inband=score,
                        n_windows=len(windows), seconds=round(secs, 2), error=err))
        print(f"  trial {i:2d}  {score:.4f}  {params}" + (f"  ({err})" if err else ""), flush=True)
    best = min(log, key=lambda r: r["mean_nmse_inband"])
    return best, log


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--windows", required=True)
    ap.add_argument("--split", default="val")
    ap.add_argument("--method", required=True)
    ap.add_argument("--space", required=True, help="search space file (.yaml or .json)")
    ap.add_argument("--pipeline", default="conj")
    ap.add_argument("--registry", default="benchmark.reference")
    ap.add_argument("--trials", type=int, default=50)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--start", default=None,
                    help="JSON settings for the first trial (default: the registry's starting settings)")
    ap.add_argument("--max-windows", type=int, default=100, help="tuning subset size (0 = all)")
    ap.add_argument("--subset-seed", type=int, default=0)
    ap.add_argument("--band", nargs=2, type=float, default=list(BAND_DEFAULT))
    ap.add_argument("--cutoff", type=float, default=CUTOFF_DEFAULT)
    ap.add_argument("--fit-split", default=None)
    ap.add_argument("--final", action="store_true", help="run the best setting on all windows of the split")
    ap.add_argument("--round", type=int, default=1)
    ap.add_argument("--out-dir", default="results")
    args = ap.parse_args()

    space, constraints = load_space(args.space)
    all_windows = list_windows(args.windows, args.split)
    if not all_windows:
        raise SystemExit("no windows found (check --windows and --split)")
    band = tuple(args.band)
    usable = scorable(all_windows, args.pipeline, band)
    sub = tuning_subset(usable, args.max_windows, args.subset_seed)
    fit = list_windows(args.windows, args.fit_split) if args.fit_split else ()
    print(f"{args.method} on {args.pipeline}: {len(all_windows)} windows in '{args.split}', "
          f"{len(usable)} with motion in the band, tuning on {len(sub)}, {args.trials} trials")

    base = load_defaults(args.registry).get(args.method, {})
    start = json.loads(args.start) if args.start else (base or None)
    best, log = tune(sub, args.method, space, constraints, args.pipeline, args.registry, args.trials,
                     args.seed, start, band, args.cutoff, fit, base)
    out = Path(args.out_dir) / "tuning"
    out.mkdir(parents=True, exist_ok=True)
    stem = f"{args.method}__{args.pipeline}"
    with open(out / f"{stem}__trials.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(log[0].keys()))
        w.writeheader()
        w.writerows(log)
    if not np.isfinite(best["mean_nmse_inband"]):
        raise SystemExit("every trial failed; see the trials file")
    summary = dict(method=args.method, pipeline=args.pipeline, params=json.loads(best["params_json"]),
                   starting_settings=base, first_trial=start,
                   mean_nmse_inband_tuning=best["mean_nmse_inband"], trials=args.trials, seed=args.seed,
                   tuning_windows=[str(p) for p in sub], split=args.split, band=list(band), cutoff=args.cutoff)
    (out / f"{stem}__best.json").write_text(json.dumps(summary, indent=2))
    print(f"best: {best['params_json']}  mean in-band NMSE {best['mean_nmse_inband']:.4f} (trial {best['trial']})")

    if args.final:
        rows = run(usable, args.method, summary["params"], args.pipeline, args.registry, band,
                   "pipeline", args.round, fit, args.cutoff)
        write_rows(rows, Path(args.out_dir) / "results.csv")
        vals = [float(r["nmse_inband"]) for r in rows]
        print(f"final: {len(rows)} windows, mean in-band NMSE {np.mean(vals):.4f} -> {args.out_dir}/results.csv")


if __name__ == "__main__":
    main()
