"""
Check of our methods' search ranges (docs/our_methods.md), with Devika's Butterworth, STFT mask
and SWT alongside for scale (her HG methods wait for her fix of their window coverage).
Not the benchmark: it uses our two-antenna test windows (experiments/method_testbed.py), not her
simulator v2 benchmark set, and nothing here enters the ranking.

Steps: make 48 tuning windows (seed 0) and 48 separate check windows (seed 1, other rooms), tune
every method with the real tuner (50 trials, same windows, same seed), then score each winner on
the check windows. A winner sitting at the edge of its range would mean the range is too narrow.

    python -m experiments.check_our_methods            # about 25 minutes, mostly Robust PCA and SSA
Writes results/our_methods_check.csv and prints the table.
"""

import argparse
import csv
import json
import tempfile
from pathlib import Path

import numpy as np

from benchmark.runner import load_defaults, run
from benchmark.tuner import load_space, tune
from experiments.method_testbed import write_windows

REG = "methods.registry"
METHODS = ("butterworth_bandpass", "stft_mask", "swt_denoise", "pca_denoise", "robust_pca", "ssa_denoise",
           "swt_pca", "hg_projection", "hg_sparse")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--trials", type=int, default=50)
    ap.add_argument("--envs", type=int, default=12)
    ap.add_argument("--out", default="results/our_methods_check.csv")
    args = ap.parse_args()

    with tempfile.TemporaryDirectory() as tmp:
        val = write_windows(Path(tmp) / "val", envs=args.envs, seed=0, split="val")
        test = write_windows(Path(tmp) / "test", envs=args.envs, seed=1, split="test")
        defaults = load_defaults(REG)
        ident = np.mean([r["nmse_inband"] for r in run(test, "identity", {}, "conj", registry=REG)])
        table = [dict(method="identity", params_json="{}", nmse_tuning="", nmse_check=round(ident, 4),
                      ms_per_window=0)]
        for name in METHODS:
            space, cons = load_space(f"configs/search_spaces/{name}.yaml")
            print(f"tuning {name}")
            best, _ = tune(val, name, space, cons, registry=REG, trials=args.trials, seed=0,
                           start=defaults[name], base_params=defaults[name])
            params = json.loads(best["params_json"])
            rows = run(test, name, params, "conj", registry=REG)
            table.append(dict(method=name, params_json=json.dumps(params, sort_keys=True),
                              nmse_tuning=round(best["mean_nmse_inband"], 4),
                              nmse_check=round(float(np.mean([r["nmse_inband"] for r in rows])), 4),
                              ms_per_window=round(float(np.median([r["runtime_ms"] for r in rows])), 1)))

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(table[0].keys()))
        w.writeheader()
        w.writerows(table)
    print(f"\n{'method':22s} {'tuning':>7s} {'check':>7s} {'ms':>7s}  settings")
    for r in table:
        print(f"{r['method']:22s} {str(r['nmse_tuning']):>7s} {r['nmse_check']:7.3f} {r['ms_per_window']:7}  {r['params_json']}")
    print(f"-> {out}")


if __name__ == "__main__":
    main()
