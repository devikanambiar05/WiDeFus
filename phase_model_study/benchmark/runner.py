"""
Benchmark runner (task K2, Contract v1): pipeline -> method -> scores -> results.csv.

For every window file (.npz, Contract v1 fields) it
  1. turns the CSI into the method's input with the chosen pipeline
     (benchmark/pipelines.py: paper, conj, conj_static_removed or amplitude; low-pass at --cutoff,
     default 200 Hz as in the ranking rule; real windows with packet times are brought to 500 Hz),
  2. runs the method                                                   (est = method.extract_human(theta, fs)),
  3. scores est against the target theta_clean_<pipeline>  (or true_hp_path_delta with --target purity),
  4. writes one row per window to results.csv, with the Contract v1 columns.

Real windows (is_real) have no target: they get a row with empty scores and are scored later by
the classifier.

The target theta_clean_<pipeline> in a window file must have been made with the same pipeline
and the same cutoff, from the noise-free, offset-free CSI.

Methods come from a registry module with a METHODS dict (name -> class). The default,
benchmark.reference, only holds test stand-ins (identity, bandpass). Devika's methods are used
through a registry that imports them, e.g. --registry vendor.comparison_registry

Run from phase_model_study/:
    python -m benchmark.runner --windows path/to/manifest.csv --split val --method bandpass \\
        --params '{"f_lo": 2, "f_hi": 60}' --pipeline conj --round 1 --out results/results.csv
--windows takes a manifest.csv (column 'path', optional 'split') or a folder of .npz files.
"""

import argparse
import csv
import importlib
import json
import time
from pathlib import Path

import numpy as np

from benchmark.metrics import nmse, inband_nmse, corr, snr_gain_db
from benchmark.pipelines import VARIANTS, make_theta

COLUMNS = ["method", "params_json", "pipeline", "mode", "motion", "snr_db", "offset_model", "ratio",
           "env_id", "window_id", "split", "round", "nmse_inband", "nmse_full", "corr",
           "snr_gain_db", "runtime_ms", "seed"]
BAND_DEFAULT = (1.0, 200.0)       # ranking rule
CUTOFF_DEFAULT = 200.0           # pipeline low-pass, ranking rule
FS_OUT = 500.0                   # real windows are resampled to this rate


def list_windows(src, split=None):
    src = Path(src)
    if src.is_dir():
        paths = sorted(src.glob("*.npz"))
        return paths if split is None else [p for p in paths if _field(p, "split") == split]
    with open(src) as fh:
        rows = list(csv.DictReader(fh))
    base = src.parent
    out = []
    for r in rows:
        if split is not None and r.get("split", split) != split:
            continue
        p = Path(r["path"])
        out.append(p if p.is_absolute() else base / p)
    return out


def _field(path, key):
    with np.load(path, allow_pickle=False) as z:
        return str(z[key]) if key in z.files else None


def load_defaults(name):
    """Starting settings per method from the registry (Devika's YAML), or {} if it has none."""
    return dict(getattr(importlib.import_module(name), "DEFAULTS", {}) or {})


def load_registry(name):
    """Returns (METHODS, PIPELINES). Pipelines in a registry are ignored by the runner, which
    always uses benchmark/pipelines.py, so every method sees exactly the same input."""
    mod = importlib.import_module(name)
    return mod.METHODS, getattr(mod, "PIPELINES", {})


def _scalar(z, key, default=""):
    if key not in z.files:
        return default
    v = z[key]
    return v.item() if v.shape == () else v


def prepare(z, pipeline_name, cutoff_hz):
    """Pipeline output for one window and its sample rate."""
    fs = float(_scalar(z, "fs"))
    t = z["t"] if bool(_scalar(z, "is_real", False)) and "t" in z.files else None
    theta = make_theta(z["csi"], fs, pipeline_name, cutoff_hz=cutoff_hz, t=t, fs_out=FS_OUT)
    return np.asarray(theta, dtype=float), (FS_OUT if t is not None else fs)


def score_window(path, method, method_name, params, pipeline_name, band, target, round_no, cutoff_hz):
    with np.load(path, allow_pickle=False) as z:
        theta, fs = prepare(z, pipeline_name, cutoff_hz)
        meta = json.loads(str(_scalar(z, "meta_json", "{}")) or "{}")
        is_real = bool(_scalar(z, "is_real", False))
        key = f"theta_clean_{pipeline_name}" if target == "pipeline" else "true_hp_path_delta"
        truth = None if is_real or key not in z.files else np.asarray(z[key], dtype=float)
        row = dict(method=method_name, params_json=json.dumps(params, sort_keys=True),
                   pipeline=pipeline_name, mode=meta.get("mode", ""),
                   motion=str(_scalar(z, "label")), snr_db=meta.get("snr_db", ""),
                   offset_model=meta.get("offset_model", ""), ratio=meta.get("ratio", ""),
                   env_id=str(_scalar(z, "environment_id")), window_id=str(_scalar(z, "window_id")),
                   split=str(_scalar(z, "split")), round=round_no, seed=meta.get("seed", ""))

    t0 = time.perf_counter()
    est = np.asarray(method.extract_human(theta, fs), dtype=float)
    row["runtime_ms"] = round((time.perf_counter() - t0) * 1e3, 3)
    if est.shape != theta.shape:
        raise ValueError(f"{method_name} returned shape {est.shape} for input {theta.shape} ({path})")

    if truth is None:
        row.update(nmse_inband="", nmse_full="", corr="", snr_gain_db="")
        return row
    if truth.ndim == 1 and theta.ndim == 2:          # one purity trace for all subcarriers
        truth = np.repeat(truth[:, None], theta.shape[1], axis=1)
    if truth.shape != theta.shape:
        raise ValueError(f"target {key} has shape {truth.shape}, pipeline output {theta.shape} ({path})")
    row.update(nmse_inband=inband_nmse(est, truth, fs, *band), nmse_full=nmse(est, truth),
               corr=corr(est, truth), snr_gain_db=snr_gain_db(theta, est, truth))
    return row


def run(windows, method_name, params, pipeline_name, registry="benchmark.reference",
        band=BAND_DEFAULT, target="pipeline", round_no=1, fit_windows=(), cutoff_hz=CUTOFF_DEFAULT):
    method = build_method(method_name, params, pipeline_name, registry, fit_windows, cutoff_hz)
    return [score_window(p, method, method_name, params, pipeline_name, band, target, round_no, cutoff_hz)
            for p in windows]


def build_method(method_name, params, pipeline_name, registry="benchmark.reference", fit_windows=(),
                 cutoff_hz=CUTOFF_DEFAULT):
    """The method with these settings, fitted on fit_windows if given (learned methods only)."""
    methods, _ = load_registry(registry)
    if method_name not in methods:
        raise KeyError(f"method '{method_name}' not in {registry}: {sorted(methods)}")
    if pipeline_name not in VARIANTS:
        raise KeyError(f"pipeline '{pipeline_name}' is not one of {VARIANTS}")
    method = methods[method_name](**params)
    if fit_windows:                                   # learned methods only; others ignore fit
        thetas, fs = [], None
        for p in fit_windows:
            with np.load(p, allow_pickle=False) as z:
                th, fs = prepare(z, pipeline_name, cutoff_hz)
                thetas.append(th)
        method.fit(thetas, fs)
    return method


def write_rows(rows, out):
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    new = not out.exists()
    with open(out, "a", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=COLUMNS)
        if new:
            w.writeheader()
        w.writerows(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--windows", required=True, help="manifest.csv or a folder of .npz windows")
    ap.add_argument("--split", default=None, help="only windows of this split (e.g. val)")
    ap.add_argument("--method", required=True)
    ap.add_argument("--params", default=None,
                    help="method parameters as JSON (default: the registry's starting settings, else {})")
    ap.add_argument("--pipeline", default="conj")
    ap.add_argument("--registry", default="benchmark.reference")
    ap.add_argument("--band", nargs=2, type=float, default=list(BAND_DEFAULT), metavar=("F_LO", "F_HI"))
    ap.add_argument("--cutoff", type=float, default=CUTOFF_DEFAULT, help="pipeline low-pass, Hz")
    ap.add_argument("--target", choices=["pipeline", "purity"], default="pipeline")
    ap.add_argument("--round", type=int, default=1)
    ap.add_argument("--fit-split", default=None, help="split used to fit learned methods, e.g. train")
    ap.add_argument("--out", default="results/results.csv")
    args = ap.parse_args()

    windows = list_windows(args.windows, args.split)
    if not windows:
        raise SystemExit("no windows found (check --windows and --split)")
    fit = list_windows(args.windows, args.fit_split) if args.fit_split else ()
    params = json.loads(args.params) if args.params is not None else load_defaults(args.registry).get(args.method, {})
    print(f"{args.method} settings: {params}")
    rows = run(windows, args.method, params, args.pipeline, args.registry,
               tuple(args.band), args.target, args.round, fit, args.cutoff)
    write_rows(rows, args.out)
    scored = [float(r["nmse_inband"]) for r in rows
              if r["nmse_inband"] != "" and np.isfinite(float(r["nmse_inband"]))]
    msg = f"{len(rows)} windows -> {args.out}"
    if scored:
        msg += f"; mean in-band NMSE {np.mean(scored):.4f} over {len(scored)} scored windows"
    print(msg)


if __name__ == "__main__":
    main()
