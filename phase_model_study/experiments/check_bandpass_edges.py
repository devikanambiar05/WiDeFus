"""
Why do band-pass filters lower the motion-vs-still proxy on real data?

Observed: identity 9.7x, band-pass 2-80 Hz 5.6x, band-pass 60-200 Hz 3.6x (full runs), although a
band-pass that keeps 2-80 Hz should leave the 2-80 Hz energy almost unchanged.

Suspicion: a zero-phase filter on a 2 s window rings at the window edges, and that ringing adds
energy to still windows (which have little of their own), so the ratio drops.

Test: compare the proxy computed on the whole window with the proxy computed after cutting
0.2 s from each end. If edge ringing is the cause, cutting the edges brings the filtered ratios
back close to identity. Also reports how long the pipeline and the filter take per window, to plan
the tuning time.

Run from phase_model_study/:
    python -m experiments.check_bandpass_edges --windows ~/research/data/operanet_windows/manifest.csv
"""

import argparse
import time

import numpy as np

from benchmark.classifier import read_manifest
from benchmark.pipelines import make_theta
from vendor.comparison_registry import METHODS

FS = 500.0
FILTERS = {
    "identity": ("identity", {}),
    "butterworth 1-200": ("butterworth_bandpass", dict(f_lo_hz=1.0, f_hi_hz=200.0, order=4)),
    "butterworth 2-80": ("butterworth_bandpass", dict(f_lo_hz=2.0, f_hi_hz=80.0, order=4)),
}


def band_energy(x, lo=2.0, hi=80.0, trim=0):
    if trim:
        x = x[trim:-trim]
    x = x - x.mean(axis=0)
    p = (np.abs(np.fft.rfft(x, axis=0)) ** 2).sum(axis=1)   # no taper, same as the classifier proxy
    f = np.fft.rfftfreq(len(x), 1 / FS)
    return float(p[(f >= lo) & (f <= hi)].sum())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--windows", required=True)
    ap.add_argument("--n", type=int, default=80, help="windows per class")
    ap.add_argument("--trim-s", type=float, default=0.2)
    args = ap.parse_args()

    rows = read_manifest(args.windows)
    rng = np.random.default_rng(0)
    pick = {}
    for lab in ("noactivity", "walk"):
        pool = [r for r in rows if r["label"] == lab]
        pick[lab] = list(rng.choice(pool, size=min(args.n, len(pool)), replace=False))
    trim = int(args.trim_s * FS)
    methods = {k: METHODS[m](**p) for k, (m, p) in FILTERS.items()}
    energy = {k: {lab: {"full": [], "trim": []} for lab in pick} for k in FILTERS}
    t_pipe, t_filt = [], []

    for lab, rs in pick.items():
        for r in rs:
            z = np.load(r["abs_path"])
            t0 = time.perf_counter()
            th = make_theta(z["csi"], float(z["fs"]), "conj", cutoff_hz=200.0, t=z["t"])
            t_pipe.append(time.perf_counter() - t0)
            for k, m in methods.items():
                t0 = time.perf_counter()
                est = m.extract_human(th, FS)
                if k == "butterworth 1-200":
                    t_filt.append(time.perf_counter() - t0)
                energy[k][lab]["full"].append(band_energy(est))
                energy[k][lab]["trim"].append(band_energy(est, trim=trim))

    print(f"{len(pick['noactivity'])} still and {len(pick['walk'])} walking windows, proxy = median walking / median still energy, 2-80 Hz")
    print(f"{'':20s} {'whole window':>14s} {'edges cut':>12s} {'still energy, cut/whole':>26s}")
    for k in FILTERS:
        e = energy[k]
        full = np.median(e["walk"]["full"]) / np.median(e["noactivity"]["full"])
        cut = np.median(e["walk"]["trim"]) / np.median(e["noactivity"]["trim"])
        still_share = np.median(np.array(e["noactivity"]["trim"]) / np.array(e["noactivity"]["full"]))
        print(f"{k:20s} {full:13.2f}x {cut:11.2f}x {still_share:25.2f}")
    print(f"\ntiming per window: pipeline {1e3 * np.median(t_pipe):.1f} ms, butterworth {1e3 * np.median(t_filt):.1f} ms")
    print("(cutting 0.2 s from each end keeps 80% of the window; with no edge effect, 'still energy, "
          "cut/whole' is about 0.8 for every filter)")


if __name__ == "__main__":
    main()
