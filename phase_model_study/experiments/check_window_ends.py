"""
Does any method lose points only because of how it treats the two ends of a 2 s window?

Found 29 Dec 2026: scipy's zero-phase filter continues the signal past the ends before it filters.
By default it mirrors it around the end sample (padtype "odd"). That suits a smooth signal. The input
here is a phase difference, where one sample is mostly noise, so the continuation starts from a wrong
level and the filter turns that step into a slow swing that lasts for tenths of a second. A plain mirror
("even") over the whole window does not.

1. Pure noise in: how much is left at the ends and in the middle, for each way of continuing the signal.
2. Butterworth tuned with each of the two, same trials and windows as experiments/check_our_methods.py.
3. Every other method at its tuned settings (docs/our_methods.md): error at the ends against the middle,
   and the score when the method sees the window with its ends mirrored outwards.

Run from phase_model_study/ (about 5 minutes):
    python -m experiments.check_window_ends
Output: results/check_window_ends.txt
"""

import argparse
import contextlib
import io
import json
import tempfile
from pathlib import Path

import numpy as np
from scipy.signal import butter, sosfiltfilt

from benchmark.metrics import inband_nmse
from benchmark.pipelines import make_theta
from benchmark.runner import run
from benchmark.tuner import load_space, tune
from experiments.method_testbed import write_windows
from methods.registry import METHODS

FS, END, PAD = 500.0, 100, 256                 # rate; 0.2 s counted as "end"; samples mirrored on each side
WAYS = {"odd, short (scipy's default)": {}, "odd, whole window": dict(padlen=-1),
        "even, short": dict(padtype="even"), "even, whole window": dict(padtype="even", padlen=-1)}
TUNED = {
    "stft_mask": dict(win_s=0.49, overlap=0.75, f_lo_hz=3.7, f_hi_hz=33.7, thr_scale=0.51),
    "swt_denoise": dict(wavelet="sym4", level=3, thr_scale=3.01),
    "pca_denoise": dict(rule="noise_floor", floor_scale=1.49, scale="std"),
    "robust_pca": dict(lam_scale=0.95),
    "ssa_denoise": dict(win_s=0.82, n_components=3, channels="joint"),
    "swt_pca": dict(order="swt_first", wavelet="db4", level=2, thr_scale=1.87, floor_scale=1.67),
    "hg_projection": dict(f_max_hz=34.7),
    "hg_sparse": dict(f_max_hz=42.5, alpha_h=0.048, alpha_d=0.087, eps_rel=1.9e-4),
}


def bandpass(x, lo, hi, order=4, padlen=None, **how):
    if padlen == -1:
        padlen = len(x) - 1
    return sosfiltfilt(butter(order, [lo, hi], btype="bandpass", fs=FS, output="sos"), x, axis=0,
                       padlen=padlen, **how)


class EvenButterworth(METHODS["butterworth_bandpass"]):
    """Devika's filter with the ends mirrored over the whole window. Not in the benchmark."""
    name = "butterworth_even"

    def extract_human(self, theta, fs, aux=None):
        return bandpass(np.asarray(theta, dtype=float), self.f_lo_hz, self.f_hi_hz, self.order,
                        padtype="even", padlen=-1)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--trials", type=int, default=50)
    ap.add_argument("--envs", type=int, default=12)
    ap.add_argument("--methods", nargs="*", default=list(TUNED))
    ap.add_argument("--out", default="results/check_window_ends.txt")
    args = ap.parse_args(argv)
    out = ["1. White phase noise through a 1 to 30 Hz band-pass: what is left (rms, rad per sample)",
           f"{'the signal is continued':<32}{'first 0.1 s':>14}{'0.1 to 0.5 s':>14}{'middle':>10}"]
    noise = np.diff(np.random.default_rng(0).standard_normal((1000, 400)) * 0.035, axis=0)
    rms = lambda a: float(np.sqrt(np.mean(a ** 2)))
    for name, how in WAYS.items():
        y = bandpass(noise, 1.0, 30.0, **how)
        out.append(f"{name:<32}{rms(y[:50]):>14.5f}{rms(y[50:250]):>14.5f}{rms(y[400:600]):>10.5f}")

    METHODS["butterworth_even"] = EvenButterworth             # only inside this script
    out += ["", f"2. Butterworth, {args.trials} trials each (in-band NMSE, lower is better)",
            f"{'method':<24}{'tuning':>8}{'check':>8}   settings"]
    try:
        with tempfile.TemporaryDirectory() as tmp:
            val = write_windows(Path(tmp) / "val", envs=args.envs, seed=0, split="val")
            test = write_windows(Path(tmp) / "test", envs=args.envs, seed=1, split="test")
            start = dict(f_lo_hz=1.0, f_hi_hz=200.0, order=4)
            space, cons = load_space("configs/search_spaces/butterworth_bandpass.yaml")
            for name in ("butterworth_bandpass", "butterworth_even"):
                with contextlib.redirect_stdout(io.StringIO()):
                    best, _ = tune(val, name, space, cons, registry="methods.registry", trials=args.trials,
                                   start=start, base_params=start)
                params = json.loads(best["params_json"])
                score = np.mean([r["nmse_inband"] for r in run(test, name, params, "conj", registry="methods.registry")])
                out.append(f"{name:<24}{best['mean_nmse_inband']:>8.3f}{score:>8.3f}   {best['params_json']}")

            out += ["", "3. The other methods on the check windows",
                    f"{'method':<24}{'NMSE':>8}{'with ends mirrored out':>25}{'error at the ends / in the middle':>36}"]
            data = []
            for p in map(str, test):
                with np.load(p) as d:
                    data.append((make_theta(d["csi"], float(d["fs"]), "conj", 200.0), d["theta_clean_conj"]))
            from methods.registry import DEFAULTS
            for name in args.methods:
                m = METHODS[name](**{**DEFAULTS[name], **TUNED[name]})
                a, b, ends, mid = [], [], [], []
                for x, y in data:
                    e = m.extract_human(x, FS)
                    wide = m.extract_human(np.pad(x, ((PAD, PAD), (0, 0)), mode="symmetric"), FS)[PAD:-PAD]
                    a.append(inband_nmse(e, y, FS, 1.0, 200.0)), b.append(inband_nmse(wide, y, FS, 1.0, 200.0))
                    err = (e - y) ** 2 / np.mean(y ** 2)
                    ends.append(np.r_[err[:END], err[-END:]].mean()), mid.append(err[END:-END].mean())
                out.append(f"{name:<24}{np.mean(a):>8.3f}{np.mean(b):>25.3f}{np.mean(ends) / np.mean(mid):>36.2f}")
    finally:
        METHODS.pop("butterworth_even", None)
    text = "\n".join(out)
    Path(args.out).parent.mkdir(exist_ok=True)
    Path(args.out).write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
