"""
Experiment 1: does the WiDeFus Hermite-Gaussian decomposition recover the human-path phase?

Same pipeline as the paper (unwrap -> Butterworth -> phase difference -> sparse HG decomposition
-> keep Ch modes -> Wiener), run on the same simulated motions under two worlds:

  mode="paper"     phases of all paths simply add            (the paper's Eq. 7 assumption)
  mode="physical"  complex path vectors add, then take angle (what a real receiver measures)

Ground truth for both: Delta theta_h = phase increment of the human path itself
(the quantity the paper says it extracts, Eq. 8).

Varied:  motion (4) x mode (2) x packet phase offsets (2) x DIP type (2) x LPF cutoff (3) x seed (3)
Fixed :  K = 20 HG modes, sigma = 100 samples (Devika's provisional choice).
         The penalty weights (alpha_h, alpha_d) are tuned first to give the paper its best case
         in its own world (paper mode, no offsets, random DIP, 10 Hz LPF, separate tuning seed),
         then frozen for every other condition.

Metrics (truth = human-path phase increment):
  * cos_h      : cosine similarity output vs truth (shape + sign, 1 = perfect, 0 = unrelated)
  * relerr_h   : ||output - truth|| / ||truth||   (0 = perfect, 1 = no better than outputting 0)
  * gain_h     : ||output|| / ||truth||           (1 = right size)
  * hg_ceiling_corr : best a plain least-squares HG projection of the measured signal can do
                      (no thresholding), i.e. a ceiling that no choice of lambda can beat
  * static_removed_corr : a simple physics-aware baseline (subtract the time-mean of complex CSI,
                      then take phase differences). Shows whether the information is recoverable.
  * dominant_hz vs doppler_hz : where the measured signal's energy actually sits

Run from phase_model_study/:
    python -m experiments.exp1_paper_vs_physical            # full grid (a few minutes)
    python -m experiments.exp1_paper_vs_physical --quick    # 1 seed, quick look
    python -m experiments.exp1_paper_vs_physical --sweep    # + K/sigma rescue sweep
Outputs: results/exp1_results.csv, results/exp1_summary.txt, figures/exp1_*.png
"""

import argparse
import csv
import itertools
from dataclasses import replace
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from core.simulator import SimulationConfig, generate_csi
from core.preprocessing import (
    extract_unwrapped_phase,
    butterworth_filter,
    compute_phase_difference,
)
from core.hermite_basis import generate_hermite_basis
from core.sparse_decomp import (
    default_lambdas,
    sparse_decompose,
    reconstruct_hp,
    wiener_denoise,
)

MOTIONS = ["arm_swing", "walking", "sitting_standing", "falling"]
MODES = ["paper", "physical"]
OFFSETS = [False, True]
DIPS = ["random", "coupled"]
CUTOFFS = [10.0, 60.0, None]          # None = no low-pass filter

K_DEFAULT, SIGMA_DEFAULT = 20, 100.0
ALPHA_GRID_H = [0.001, 0.005, 0.01, 0.02, 0.05, 0.1]
ALPHA_GRID_D = [0.05, 0.1, 0.2, 0.5, 1.0]
TUNE_SEED = 100
MOTION_JITTER = 0.3      # each seed gets a different trajectory (+/-30% amplitude, speed, timing)


# ------------------------------------------------------------------ helpers
def cos_sim(a, b):
    a, b = np.ravel(a), np.ravel(b)
    den = np.linalg.norm(a) * np.linalg.norm(b)
    return float(a @ b / den) if den > 0 else 0.0


def corr(a, b):
    a = np.ravel(a) - np.mean(a)
    b = np.ravel(b) - np.mean(b)
    den = np.linalg.norm(a) * np.linalg.norm(b)
    return float(a @ b / den) if den > 0 else 0.0


def rel_err(est, true):
    return float(np.linalg.norm(est - true) / max(np.linalg.norm(true), 1e-12))


def ls_projection(H, X):
    coef, *_ = np.linalg.lstsq(H, X, rcond=None)
    return H @ coef


def dominant_freq(X, fs):
    Xc = X - X.mean(axis=0, keepdims=True)
    spec = np.mean(np.abs(np.fft.rfft(Xc, axis=0)), axis=1)
    f = np.fft.rfftfreq(X.shape[0], 1 / fs)
    spec[0] = 0
    return float(f[np.argmax(spec)])


def measured_theta(csi, fs, cutoff):
    _, unwrapped = extract_unwrapped_phase(csi)
    if cutoff is not None:
        unwrapped = butterworth_filter(unwrapped, sampling_rate=fs, cutoff=cutoff, filter_order=4)
    return compute_phase_difference(unwrapped)


def static_removed_theta(csi, fs, cutoff):
    """Physics-aware baseline: remove the static vector (time-mean of complex CSI), then the phase
    follows the moving path. Same LPF + differencing as the main pipeline."""
    dyn = csi - csi.mean(axis=0, keepdims=True)
    return measured_theta(dyn, fs, cutoff)


def run_pipeline(Theta, H, alphas):
    lam_h, lam_d = default_lambdas(Theta, H, *alphas)
    out = sparse_decompose(Theta, H, lam_h, lam_d)
    hp, keep = reconstruct_hp(H, out["Ch"])
    hp_w = wiener_denoise(hp)
    total = H @ (out["Ch"] + out["Cd"])
    cd_share = float(np.sum((H @ out["Cd"]) ** 2) / max(np.sum(total ** 2), 1e-20))
    return hp_w, keep, cd_share, out["iterations"]


# ------------------------------------------------------------------ fair tuning
def tune_alphas():
    """Pick (alpha_h, alpha_d) that minimise mean relerr in the PAPER world (its best case)."""
    base = replace(SimulationConfig(), random_seed=TUNE_SEED)
    fs = base.sampling_rate
    H = generate_hermite_basis(base.num_samples - 1, num_basis=K_DEFAULT, sigma=SIGMA_DEFAULT)
    data = []
    for motion in MOTIONS:
        d = generate_csi(base, motion_type=motion, mode="paper", phase_offset=False, dip_mode="random",
                         motion_jitter=MOTION_JITTER)
        data.append((measured_theta(d["csi"], fs, 10.0), d["true_hp_path_delta"]))
    table = {}
    for ah, ad in itertools.product(ALPHA_GRID_H, ALPHA_GRID_D):
        errs = [rel_err(run_pipeline(Th, H, (ah, ad))[0], tr) for Th, tr in data]
        table[(ah, ad)] = float(np.mean(errs))
    best = min(table, key=table.get)
    lines = ["=== alpha tuning in the paper's own world (mean relerr over 4 motions) ===",
             "alpha_h \\ alpha_d " + "".join(f"{ad:>8}" for ad in ALPHA_GRID_D)]
    for ah in ALPHA_GRID_H:
        lines.append(f"{ah:<18}" + "".join(f"{table[(ah, ad)]:8.3f}" for ad in ALPHA_GRID_D))
    lines.append(f"chosen (alpha_h, alpha_d) = {best}  ->  relerr {table[best]:.3f}")
    text = "\n".join(lines)
    return best, text


# ------------------------------------------------------------------ main grid
def run_grid(seeds, alphas):
    base = SimulationConfig()
    fs = base.sampling_rate
    H = generate_hermite_basis(base.num_samples - 1, num_basis=K_DEFAULT, sigma=SIGMA_DEFAULT)
    rows = []

    for motion, mode, off, dip, cutoff, seed in itertools.product(
        MOTIONS, MODES, OFFSETS, DIPS, CUTOFFS, seeds
    ):
        cfg = replace(base, random_seed=seed)
        d = generate_csi(cfg, motion_type=motion, mode=mode, phase_offset=off, dip_mode=dip,
                         motion_jitter=MOTION_JITTER)
        truth = d["true_hp_path_delta"]
        dip_truth = d["true_dip_path_delta"]

        Theta = measured_theta(d["csi"], fs, cutoff)
        hp, keep, cd_share, iters = run_pipeline(Theta, H, alphas)

        speed = np.max(np.abs(np.gradient(d["human_path"], 1 / fs)))
        row = dict(
            motion=motion, mode=mode, phase_offset=off, dip=dip,
            cutoff="none" if cutoff is None else int(cutoff), seed=seed,
            cos_h=cos_sim(hp, truth),
            relerr_h=rel_err(hp, truth),
            gain_h=float(np.linalg.norm(hp) / max(np.linalg.norm(truth), 1e-12)),
            cos_dip=cos_sim(hp, dip_truth),
            hg_ceiling_cos=cos_sim(ls_projection(H, Theta), truth),
            truth_in_hg_span=1 - rel_err(ls_projection(H, truth), truth),
            energy_in_lowK=float(np.sum(ls_projection(H, Theta) ** 2) / np.sum(Theta ** 2)),
            static_removed_cos=cos_sim(static_removed_theta(d["csi"], fs, cutoff), truth),
            dominant_hz=dominant_freq(Theta, fs),
            doppler_hz=float(speed / cfg.wavelength),
            modes_kept=len(keep), cd_energy_share=cd_share, iterations=iters,
        )
        rows.append(row)
    return rows


def summarise(rows, path, header=""):
    lines = [header] if header else []
    def block(title, keyf, filt=lambda r: True):
        groups = {}
        for r in rows:
            if filt(r):
                groups.setdefault(keyf(r), []).append(r)
        lines.append(f"\n=== {title} ===")
        lines.append(f"{'group':<44}{'cos_h':>8}{'relerr':>8}{'gain':>8}{'ceiling':>9}"
                     f"{'static-rm':>10}{'dom Hz':>8}{'dopp Hz':>9}")
        for k in sorted(groups, key=str):
            g = groups[k]
            m = lambda key: np.nanmean([x[key] for x in g])
            lines.append(f"{str(k):<44}{m('cos_h'):8.3f}{m('relerr_h'):8.2f}{m('gain_h'):8.2f}"
                         f"{m('hg_ceiling_cos'):9.3f}{m('static_removed_cos'):10.3f}"
                         f"{m('dominant_hz'):8.1f}{m('doppler_hz'):9.1f}")

    block("by world (mode) x offsets", lambda r: (r["mode"], f"offset={r['phase_offset']}"))
    block("clean case (no offsets, random DIP): mode x LPF cutoff",
          lambda r: (r["mode"], f"cutoff={r['cutoff']}"),
          lambda r: not r["phase_offset"] and r["dip"] == "random")
    block("clean case, cutoff=10 Hz: mode x motion",
          lambda r: (r["mode"], r["motion"]),
          lambda r: not r["phase_offset"] and r["dip"] == "random" and r["cutoff"] == 10)
    block("DIP leakage (no offsets, cutoff=10): mode x DIP type  [gain>>1 = DIP leaked into 'human']",
          lambda r: (r["mode"], f"dip={r['dip']}"),
          lambda r: not r["phase_offset"] and r["cutoff"] == 10)

    text = "\n".join(lines)
    Path(path).write_text(text)
    print(text)


def physical_oracle_alphas():
    """Give the method an unfair advantage: pick alphas in the PHYSICAL world using the truth."""
    base = replace(SimulationConfig(), random_seed=TUNE_SEED)
    fs = base.sampling_rate
    H = generate_hermite_basis(base.num_samples - 1, num_basis=K_DEFAULT, sigma=SIGMA_DEFAULT)
    data = []
    for motion in MOTIONS:
        d = generate_csi(base, motion_type=motion, mode="physical", phase_offset=False,
                         dip_mode="random", motion_jitter=MOTION_JITTER)
        data.append((measured_theta(d["csi"], fs, 10.0), d["true_hp_path_delta"]))
    best = (-2, None)
    for ah, ad in itertools.product(ALPHA_GRID_H, ALPHA_GRID_D):
        c = float(np.mean([cos_sim(run_pipeline(Th, H, (ah, ad))[0], tr) for Th, tr in data]))
        if c > best[0]:
            best = (c, (ah, ad))
    text = (f"\n=== oracle: alphas picked in the PHYSICAL world using the truth ===\n"
            f"best mean cos = {best[0]:+.3f} at (alpha_h, alpha_d) = {best[1]}")
    print(text)
    return text


def rescue_sweep():
    """Can ANY (K, sigma) make a least-squares HG fit of the physical measurement track the truth?"""
    base = SimulationConfig()
    fs, T = base.sampling_rate, base.num_samples - 1
    lines = ["\n=== K/sigma rescue sweep (physical, no offsets, random DIP), "
             "best LS-projection cosine with truth ==="]
    for motion in MOTIONS:
        d = generate_csi(base, motion_type=motion, mode="physical", phase_offset=False, dip_mode="random",
                         motion_jitter=MOTION_JITTER)
        truth = d["true_hp_path_delta"]
        best = (-2, None)
        for cutoff in (10.0, 60.0, None):
            Theta = measured_theta(d["csi"], fs, cutoff)
            for K in (5, 10, 20, 40, 80, 160):
                for sigma in (30.0, 60.0, 100.0, (T / 2) / np.sqrt(2 * K + 1)):
                    try:
                        H = generate_hermite_basis(T, num_basis=K, sigma=float(sigma))
                    except ValueError:
                        continue
                    c = cos_sim(ls_projection(H, Theta), truth)
                    if c > best[0]:
                        best = (c, (K, round(float(sigma), 1), cutoff))
        lines.append(f"{motion:<18} best cos = {best[0]:+.3f}  at (K, sigma, cutoff) = {best[1]}")
    text = "\n".join(lines)
    print(text)
    return text


def example_figure(out_png, alphas):
    base = SimulationConfig()
    fs = base.sampling_rate
    H = generate_hermite_basis(base.num_samples - 1, num_basis=K_DEFAULT, sigma=SIGMA_DEFAULT)
    t = np.arange(base.num_samples - 1) / fs
    fig, axes = plt.subplots(2, 2, figsize=(12, 7), constrained_layout=True)
    for col, motion in enumerate(["arm_swing", "sitting_standing"]):
        for row, mode in enumerate(MODES):
            d = generate_csi(base, motion_type=motion, mode=mode, phase_offset=False, dip_mode="random")
            Theta = measured_theta(d["csi"], fs, 10.0)
            hp, *_ = run_pipeline(Theta, H, alphas)
            ax = axes[row, col]
            k = 15
            ax.plot(t, d["true_hp_path_delta"][:, k], lw=1.6, label="truth: human-path phase increment")
            ax.plot(t, Theta[:, k], lw=0.8, alpha=0.7, label="measured phase difference (input)")
            ax.plot(t, hp[:, k], lw=1.2, ls="--", label="WiDeFus HP output")
            ax.set_title(f"{motion} | {mode} world | cos = {cos_sim(hp, d['true_hp_path_delta']):+.2f}")
            ax.set_xlabel("time (s)")
            ax.grid(alpha=0.3)
            if row == 0 and col == 0:
                ax.legend(fontsize=8)
    fig.suptitle("Same pipeline, same motion: additive-phase world vs physical world (subcarrier 15)")
    fig.savefig(out_png, dpi=140)
    print(f"wrote {out_png}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="1 seed instead of 3")
    ap.add_argument("--sweep", action="store_true", help="also run the K/sigma rescue sweep")
    args = ap.parse_args()

    Path("results").mkdir(exist_ok=True)
    Path("figures").mkdir(exist_ok=True)

    alphas, tune_text = tune_alphas()
    rows = run_grid(seeds=[0] if args.quick else [0, 1, 2], alphas=alphas)
    with open("results/exp1_results.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"wrote results/exp1_results.csv ({len(rows)} runs)")

    summarise(rows, "results/exp1_summary.txt", header=tune_text)
    if args.sweep:
        txt = physical_oracle_alphas() + "\n" + rescue_sweep()
        with open("results/exp1_summary.txt", "a") as f:
            f.write("\n" + txt + "\n")
    example_figure("figures/exp1_paper_vs_physical.png", alphas)


if __name__ == "__main__":
    main()
