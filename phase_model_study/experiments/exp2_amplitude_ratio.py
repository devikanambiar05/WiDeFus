"""
Experiment 2: when does the paper's additive-phase assumption hold?

Sweep the strength of the human reflection relative to the line-of-sight path (LoS = 1.0) in the
physical world and measure how well the WiDeFus pipeline recovers the human-path phase increment.
Compared against the simple physics-aware baseline (subtract static vector, then take phase).

Prediction from theory: the measured phase follows the human path only when the human
reflection dominates the static paths (|a_h| > |sum of static|). In a LoS room it usually doesn't.

Run from phase_model_study/:   python -m experiments.exp2_amplitude_ratio
Outputs: results/exp2_amplitude_ratio.csv, figures/exp2_amplitude_ratio.png
"""

import csv
from dataclasses import replace
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from core.simulator import SimulationConfig, generate_csi
from core.hermite_basis import generate_hermite_basis
from core.dynamic_ratio import dynamic_static_ratio
from experiments.exp1_paper_vs_physical import (
    MOTIONS, K_DEFAULT, SIGMA_DEFAULT, MOTION_JITTER, tune_alphas,
    measured_theta, static_removed_theta, run_pipeline, cos_sim,
)

AMPS = [0.05, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 5.0]
SEEDS = [0, 1, 2]
CUTOFF = 10.0


def main():
    Path("results").mkdir(exist_ok=True)
    Path("figures").mkdir(exist_ok=True)

    alphas, _ = tune_alphas()
    print(f"using alphas tuned in the paper's own world: {alphas}")

    base = SimulationConfig()
    fs = base.sampling_rate
    H = generate_hermite_basis(base.num_samples - 1, num_basis=K_DEFAULT, sigma=SIGMA_DEFAULT)

    rows = []
    for amp in AMPS:
        for motion in MOTIONS:
            for seed in SEEDS:
                cfg = replace(base, random_seed=seed)
                kw = dict(mode="physical", phase_offset=False, dip_mode="random",
                          motion_jitter=MOTION_JITTER)
                d = generate_csi(cfg, motion_type=motion, hp_amplitude=amp, **kw)
                idle = generate_csi(cfg, motion_type=motion, hp_amplitude=0.0, **kw)["csi"]
                truth = d["true_hp_path_delta"]
                Theta = measured_theta(d["csi"], fs, CUTOFF)
                hp, *_ = run_pipeline(Theta, H, alphas)
                static_mag = float(np.mean(np.abs(idle.mean(axis=0))))   # empty-room level
                rows.append(dict(
                    hp_amplitude=amp, motion=motion, seed=seed,
                    static_magnitude=static_mag,
                    true_ratio=amp / static_mag,
                    amp_estimated_ratio=dynamic_static_ratio(np.abs(d["csi"]), np.abs(idle)),
                    widefus_cos=cos_sim(hp, truth),
                    static_removed_cos=cos_sim(static_removed_theta(d["csi"], fs, CUTOFF), truth),
                ))

    with open("results/exp2_amplitude_ratio.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    print(f"\n{'human/LoS':>10}{'human/static':>14}{'est. from |H|':>15}{'WiDeFus cos':>14}{'static-removed cos':>20}")
    means_w, means_s, sd_w, ratios = [], [], [], []
    for amp in AMPS:
        g = [r for r in rows if r["hp_amplitude"] == amp]
        mw = np.mean([r["widefus_cos"] for r in g])
        ms = np.mean([r["static_removed_cos"] for r in g])
        means_w.append(mw); means_s.append(ms)
        sd_w.append(np.std([r["widefus_cos"] for r in g]))
        tr = np.mean([r["true_ratio"] for r in g]); er = np.mean([r["amp_estimated_ratio"] for r in g])
        ratios.append(tr)
        print(f"{amp:>10}{tr:>14.3f}{er:>15.3f}{mw:>14.3f}{ms:>20.3f}")
    static_mag = np.mean([r["static_magnitude"] for r in rows])
    print(f"\nmean |static channel| (empty room) = {static_mag:.2f}  (LoS alone = 1.0)")

    fig, ax = plt.subplots(figsize=(8, 4.5), constrained_layout=True)
    ax.semilogx(ratios, means_w, "o-", label="WiDeFus HG decomposition")
    ax.fill_between(ratios, np.array(means_w) - sd_w, np.array(means_w) + sd_w, alpha=0.2)
    ax.semilogx(ratios, means_s, "s--", label="static-removed phase (simple baseline)")
    ax.axvline(1.0, color="k", lw=0.8, ls=":")
    ax.text(1.05, 0.05, "human = static", fontsize=8)
    ax.set_xlabel("human reflection amplitude / |static channel|   (real data: estimate from |H|)")
    ax.set_ylabel("cosine similarity with true human-path phase increment")
    ax.set_ylim(-0.1, 1.05)
    ax.grid(alpha=0.3, which="both")
    ax.legend()
    ax.set_title("Additive-phase assumption only holds when the human dominates the channel")
    fig.savefig("figures/exp2_amplitude_ratio.png", dpi=140)
    print("wrote figures/exp2_amplitude_ratio.png and results/exp2_amplitude_ratio.csv")


if __name__ == "__main__":
    main()
