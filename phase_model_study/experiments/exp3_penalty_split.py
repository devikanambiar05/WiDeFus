"""
Experiment 3: is the "human vs interference" split physical, or set by the penalty weights?

Eq. 11 uses the SAME Hermite dictionary for C_h (human) and C_d (interference); only the penalty
differs (group-L2 across subcarriers vs element-wise L1). A physical path - human OR interference -
moves all 30 subcarriers almost identically, so both look "shared across channels" to the penalty.

Prediction: at convergence the split is all-or-nothing and flips at alpha_h / alpha_d ~ 1;
interference that moves with the person always ends up wherever the human ends up.

Run from phase_model_study/:   python -m experiments.exp3_penalty_split
Outputs: results/exp3_penalty_split.csv, figures/exp3_penalty_split.png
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
from experiments.exp1_paper_vs_physical import (
    MOTIONS, K_DEFAULT, SIGMA_DEFAULT, MOTION_JITTER, measured_theta, run_pipeline, cos_sim,
)

ALPHA_D = 0.05
RATIOS = [0.2, 0.5, 0.8, 0.9, 1.0, 1.1, 1.2, 1.5, 2.0, 4.0]
SEEDS = [0, 1, 2]


def main():
    Path("results").mkdir(exist_ok=True)
    Path("figures").mkdir(exist_ok=True)
    base = SimulationConfig()
    fs = base.sampling_rate
    H = generate_hermite_basis(base.num_samples - 1, num_basis=K_DEFAULT, sigma=SIGMA_DEFAULT)

    rows = []
    for ratio in RATIOS:
        for motion in MOTIONS:
            for seed in SEEDS:
                d = generate_csi(replace(base, random_seed=seed), motion, "paper",
                                 phase_offset=False, dip_mode="coupled", motion_jitter=MOTION_JITTER)
                Theta = measured_theta(d["csi"], fs, 10.0)
                hp, keep, cd_share, _ = run_pipeline(Theta, H, (ratio * ALPHA_D, ALPHA_D))
                rows.append(dict(
                    alpha_ratio=ratio, motion=motion, seed=seed, cd_share=cd_share,
                    cos_human_only=cos_sim(hp, d["true_hp_path_delta"]),
                    cos_human_plus_dip=cos_sim(hp, d["true_hp_path_delta"] + d["true_dip_path_delta"]),
                    gain_vs_human=float(np.linalg.norm(hp) / np.linalg.norm(d["true_hp_path_delta"])),
                ))

    with open("results/exp3_penalty_split.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    print("paper's own world, interference that moves with the person (coupled DIP)")
    print(f"{'alpha_h/alpha_d':>16}{'share to Cd':>13}{'HP size / human size':>22}")
    share, gain = [], []
    for r_ in RATIOS:
        g = [r for r in rows if r["alpha_ratio"] == r_]
        share.append(np.mean([r["cd_share"] for r in g]))
        gain.append(np.mean([r["gain_vs_human"] for r in g]))
        print(f"{r_:>16}{share[-1]:>13.2f}{gain[-1]:>22.2f}")
    print("\nA real separation would show share to Cd between 0 and 1 and HP size ~1.0 somewhere.")

    fig, ax = plt.subplots(figsize=(7, 4), constrained_layout=True)
    ax.semilogx(RATIOS, share, "o-", label="share of signal sent to C_d ('interference')")
    ax.semilogx(RATIOS, gain, "s--", label="size of 'human' output / true human size")
    ax.axhline(1.0, color="k", lw=0.6, ls=":")
    ax.set_xlabel("alpha_h / alpha_d  (penalty ratio)")
    ax.grid(alpha=0.3, which="both")
    ax.legend(fontsize=8)
    ax.set_title("The human/interference split is a switch set by the penalty ratio")
    fig.savefig("figures/exp3_penalty_split.png", dpi=140)
    print("wrote figures/exp3_penalty_split.png and results/exp3_penalty_split.csv")


if __name__ == "__main__":
    main()
