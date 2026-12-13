"""
Checks two pieces of theory against the simulator (physical mode):

1. First-order phase model (the theory section of our paper):
       Delta theta(t) ~= Im( Delta H(t) * conj(Hs) ) / |Hs|^2
   i.e. the measured phase difference is the moving part PROJECTED onto the static vector and
   SCALED by 1/|Hs| - not the human path's own phase. Should hold for dynamic/static < ~0.5.

2. Amplitude-only dynamic/static ratio estimator (core/dynamic_ratio.py), which we will use
   on real data. Must be monotonic and accurate around ratio ~ 1 (the decision point).

Run from phase_model_study/:   python -m experiments.check_theory
"""

from dataclasses import replace

import numpy as np

from core.simulator import SimulationConfig, generate_csi
from core.dynamic_ratio import dynamic_static_ratio

MOTIONS = ["arm_swing", "walking", "sitting_standing", "falling"]


def cos_sim(a, b):
    a, b = np.ravel(a), np.ravel(b)
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))


def main():
    base = SimulationConfig()

    print("1. first-order phase model vs simulator (noise-free)")
    for amp in [0.05, 0.2, 0.5, 1.0]:
        d = generate_csi(replace(base, snr_db=200), "sitting_standing", "physical",
                         phase_offset=False, dip_mode="random", hp_amplitude=amp)
        H = d["csi"]
        Hs = H.mean(axis=0, keepdims=True)
        measured = np.diff(np.unwrap(np.angle(H), axis=0), axis=0)
        theory = np.imag(np.diff(H, axis=0) * np.conj(Hs)) / np.abs(Hs) ** 2
        note = "(should hold)" if amp <= 0.5 else "(expected to break: not small any more)"
        print(f"   human/LoS {amp:<4}: cos(measured, theory) = {cos_sim(measured, theory):.3f}  {note}")

    print("\n2. amplitude-only ratio estimator vs truth (20 dB SNR, randomised motions, 2 seeds)")
    print(f"   {'human/LoS':>10}{'true human/static':>19}{'estimate':>10}{'range':>18}")
    prev = -1.0
    monotonic = True
    for amp in [0.05, 0.1, 0.2, 0.5, 1.0, 1.5, 2.0, 3.0, 5.0]:
        trues, ests = [], []
        for motion in MOTIONS:
            for seed in [0, 1]:
                cfg = replace(base, random_seed=seed)
                kw = dict(mode="physical", phase_offset=False, dip_mode="random", motion_jitter=0.3)
                act = generate_csi(cfg, motion, hp_amplitude=amp, **kw)["csi"]
                idle = generate_csi(cfg, motion, hp_amplitude=0.0, **kw)["csi"]
                trues.append(amp / np.mean(np.abs(idle.mean(axis=0))))
                ests.append(dynamic_static_ratio(np.abs(act), np.abs(idle)))
        m = float(np.mean(ests))
        monotonic &= m > prev
        prev = m
        print(f"   {amp:>10}{np.mean(trues):>19.3f}{m:>10.3f}   [{min(ests):.3f}, {max(ests):.3f}]")
    print(f"\n   monotonic: {monotonic}   (must be True, otherwise the real-data verdict is unreliable)")


if __name__ == "__main__":
    main()
