"""
Two-antenna test windows for checking our methods' settings and search ranges, until Devika's
simulator v2 benchmark set exists. Not the benchmark: the ranking uses her windows only.

Each window is the ranking rule's main condition in a simple form:
  * physical model (complex paths add), 30 subcarriers at 5.3 GHz, 1.25 MHz apart, 500 Hz, 2 s
  * per antenna: line of sight plus 4 static paths with random lengths and strengths
  * the person: one path moving with Devika's motion models (core/simulator.py, jitter 0.3),
    plus 2 weaker paths that move with it (person -> wall -> receiver, 1.4x and 1.7x the
    length change); antenna 2 sees the same paths a few cm shifted
  * person vs room strength ("ratio", median |moving| / |static| over subcarriers) 0.05 to 0.5
  * per-packet offsets common to both antennas (random phase and a linear slope over
    subcarriers), which the conj pipeline cancels
  * noise at 20 or 30 dB SNR, independent per antenna (real empty-room conj phase noise, about
    0.035 rad, matches about 29 dB)
  * slow phase drift between the two antennas (random walk, about 0.04 rad over the window)
  * bursts: about 13.5 per minute, one packet each, 10x the noise
Target: the conj pipeline (200 Hz low-pass) on the same CSI without noise, offsets, drift or
bursts. Files follow Contract v1, so benchmark.runner and benchmark.tuner read them as they are.

    python -m experiments.method_testbed --out /tmp/testbed --envs 12
"""

import argparse
import json
from pathlib import Path

import numpy as np

from benchmark.pipelines import make_theta
from core.simulator import generate_human_motion

C = 3e8
FC, DF, M = 5.3e9, 1.25e6, 30
FS, DUR = 500.0, 2.0
FREQS = FC + (np.arange(M) - (M - 1) / 2) * DF
MOTIONS = ("arm_swing", "walking", "sitting_standing", "falling")


def _paths(lengths, amps):
    """Sum of paths: lengths (T, P) or (P,), amps (P,) -> (T, M) or (M,) complex."""
    phase = -2j * np.pi * FREQS * np.asarray(lengths)[..., None] / C
    return np.sum(np.asarray(amps)[:, None] * np.exp(phase), axis=-2)


def make_window(env_seed, motion, rng):
    env = np.random.default_rng(env_seed)                         # room: same for every motion
    t = np.arange(int(FS * DUR)) / FS
    static_len = np.r_[env.uniform(3, 5), env.uniform(4, 10, 4)]
    static_amp = np.r_[1.0, env.uniform(0.15, 0.45, 4)]
    shift = env.uniform(-0.05, 0.05, 5)                            # antenna 2 geometry

    path = generate_human_motion(t, motion, d0=rng.uniform(2.5, 4.0), rng=rng, jitter=0.3)
    moving = np.stack([path, 6.0 + 1.4 * (path - path[0]), 7.0 + 1.7 * (path - path[0])], axis=1)
    moving_rel = np.array([1.0, 0.3, 0.2])
    ratio = float(rng.uniform(0.05, 0.5))
    snr_db = float(rng.choice([20.0, 30.0]))

    clean = np.empty((t.size, M, 2), complex)
    for a in range(2):
        hs = _paths(static_len + a * shift, static_amp)
        amp_h = ratio * np.median(np.abs(hs)) / np.median(np.abs(_paths(moving[:1], moving_rel)))
        hd = _paths(moving + a * rng.uniform(-0.03, 0.03), amp_h * moving_rel)
        clean[:, :, a] = hs[None, :] + hd

    power = np.mean(np.abs(clean) ** 2)
    sigma = np.sqrt(power / 10 ** (snr_db / 10) / 2)
    noise = sigma * (rng.standard_normal(clean.shape) + 1j * rng.standard_normal(clean.shape))
    bursts = rng.random(t.size) < 13.5 / 60 / FS
    noise[bursts] *= 10
    offsets = rng.uniform(-np.pi, np.pi, (t.size, 1)) + rng.normal(0, 0.02, (t.size, 1)) * np.arange(M)
    drift = np.cumsum(rng.normal(0, 0.04 / np.sqrt(t.size), t.size))
    noisy = (clean + noise) * np.exp(1j * offsets)[:, :, None]
    noisy[:, :, 0] *= np.exp(1j * drift)[:, None]
    meta = dict(mode="physical", snr_db=snr_db, offset_model="per_packet", ratio=round(ratio, 4),
                seed=int(env_seed), bursts=int(bursts.sum()))
    return noisy, clean, meta


def write_windows(out, envs=12, seed=0, split="val"):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    paths = []
    for e in range(envs):
        for motion in MOTIONS:
            noisy, clean, meta = make_window(1000 * seed + e, motion, rng)
            wid = f"s{seed}_e{e}_{motion}"
            p = out / f"{wid}.npz"
            np.savez(p, csi=noisy.astype(np.complex64), fs=FS, t=np.arange(noisy.shape[0]) / FS,
                     label=motion, environment_id=f"s{seed}_e{e}", window_id=wid, split=split,
                     is_real=False, still_flag=False,
                     theta_clean_conj=make_theta(clean, FS, "conj", cutoff_hz=200.0),
                     meta_json=json.dumps(meta))
            paths.append(p)
    return paths


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--envs", type=int, default=12)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--split", default="val")
    args = ap.parse_args()
    paths = write_windows(args.out, args.envs, args.seed, args.split)
    print(f"{len(paths)} windows -> {args.out}")


if __name__ == "__main__":
    main()
