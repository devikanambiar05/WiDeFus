"""
Does Experiment 4 read the moving/static ratio right? Known-truth check of its exact steps.

Each simulated recording is one random room with two receive antennas. As in OPERAnet, the person is
in the room all the time: 12 still periods (swaying by 1 mm to 6 cm, like a real person who is "still")
and 20 activity windows (walking, falling, arm swings) from different places. Noise, gain flicker and
per-packet phase offsets are the measured ones (results/noise_profile.json, person_still).

Three questions:
  1. ratio below 1: how far off is each version of the estimate, and how often is it a false 0?
  2. ratio above 1: what does it read then, and does the antenna phase check notice?
  3. what should the antenna phase check read for the ratios measured on the real recordings, and for
     1, 2, 4 and 8 times those? Real sit, stand and lie windows often hold only a short move, so this
     is done with full motion and with short moves (added after seeing the real data, FINDINGS 18)

Run from phase_model_study/ (about 8 minutes):
    python -m experiments.check_ratio_estimator
Output: results/check_ratio_estimator.txt
"""

import argparse
import json
from pathlib import Path

import numpy as np

from core.dynamic_ratio import (antenna_phase_check, calm_spread, dynamic_static_ratio, relative_spread,
                                remove_fast_gain)
from core.impairments import apply_impairments, params_from_profile, recordings
from core.simulator import generate_human_motion
from experiments.exp4_real_ratio import per_packet_normalise
from experiments.method_testbed import MOTIONS

FS = 1550.0
T = np.arange(int(2 * FS)) / FS
LAM = 3e8 / 5.745e9
K = 2 * np.pi * (5.745e9 + (np.arange(30) - 14.5) * 1.25e6) / 3e8
RATIOS = (0.05, 0.1, 0.16, 0.3, 0.6, 1.0, 2.0, 4.0, 8.0)
REAL_READING = (0.0, 0.054, 0.193, 0.476, 0.688, 0.8)     # Exp 4 main, real data: min, p10, median, p90, p99, top
REAL_AT = (0.0, 0.1, 0.5, 0.9, 0.99, 1.0)
READS_HIGH = 1.2                                         # part 1: the main estimate reads about 20 % high
SWAY_M = (0.001, 0.006, 0.02, 0.06)                       # amplitude of the path-length change of a "still" person


def random_room(rng):
    """(30, 2): direct path and 8 strong echoes on two antennas half a wavelength apart."""
    length = np.r_[rng.uniform(3, 5), rng.uniform(4, 20, 8)]
    gain = np.r_[1.0, rng.uniform(0.3, 0.9, 8)]
    angle = rng.uniform(-np.pi / 2, np.pi / 2, 9)
    return np.stack([sum(g * np.exp(-1j * K * (l + rx * LAM / 2 * np.sin(a)))
                         for g, l, a in zip(gain, length, angle)) for rx in range(2)], -1)


def person_paths(dist, angle, rng):
    """(T, 30, 2): the person's main reflection and two weaker ones, for a path length over time."""
    out = np.zeros((len(dist), 30, 2), complex)
    for w, scale, extra, turn in ((1.0, 1.0, 0.0, 0.0), (0.3, 1.4, 2.0, rng.uniform(-0.6, 0.6)),
                                  (0.2, 1.7, 3.0, rng.uniform(-0.6, 0.6))):
        d = dist[0] + extra + scale * (dist - dist[0])
        for rx in range(2):
            out[..., rx] += w * np.exp(-1j * K[None] * (d[:, None] + rx * LAM / 2 * np.sin(angle + turn)))
    return out


def one_recording(ratio, seed, profile, names, still_n=12, act_n=20):
    rng = np.random.default_rng(seed)
    room = random_room(rng)
    par = dict(params_from_profile(profile, recording=names[seed % len(names)]), moving_psd=None)
    windows = par["flicker_windows"]

    def record(person):
        par["flicker_windows"] = [windows[rng.integers(len(windows))]]
        H = apply_impairments(room[None] + person, FS, rng, par)[0]
        A = np.abs(H).transpose(0, 2, 1).reshape(len(H), 60)
        return remove_fast_gain(A, FS), per_packet_normalise(A), (H[..., 0] * H[..., 1].conj()).mean(axis=0)

    size = ratio * np.median(np.abs(room))
    still = []
    for _ in range(still_n):
        d = rng.uniform(4, 8) + rng.choice(SWAY_M) * np.sin(2 * np.pi * 0.3 * T + rng.uniform(0, 2 * np.pi))
        still.append(record(size * person_paths(d, rng.uniform(-1.4, 1.4), rng)))
    calm = calm_spread([relative_spread(s[0]) for s in still])
    calm_n = calm_spread([relative_spread(s[1]) for s in still])

    rows, means = [], []
    for i in range(act_n):
        d = generate_human_motion(T, MOTIONS[i % 3], d0=rng.uniform(2.5, 4), rng=rng, jitter=0.3)
        person = size * person_paths(d, rng.uniform(-1.4, 1.4), rng)
        A, An, c = record(person)
        R, Rn, _ = still[rng.integers(still_n)]
        rows.append((np.median(np.median(np.abs(person), axis=0) / np.abs(room)),
                     dynamic_static_ratio(A, R, noise_rel=calm), dynamic_static_ratio(A, R, noise_rel=0.0),
                     dynamic_static_ratio(An, Rn, noise_rel=calm_n), dynamic_static_ratio(A, R)))
        means.append(c)
    return np.array(rows), antenna_phase_check(means)


def short_move(t, rng):
    """One move of 0.1 to 0.8 m in path length within about 0.3 to 1 s, still before and after."""
    size, width = rng.uniform(0.1, 0.8) * rng.choice([-1, 1]), rng.uniform(0.3, 1.0) / 8
    return rng.uniform(4, 8) + size / (1 + np.exp(-(t - rng.uniform(0.2, 1.8)) / width))


def phase_recording(draw_ratio, short, seed, n=100):
    """n windows without noise (the phase check averages it out anyway), every 8th packet."""
    rng = np.random.default_rng([99, seed])
    room = random_room(rng)
    level = np.median(np.abs(room))
    means, reads = [], []
    for i in range(n):
        d = short_move(T[::8], rng) if short else \
            generate_human_motion(T, MOTIONS[i % 3], d0=rng.uniform(2.5, 4), rng=rng, jitter=0.3)[::8]
        r = draw_ratio(rng)
        person = r * level * person_paths(d, rng.uniform(-1.4, 1.4), rng)
        still = r * level * person_paths(np.full(3, rng.uniform(4, 8)), rng.uniform(-1.4, 1.4), rng)
        H = room[None] + person
        means.append((H[..., 0] * H[..., 1].conj()).mean(axis=0))
        true = np.median(np.median(np.abs(person), axis=0) / np.abs(room))
        reads.append(dynamic_static_ratio(np.abs(H).reshape(len(H), -1), np.abs(room[None] + still).reshape(3, -1),
                                          noise_rel=0.0) / true)
    return antenna_phase_check(means), np.array(reads)


def part_three(recs):
    out = ["", "3. antenna phase check for the ratios measured on real data, and for multiples of them",
           f"{'person strength':<30}{'motion':<8}{'reading / true':>22}{'phase stability, median [min, max]':>38}"
           f"{'dev median':>12}{'p90':>7}{'p99':>7}{'> 90 deg':>10}"]
    real = np.array(REAL_READING) / READS_HIGH
    cases = [(f"measured ratios x {k}", lambda rng, k=k: k * max(np.interp(rng.random(), REAL_AT, real), 0.01)) for k in (1, 2, 4, 8)]
    cases += [(f"ratio {r} in every window", lambda rng, r=r: r) for r in (0.3, 0.6, 1.0, 2.0)]
    for short in (False, True):
        for name, draw in cases:
            runs = [phase_recording(draw, short, s) for s in range(recs)]
            st, dev = np.array([x[0][0] for x in runs]), np.concatenate([x[0][1] for x in runs])
            p10, med, p90 = np.percentile(np.concatenate([x[1] for x in runs]), [10, 50, 90])
            out.append(f"{name:<30}{'short' if short else 'full':<8}{f'{med:.2f} [{p10:.2f}, {p90:.2f}]':>22}"
                       f"{f'{np.median(st):.3f} [{st.min():.3f}, {st.max():.3f}]':>38}"
                       f"{np.median(dev):>12.1f}{np.percentile(dev, 90):>7.1f}{np.percentile(dev, 99):>7.1f}{np.mean(dev > 90):>10.1%}")
            print(out[-1], flush=True)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--profile", default="results/noise_profile.json")
    ap.add_argument("--recordings", type=int, default=18, help="simulated recordings per ratio")
    ap.add_argument("--ratios", type=float, nargs="*", default=RATIOS)
    ap.add_argument("--out", default="results/check_ratio_estimator.txt")
    args = ap.parse_args(argv)
    profile = json.load(open(args.profile))
    names = recordings(profile, "person_still")

    out = ["Known-truth check of Experiment 4, person in the room during the still periods",
           f"{args.recordings} simulated recordings x 20 activity windows per row", "",
           "1. estimate / true ratio, median [10th, 90th percentile], and share of false zeros",
           f"{'true':>6}" + "".join(f"{n:>32}" for n in ("main", "upper", "normalised", "nearest still period"))]
    two = ["", "2. what the main estimate reads, and the antenna phase check",
           f"{'true':>6}{'reading, median [p10, p90]':>30}{'reads >= 1':>12}{'reads < 0.2':>13}"
           f"{'phase stability, median [min, max]':>38}{'p99 dev':>10}{'dev > 90 deg':>14}"]
    for r in args.ratios:
        runs = [one_recording(r, s, profile, names) for s in range(args.recordings)]
        v = np.concatenate([x[0] for x in runs])
        cells = ""
        for k in range(1, 5):
            p10, med, p90 = np.percentile(v[:, k] / v[:, 0], [10, 50, 90])
            cells += f"{f'{med:.2f} [{p10:.2f}, {p90:.2f}] 0s {np.mean(v[:, k] == 0):.0%}':>32}"
        out.append(f"{r:>6g}{cells}")
        st, dev = np.array([x[1][0] for x in runs]), np.concatenate([x[1][1] for x in runs])
        p10, med, p90 = np.percentile(v[:, 1], [10, 50, 90])
        two.append(f"{r:>6g}{f'{med:.2f} [{p10:.2f}, {p90:.2f}]':>30}{np.mean(v[:, 1] >= 1):>12.1%}{np.mean(v[:, 1] < 0.2):>13.1%}"
                   f"{f'{np.median(st):.3f} [{st.min():.3f}, {st.max():.3f}]':>38}{np.percentile(dev, 99):>10.1f}{np.mean(dev > 90):>14.1%}")
        print(out[-1], "|", two[-1], flush=True)
    text = "\n".join(out + two + part_three(args.recordings))
    Path(args.out).parent.mkdir(exist_ok=True)
    Path(args.out).write_text(text + "\n")
    print("\n" + text)


if __name__ == "__main__":
    main()
