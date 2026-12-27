"""Shared helpers for tests/test_noise_profile.py: a still two-antenna recording with known
impairments, written in the OPERAnet file layout (tools/make_mock_operanet.write_table)."""

import numpy as np

from core.impairments import apply_impairments
from core.noise_measures import PSD_GRID_HZ
from tools.make_mock_operanet import write_table

FS = 1550.0
GRID = np.array(PSD_GRID_HZ)
KNOWN = dict(noise_rel=0.025, gain_wobble_rel=0.015, gain_wobble_corr=0.6,
             jump_rate_per_min=10.0, jump_sizes_db=[-2.5, -1.5, 1.5, 2.5], jump_shared=0.5,
             burst_rate_per_min=20.0, burst_sizes_rel=[0.3, -0.3], burst_shared=0.5,
             offsets=True, slope_std=0.02, independent_rad=0.01,
             psd_grid_hz=GRID, drift_phase_psd=2e-5 * (GRID / 2.0) ** -2)

# KNOWN has no gain flicker and stays as it is (the frozen version 1 numbers come from it).
# REAL_LIKE is what the real recordings look like (FINDINGS.md section 16): the gain flickers
# between two levels on both antennas, little wobble is left, bursts are on one antenna, a few weak
# reflections move slowly (section 17), and the common phase offset is not quite uniform.
REAL_LIKE = dict(KNOWN, gain_wobble_rel=0.004, gain_wobble_corr=0.8,
                 
                 flicker_windows=[(0.0, 0.0), (0.005, 1.0), (0.01, 1.1), (0.02, 1.3), (0.04, 1.2), (0.06, 1.3), (0.08, 1.2),
                                  (0.1, 1.2), (0.13, 1.3), (0.18, 1.15), (0.3, 1.15), (0.5, 1.3)], flicker_redraw_s=2.0,
                 jump_rate_per_min=6.0, jump_shared=0.7, burst_shared=0.0,
                 drift_phase_psd=None, moving_psd=list(2e-3 * (GRID / 2.0) ** -2.5), moving_shares=[0.65, 0.25, 0.1],
                 common_std_rad=1.05)


def static_channel(seed=3, carrier=5.745e9, n_sub=30):
    """Two antennas: a line of sight and 4 other paths with random lengths and strengths."""
    r = np.random.default_rng(seed)
    freqs = carrier + (np.arange(n_sub) - (n_sub - 1) / 2) * 1.25e6
    out = []
    for a in range(2):
        lengths = np.r_[r.uniform(3, 5), r.uniform(4, 10, 4)] + a * r.uniform(-0.05, 0.05, 5)
        gains = np.r_[1.0, r.uniform(0.15, 0.45, 4)]
        out.append(np.sum(gains[:, None] * np.exp(-2j * np.pi * freqs[None, :] * lengths[:, None] / 3e8), axis=0))
    return np.stack(out, -1)


def impaired(seconds, seed=7, params=KNOWN):
    n = int(FS * seconds)
    clean = np.repeat(static_channel()[None], n, axis=0)
    return apply_impairments(clean, FS, np.random.default_rng(seed), params)


def make_mock_recording(path, seconds=60.0, seed=7, params=KNOWN):
    x, truth = impaired(seconds, seed, params)
    write_table(path, ["noactivity"] * len(x), {"tx1rx1": x[:, :, 0], "tx1rx2": x[:, :, 1]}, FS,
                exp_no="exp_998", person="One", room="1")
    return truth
