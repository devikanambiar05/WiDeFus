"""
How strong is the moving (dynamic) part of the channel compared with the static part?

This number decides whether the WiDeFus additive-phase assumption can hold (Experiment 2):
it only works when dynamic/static is roughly > 1.

AMPLITUDE ONLY, so random per-packet phase offsets on real NICs don't matter.

Model per subcarrier: H(t) = Hs + Hd(t). While the person moves >= ~1 wavelength the relative
angle between Hd and Hs sweeps a full turn, so |H| swings between | |Hs| - |Hd| | and |Hs| + |Hd|.

    half_sum  = (A_hi + A_lo) / 2  = max(|Hs|, |Hd|)
    half_diff = (A_hi - A_lo) / 2  = min(|Hs|, |Hd|)
    half_diff / half_sum           = min(r, 1/r)          <- ambiguous on its own

The ambiguity (r vs 1/r) is resolved with an idle / empty-room segment of the same link:
the idle amplitude is |Hs|. If half_sum ~ |Hs| the person is the WEAKER part (r < 1),
if half_diff ~ |Hs| the person is the STRONGER part (r > 1).

Percentiles (2/98) instead of min/max for robustness. Noise widens the swing, so a noise spread is
removed from half_diff. By default that is the idle segment's own spread. If the person was a bit
restless in that segment, this removes real motion too and can give a false 0, so Experiment 4 passes
the spread of the calm still periods of the recording instead (calm_spread, FINDINGS.md section 18).

Validated against simulation truth in experiments/check_theory.py with an EMPTY room as the idle
segment: accurate around r ~ 1 (the decision point), reads ~20-50 % high at r < 0.1 (biased in the
paper's favour) and ~25 % low at r > 3.

If the idle segment has the person standing still in the room, which is what the OPERAnet recordings
offer, its amplitude is |Hs + Hd| and not |Hs|. Then r and 1/r can no longer be told apart per window:
true ratios of 1 to 8 read about 0.5 to 0.8 (experiments/check_ratio_estimator.py). A low reading
still means a small ratio, but "few windows read >= 1" is not evidence. antenna_phase_check gives
that evidence in a second, independent way.

NOTE: an earlier small-r formula sqrt(2)*std/mean is kept as `small_ratio_estimate`; it is only
valid for r < ~0.5 and saturates above that, so do NOT use it to decide r vs 1.
"""

import numpy as np
from scipy.signal import butter, sosfiltfilt


def relative_spread(A, lo=2.0, hi=98.0):
    """Half the lo..hi percentile range of each channel, divided by its median. A: (T, M) amplitudes."""
    A = np.asarray(A, dtype=float)
    a_lo, mid, a_hi = np.percentile(A, [lo, 50.0, hi], axis=0)
    return 0.5 * (a_hi - a_lo) / np.maximum(mid, 1e-12)


def calm_spread(still_spreads):
    """
    Noise level of a recording from the relative_spread of its still periods, (periods, M) -> (M,).
    The 25th percentile: low enough to skip the periods where the person moved a little, and not the
    single lowest one, which would be luck.
    """
    return np.percentile(np.asarray(still_spreads, dtype=float), 25, axis=0)


def dynamic_static_ratio(amp_activity, amp_idle, lo=2.0, hi=98.0, per_channel=False, noise_rel=None):
    """
    amp_activity : (T, M) |CSI| during an activity window
    amp_idle     : (T', M) |CSI| of the same link with nobody moving
    noise_rel    : noise spread to remove, relative to the idle level, per channel or one number
                   (0 = remove nothing). None = the spread of amp_idle itself.
    Returns the median over subcarriers of the estimated |Hd| / |Hs| (or per-channel array).
    """
    A = np.asarray(amp_activity, dtype=float)
    E = np.asarray(amp_idle, dtype=float)

    a_hi, a_lo = np.percentile(A, hi, axis=0), np.percentile(A, lo, axis=0)
    e_hi, e_lo = np.percentile(E, hi, axis=0), np.percentile(E, lo, axis=0)
    s_idle = np.median(E, axis=0)

    half_sum = 0.5 * (a_hi + a_lo)
    half_diff = 0.5 * (a_hi - a_lo)
    idle_half = 0.5 * (e_hi - e_lo) if noise_rel is None else np.asarray(noise_rel) * s_idle
    half_diff = np.sqrt(np.maximum(half_diff ** 2 - idle_half ** 2, 0.0))     # noise correction

    r_small = half_diff / np.maximum(half_sum, 1e-12)                          # = min(r, 1/r)
    person_is_weaker = np.abs(half_sum - s_idle) <= np.abs(half_diff - s_idle)
    r = np.where(person_is_weaker, r_small, 1.0 / np.maximum(r_small, 1e-9))
    return r if per_channel else float(np.median(r))


def antenna_phase_check(window_means):
    """
    Which part is stronger, the room or the person? From the phase between two receive antennas.

    window_means : (windows, subcarriers) complex, the mean over time of H1 * conj(H2) per window.
    The mean is |Hs|^2-like from the room plus |Hd|^2-like from the person. The room part has the same
    phase in every window; the person part depends on where the person is. So the phase stays put as
    long as the room is stronger (r < 1) and wanders over the windows when the person is (r > 1).
    Per-packet phase offsets and gain changes drop out.

    Returns (stability, deviation_deg): stability is 1 for a fixed phase and near 0 for a random one
    (median over subcarriers); deviation_deg is how far each window is from the recording's own
    average phase (median over subcarriers).
    """
    C = np.asarray(window_means)
    U = C / np.maximum(np.abs(C), 1e-30)
    centre = U.mean(axis=0)
    dev = np.abs(np.angle(U * np.conj(centre)[None]))
    return float(np.median(np.abs(centre))), np.degrees(np.median(dev, axis=1))


def remove_fast_gain(A, fs, keep_hz=40.0):
    """
    Amplitudes (T, channels) without the receiver's gain flicker (FINDINGS.md section 16).

    The receiver switches its gain by about 1 dB from packet to packet, on all links and
    subcarriers together. A person changes the overall level too, but slowly. So the overall level
    (mean over all channels) is split at keep_hz, and only its fast part is divided out. Changes of
    single subcarriers, which carry most of the person's effect, are not touched at any speed.

    Checked on simulated walking, falling and arm swings with the measured flicker: the estimate is
    the same as without any flicker, for true ratios of 0.05 to 1 and for any keep_hz from 20 to 100.
    Dividing by the whole level instead (the normalised version) also takes out a part of the person.
    A gain change that stays, a jump, is slow and is not removed.
    """
    A = np.asarray(A, dtype=float)
    level = np.log(np.maximum(A.mean(axis=1), 1e-12))
    if len(level) <= 30 or keep_hz >= fs / 2:          # nothing fast to remove, or too short to filter
        return A
    slow = sosfiltfilt(butter(4, keep_hz, fs=fs, output="sos"), level)
    return A * np.exp(slow - level)[:, None]


def small_ratio_estimate(amplitude, axis=0):
    """sqrt(2)*std/mean. Only valid for r < ~0.5 (first-order expansion). Kept for reference."""
    A = np.asarray(amplitude, dtype=float)
    return float(np.mean(np.sqrt(2.0) * A.std(axis=axis) / np.maximum(A.mean(axis=axis), 1e-12)))
