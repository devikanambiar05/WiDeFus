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

Percentiles (2/98) instead of min/max for robustness; the idle segment's own spread is
removed from half_diff as a noise correction.

Validated against simulation truth in experiments/check_theory.py:
accurate around r ~ 1 (the decision point), reads ~20-50 % high at r < 0.1 (biased in the
paper's favour) and ~25 % low at r > 3.

NOTE: an earlier small-r formula sqrt(2)*std/mean is kept as `small_ratio_estimate`; it is only
valid for r < ~0.5 and saturates above that, so do NOT use it to decide r vs 1.
"""

import numpy as np


def dynamic_static_ratio(amp_activity, amp_idle, lo=2.0, hi=98.0, per_channel=False):
    """
    amp_activity : (T, M) |CSI| during an activity window
    amp_idle     : (T', M) |CSI| of the same link with nobody moving
    Returns the median over subcarriers of the estimated |Hd| / |Hs| (or per-channel array).
    """
    A = np.asarray(amp_activity, dtype=float)
    E = np.asarray(amp_idle, dtype=float)

    a_hi, a_lo = np.percentile(A, hi, axis=0), np.percentile(A, lo, axis=0)
    e_hi, e_lo = np.percentile(E, hi, axis=0), np.percentile(E, lo, axis=0)
    s_idle = np.median(E, axis=0)

    half_sum = 0.5 * (a_hi + a_lo)
    half_diff = 0.5 * (a_hi - a_lo)
    idle_half = 0.5 * (e_hi - e_lo)
    half_diff = np.sqrt(np.maximum(half_diff ** 2 - idle_half ** 2, 0.0))     # noise correction

    r_small = half_diff / np.maximum(half_sum, 1e-12)                          # = min(r, 1/r)
    person_is_weaker = np.abs(half_sum - s_idle) <= np.abs(half_diff - s_idle)
    r = np.where(person_is_weaker, r_small, 1.0 / np.maximum(r_small, 1e-9))
    return r if per_channel else float(np.median(r))


def small_ratio_estimate(amplitude, axis=0):
    """sqrt(2)*std/mean. Only valid for r < ~0.5 (first-order expansion). Kept for reference."""
    A = np.asarray(amplitude, dtype=float)
    return float(np.mean(np.sqrt(2.0) * A.std(axis=axis) / np.maximum(A.mean(axis=axis), 1e-12)))
