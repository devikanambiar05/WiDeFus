"""
Noise measurements for the simulator hand-off (results/noise_profile.json, version 2).

Used in two places, so real data and simulated data are measured by the same code:
  * experiments/noise_profile.py, on still periods of real OPERAnet recordings
  * experiments/check_simulator_realism.py, on Devika's simulated still windows (K-D2)

H1, H2: (n, S) complex CSI of the two receive antennas over one still stretch, fs packets/s.
Every function takes plain arrays, so they also work on simulated CSI. What each one returns
is explained in docs/noise_profile.md.
"""

import warnings

import numpy as np
from scipy.ndimage import median_filter
from scipy.signal import welch

PSD_GRID_HZ = (2.0, 4.0, 8.0, 16.0, 32.0, 64.0, 128.0, 256.0, 512.0)
JUMP_BLOCK_S = 0.05
JUMP_SIDE_S = 0.1
BURST_Z = 6.0
BURST_MAX_MS = 3.0     # longer events are level steps (gain jumps) seen inside a window, not bursts
BURST_LOCAL_PACKETS = 41   # running-median length for the local level (about 26 ms at 1550 packets/s)


def robust_std(x, axis=None):
    """1.4826 x median absolute deviation: the std of Gaussian data, unmoved by rare outliers."""
    x = np.asarray(x, dtype=float)
    med = np.median(x, axis=axis, keepdims=True)
    return 1.4826 * np.median(np.abs(x - med), axis=axis)


def circ_std(x, axis=0):
    R = np.abs(np.mean(np.exp(1j * x), axis=axis))
    return np.sqrt(-2.0 * np.log(np.clip(R, 1e-12, 1.0)))


# ---- per-packet gain wobble ------------------------------------------------------------------

def gain_wobble(A):
    """Per-packet change of the overall level (all subcarriers together) of one antenna.

    A: (n, S) amplitudes. rel = A / mean - 1 per subcarrier. The subcarrier mean c(t) of rel
    holds the common wobble j plus white noise averaged over S subcarriers. With w the white
    noise per subcarrier, robust std of diff(c) / sqrt(2) = sqrt(j^2 + mean(w^2) / S), and the
    per-subcarrier value is sqrt(w^2 + j^2), so j^2 = (raw^2 - white^2) / (1 - 1/S).
    Robust std, so a burst packet does not count as wobble.
    Returns (wobble_rel, diff(c), raw) ; diff(c) and raw are used for the correlation between
    antennas (wobble_correlation).
    """
    S = A.shape[1]
    rel = A / A.mean(axis=0) - 1.0
    dc = np.diff(rel.mean(axis=1))
    raw = robust_std(dc) / np.sqrt(2)
    per_sub = robust_std(np.diff(rel, axis=0), axis=0) / np.sqrt(2)
    white = np.sqrt(np.mean(per_sub ** 2) / S)
    wobble = np.sqrt(max(raw ** 2 - white ** 2, 0.0) / (1 - 1 / S))
    return float(wobble), dc, float(raw)


def white_noise_rel(A):
    """Receiver noise of one antenna, relative to amplitude: the packet-to-packet amplitude noise
    of each subcarrier after taking out the common per-packet change (wobble, bursts), median
    over subcarriers. Taking out the subcarrier mean also removes 1/S of the white noise, which
    the factor sqrt(S / (S - 1)) puts back. For complex white noise s (N(0,1) + j N(0,1)) this is
    s / |H| at the median subcarrier: the recipe's noise_rel."""
    S = A.shape[1]
    rel = A / A.mean(axis=0) - 1.0
    resid = rel - rel.mean(axis=1, keepdims=True)
    per_sub = robust_std(np.diff(resid, axis=0), axis=0) / np.sqrt(2)
    return float(np.median(per_sub) * np.sqrt(S / (S - 1)))


def wobble_correlation(dc1, dc2, raw1=None, w1=None, raw2=None, w2=None):
    """Correlation of the per-packet wobble of the two antennas (1 = fully shared).

    diff(c) also holds white noise averaged over the subcarriers, which the two antennas do not
    share, so the plain correlation of diff(c) is lowered by the factor w1 w2 / (raw1 raw2).
    With raw and wobble given, that factor is taken out. NaN when there is no wobble to correlate.
    """
    if np.std(dc1) == 0 or np.std(dc2) == 0:
        return float("nan")
    c = float(np.corrcoef(dc1, dc2)[0, 1])
    if raw1 is None:
        return c
    if not (w1 and w2):
        return float("nan")
    return float(np.clip(c * raw1 * raw2 / (w1 * w2), -1.0, 1.0))


# ---- gain jumps ------------------------------------------------------------------------------

def gain_jump_events(H, fs):
    """Sudden steps of the overall level of one antenna over one still stretch.

    Same rule as experiments/noise_profile.gain_jumps (median level in 50 ms blocks, step = median
    of the 0.1 s after minus the 0.1 s before, counted above max(1 dB, 6 x the usual block-to-block
    noise)), and the same step sizes, with the time of each step added.
    Returns a list of (time_s from the start, size_db with sign).
    """
    g = 20 * np.log10(np.maximum(np.abs(H).mean(axis=1), 1e-12))
    b = max(int(JUMP_BLOCK_S * fs), 1)
    nb = len(g) // b
    if nb < 8:
        return []
    gb = np.median(g[: nb * b].reshape(nb, b), axis=1)
    k = max(int(JUMP_SIDE_S / JUMP_BLOCK_S), 1)
    sigma = 1.4826 * np.median(np.abs(np.diff(gb) - np.median(np.diff(gb))))
    thr = max(1.0, 6 * sigma)
    steps = np.array([np.median(gb[i:i + k]) - np.median(gb[i - k:i]) for i in range(k, nb - k + 1)])
    out, i = [], 0
    while i < len(steps):
        if abs(steps[i]) > thr:
            j = min(i + 2 * k, len(steps))
            p = i + int(np.argmax(np.abs(steps[i:j])))
            out.append(((p + k) * b / fs, float(steps[p])))
            i = j
        else:
            i += 1
    return out


def match_events(times_a, times_b, tol_s):
    """For each time in times_a: is there a time in times_b within tol_s?"""
    tb = np.asarray(times_b, dtype=float)
    return [bool(tb.size and np.min(np.abs(tb - t)) <= tol_s) for t in times_a]


# ---- bursts ----------------------------------------------------------------------------------

def burst_events(A, fs, max_ms=None, local_packets=None):
    """Packets where at least half the subcarriers sit more than 6 robust sigmas from the window
    median (with the defaults: same rule and size as experiments/noise_profile.window_measures).
    With local_packets, the reference is a running median over that many packets instead of the
    window median, so a gain jump (a level step) is followed and does not flag the packets after
    it; the robust sigma is then taken from the deviations from that running median.
    Returns a list of (start_packet, end_packet_exclusive, length_ms, size_rel, signed_rel):
    size_rel = median |A - med| / med during the burst (as before), signed_rel the same with sign.
    With max_ms, events longer than that are left out: a gain jump inside the window shifts half
    of it and would otherwise show up as one long "burst".
    """
    if local_packets:
        med = median_filter(A, size=(int(local_packets), 1), mode="nearest")
        dev_all = A - med
        mad = 1.4826 * np.median(np.abs(dev_all - np.median(dev_all, axis=0)), axis=0)
    else:
        med = np.median(A, axis=0)
        mad = 1.4826 * np.median(np.abs(A - med), axis=0)
    z = np.abs(A - med) / np.maximum(mad, 1e-12)
    bad = (z > BURST_Z).mean(axis=1) >= 0.5
    out = []
    if bad.any():
        edges = np.flatnonzero(np.diff(np.r_[0, bad.astype(int), 0]))
        for s, e in zip(edges[::2], edges[1::2]):
            ref = med[s:e] if med.ndim == 2 else med          # running median: its own packets
            dev = (A[s:e] - ref) / np.maximum(ref, 1e-12)
            if max_ms is not None and (e - s) / fs * 1e3 > max_ms:
                continue
            out.append((int(s), int(e), (e - s) / fs * 1e3, float(np.median(np.abs(dev))),
                        float(np.median(dev))))
    return out


def burst_overlaps(events_a, events_b, slack=1):
    """For each burst in events_a: does a burst in events_b overlap it (within slack packets)?"""
    return [any(sb < e + slack and s - slack < eb for sb, eb, *_ in events_b) for s, e, *_ in events_a]


def conj_phase_jump(P, s, e, side=5):
    """How far the two-antenna phase of packets s..e-1 is from its neighbours: median over
    subcarriers of the angle between P during the event and the circular mean of `side` packets
    on each side. Compare with the same value at ordinary packets."""
    n = len(P)
    nb = np.r_[np.arange(max(s - side, 0), s), np.arange(e, min(e + side, n))]
    if nb.size == 0:
        return float("nan")
    ref = np.angle(np.mean(P[nb] / np.maximum(np.abs(P[nb]), 1e-12), axis=0))
    dev = np.abs(np.angle(P[s:e] * np.exp(-1j * ref)))
    return float(np.median(dev))


# ---- per-packet offsets (single antenna) -----------------------------------------------------

def offset_measures(H1, H2, phase_white_rad):
    """Per-packet phase offsets, which the two-antenna product cancels.

    common_R_rx1, common_R_rx2: resultant length of the packet-to-packet common phase step of each
        antenna (weighted over subcarriers). Near 0: the common offset is new and uniform every
        packet. Near 1: no per-packet offset.
    slope_std_rx1, slope_std_rx2: spread of the phase slope across subcarriers from packet to packet
        (rad per subcarrier index), as left by timing offsets.
    independent_rad: per-packet common phase that is NOT shared by the two antennas, after taking
        out what the white noise explains. The common phase of P is own_1 - own_2 (variance 2 o^2),
        its packet-to-packet step has variance 4 o^2 plus white noise, so o = sqrt(raw^2 - white^2)
        / 2, with the 1 - 1/S correction as for the wobble. Approximate: the white part is
        estimated from the median subcarrier, while the common step weights strong subcarriers more.
    """
    out = {}
    S = H1.shape[1]
    for name, H in (("rx1", H1), ("rx2", H2)):
        step = np.angle(np.sum(H[1:] * np.conj(H[:-1]), axis=1))
        out[f"common_R_{name}"] = float(np.abs(np.mean(np.exp(1j * step))))
        slope = np.angle(np.sum(H[:, 1:] * np.conj(H[:, :-1]), axis=1))
        out[f"slope_std_{name}"] = float(circ_std(slope - np.angle(np.mean(np.exp(1j * slope)))))
    P = H1 * np.conj(H2)
    cstep = np.angle(np.sum(P[1:] * np.conj(P[:-1]), axis=1))
    raw = circ_std(cstep)
    white = np.sqrt(2) * phase_white_rad / np.sqrt(S)
    out["independent_rad"] = float(np.sqrt(max(raw ** 2 - white ** 2, 0.0) / (1 - 1 / S)) / 2)
    return out


# ---- spectra ---------------------------------------------------------------------------------

def band_psd(x, fs, grid=PSD_GRID_HZ):
    """One-sided power spectral density of the columns of x (Welch, one Hann segment over the
    whole stretch), averaged over columns, then averaged in bands from g/sqrt 2 to g*sqrt 2 around
    each grid frequency g. NaN for bands above fs/2 or with no frequency bin.
    Reliable from 2 Hz up for 2 s stretches (checked against known spectra, docs/noise_profile.md)."""
    x = np.asarray(x, dtype=float)
    if x.ndim == 1:
        x = x[:, None]
    f, p = welch(x, fs, nperseg=len(x), window="hann", detrend="constant", axis=0)
    p = p.mean(axis=1)
    out = []
    for g in grid:
        band = (f >= g / np.sqrt(2)) & (f < g * np.sqrt(2))
        out.append(float(np.mean(p[band])) if band.any() and g * np.sqrt(2) <= fs / 2 * 1.0001 else float("nan"))
    return out


def spectra(H1, H2, fs):
    """Spectra of a still stretch, all on PSD_GRID_HZ:
    phase_sub: two-antenna phase per subcarrier (rad^2/Hz), phase_common: its subcarrier mean;
    amp_sub: amplitude of antenna 1 relative to its mean, per subcarrier (1/Hz), amp_common: mean."""
    P = H1 * np.conj(H2)
    ph = np.unwrap(np.angle(P), axis=0)
    A = np.abs(H1)
    rel = A / A.mean(axis=0) - 1.0
    return dict(phase_sub=band_psd(ph, fs), phase_common=band_psd(ph.mean(axis=1), fs),
                amp_sub=band_psd(rel, fs), amp_common=band_psd(rel.mean(axis=1), fs))


# ---- summaries -------------------------------------------------------------------------------

def quantiles(x):
    x = np.asarray([v for v in x if v is not None and np.isfinite(v)], dtype=float)
    if len(x) == 0:
        return dict(n=0)
    q = np.percentile(x, [10, 25, 50, 75, 90])
    return dict(n=int(len(x)), p10=float(q[0]), p25=float(q[1]), median=float(q[2]),
                p75=float(q[3]), p90=float(q[4]))


ICDF_PERCENTS = tuple(range(0, 101, 5))


def icdf(x):
    """The distribution of x as its 0, 5, ..., 100th percentiles (21 values), so a simulator can
    draw from it: take u uniform in [0, 100] and interpolate (core/impairments.draw_icdf)."""
    x = np.asarray([v for v in x if v is not None and np.isfinite(v)], dtype=float)
    if len(x) == 0:
        return None
    return [float(v) for v in np.percentile(x, ICDF_PERCENTS)]


def median_spectrum(rows, key):
    """Median over windows of one spectrum, per grid frequency (NaN-aware)."""
    arr = np.array([r[key] for r in rows], dtype=float)
    if arr.size == 0:
        return []
    with np.errstate(all="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)      # bands above fs/2 are all NaN
        med = np.nanmedian(arr, axis=0)
    return [None if not np.isfinite(v) else float(v) for v in med]
