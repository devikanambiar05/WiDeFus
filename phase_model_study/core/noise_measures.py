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
FLICKER_MIN_DB = 0.3       # shared level steps above this are flicker (real steps sit at 0.5 dB and up,
                           # ordinary packet-to-packet changes have a std of about 0.06 dB)
DB_PER_LN = 20 / np.log(10)


def robust_std(x, axis=None):
    """1.4826 x median absolute deviation: the std of Gaussian data, unmoved by rare outliers."""
    x = np.asarray(x, dtype=float)
    med = np.median(x, axis=axis, keepdims=True)
    return 1.4826 * np.median(np.abs(x - med), axis=axis)


def circ_std(x, axis=0):
    R = np.abs(np.mean(np.exp(1j * x), axis=axis))
    return np.sqrt(-2.0 * np.log(np.clip(R, 1e-12, 1.0)))


def new_packets(H1, H2):
    """False for packets that are an exact copy of the one before on both antennas. One recording
    (exp029) stores 38 % of its packets twice, which halves its apparent noise."""
    same = (H1[1:] == H1[:-1]).all(axis=1) & (H2[1:] == H2[:-1]).all(axis=1)
    return np.r_[True, ~same]


# ---- per-packet gain: flicker and wobble -----------------------------------------------------

def level_steps(A):
    """Packet-to-packet change of the overall level (all subcarriers together) of one antenna,
    as a natural log, so 0.115 is 1 dB."""
    return np.diff(np.log(np.maximum((A / A.mean(axis=0)).mean(axis=1), 1e-12)))


def gain_measures(A1, A2):
    """Per-packet gain changes of a two-antenna stretch. A1, A2: (n, S) amplitudes.

    The receiver switches between a few fixed gain levels, about 1 dB apart, from one packet to the
    next, on both antennas at once (FINDINGS.md section 16). This splits every packet-to-packet
    level step into
      flicker  steps above FLICKER_MIN_DB (or 5 x the noise, if that is larger) that both antennas
               make the same way. The noise is taken from the difference of the two antennas, where
               shared gain cancels, so it stays right however often the gain switches.
      calm     small steps on both antennas: receiver noise plus the gain wobble.
    Steps of one antenna only are neither (see burst_events).

    Returns
      flicker_steps         share of packets with a flicker step
      flicker_share         p: share of packets on the less common of two levels, from
                            flicker_steps = 2 p (1 - p), which holds when every packet is an
                            independent draw (true in every real recording with much flicker,
                            except exp019, which has a regular pattern)
      flicker_gap_db        distance of the two levels that gives the measured power,
                            p (1 - p) gap^2 = mean square flicker step / 2
      wobble_rel            per-packet gain wobble left on calm packets, relative
      wobble_corr           how much of it the antennas share. The shared part is the covariance
                            of the two antennas (receiver noise is not shared, so nothing has to be
                            taken off); NaN when there is no wobble
      shared_gain_std_db    everything the antennas share per packet, flicker and wobble together
      is_flicker            (n - 1,) bool, the flicker steps
    """
    d1, d2 = level_steps(A1), level_steps(A2)
    both, apart = (d1 + d2) / 2, np.abs(d1 - d2)
    thr = max(FLICKER_MIN_DB / DB_PER_LN, 5 * robust_std(d1 - d2) / 2)
    flick = (np.abs(both) > thr) & (apart < np.abs(both))
    calm = ~flick & (np.abs(d1) < 1.5 * thr) & (np.abs(d2) < 1.5 * thr)

    f = float(flick.mean())
    out = dict(flicker_steps=f, flicker_share=0.0, flicker_gap_db=float("nan"))
    if f > 0:
        power = np.mean(both[flick] ** 2) * f / 2             # variance of an independent draw per packet
        p = (1 - np.sqrt(max(1 - 2 * f, 0.0))) / 2            # 1/2 when more than half the steps flicker
        out.update(flicker_share=float(p), flicker_gap_db=float(DB_PER_LN * np.sqrt(power / (p * (1 - p)))))

    shared, own = 0.0, []
    if calm.sum() > 100:
        shared = max(float(np.mean(d1[calm] * d2[calm])) / 2, 0.0)
        for A, d in ((A1, d1), (A2, d2)):
            own.append(float(np.mean(d[calm] ** 2)) / 2 - np.mean(_sub_noise(A) ** 2) / A.shape[1])
    wob = max(np.mean(own) if own else 0.0, shared)
    keep = flick | calm
    out.update(wobble_rel=float(np.sqrt(wob)), wobble_corr=float(shared / wob) if wob > 0 else float("nan"),
               shared_gain_std_db=float(DB_PER_LN * np.sqrt(max(np.mean(d1[keep] * d2[keep]) / 2, 0.0))) if keep.any() else 0.0,
               is_flicker=flick)
    return out


def flicker_phase(P, is_flicker):
    """Does a flicker step move the two-antenna phase? Median |phase step| of P = H1 conj(H2) at
    flicker steps over that at the other steps. About 1: it does not. NaN with under 10 steps."""
    if is_flicker.sum() < 10 or is_flicker.all():
        return float("nan")
    step = np.median(np.abs(np.angle(P[1:] * np.conj(P[:-1]))), axis=1)
    return float(np.median(step[is_flicker]) / np.median(step[~is_flicker]))


def _sub_noise(A):
    """Packet-to-packet noise of each subcarrier, relative to its mean, without the change all
    subcarriers share. Taking out the subcarrier mean also takes 1/S of the noise, which the
    factor sqrt(S / (S - 1)) puts back."""
    S = A.shape[1]
    rel = A / A.mean(axis=0)
    resid = rel / rel.mean(axis=1, keepdims=True)
    return robust_std(np.diff(resid, axis=0), axis=0) / np.sqrt(2) * np.sqrt(S / (S - 1))


def white_noise_rel(A):
    """Receiver noise of one antenna, relative to amplitude: the packet-to-packet amplitude noise
    of each subcarrier after taking out the common per-packet change (flicker, wobble, bursts),
    median over subcarriers. For complex white noise s (N(0,1) + j N(0,1)) this is s / |H| at the
    median subcarrier: the recipe's noise_rel."""
    return float(np.median(_sub_noise(A)))


# ---- gain jumps ------------------------------------------------------------------------------

def gain_jump_events(H, fs, average=np.median):
    """Sudden steps of the overall level of one antenna over one still stretch.

    Same rule as experiments/noise_profile.gain_jumps (median level in 50 ms blocks, step = median
    of the 0.1 s after minus the 0.1 s before, counted above max(1 dB, 6 x the usual block-to-block
    noise)), and the same step sizes, with the time of each step added. average=np.mean takes block
    means instead (jump_events uses this): when the flicker spends about half the packets on each of
    its two levels, a median hops between them and every hop looks like a jump; a mean does not.
    Returns a list of (time_s from the start, size_db with sign).
    """
    g = 20 * np.log10(np.maximum(np.abs(H).mean(axis=1), 1e-12))
    b = max(int(JUMP_BLOCK_S * fs), 1)
    nb = len(g) // b
    if nb < 8:
        return []
    gb = average(g[: nb * b].reshape(nb, b), axis=1)
    k = max(int(JUMP_SIDE_S / JUMP_BLOCK_S), 1)
    sigma = 1.4826 * np.median(np.abs(np.diff(gb) - np.median(np.diff(gb))))
    thr = max(1.0, 6 * sigma)
    steps = np.array([average(gb[i:i + k]) - average(gb[i - k:i]) for i in range(k, nb - k + 1)])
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


def _step_at(H, fs, t_s):
    """Level step (dB) of one antenna at time t_s: mean of 0.1 s after minus 0.1 s before, leaving
    out 25 ms on each side, because t_s is a block edge and the step lies up to half a block off."""
    c, h, skip = int(round(t_s * fs)), max(int(JUMP_SIDE_S * fs), 1), int(JUMP_BLOCK_S / 2 * fs)
    pre, post = np.abs(H[max(c - skip - h, 0):max(c - skip, 0)]), np.abs(H[c + skip:c + skip + h])
    if len(pre) == 0 or len(post) == 0:
        return 0.0
    db = lambda A: np.mean(20 * np.log10(np.maximum(A.mean(axis=1), 1e-12)))
    return float(db(post) - db(pre))


def _same_way(own, other, share=0.5):
    """Does the other antenna move in the same direction, by at least `share` as much?"""
    return own * other > 0 and abs(other) >= share * abs(own)


def jump_events(H1, H2, fs):
    """Gain jumps of a two-antenna stretch, each counted once: (time_s, size_db, antenna), antenna
    'both', 'rx1' or 'rx2'. A jump found on one antenna is on both if the other antenna's level
    makes the same step. Asking the detector for it on both antennas missed many shared jumps: real
    ones are just above its 1 dB threshold and often fall just below it on the other antenna."""
    out = []
    for a, (own, other) in enumerate(((H1, H2), (H2, H1))):
        for t, size in gain_jump_events(own, fs, np.mean):
            size = _step_at(own, fs, t) or size                   # not blurred by the block it lies in
            both = _same_way(size, _step_at(other, fs, t))
            if both and any(ant == "both" and abs(t - u) <= 3 * JUMP_SIDE_S for u, _, ant in out):
                continue                                          # already found on antenna 1
            out.append((t, size, "both" if both else f"rx{a + 1}"))
    return sorted(out)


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


def single_antenna_bursts(A1, A2, fs, side=20):
    """Bursts of one antenna alone: (start, end, length_ms, size_rel, signed_rel, antenna).
    A burst that the other antenna makes too is a gain change of the receiver and belongs to the
    flicker (gain_measures). In the 12 real recordings that was nearly all of them."""
    out = []
    for a, (own, other) in enumerate(((A1, A2), (A2, A1))):
        for s, e, ms, size, signed in burst_events(own, fs, BURST_MAX_MS, BURST_LOCAL_PACKETS):
            lv, k = other[max(s - side, 0):e + side].mean(axis=1), s - max(s - side, 0)
            ref = np.median(np.r_[lv[:k], lv[k + e - s:]])            # ordinary packets around it
            if not _same_way(signed, float(np.median(lv[k:k + e - s])) / ref - 1):
                out.append((s, e, ms, size, signed, f"rx{a + 1}"))
    return sorted(out)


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
      phase_sub     two-antenna phase of the median subcarrier (rad^2/Hz)
      phase_common  two-antenna phase of all subcarriers together, strong ones counting more
      amp_sub       amplitude of antenna 1 relative to its mean, median subcarrier (1/Hz)
      amp_common    the same for its overall level
      moving        slow change of the channel itself, see moving_part
    The median over subcarriers, not the mean: a subcarrier in a deep fade has a phase that slips
    whole turns, and one such subcarrier raised the mean up to 36000 times above the median in real
    windows (FINDINGS.md section 17)."""
    P = H1 * np.conj(H2)
    ph = np.unwrap(np.angle(P), axis=0)
    turned = P * np.exp(-1j * np.angle(np.mean(P, axis=0)))
    common = np.unwrap(np.angle(turned.sum(axis=1)))
    rel = np.abs(H1) / np.abs(H1).mean(axis=0) - 1.0
    per_sub = lambda x: [float(v) for v in np.median([band_psd(x[:, m], fs) for m in range(x.shape[1])], axis=0)]
    return dict(phase_sub=per_sub(ph), phase_common=band_psd(common, fs),
                amp_sub=per_sub(rel), amp_common=band_psd(rel.mean(axis=1), fs),
                moving=moving_part(H1, H2, fs)[0])


def moving_part(H1, H2, fs, slow_hz=16.0):
    """Slow change of the channel while nobody walks: breathing and small movements move a few weak
    reflections. In P = H1 conj(H2), with the gain of each packet taken out, that is a small complex
    term added to the static value, on one scale for all subcarriers (a phase per subcarrier is not:
    the same reflection turns the phase of a faded subcarrier much further).
    Returns (spectrum, shares): the power per Hz of the change relative to the static power, on
    PSD_GRID_HZ and with the noise floor still in it, and the shares of the 3 strongest patterns
    over the subcarriers below slow_hz (None when that part is under 3 x the noise)."""
    P = H1 * np.conj(H2)
    P = P / np.mean(np.abs(H1) ** 2 + np.abs(H2) ** 2, axis=1)[:, None]
    power = np.mean(np.abs(P.mean(axis=0)) ** 2)
    psd = np.array(band_psd(P.real, fs)) + np.array(band_psd(P.imag, fs))
    b = max(int(fs / (2 * slow_hz)), 1)
    n = len(P) // b
    Q = P[: n * b].reshape(n, b, -1).mean(axis=1)
    e = np.linalg.svd(Q - Q.mean(axis=0), compute_uv=False) ** 2
    noise = np.sum(np.mean(np.abs(np.diff(P, axis=0)) ** 2, axis=0)) / 2 / b * (n - 1)
    shares = [float(v) for v in e[:3] / e.sum()] if e.sum() > 3 * noise else None
    return [float(v) for v in psd / power], shares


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
