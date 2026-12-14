"""
Scores for the method benchmark (task K1, Contract v1).

All functions take arrays shaped (T, M): time along axis 0, subcarriers (or any channels)
along axis 1. A 1-D array is treated as a single channel.

    nmse(est, truth)                         ||est - truth|| / ||truth||   (0 = perfect, 1 = as bad as
                                             outputting zeros). Not squared, as in the v1 guide.
    bandlimit(x, fs, f_lo, f_hi)             keeps only f_lo..f_hi Hz along time (FFT mask, zero phase)
    inband_nmse(est, truth, fs, f_lo, f_hi)  nmse after band-limiting both. The main ranking score.
    corr(est, truth)                         Pearson correlation, each channel's mean removed first
    snr_gain_db(raw, est, truth)             how much closer to the truth the method got than its input,
                                             20 log10(nmse(raw) / nmse(est)). Positive = improvement.

Proposed, not yet in Contract v1 (for comparing pipelines, agreed on chat, to be confirmed):
    doppler_error_hz(est, true_doppler_hz, fs) median gap between the strongest frequency in the
                                             output and the true Doppler, over moving frames.
"""

import numpy as np


def _2d(x):
    x = np.asarray(x, dtype=float)
    return x[:, None] if x.ndim == 1 else x


def nmse(est, truth):
    est, truth = _2d(est), _2d(truth)
    if est.shape != truth.shape:
        raise ValueError(f"shape mismatch: est {est.shape} vs truth {truth.shape}")
    den = np.linalg.norm(truth)
    return float(np.linalg.norm(est - truth) / den) if den > 0 else float("nan")


def bandlimit(x, fs, f_lo, f_hi):
    """Zero everything outside f_lo..f_hi Hz along axis 0 (applied the same way to est and truth)."""
    x = _2d(x)
    X = np.fft.rfft(x, axis=0)
    f = np.fft.rfftfreq(x.shape[0], d=1.0 / fs)
    X[(f < f_lo) | (f > f_hi)] = 0
    return np.fft.irfft(X, n=x.shape[0], axis=0)


def inband_nmse(est, truth, fs, f_lo, f_hi):
    return nmse(bandlimit(est, fs, f_lo, f_hi), bandlimit(truth, fs, f_lo, f_hi))


def corr(est, truth):
    est, truth = _2d(est), _2d(truth)
    a = (est - est.mean(axis=0)).ravel()
    b = (truth - truth.mean(axis=0)).ravel()
    den = np.linalg.norm(a) * np.linalg.norm(b)
    return float(a @ b / den) if den > 0 else float("nan")


def snr_gain_db(raw, est, truth):
    n_raw, n_est = nmse(raw, truth), nmse(est, truth)
    if not (n_raw > 0 and n_est > 0):
        return float("inf") if n_est == 0 else float("nan")
    return float(20 * np.log10(n_raw / n_est))


def doppler_error_hz(est, true_doppler_hz, fs, frame_s=0.25, f_lo=1.0, f_hi=None, min_true_hz=2.0):
    """Median |strongest frequency of est - |true Doppler|| over frames where the person moves.

    est: (T, M) output of a method. true_doppler_hz: (T,) signed Doppler of the person's path.
    Each frame's spectrum is summed over channels; frames whose true |Doppler| is below
    min_true_hz (person almost still) are skipped. Returns nan if no frame qualifies.
    """
    est = _2d(est)
    fd = np.abs(np.asarray(true_doppler_hz, dtype=float))[: est.shape[0]]
    n = max(int(frame_s * fs), 8)
    f_hi = fs / 2 if f_hi is None else f_hi
    f = np.fft.rfftfreq(n, d=1.0 / fs)
    keep = (f >= f_lo) & (f <= f_hi)
    errs = []
    win = np.hanning(n)[:, None]
    for s in range(0, est.shape[0] - n + 1, n):
        truth_f = np.mean(fd[s:s + n])
        if truth_f < min_true_hz:
            continue
        seg = est[s:s + n] - est[s:s + n].mean(axis=0)
        p = (np.abs(np.fft.rfft(seg * win, axis=0)) ** 2).sum(axis=1)
        errs.append(abs(f[keep][np.argmax(p[keep])] - truth_f))
    return float(np.median(errs)) if errs else float("nan")
