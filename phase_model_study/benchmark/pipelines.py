"""
The four preprocessing pipelines, mirrored from Devika's comparison/preprocessing/pipeline.py
(commit 043a1a8), with one addition our real-data side needs: packet timestamps.

Without timestamps, make_theta gives exactly the same output as her version (checked by
tests/test_pipelines.py against a frozen copy of her file). With timestamps, the unevenly spaced
packets are put on an even grid right after the per-packet step, where it has to happen:

    per-packet step (antenna product, phase or amplitude)
    -> unwrap (phase variants)
    -> interpolate onto an even grid at the packets' own average rate
    -> low-pass (also the anti-alias filter)
    -> down to fs_out
    -> difference (phase variants)

Resampling raw CSI instead would mix packets that carry different random phase errors, and they
would no longer cancel in the antenna product.

If Devika changes her pipeline, this file is updated to match and the equality test reruns.
"""

import numpy as np
from scipy.signal import butter, filtfilt

VARIANTS = ("paper", "conj", "conj_static_removed", "amplitude")


def _lowpass(x, fs, cutoff_hz, order=4):
    b, a = butter(order, cutoff_hz, btype="low", fs=fs)
    return filtfilt(b, a, x, axis=0)


def _per_packet(csi, variant):
    if variant == "paper":
        return csi[:, :, 0]
    if variant in ("conj", "conj_static_removed"):
        if csi.shape[2] < 2:
            raise ValueError(f"the '{variant}' variant needs at least 2 antennas")
        p = csi[:, :, 0] * np.conj(csi[:, :, 1])
        if variant == "conj_static_removed":
            p = p - p.mean(axis=0, keepdims=True)
        return p
    if variant == "amplitude":
        return np.abs(csi[:, :, 0])
    raise ValueError(f"unknown preprocessing variant: {variant}")


def _to_even_grid(x, t, fs_out, cutoff_hz):
    """x sampled at uneven times t (seconds). Returns (x on an even grid at fs_out, fs_out)."""
    t = np.asarray(t, dtype=float) - float(t[0])
    if np.any(np.diff(t) < 0):
        raise ValueError("timestamps must not go backwards")
    keep = np.r_[True, np.diff(t) > 0]            # repeated timestamps: keep the first packet
    t, x = t[keep], x[keep]
    fs_native = (len(t) - 1) / (t[-1] - t[0])
    tn = np.arange(0.0, t[-1], 1.0 / fs_native)
    xn = np.stack([np.interp(tn, t, x[:, m]) for m in range(x.shape[1])], axis=1)
    lp = cutoff_hz if cutoff_hz is not None else 0.4 * fs_out
    lp = min(lp, 0.45 * fs_out)                   # anti-alias for the step down to fs_out
    xn = _lowpass(xn, fs_native, lp)
    to = np.arange(0.0, tn[-1], 1.0 / fs_out)
    return np.stack([np.interp(to, tn, xn[:, m]) for m in range(xn.shape[1])], axis=1)


def make_theta(csi, fs, variant="paper", cutoff_hz=None, t=None, fs_out=500.0):
    """csi: (T, M, A) complex. Without t: identical to Devika's make_theta.
    With t (packet times in seconds, length T): resampled to fs_out after the per-packet step;
    the output is then at fs_out, not fs."""
    csi = np.asarray(csi)
    if csi.ndim != 3 or not np.iscomplexobj(csi):
        raise ValueError("CSI must be a complex array shaped (T, M, A)")
    if not np.all(np.isfinite(csi)):
        raise ValueError("CSI contains non-finite values")
    if variant not in VARIANTS:
        raise ValueError(f"unknown preprocessing variant: {variant}")

    x = _per_packet(csi, variant)

    if variant == "amplitude":
        if t is not None:
            x = _to_even_grid(x, t, fs_out, cutoff_hz)
        mean = x.mean(axis=0, keepdims=True)
        std = x.std(axis=0, keepdims=True)
        std = np.where(np.isclose(std, 0.0, atol=1e-12), 1.0, std)
        return (x - mean) / std                   # as in her version: no low-pass, no difference

    ph = np.unwrap(np.angle(x), axis=0)
    if t is not None:
        ph = _to_even_grid(ph, t, fs_out, cutoff_hz)   # low-pass happens inside, once
    elif cutoff_hz is not None:
        ph = _lowpass(ph, fs, cutoff_hz)
    return np.diff(ph, axis=0)
