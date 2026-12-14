"""
Stand-ins used only to test the runner before Devika's code is copied in.

They follow Contract v1 (same method API, same pipeline output shape), so the runner works the
same way with them as with the real methods and pipelines from comparison/. They are not the
benchmark's methods and are never reported.
"""

import numpy as np
from scipy.signal import butter, sosfiltfilt


class IdentityMethod:
    """Returns its input unchanged. Its scores are the 'do nothing' baseline."""
    name = "identity"

    def __init__(self, **params):
        self.params = params

    def fit(self, thetas, fs):
        pass

    def extract_human(self, theta, fs):
        return np.asarray(theta, dtype=float).copy()


class BandpassMethod:
    """Zero-phase Butterworth band-pass. Params: f_lo, f_hi (Hz), order."""
    name = "bandpass"

    def __init__(self, f_lo=1.0, f_hi=80.0, order=4):
        self.params = dict(f_lo=f_lo, f_hi=f_hi, order=order)

    def fit(self, thetas, fs):
        pass

    def extract_human(self, theta, fs):
        p = self.params
        sos = butter(p["order"], [p["f_lo"], min(p["f_hi"], 0.45 * fs)], btype="band", fs=fs, output="sos")
        return sosfiltfilt(sos, np.asarray(theta, dtype=float), axis=0)


def conj_pipeline(csi, fs):
    """Two-antenna phase difference: P = H_rx1 conj(H_rx2), unwrap over time, first difference.
    csi: (T, M, A) with A >= 2. Returns (T - 1, M)."""
    P = csi[:, :, 0] * np.conj(csi[:, :, 1])
    return np.diff(np.unwrap(np.angle(P), axis=0), axis=0)


METHODS = {"identity": IdentityMethod, "bandpass": BandpassMethod}
PIPELINES = {"conj": conj_pipeline}
