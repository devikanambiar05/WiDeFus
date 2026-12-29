"""
Stand-ins used only to test the runner before Devika's code is copied in.

They follow Contract v1 (same method API), so the runner works the same way with them as with
the real methods from comparison/. They are not the benchmark's methods and are never reported.
Pipelines live in benchmark/pipelines.py.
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
    """Zero-phase Butterworth band-pass. Params: f_lo, f_hi (Hz), order, pad.
    pad "even" mirrors the whole window at both ends before filtering. "odd" is scipy's default, used
    here until 29 Dec 2026; it leaves a slow swing at the window ends (FINDINGS.md section 19)."""
    name = "bandpass"

    def __init__(self, f_lo=1.0, f_hi=80.0, order=4, pad="even"):
        if pad not in ("even", "odd"):
            raise ValueError("pad must be 'even' or 'odd'")
        self.params = dict(f_lo=f_lo, f_hi=f_hi, order=order, pad=pad)

    def fit(self, thetas, fs):
        pass

    def extract_human(self, theta, fs):
        p = self.params
        sos = butter(p["order"], [p["f_lo"], min(p["f_hi"], 0.45 * fs)], btype="band", fs=fs, output="sos")
        theta = np.asarray(theta, dtype=float)
        if p["pad"] == "odd":
            return sosfiltfilt(sos, theta, axis=0)
        return sosfiltfilt(sos, theta, axis=0, padtype="even", padlen=len(theta) - 1)


METHODS = {"identity": IdentityMethod, "bandpass": BandpassMethod}
