"""
Copied from Devika's comparison/methods/baselines.py (her repo files, 16 Dec 2026). Do not edit here:
when her file changes, copy it again. Only change: the import of base.py is relative, so the
copy works inside phase_model_study/.
"""

import numpy as np
from scipy.signal import butter, sosfiltfilt

from .base import Method, register_method


class ButterworthBandpass(Method):
    """Zero-phase Butterworth band-pass filtering baseline."""

    name = "butterworth_bandpass"

    def __init__(self, f_lo_hz, f_hi_hz, order):
        super().__init__(
            f_lo_hz=f_lo_hz,
            f_hi_hz=f_hi_hz,
            order=order,
        )

        self.f_lo_hz = float(f_lo_hz)
        self.f_hi_hz = float(f_hi_hz)
        self.order = int(order)

    def extract_human(self, theta, fs):
        theta = np.asarray(theta)

        if theta.ndim != 2:
            raise ValueError("theta must be a 2D array (time, subcarriers).")

        if not np.isrealobj(theta):
            raise ValueError("theta must contain real-valued data.")

        if not np.all(np.isfinite(theta)):
            raise ValueError("theta must contain only finite values.")

        if fs <= 0:
            raise ValueError("Sampling frequency must be positive.")

        if not (0 < self.f_lo_hz < self.f_hi_hz < 0.9 * fs / 2):
            raise ValueError("Invalid filter frequencies for this sampling rate.")

        sos = butter(
            self.order,
            [self.f_lo_hz, self.f_hi_hz],
            btype="bandpass",
            fs=fs,
            output="sos",
        )

        return sosfiltfilt(sos, theta, axis=0)


register_method(ButterworthBandpass)
