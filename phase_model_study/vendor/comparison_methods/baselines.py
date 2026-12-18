"""
Copied from Devika's comparison/methods/baselines.py (commit e739b90, 18 Dec 2026). Do not edit here:
when her file changes, copy it again. Only change: the import of base.py is relative, so the
copy works inside phase_model_study/.
"""

import numpy as np
from scipy.signal import butter, sosfiltfilt, stft, istft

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

    def extract_human(self, theta, fs, aux=None):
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


class STFTMask(Method):
    """STFT-based hard frequency and magnitude mask baseline."""

    name = "stft_mask"

    def __init__(self, win_s, overlap, f_lo_hz, f_hi_hz, thr_scale):
        super().__init__(
            win_s=win_s,
            overlap=overlap,
            f_lo_hz=f_lo_hz,
            f_hi_hz=f_hi_hz,
            thr_scale=thr_scale,
        )

        self.win_s = float(win_s)
        self.overlap = float(overlap)
        self.f_lo_hz = float(f_lo_hz)
        self.f_hi_hz = float(f_hi_hz)
        self.thr_scale = float(thr_scale)

    def extract_human(self, theta, fs, aux=None):
        theta = np.asarray(theta)

        if theta.ndim != 2 or theta.shape[0] == 0 or theta.shape[1] == 0:
            raise ValueError("theta must be a non-empty 2D array.")

        if not np.isrealobj(theta):
            raise ValueError("theta must contain real-valued data.")

        if not np.all(np.isfinite(theta)):
            raise ValueError("theta must contain only finite values.")

        if not np.isfinite(fs) or fs <= 0:
            raise ValueError("Sampling frequency must be positive and finite.")

        if not np.isfinite(self.win_s) or self.win_s <= 0:
            raise ValueError("Window duration must be positive and finite.")

        if not (0 <= self.overlap < 1):
            raise ValueError("Overlap must be between 0 and 1.")

        if not (0 <= self.f_lo_hz < self.f_hi_hz <= fs / 2):
            raise ValueError("Invalid frequency range for this sampling rate.")

        if not np.isfinite(self.thr_scale) or self.thr_scale < 0:
            raise ValueError("Threshold scale must be non-negative and finite.")

        nperseg = round(self.win_s * fs)

        if nperseg < 2 or nperseg > theta.shape[0]:
            raise ValueError(
                "Window length must be between 2 and the signal length."
            )

        noverlap = round(self.overlap * nperseg)

        # Transform all subcarrier columns together.
        frequencies, _, spectrum = stft(
            theta,
            fs=fs,
            window="hann",
            nperseg=nperseg,
            noverlap=noverlap,
            axis=0,
        )

        # Calculate one median noise floor per subcarrier.
        floor = np.median(
            np.abs(spectrum),
            axis=(0, 2),
            keepdims=True,
        )

        # Frequency condition.
        frequency_mask = (
            (frequencies >= self.f_lo_hz)
            & (frequencies <= self.f_hi_hz)
        )[:, None, None]

        # Magnitude condition.
        magnitude_mask = np.abs(spectrum) > self.thr_scale * floor

        # A bin must satisfy BOTH conditions.
        masked_spectrum = spectrum * (frequency_mask & magnitude_mask)

        # Move subcarrier dimension before frequency and time dimensions.
        spectrum_for_istft = np.transpose(masked_spectrum, (1, 0, 2))

        # Reconstruct each subcarrier using the default frequency/time axes.
        _, reconstructed = istft(
            spectrum_for_istft,
            fs=fs,
            window="hann",
            nperseg=nperseg,
            noverlap=noverlap,
            input_onesided=True,
        )

        # Convert back to (time, subcarriers).
        result = reconstructed.T

        # Ensure output has exactly the original time length.
        result = result[:theta.shape[0], :]

        if result.shape[0] < theta.shape[0]:
            padding = theta.shape[0] - result.shape[0]
            result = np.pad(result, ((0, padding), (0, 0)))

        return result


register_method(STFTMask)
