"""
Copied from Devika's comparison/methods/baselines.py (commit e797fa3, 29 Dec 2026).
Do not edit here: when her file changes, copy it again.
Only change: the imports of her base.py and vendor files are relative,
so the copy works inside phase_model_study/.
"""


import numpy as np
import pywt
from scipy.signal import butter, sosfiltfilt, stft, istft

from .base import Method, register_method

from ..comparison_vendor.hermite_basis import generate_hermite_basis

from ..comparison_vendor.sparse_decomp import (
    default_lambdas,
    sparse_decompose,
    reconstruct_hp,
    wiener_denoise,
)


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


class HGProjection(Method):
    """
    Hermite-Gaussian projection using automatically derived basis parameters.
    """

    name = "hg_projection"

    def __init__(
        self,
        f_max_hz,
        k_fraction=1.0,
        ridge=0.0,
        energy_threshold=None,
        wiener=False,
    ):
        super().__init__(
            f_max_hz=f_max_hz,
            k_fraction=k_fraction,
            ridge=ridge,
            energy_threshold=energy_threshold,
            wiener=wiener,
        )

        if not np.isfinite(f_max_hz) or f_max_hz <= 0:
            raise ValueError("f_max_hz must be positive and finite.")

        if not np.isfinite(k_fraction) or not (0 < k_fraction <= 1):
            raise ValueError("k_fraction must be in the interval (0, 1].")

        if not np.isfinite(ridge) or ridge < 0:
            raise ValueError("ridge must be non-negative and finite.")

        if energy_threshold is not None:
            raise NotImplementedError(
                "energy_threshold is not implemented yet. Use None."
            )

        if wiener:
            raise NotImplementedError(
                "Wiener filtering is not implemented for HGProjection yet."
            )

        self.f_max_hz = float(f_max_hz)
        self.k_fraction = float(k_fraction)
        self.ridge = float(ridge)

        # These are calculated when the input window is received.
        self.K = None
        self.sigma_s = None
        self.sigma_samples = None
        self.reach_hz = None
        self.coverage = None
        self.coefficients = None

    def extract_human(self, theta, fs, aux=None):
        theta = np.asarray(theta, dtype=float)

        if theta.ndim != 2 or theta.shape[0] < 2:
            raise ValueError("theta must have shape (T, M), with T >= 2.")

        if not np.all(np.isfinite(theta)):
            raise ValueError("theta must contain only finite values.")

        if not np.isfinite(fs) or fs <= 0:
            raise ValueError("fs must be positive and finite.")

        if self.f_max_hz >= fs / 2:
            raise ValueError("f_max_hz must be below the Nyquist frequency.")

        T = theta.shape[0]
        window_s = T / fs

        # Derive the full basis size from the requested frequency.
        full_K = int(
            np.floor((np.pi * self.f_max_hz * window_s + 1) / 2)
        )

        # Optional compression study: retain fewer modes.
        self.K = max(1, int(np.floor(full_K * self.k_fraction)))

        # Derive temporal spread using the actual retained K.
        self.sigma_s = (
            np.sqrt(2 * self.K - 1)
            / (2 * np.pi * self.f_max_hz)
        )
        self.sigma_samples = self.sigma_s * fs

        # Calculate basis coverage and frequency reach.
        self.coverage = (
            (2 * self.K - 1)
            / (np.pi * self.f_max_hz * window_s)
        )

        self.reach_hz = (
            np.sqrt(2 * self.K - 1) * fs
            / (2 * np.pi * self.sigma_samples)
        )

        if self.coverage > 1.0 + 1e-9:
            raise ValueError(
                f"HG basis exceeds the window: coverage={self.coverage:.3f}"
            )

        if self.coverage < 0.9:
            import warnings
            warnings.warn(
                f"HG basis covers only {self.coverage:.1%} of the window.",
                RuntimeWarning,
            )

        if self.k_fraction < 1.0:
            import warnings
            warnings.warn(
                f"k_fraction={self.k_fraction} reduces HG coverage "
                f"to {self.coverage:.1%}.",
                RuntimeWarning,
            )

        H = generate_hermite_basis(
            num_samples=T,
            num_basis=self.K,
            sigma=self.sigma_samples,
        )

        # SVD-based least squares / ridge regression.
        U, singular_values, Vh = np.linalg.svd(
            H,
            full_matrices=False,
        )

        if self.ridge == 0:
            # Preserve the ordinary least-squares solution.
            self.coefficients, _, _, _ = np.linalg.lstsq(
                H,
                theta,
                rcond=None,
            )
        else:
            # Dimensionless ridge strength.
            lam = self.ridge * singular_values[0] ** 2

            factors = singular_values / (
                singular_values**2 + lam
            )

            self.coefficients = Vh.T @ (
                factors[:, None] * (U.T @ theta)
            )

        return H @ self.coefficients


register_method(HGProjection)


class HGSparse(Method):
    """
    Hermite-Gaussian sparse decomposition.

    K and sigma are derived automatically from f_max_hz.
    The underlying sparse decomposition solver is unchanged.
    """

    name = "hg_sparse"

    def __init__(
        self,
        f_max_hz,
        alpha_h=0.05,
        alpha_d=0.05,
        eps_rel=1e-3,
        wiener=False,
    ):
        super().__init__(
            f_max_hz=f_max_hz,
            alpha_h=alpha_h,
            alpha_d=alpha_d,
            eps_rel=eps_rel,
            wiener=wiener,
        )

        if not np.isfinite(f_max_hz) or f_max_hz <= 0:
            raise ValueError("f_max_hz must be positive and finite.")

        if not (0 < alpha_h < 1) or not (0 < alpha_d < 1):
            raise ValueError("alpha_h and alpha_d must be between 0 and 1.")

        if not np.isfinite(eps_rel) or eps_rel < 0:
            raise ValueError("eps_rel must be non-negative.")

        if not isinstance(wiener, bool):
            raise ValueError("wiener must be a boolean.")

        if wiener:
            raise NotImplementedError(
                "Wiener filtering is not implemented for HGSparse yet."
            )

        self.f_max_hz = float(f_max_hz)
        self.alpha_h = alpha_h
        self.alpha_d = alpha_d
        self.eps_rel = eps_rel
        self.wiener = wiener

        self.K = None
        self.sigma_s = None
        self.sigma_samples = None
        self.reach_hz = None
        self.coverage = None

    def extract_human(self, theta, fs, aux=None):
        theta = np.asarray(theta, dtype=float)

        if theta.ndim != 2 or theta.shape[0] < 2:
            raise ValueError(
                "theta must be a 2D array with at least 2 samples."
            )

        if not np.all(np.isfinite(theta)):
            raise ValueError("theta must contain only finite values.")

        if not np.isfinite(fs) or fs <= 0:
            raise ValueError("fs must be positive and finite.")

        if self.f_max_hz >= fs / 2:
            raise ValueError("f_max_hz must be below the Nyquist frequency.")

        T, M = theta.shape
        window_s = T / fs

        # Derive K and sigma from the requested frequency.
        self.K = int(
            np.floor((np.pi * self.f_max_hz * window_s + 1) / 2)
        )
        self.K = max(1, self.K)

        self.sigma_s = (
            np.sqrt(2 * self.K - 1)
            / (2 * np.pi * self.f_max_hz)
        )
        self.sigma_samples = self.sigma_s * fs

        self.coverage = (
            (2 * self.K - 1)
            / (np.pi * self.f_max_hz * window_s)
        )

        self.reach_hz = (
            np.sqrt(2 * self.K - 1) * fs
            / (2 * np.pi * self.sigma_samples)
        )

        if self.coverage > 1.0 + 1e-9:
            raise ValueError(
                f"HG basis exceeds the window: coverage={self.coverage:.3f}"
            )

        if self.coverage < 0.9:
            import warnings
            warnings.warn(
                f"HG basis covers only {self.coverage:.1%} of the window.",
                RuntimeWarning,
            )

        H = generate_hermite_basis(
            num_samples=T,
            num_basis=self.K,
            sigma=self.sigma_samples,
        )

        # Existing sparse decomposition solver.
        lam_h, lam_d = default_lambdas(
            theta,
            H,
            alpha_h=self.alpha_h,
            alpha_d=self.alpha_d,
        )

        result = sparse_decompose(
            theta,
            H,
            lam_h,
            lam_d,
        )

        human, _ = reconstruct_hp(
            H,
            result["Ch"],
            eps_rel=self.eps_rel,
        )

        if self.wiener:
            human = wiener_denoise(human)

        return human


register_method(HGSparse)


class SWTDenoise(Method):
    """Stationary Wavelet Transform denoising baseline."""

    name = "swt_denoise"

    def __init__(
        self,
        wavelet="db4",
        level=5,
        thr_scale=1.0,
        drop_approx=False,
    ):
        super().__init__(
            wavelet=wavelet,
            level=level,
            thr_scale=thr_scale,
            drop_approx=drop_approx,
        )

        if not isinstance(wavelet, str):
            raise ValueError("wavelet must be a string.")

        try:
            pywt.Wavelet(wavelet)
        except (ValueError, TypeError):
            raise ValueError(f"Unsupported wavelet: {wavelet}")

        if not isinstance(level, int) or isinstance(level, bool) or level < 1:
            raise ValueError("level must be a positive integer.")

        if not np.isfinite(thr_scale) or thr_scale < 0:
            raise ValueError("thr_scale must be non-negative and finite.")

        if not isinstance(drop_approx, bool):
            raise ValueError("drop_approx must be a boolean.")

        self.wavelet = wavelet
        self.level = level
        self.thr_scale = float(thr_scale)
        self.drop_approx = drop_approx

    def extract_human(self, theta, fs, aux=None):
        theta = np.asarray(theta, dtype=float)

        # Input validation
        if theta.ndim != 2 or theta.shape[0] < 2 or theta.shape[1] < 1:
            raise ValueError(
                "theta must be a 2D array with at least 2 samples."
            )

        if not np.all(np.isfinite(theta)):
            raise ValueError("theta must contain only finite values.")

        if not np.isfinite(fs) or fs <= 0:
            raise ValueError("fs must be positive and finite.")

        T, M = theta.shape

        # Pad signal length to a multiple of 2**level
        block_size = 2 ** self.level
        pad_length = (-T) % block_size

        if pad_length > 0:
            theta = np.pad(
                theta,
                ((0, pad_length), (0, 0)),
                mode="symmetric",
            )

        result = np.zeros_like(theta)

        # Process each subcarrier separately
        for col in range(M):
            signal = theta[:, col]

            # Apply Stationary Wavelet Transform
            coefficients = pywt.swt(
                signal,
                self.wavelet,
                level=self.level,
            )

            # Estimate noise using the finest detail band
            finest_detail = coefficients[-1][1]

            sigma_hat = np.median(
                np.abs(finest_detail)
            ) / 0.6745

            # Calculate threshold
            threshold = (
                self.thr_scale
                * sigma_hat
                * np.sqrt(2 * np.log(len(signal)))
            )

            # Apply soft thresholding to detail coefficients
            thresholded_coefficients = []

            for i, (approximation, detail) in enumerate(coefficients):

                thresholded_detail = pywt.threshold(
                    detail,
                    threshold,
                    mode="soft",
                )

                # Optionally remove the deepest approximation band
                if self.drop_approx and i == 0:
                    approximation = np.zeros_like(approximation)

                thresholded_coefficients.append(
                    (approximation, thresholded_detail)
                )

            # Reconstruct the denoised signal
            reconstructed = pywt.iswt(
                thresholded_coefficients,
                self.wavelet,
            )

            result[:, col] = reconstructed

        # Remove the padding and restore original signal length
        return result[:T, :]


register_method(SWTDenoise)