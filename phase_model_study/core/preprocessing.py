"""
Preprocessing (phase unwrap, Butterworth low-pass, phase difference).

Frozen copy of preprocessing/preprocessing.py at the repo root (Devika's code, unchanged), kept
here so the results in this folder stay reproducible if the root version changes.
"""
import numpy as np


def extract_unwrapped_phase(csi):
    """
    Extract and unwrap CSI phase.

    Parameters
    ----------
    csi : np.ndarray
        Complex CSI matrix of shape (T, M).

    Returns
    -------
    phase : np.ndarray
        Wrapped phase matrix in radians.

    unwrapped_phase : np.ndarray
        Unwrapped phase matrix in radians.
    """

    csi = np.asarray(csi)

    # Validate input dimensions
    if csi.ndim != 2:
        raise ValueError(
            "CSI must be a 2D matrix (time, subcarriers)."
        )

    if not np.iscomplexobj(csi):
        raise TypeError(
            "CSI input must contain complex values."
        )

    if not np.all(np.isfinite(csi)):
        raise ValueError(
            "CSI contains NaN or infinite values."
        )

    # Extract wrapped phase
    phase = np.angle(csi)

    # Unwrap phase along the time axis
    unwrapped_phase = np.unwrap(
        phase,
        axis=0
    )

    return phase, unwrapped_phase



from scipy.signal import butter, filtfilt


def butterworth_filter(
    unwrapped_phase,
    sampling_rate=500.0,
    cutoff=10.0,
    filter_order=4
):
    """
    Apply a Butterworth low-pass filter to
    unwrapped CSI phase.

    Parameters
    ----------
    unwrapped_phase : np.ndarray
        Unwrapped phase matrix (T, M).

    sampling_rate : float
        CSI sampling frequency in Hz.

    cutoff : float
        Low-pass cutoff frequency in Hz.

    filter_order : int
        Butterworth filter order.

    Returns
    -------
    filtered_phase : np.ndarray
        Filtered phase matrix (T, M).
    """

    unwrapped_phase = np.asarray(unwrapped_phase)

    if unwrapped_phase.ndim != 2:
        raise ValueError(
            "Phase input must be a 2D matrix."
        )

    if not np.all(np.isfinite(unwrapped_phase)):
        raise ValueError(
            "Phase contains NaN or infinite values."
        )

    if sampling_rate <= 0:
        raise ValueError("Sampling rate must be positive.")

    if not 0 < cutoff < sampling_rate / 2:
        raise ValueError(
            "Cutoff must be between 0 and Nyquist frequency."
        )

    if not isinstance(filter_order, int) or filter_order < 1:
        raise ValueError(
            "Filter order must be a positive integer."
        )

    # Design Butterworth low-pass filter
    b, a = butter(
        filter_order,
        cutoff,
        btype="low",
        fs=sampling_rate
    )

    # Apply forward-backward filtering along time
    filtered_phase = filtfilt(
        b,
        a,
        unwrapped_phase,
        axis=0
    )

    return filtered_phase



def compute_phase_difference(filtered_phase):
    """
    Compute phase differences between consecutive
    time samples for every CSI subcarrier.

    Parameters
    ----------
    filtered_phase : np.ndarray
        Filtered phase matrix of shape (T, M).

    Returns
    -------
    phase_difference : np.ndarray
        Phase difference matrix of shape (T-1, M).
    """

    filtered_phase = np.asarray(filtered_phase)

    if filtered_phase.ndim != 2:
        raise ValueError(
            "Filtered phase must be a 2D matrix."
        )

    if not np.all(np.isfinite(filtered_phase)):
        raise ValueError(
            "Filtered phase contains NaN or infinite values."
        )

    if filtered_phase.shape[0] < 2:
        raise ValueError(
            "At least two time samples are required."
        )

    # Calculate consecutive phase differences
    phase_difference = np.diff(
        filtered_phase,
        axis=0
    )

    return phase_difference

