"""
Frozen copy of comparison/preprocessing/pipeline.py (Devika, commit 043a1a8), used only by
tests/test_pipelines.py to check that benchmark/pipelines.py matches it. Import line adapted to
load her preprocessing functions from core/preprocessing.py (the same, unchanged code).
"""

import numpy as np

from core.preprocessing import (
    extract_unwrapped_phase,
    butterworth_filter,
    compute_phase_difference,
)


def make_theta(csi, fs, variant="paper", cutoff_hz=None):
    """
    Generate the phase-difference representation (theta)
    using the selected preprocessing variant.

    Parameters
    ----------
    csi : numpy.ndarray
        Complex CSI array with shape (T, M, A):
        T = time samples
        M = subcarriers
        A = antennas

    fs : float
        Sampling frequency in Hz.

    variant : str
        Preprocessing variant:
        "paper", "conj", "conj_static_removed" or "amplitude".

    cutoff_hz : float or None
        Optional low-pass filter cutoff frequency in Hz.

    Returns
    -------
    numpy.ndarray
        Phase difference array.
    """

    # Validate CSI dimensions.
    if not isinstance(csi, np.ndarray) or csi.ndim != 3:
        raise ValueError("CSI must be a 3D numpy array with shape (T, M, A).")

    if not np.iscomplexobj(csi):
        raise ValueError("CSI must contain complex values.")

    if not np.all(np.isfinite(csi)):
        raise ValueError("CSI contains non-finite values.")

    if csi.shape[0] < 2:
        raise ValueError("CSI must contain at least two time samples.")

    if csi.shape[2] < 1:
        raise ValueError("CSI must contain at least one antenna.")

    if not np.isfinite(fs) or fs <= 0:
        raise ValueError("Sampling frequency must be positive.")

    # Select the preprocessing variant.
    if variant == "paper":
        # Use the first antenna.
        phase_source = csi[:, :, 0]

    elif variant == "conj":
        if csi.shape[2] < 2:
            raise ValueError(
                "The 'conj' variant requires at least 2 antennas."
            )

        # Multiply the first antenna by the conjugate of the second.
        phase_source = csi[:, :, 0] * np.conj(csi[:, :, 1])

    elif variant == "conj_static_removed":
        if csi.shape[2] < 2:
            raise ValueError(
                "The 'conj_static_removed' variant requires at least 2 antennas."
            )

        # Form the conjugate product.
        phase_source = csi[:, :, 0] * np.conj(csi[:, :, 1])

        # Remove the time mean for each subcarrier.
        phase_source = phase_source - np.mean(
            phase_source, axis=0, keepdims=True
        )

    elif variant == "amplitude":
        # Use the amplitude of the first antenna.
        amplitude = np.abs(csi[:, :, 0])

        # Normalize each subcarrier over time.
        mean = np.mean(amplitude, axis=0, keepdims=True)
        std = np.std(amplitude, axis=0, keepdims=True)

        # Avoid division by zero for constant-amplitude subcarriers.
        std = np.where(np.isclose(std, 0.0, atol=1e-12), 1.0, std)

        return (amplitude - mean) / std

    else:
        raise ValueError(f"Unknown preprocessing variant: {variant}")

    # Extract and unwrap phase.
    _, unwrapped_phase = extract_unwrapped_phase(phase_source)

    # Apply low-pass filtering if a cutoff frequency is provided.
    if cutoff_hz is not None:
        unwrapped_phase = butterworth_filter(
            unwrapped_phase,
            sampling_rate=fs,
            cutoff=cutoff_hz,
        )

    # Calculate phase difference over time.
    theta = compute_phase_difference(unwrapped_phase)

    return theta
