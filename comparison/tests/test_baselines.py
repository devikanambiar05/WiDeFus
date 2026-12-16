
import numpy as np
import pytest

from comparison.methods.baselines import ButterworthBandpass


def estimate_amplitude(signal, frequency, fs):
    """Estimate a sine wave's amplitude using its frequency component."""
    t = np.arange(len(signal)) / fs
    sine = np.sin(2 * np.pi * frequency * t)
    cosine = np.cos(2 * np.pi * frequency * t)

    return 2 * np.sqrt(
        np.mean(signal * sine) ** 2
        + np.mean(signal * cosine) ** 2
    )


def test_butterworth_preserves_in_band_and_suppresses_out_of_band():
    fs = 500
    duration = 4
    t = np.arange(fs * duration) / fs

    # 10 Hz is inside the filter band; 230 Hz is outside it.
    in_band = np.sin(2 * np.pi * 10 * t)
    out_of_band = np.sin(2 * np.pi * 230 * t)

    theta = (in_band + out_of_band).reshape(-1, 1)

    method = ButterworthBandpass(
        f_lo_hz=1.0,
        f_hi_hz=200.0,
        order=4,
    )

    result = method.extract_human(theta, fs)

    assert result.shape == theta.shape

    # Ignore the edges to reduce filtering boundary effects.
    start = fs // 2
    end = -fs // 2
    filtered = result[start:end, 0]
    original = theta[start:end, 0]

    in_band_amplitude = estimate_amplitude(filtered, 10, fs)
    out_band_amplitude = estimate_amplitude(filtered, 230, fs)

    assert in_band_amplitude > 0.9
    assert out_band_amplitude < 0.1


def test_butterworth_rejects_invalid_frequency_range():
    method = ButterworthBandpass(
        f_lo_hz=1.0,
        f_hi_hz=200.0,
        order=4,
    )

    theta = np.ones((1000, 2))

    with pytest.raises(ValueError):
        method.extract_human(theta, fs=300)
