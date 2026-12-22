
import numpy as np
import pytest

from comparison.methods.baselines import (
    ButterworthBandpass,
    STFTMask,
    HGProjection,
    HGSparse,
    SWTDenoise,
)

from comparison.vendor.hermite_basis import generate_hermite_basis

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


def test_stft_mask_preserves_signal_with_full_frequency_band():
    fs = 500
    t = np.arange(1000) / fs

    theta = np.column_stack([
        np.sin(2 * np.pi * 5 * t),
        np.sin(2 * np.pi * 10 * t),
    ])

    method = STFTMask(
        win_s=0.256,
        overlap=0.75,
        f_lo_hz=0.0,
        f_hi_hz=fs / 2,
        thr_scale=0.0,
    )

    result = method.extract_human(theta, fs)

    assert result.shape == theta.shape

    nmse = np.sum((theta - result) ** 2) / np.sum(theta ** 2)
    assert nmse < 1e-10



def test_stft_mask_preserves_5hz_signal_with_noise():
    fs = 500
    duration = 4
    t = np.arange(fs * duration) / fs

    rng = np.random.default_rng(42)

    clean_signal = np.sin(2 * np.pi * 5 * t)
    noise = 0.2 * rng.normal(size=len(t))

    theta = (clean_signal + noise).reshape(-1, 1)

    method = STFTMask(
        win_s=0.256,
        overlap=0.75,
        f_lo_hz=1.0,
        f_hi_hz=20.0,
        thr_scale=1.0,
    )

    result = method.extract_human(theta, fs)

    correlation = np.corrcoef(
        clean_signal,
        result[:, 0],
    )[0, 1]

    assert correlation > 0.9


def test_stft_mask_suppresses_out_of_band_frequency():
    fs = 500
    duration = 4
    t = np.arange(fs * duration) / fs

    in_band = np.sin(2 * np.pi * 10 * t)
    out_of_band = np.sin(2 * np.pi * 120 * t)

    theta = (in_band + out_of_band).reshape(-1, 1)

    method = STFTMask(
        win_s=0.256,
        overlap=0.75,
        f_lo_hz=1.0,
        f_hi_hz=60.0,
        thr_scale=0.0,
    )

    result = method.extract_human(theta, fs)

    # Ignore edges to reduce boundary effects.
    start = fs // 2
    end = -fs // 2
    filtered = result[start:end, 0]

    in_band_amplitude = estimate_amplitude(filtered, 10, fs)
    out_band_amplitude = estimate_amplitude(filtered, 120, fs)

    assert in_band_amplitude > 0.8
    assert out_band_amplitude < 0.1



def test_stft_mask_processes_multiple_subcarriers():
    fs = 500
    t = np.arange(1000) / fs

    theta = np.column_stack([
        np.sin(2 * np.pi * 5 * t),
        np.sin(2 * np.pi * 10 * t),
        np.sin(2 * np.pi * 15 * t),
        np.sin(2 * np.pi * 120 * t),
    ])

    method = STFTMask(
        win_s=0.256,
        overlap=0.75,
        f_lo_hz=1.0,
        f_hi_hz=60.0,
        thr_scale=0.0,
    )

    result = method.extract_human(theta, fs)

    assert result.shape == theta.shape

    for column in range(theta.shape[1]):
        assert np.all(np.isfinite(result[:, column]))

def test_hg_projection_recovers_signal_in_basis_span():
    fs = 100
    T = 200
    K = 5
    f_max_hz = 5.0

    sigma_s = np.sqrt(2 * K + 1) / (2 * np.pi * f_max_hz)
    sigma_samples = sigma_s * fs

    H = generate_hermite_basis(
        num_samples=T,
        num_basis=K,
        sigma=sigma_samples,
    )

    # Construct a signal that lies exactly in the HG basis span.
    coefficients = np.arange(1, K + 1, dtype=float).reshape(K, 1)
    theta = H @ coefficients

    method = HGProjection(K=K, f_max_hz=f_max_hz)
    result = method.extract_human(theta, fs)

    assert result.shape == theta.shape
    assert np.allclose(result, theta, atol=1e-10)


def test_hg_projection_preserves_multiple_subcarriers():
    fs = 100
    T = 200

    theta = np.random.default_rng(42).normal(size=(T, 3))

    method = HGProjection(K=5, f_max_hz=5.0)
    result = method.extract_human(theta, fs)

    assert result.shape == theta.shape
    assert np.all(np.isfinite(result))
    assert method.reach_hz == pytest.approx(5.0)


def test_hg_projection_rejects_invalid_frequency():
    method = HGProjection(K=5, f_max_hz=60.0)

    theta = np.ones((200, 2))

    with pytest.raises(ValueError):
        method.extract_human(theta, fs=100)


def test_hg_sparse_preserves_output_shape_and_finite_values():
    fs = 100
    T = 200

    rng = np.random.default_rng(42)
    theta = rng.normal(size=(T, 3))

    method = HGSparse(
        K=5,
        f_max_hz=5.0,
    )

    result = method.extract_human(theta, fs)

    assert result.shape == theta.shape
    assert np.all(np.isfinite(result))

def test_hg_sparse_wiener_option_returns_valid_output():
    fs = 100
    T = 200

    rng = np.random.default_rng(42)
    theta = rng.normal(size=(T, 3))

    method = HGSparse(
        K=5,
        f_max_hz=5.0,
        wiener=True,
    )

    result = method.extract_human(theta, fs)

    assert result.shape == theta.shape
    assert np.all(np.isfinite(result))

def test_hg_sparse_rejects_invalid_frequency():
    method = HGSparse(
        K=5,
        f_max_hz=60.0,
    )

    theta = np.ones((200, 2))

    with pytest.raises(ValueError):
        method.extract_human(theta, fs=100)


def test_swt_denoise_preserves_5hz_signal_with_noise():
    fs = 500
    duration = 4
    t = np.arange(fs * duration) / fs

    rng = np.random.default_rng(42)

    clean_signal = np.sin(2 * np.pi * 5 * t)
    noise = 0.2 * rng.normal(size=len(t))

    theta = (clean_signal + noise).reshape(-1, 1)

    method = SWTDenoise(
        wavelet="db4",
        level=5,
        thr_scale=1.0,
    )

    result = method.extract_human(theta, fs)

    correlation = np.corrcoef(
        clean_signal,
        result[:, 0],
    )[0, 1]

    assert result.shape == theta.shape
    assert correlation > 0.9


def test_swt_denoise_preserves_step_edge():
    fs = 500
    duration = 4
    t = np.arange(fs * duration) / fs

    rng = np.random.default_rng(42)

    edge_position = 2 * fs

    # Create a step signal
    step_signal = np.zeros(len(t))
    step_signal[edge_position:] = 2.0

    # Add a 5 Hz sine wave and Gaussian noise
    sine_signal = 0.3 * np.sin(2 * np.pi * 5 * t)
    noise = 0.2 * rng.normal(size=len(t))

    theta = (
        step_signal + sine_signal + noise
    ).reshape(-1, 1)

    method = SWTDenoise(
        wavelet="db4",
        level=5,
        thr_scale=1.0,
    )

    result = method.extract_human(theta, fs)

    # Find the detected edge using the largest signal change
    detected_edge = np.argmax(np.abs(np.diff(result[:, 0])))

    edge_error = abs(detected_edge - edge_position)

    assert edge_error < 3