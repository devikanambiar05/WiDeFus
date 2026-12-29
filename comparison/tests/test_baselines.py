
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
    f_max_hz = 5.0

    K = int(np.floor((np.pi * f_max_hz * (T / fs) + 1) / 2))
    sigma_s = np.sqrt(2 * K - 1) / (2 * np.pi * f_max_hz)
    sigma_samples = sigma_s * fs

    H = generate_hermite_basis(
        num_samples=T,
        num_basis=K,
        sigma=sigma_samples,
    )

    coefficients = np.arange(1, K + 1, dtype=float).reshape(K, 1)
    theta = H @ coefficients

    method = HGProjection(f_max_hz=f_max_hz)
    result = method.extract_human(theta, fs)

    assert result.shape == theta.shape
    assert np.allclose(result, theta, atol=1e-10)
    assert method.K == K


def test_hg_projection_preserves_multiple_subcarriers():
    fs = 100
    theta = np.random.default_rng(42).normal(size=(200, 3))

    method = HGProjection(f_max_hz=5.0)
    result = method.extract_human(theta, fs)

    assert result.shape == theta.shape
    assert np.all(np.isfinite(result))
    assert method.reach_hz == pytest.approx(5.0)
    assert 0.95 <= method.coverage <= 1.0


def test_hg_projection_rejects_invalid_frequency():
    method = HGProjection(f_max_hz=60.0)
    theta = np.ones((200, 2))

    with pytest.raises(ValueError):
        method.extract_human(theta, fs=100)


def test_hg_projection_ridge_zero_matches_lstsq():
    fs = 100
    theta = np.random.default_rng(10).normal(size=(200, 3))

    method = HGProjection(f_max_hz=5.0, ridge=0.0)
    result = method.extract_human(theta, fs)

    H = generate_hermite_basis(
        num_samples=200,
        num_basis=method.K,
        sigma=method.sigma_samples,
    )

    coefficients, _, _, _ = np.linalg.lstsq(H, theta, rcond=None)

    assert np.allclose(result, H @ coefficients, atol=1e-10)


def test_hg_projection_ridge_matches_closed_form():
    fs = 100
    theta = np.random.default_rng(11).normal(size=(200, 3))
    ridge = 0.1

    method = HGProjection(f_max_hz=5.0, ridge=ridge)
    method.extract_human(theta, fs)

    H = generate_hermite_basis(
        num_samples=200,
        num_basis=method.K,
        sigma=method.sigma_samples,
    )

    s_max = np.linalg.svd(H, compute_uv=False)[0]
    lam = ridge * s_max**2

    expected = np.linalg.solve(
        H.T @ H + lam * np.eye(method.K),
        H.T @ theta,
    )

    assert np.allclose(method.coefficients, expected, atol=1e-10)


def test_hg_projection_coefficient_norm_decreases_with_ridge():
    theta = np.random.default_rng(12).normal(size=(200, 3))

    low_ridge = HGProjection(f_max_hz=5.0, ridge=0.01)
    high_ridge = HGProjection(f_max_hz=5.0, ridge=1.0)

    low_ridge.extract_human(theta, fs=100)
    high_ridge.extract_human(theta, fs=100)

    assert np.linalg.norm(high_ridge.coefficients) < np.linalg.norm(
        low_ridge.coefficients
    )


def test_hg_projection_rejects_energy_threshold():
    with pytest.raises(NotImplementedError):
        HGProjection(f_max_hz=5.0, energy_threshold=0.01)


def test_hg_projection_rejects_wiener():
    with pytest.raises(NotImplementedError):
        HGProjection(f_max_hz=5.0, wiener=True)


def test_hg_sparse_preserves_output_shape_and_finite_values():
    fs = 100
    theta = np.random.default_rng(20).normal(size=(200, 3))

    method = HGSparse(f_max_hz=5.0)
    result = method.extract_human(theta, fs)

    assert result.shape == theta.shape
    assert np.all(np.isfinite(result))
    assert method.K > 0
    assert 0.95 <= method.coverage <= 1.0


def test_hg_sparse_rejects_wiener():
    with pytest.raises(NotImplementedError):
        HGSparse(f_max_hz=5.0, wiener=True)

def test_hg_sparse_rejects_invalid_frequency():
    method = HGSparse(f_max_hz=60.0)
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

@pytest.mark.parametrize("f_max_hz", [10, 20, 40, 100, 200])
def test_hg_projection_frequency_coverage_and_reach(f_max_hz):
    fs = 500.0
    n_samples = 999
    theta = np.zeros((n_samples, 2))

    method = HGProjection(f_max_hz=f_max_hz)
    method.extract_human(theta, fs)

    # Check the derived number of HG modes.
    T = n_samples / fs
    expected_K = int(np.floor((np.pi * f_max_hz * T + 1) / 2))
    assert method.K == expected_K

    # Check the coverage formula.
    expected_coverage = (
        (2 * method.K - 1) / (np.pi * f_max_hz * T)
    )
    assert 0.95 <= expected_coverage <= 1.0
    assert method.coverage == pytest.approx(expected_coverage)

    # Measure the frequency reach using the highest HG basis mode.
    sigma_s = np.sqrt(2 * method.K - 1) / (2 * np.pi * f_max_hz)
    H = generate_hermite_basis(
        n_samples,
        method.K,
        sigma_s * fs,
    )

    highest_mode = H[:, -1]
    power = np.abs(np.fft.rfft(highest_mode)) ** 2
    frequencies = np.fft.rfftfreq(n_samples, d=1 / fs)

    cumulative_energy = np.cumsum(power) / np.sum(power)
    index = np.searchsorted(cumulative_energy, 0.95)
    measured_reach = frequencies[index]

    assert abs(measured_reach - f_max_hz) <= 1.0


def test_hg_projection_warns_when_coverage_is_below_90_percent():
    fs = 500.0
    theta = np.zeros((999, 2))

    method = HGProjection(
        f_max_hz=40.0,
        k_fraction=0.5,
    )

    with pytest.warns(RuntimeWarning):
        method.extract_human(theta, fs)