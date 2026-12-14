import numpy as np

from comparison.preprocessing.pipeline import make_theta


def test_paper_variant_output_shape_and_values():
    # Create simple CSI data: 10 time samples, 3 subcarriers, 2 antennas.
    rng = np.random.default_rng(42)
    phase = rng.uniform(-1, 1, size=(10, 3, 2))
    csi = np.exp(1j * phase)

    theta = make_theta(csi, fs=100, variant="paper")

    # The first antenna is used, and differencing reduces T by one.
    expected = np.diff(
        np.unwrap(np.angle(csi[:, :, 0]), axis=0),
        axis=0,
    )

    assert theta.shape == (9, 3)
    assert np.isrealobj(theta)
    assert np.all(np.isfinite(theta))
    np.testing.assert_allclose(theta, expected)


def test_paper_variant_with_lowpass_filter():
    rng = np.random.default_rng(42)
    phase = rng.uniform(-1, 1, size=(100, 3, 2))
    csi = np.exp(1j * phase)

    theta = make_theta(
        csi,
        fs=100,
        variant="paper",
        cutoff_hz=10,
    )

    assert theta.shape == (99, 3)
    assert np.all(np.isfinite(theta))


def test_paper_variant_rejects_invalid_dimensions():
    csi = np.ones((10, 3), dtype=complex)

    try:
        make_theta(csi, fs=100)
    except ValueError:
        pass
    else:
        raise AssertionError("Expected ValueError for invalid CSI dimensions")


def test_conj_cancels_shared_phase_offset():
    rng = np.random.default_rng(42)

    T, M = 100, 3

    # Create two antenna signals.
    phase1 = rng.uniform(-1, 1, size=(T, M))
    phase2 = rng.uniform(-1, 1, size=(T, M))

    csi = np.stack(
        [np.exp(1j * phase1), np.exp(1j * phase2)],
        axis=2,
    )

    # Create a time-varying phase offset shared by both antennas.
    common_offset = np.linspace(0, 4 * np.pi, T)
    offset = np.exp(1j * common_offset[:, None, None])

    csi_with_offset = csi * offset

    # Process both versions using the conjugate pipeline.
    theta_original = make_theta(csi, fs=100, variant="conj")
    theta_offset = make_theta(csi_with_offset, fs=100, variant="conj")

    # The shared phase offset should cancel.
    np.testing.assert_allclose(
        theta_offset,
        theta_original,
        atol=1e-10,
    )


def test_conj_static_removed_matches_manual_calculation():
    rng = np.random.default_rng(42)

    T, M, A = 100, 3, 2

    # Generate complex CSI for two antennas.
    csi = (
        rng.normal(size=(T, M, A))
        + 1j * rng.normal(size=(T, M, A))
    )

    # Manually perform conjugate multiplication.
    phase_source = csi[:, :, 0] * np.conj(csi[:, :, 1])

    # Remove the time mean for each subcarrier.
    phase_source = phase_source - np.mean(
        phase_source, axis=0, keepdims=True
    )

    # Extract phase, unwrap it, and calculate phase difference.
    expected = np.diff(
        np.unwrap(np.angle(phase_source), axis=0),
        axis=0,
    )

    # Run the implementation.
    actual = make_theta(
        csi,
        fs=100,
        variant="conj_static_removed",
    )

    np.testing.assert_allclose(actual, expected, atol=1e-10)


def test_amplitude_variant_output_shape():
    rng = np.random.default_rng(42)

    T, M, A = 100, 3, 2

    csi = (
        rng.normal(size=(T, M, A))
        + 1j * rng.normal(size=(T, M, A))
    )

    theta = make_theta(csi, fs=100, variant="amplitude")

    assert theta.shape == (T, M)


def test_amplitude_variant_matches_manual_normalization():
    rng = np.random.default_rng(42)

    T, M, A = 100, 3, 2

    amplitudes = rng.uniform(1, 5, size=(T, M))
    amplitudes[:, 2] = 3.0  # Constant-amplitude subcarrier.

    phases = rng.uniform(-np.pi, np.pi, size=(T, M))
    first_antenna = amplitudes * np.exp(1j * phases)

    second_antenna = np.ones((T, M), dtype=complex)
    csi = np.stack([first_antenna, second_antenna], axis=2)

    mean = np.mean(amplitudes, axis=0, keepdims=True)
    std = np.std(amplitudes, axis=0, keepdims=True)
    std = np.where(std == 0, 1.0, std)

    expected = (amplitudes - mean) / std

    actual = make_theta(csi, fs=100, variant="amplitude")

    np.testing.assert_allclose(actual, expected, atol=1e-10)