"""Checks benchmark/pipelines.py against Devika's pipeline and tests the timestamp path."""

import numpy as np
import pytest

from benchmark.pipelines import VARIANTS, make_theta
from tests.frozen.devika_pipeline import make_theta as devika_make_theta

FS = 500.0


def scene(T=1000, M=6, ratio=0.16, f_d=20.0, noise=0.02, offsets=True, t=None, seed=0):
    """Static channel + one moving path on 2 antennas, optional per-packet offsets."""
    rng = np.random.default_rng(seed)
    t = np.arange(T) / FS if t is None else t
    hs = np.exp(1j * rng.uniform(-np.pi, np.pi, (1, M, 2)))
    moving = ratio * np.exp(1j * (2 * np.pi * f_d * t)[:, None, None] + 1j * np.array([0, 0.7]))
    csi = hs + moving + noise * (rng.standard_normal((T, M, 2)) + 1j * rng.standard_normal((T, M, 2)))
    if offsets:
        csi = csi * np.exp(1j * rng.uniform(-np.pi, np.pi, (T, 1, 1)))
    return csi, hs + moving


@pytest.mark.parametrize("variant", VARIANTS)
@pytest.mark.parametrize("cutoff", [None, 80.0])
def test_matches_devika_without_timestamps(variant, cutoff):
    csi, _ = scene()
    ours = make_theta(csi, FS, variant, cutoff)
    hers = devika_make_theta(csi.copy(), FS, variant, cutoff)
    np.testing.assert_allclose(ours, hers, atol=1e-10)


def test_uneven_timestamps_land_on_even_grid():
    rng = np.random.default_rng(1)
    T = 3100                                   # 2 s at about 1550 packets/s, uneven
    t = np.sort(rng.uniform(0, 2.0, T))
    csi, _ = scene(T=T, t=t, offsets=True)
    th = make_theta(csi, 1550.0, "conj", cutoff_hz=80.0, t=t, fs_out=500.0)
    assert th.shape[1] == 6
    assert abs(th.shape[0] - 999) <= 2        # about 2 s at 500 Hz, minus one for the difference
    assert np.all(np.isfinite(th))


def test_offsets_still_cancel_with_uneven_timestamps():
    """Same scene with and without per-packet offsets gives the same conj output."""
    rng = np.random.default_rng(2)
    T = 3100
    t = np.sort(rng.uniform(0, 2.0, T))
    with_off, _ = scene(T=T, t=t, offsets=True, seed=5)
    without, _ = scene(T=T, t=t, offsets=False, seed=5)
    a = make_theta(with_off, 1550.0, "conj", cutoff_hz=80.0, t=t)
    b = make_theta(without, 1550.0, "conj", cutoff_hz=80.0, t=t)
    np.testing.assert_allclose(a, b, atol=1e-8)


def test_doppler_survives_resampling():
    """A 20 Hz person shows up at 20 Hz after uneven packets are resampled to 500 Hz."""
    rng = np.random.default_rng(3)
    T = 3100
    t = np.sort(rng.uniform(0, 2.0, T))
    csi, _ = scene(T=T, t=t, noise=0.0, offsets=True)
    th = make_theta(csi, 1550.0, "conj", cutoff_hz=80.0, t=t)
    p = (np.abs(np.fft.rfft(th - th.mean(0), axis=0)) ** 2).sum(axis=1)
    f = np.fft.rfftfreq(th.shape[0], 1 / 500.0)
    assert abs(f[np.argmax(p)] - 20.0) <= 1.0


def test_resampling_raw_csi_would_break_cancellation():
    """Why resampling has to come after the antenna product. Resampling the raw CSI the usual way
    (even grid, anti-alias low-pass, down to 500 Hz) mixes packets with different random offsets,
    so they stop cancelling: the conj output is far off (NMSE about 0.8 here, 0 in our path)."""
    from benchmark.pipelines import _lowpass
    rng = np.random.default_rng(4)
    T = 3100
    t = np.sort(rng.uniform(0, 2.0, T))
    with_off, _ = scene(T=T, t=t, offsets=True, seed=7)
    without, _ = scene(T=T, t=t, offsets=False, seed=7)
    tt = t - t[0]
    tn = np.arange(0, tt[-1], 1 / 1550.0)
    grid = np.arange(0, tt[-1], 1 / 500.0)

    def raw_resample(c):
        out = np.empty((len(grid),) + c.shape[1:], complex)
        for m in range(c.shape[1]):
            for a in range(c.shape[2]):
                z = np.interp(tn, tt, c[:, m, a].real) + 1j * np.interp(tn, tt, c[:, m, a].imag)
                z = _lowpass(z.real[:, None], 1550.0, 200.0)[:, 0] + 1j * _lowpass(z.imag[:, None], 1550.0, 200.0)[:, 0]
                out[:, m, a] = np.interp(grid, tn, z.real) + 1j * np.interp(grid, tn, z.imag)
        return out

    wrong = make_theta(raw_resample(with_off), 500.0, "conj", 80.0)
    right = make_theta(raw_resample(without), 500.0, "conj", 80.0)
    assert np.linalg.norm(wrong - right) / np.linalg.norm(right) > 0.5

    ours_off = make_theta(with_off, 1550.0, "conj", 80.0, t=t)
    ours_clean = make_theta(without, 1550.0, "conj", 80.0, t=t)
    assert np.linalg.norm(ours_off - ours_clean) / np.linalg.norm(ours_clean) < 1e-8
