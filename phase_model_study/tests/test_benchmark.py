"""Tests for benchmark/metrics.py (K1) and benchmark/runner.py (K2). Run: python -m pytest -q tests"""

import csv
import json

import numpy as np
import pytest

from benchmark import metrics as M
from benchmark.pipelines import make_theta
from benchmark.runner import COLUMNS, list_windows, run, write_rows

FS = 500.0
T = 1000


def tone(f, n=T, fs=FS, m=4, phase=0.0):
    t = np.arange(n) / fs
    return np.repeat(np.sin(2 * np.pi * f * t + phase)[:, None], m, axis=1)


# ---------------------------------------------------------------- K1 metrics

def test_perfect_estimate_scores_zero():
    x = tone(10)
    assert M.nmse(x, x) == 0
    assert M.inband_nmse(x, x, FS, 1, 80) == 0
    assert M.corr(x, x) == pytest.approx(1.0)


def test_zero_output_scores_one():
    x = tone(10)
    assert M.nmse(np.zeros_like(x), x) == pytest.approx(1.0)


def test_out_of_band_error_is_ignored_in_band():
    truth = tone(10)
    est = truth + 0.5 * tone(150)            # error only at 150 Hz, outside 1 to 80 Hz
    assert M.nmse(est, truth) > 0.3
    assert M.inband_nmse(est, truth, FS, 1, 80) < 1e-6


def test_in_band_error_counts():
    truth = tone(10)
    est = truth + 0.5 * tone(40)
    assert M.inband_nmse(est, truth, FS, 1, 80) == pytest.approx(0.5, rel=0.02)


def test_bandlimit_keeps_in_band_and_removes_out_of_band():
    x = tone(10) + tone(150)
    y = M.bandlimit(x, FS, 1, 80)
    assert M.nmse(y, tone(10)) < 1e-6


def test_snr_gain_sign():
    truth = tone(10)
    raw = truth + 0.5 * tone(40)
    better = truth + 0.1 * tone(40)
    assert M.snr_gain_db(raw, better, truth) == pytest.approx(20 * np.log10(5), rel=0.01)
    assert M.snr_gain_db(raw, raw, truth) == pytest.approx(0.0)


def test_shape_mismatch_raises():
    with pytest.raises(ValueError):
        M.nmse(np.zeros((10, 2)), np.ones((10, 3)))


def test_doppler_error_finds_the_tone():
    fd = np.full(T, 30.0)
    assert M.doppler_error_hz(tone(30), fd, FS) <= 4.0          # 0.25 s frames: 4 Hz bins
    assert M.doppler_error_hz(tone(60), fd, FS) >= 26.0


# ---------------------------------------------------------------- K2 runner

def make_windows(folder, n=3, noise=0.3, seed=0):
    """Two-antenna CSI whose clean conj phase difference is a 20 Hz wobble; noise is broadband."""
    rng = np.random.default_rng(seed)
    t = np.arange(T) / FS
    paths = []
    for i in range(n):
        wobble = 0.4 * np.sin(2 * np.pi * 20 * t + i)
        clean = np.ones((T, 4, 2), complex)
        clean[:, :, 0] *= np.exp(1j * wobble)[:, None]
        noisy = clean * np.exp(1j * noise * rng.standard_normal(clean.shape))
        p = folder / f"w{i}.npz"
        np.savez(p, csi=noisy.astype(np.complex64), fs=FS, t=t, label="walk",
                 environment_id=f"env{i}", window_id=f"w{i}", split="val", is_real=False,
                 still_flag=False, theta_clean_conj=make_theta(clean, FS, "conj", cutoff_hz=200.0),
                 meta_json=json.dumps(dict(mode="physical", snr_db=20, offset_model="none",
                                           ratio=0.2, seed=i)))
        paths.append(p)
    return paths


def test_identity_has_zero_gain(tmp_path):
    rows = run(make_windows(tmp_path), "identity", {}, "conj")
    assert all(abs(r["snr_gain_db"]) < 1e-9 for r in rows)


def test_bandpass_beats_identity_on_broadband_noise(tmp_path):
    w = make_windows(tmp_path)
    ident = run(w, "identity", {}, "conj")
    bp = run(w, "bandpass", {"f_lo": 10, "f_hi": 30}, "conj")
    assert np.mean([r["nmse_inband"] for r in bp]) < np.mean([r["nmse_inband"] for r in ident])
    assert all(r["snr_gain_db"] > 3 for r in bp)


def test_results_csv_has_contract_columns(tmp_path):
    rows = run(make_windows(tmp_path), "identity", {}, "conj", round_no=1)
    out = tmp_path / "results.csv"
    write_rows(rows, out)
    write_rows(rows, out)                        # appending keeps one header
    with open(out) as fh:
        got = list(csv.DictReader(fh))
    assert list(got[0].keys()) == COLUMNS
    assert len(got) == 6
    assert got[0]["motion"] == "walk" and got[0]["env_id"] == "env0" and got[0]["seed"] == "0"


def test_manifest_and_split_filter(tmp_path):
    w = make_windows(tmp_path)
    man = tmp_path / "manifest.csv"
    with open(man, "w", newline="") as fh:
        wr = csv.writer(fh)
        wr.writerow(["path", "split"])
        wr.writerow([w[0].name, "train"])
        wr.writerow([w[1].name, "val"])
        wr.writerow([w[2].name, "val"])
    assert len(list_windows(man, "val")) == 2
    assert len(list_windows(man, "train")) == 1


def test_real_window_gets_empty_scores(tmp_path):
    p = make_windows(tmp_path, n=1)[0]
    z = dict(np.load(p))
    z["is_real"] = True
    del z["theta_clean_conj"]
    np.savez(p, **z)
    row = run([p], "identity", {}, "conj")[0]
    assert row["nmse_inband"] == "" and row["runtime_ms"] >= 0


def test_wrong_output_shape_is_caught(tmp_path):
    from benchmark import reference

    class Bad(reference.IdentityMethod):
        def extract_human(self, theta, fs):
            return theta[:-1]

    reference.METHODS["bad"] = Bad
    try:
        with pytest.raises(ValueError):
            run(make_windows(tmp_path, n=1), "bad", {}, "conj")
    finally:
        del reference.METHODS["bad"]


def test_reference_bandpass_leaves_no_swing_at_the_window_ends():
    from benchmark.reference import BandpassMethod
    noise = np.diff(np.random.default_rng(0).standard_normal((1000, 100)) * 0.035, axis=0)
    left = {pad: BandpassMethod(f_lo=1.0, f_hi=30.0, pad=pad).extract_human(noise, 500.0) for pad in ("even", "odd")}
    ends = lambda y: np.sqrt(np.mean(y[:50] ** 2) / np.mean(y[400:600] ** 2))
    assert ends(left["even"]) < 2 and ends(left["odd"]) > 5


def test_window_end_check_runs(tmp_path):
    from experiments import check_window_ends as cwe
    cwe.main(["--trials", "2", "--envs", "1", "--methods", "hg_projection", "--out", str(tmp_path / "x.txt")])
    assert "butterworth_even" in (tmp_path / "x.txt").read_text()
