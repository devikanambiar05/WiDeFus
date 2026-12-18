"""Devika's methods work through our runner and tuner (copies in vendor/comparison_methods/)."""

import json

import numpy as np
from scipy.signal import butter, sosfiltfilt

from benchmark.runner import load_defaults, run
from benchmark.tuner import load_space, tune
from tests.test_benchmark import make_windows
from vendor.comparison_registry import DEFAULTS, METHODS

REG = "vendor.comparison_registry"


def test_registry_has_her_names_and_starting_settings():
    assert {"identity", "butterworth_bandpass", "stft_mask"} <= set(METHODS)
    assert DEFAULTS["butterworth_bandpass"] == {"f_lo_hz": 1.0, "f_hi_hz": 200.0, "order": 4}
    assert DEFAULTS["stft_mask"] == {"win_s": 0.256, "overlap": 0.75, "f_lo_hz": 1.0,
                                     "f_hi_hz": 200.0, "thr_scale": 1.0}
    assert load_defaults(REG)["stft_mask"]["overlap"] == 0.75
    assert load_defaults("benchmark.reference") == {}


def test_her_butterworth_is_a_plain_zero_phase_bandpass():
    x = np.random.default_rng(0).standard_normal((999, 5))
    m = METHODS["butterworth_bandpass"](f_lo_hz=2.0, f_hi_hz=80.0, order=4)
    ref = sosfiltfilt(butter(4, [2.0, 80.0], btype="bandpass", fs=500.0, output="sos"), x, axis=0)
    np.testing.assert_allclose(m.extract_human(x, 500.0), ref)


def test_her_stft_mask_keeps_everything_when_open_and_keeps_shape():
    x = np.random.default_rng(1).standard_normal((999, 30))
    full = METHODS["stft_mask"](win_s=0.256, overlap=0.75, f_lo_hz=0.0, f_hi_hz=250.0, thr_scale=0.0)
    np.testing.assert_allclose(full.extract_human(x, 500.0), x, atol=1e-10)
    m = METHODS["stft_mask"](**DEFAULTS["stft_mask"])
    assert m.extract_human(x, 500.0).shape == x.shape


def test_aux_is_optional_for_every_method():
    x = np.random.default_rng(2).standard_normal((999, 4))
    for name, cls in METHODS.items():
        m = cls(**DEFAULTS.get(name, {}))
        np.testing.assert_allclose(m.extract_human(x, 500.0), m.extract_human(x, 500.0, aux={}))


def test_her_methods_run_and_tune_through_our_tools(tmp_path):
    w = make_windows(tmp_path, n=3)
    ident = run(w, "identity", {}, "conj", registry=REG)
    assert all(abs(r["snr_gain_db"]) < 1e-9 for r in ident)
    ident_mean = np.mean([r["nmse_inband"] for r in ident])

    space, cons = load_space("configs/search_spaces/butterworth_bandpass.yaml")
    best, log = tune(w, "butterworth_bandpass", space, cons, registry=REG, trials=10,
                     start=DEFAULTS["butterworth_bandpass"], base_params=DEFAULTS["butterworth_bandpass"])
    assert json.loads(log[0]["params_json"]) == DEFAULTS["butterworth_bandpass"]
    assert best["mean_nmse_inband"] < ident_mean

    space, cons = load_space("configs/search_spaces/stft_mask.yaml")
    best, log = tune(w, "stft_mask", space, cons, registry=REG, trials=10,
                     start=DEFAULTS["stft_mask"], base_params=DEFAULTS["stft_mask"])
    assert json.loads(log[0]["params_json"]) == DEFAULTS["stft_mask"]
    assert all(json.loads(r["params_json"])["overlap"] == 0.75 for r in log)   # left out of the space
    assert all(np.isfinite(r["mean_nmse_inband"]) for r in log)
    assert best["mean_nmse_inband"] < ident_mean
