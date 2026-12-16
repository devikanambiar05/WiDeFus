"""Devika's methods work through our runner and tuner (copies in vendor/comparison_methods/)."""

import json

import numpy as np
from scipy.signal import butter, sosfiltfilt

from benchmark.runner import run
from benchmark.tuner import load_space, tune
from tests.test_benchmark import make_windows
from vendor.comparison_registry import METHODS

REG = "vendor.comparison_registry"


def test_registry_has_her_names():
    assert {"identity", "butterworth_bandpass"} <= set(METHODS)


def test_her_butterworth_is_a_plain_zero_phase_bandpass():
    x = np.random.default_rng(0).standard_normal((999, 5))
    m = METHODS["butterworth_bandpass"](f_lo_hz=2.0, f_hi_hz=80.0, order=4)
    ref = sosfiltfilt(butter(4, [2.0, 80.0], btype="bandpass", fs=500.0, output="sos"), x, axis=0)
    np.testing.assert_allclose(m.extract_human(x, 500.0), ref)


def test_her_methods_run_and_tune_through_our_tools(tmp_path):
    w = make_windows(tmp_path, n=3)
    ident = run(w, "identity", {}, "conj", registry=REG)
    assert all(abs(r["snr_gain_db"]) < 1e-9 for r in ident)
    space, cons = load_space("configs/search_spaces/butterworth_bandpass.yaml")
    best, log = tune(w, "butterworth_bandpass", space, cons, registry=REG, trials=10)
    assert best["mean_nmse_inband"] < np.mean([r["nmse_inband"] for r in ident])
    assert json.loads(best["params_json"])["order"] == 4
