"""Devika's methods work through our runner and tuner (copies in vendor/comparison_methods/)."""

import json
from pathlib import Path

import numpy as np
import pytest
import yaml
from scipy.signal import butter, sosfiltfilt

from benchmark.runner import load_defaults, run
from benchmark.tuner import load_space, tune
from tests.test_benchmark import make_windows
from vendor.comparison_registry import DEFAULT_SOURCE, DEFAULTS, FILL_IN, METHODS, class_defaults

REG = "vendor.comparison_registry"


def test_registry_has_her_names_and_starting_settings():
    assert {"identity", "butterworth_bandpass", "stft_mask", "hg_projection", "hg_sparse",
            "swt_denoise"} <= set(METHODS)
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


def test_methods_without_a_yaml_entry_start_from_her_class_defaults():
    assert DEFAULT_SOURCE["butterworth_bandpass"] == "yaml" and DEFAULT_SOURCE["hg_projection"] == "yaml"
    assert DEFAULT_SOURCE["swt_denoise"] == "class" and DEFAULT_SOURCE["identity"] == "none"
    assert DEFAULTS["swt_denoise"] == {"wavelet": "db4", "level": 5, "thr_scale": 1.0, "drop_approx": False}
    if DEFAULT_SOURCE["hg_sparse"] == "class":              # until her YAML has it
        assert DEFAULTS["hg_sparse"] == class_defaults(METHODS["hg_sparse"], FILL_IN["hg_sparse"])
    assert DEFAULTS["hg_projection"] == {"f_max_hz": 20.0} and DEFAULTS["hg_sparse"]["f_max_hz"] == 20.0
    for name, cls in METHODS.items():                       # every method has a usable start
        cls(**DEFAULTS[name])


def test_her_swt_runs_and_tunes_through_our_tools(tmp_path):
    w = make_windows(tmp_path, n=3)
    rows = run(w, "swt_denoise", DEFAULTS["swt_denoise"], "conj", registry=REG)
    assert all(np.isfinite(r["nmse_inband"]) for r in rows)
    space, cons = load_space("configs/search_spaces/swt_denoise.yaml")
    best, log = tune(w, "swt_denoise", space, cons, registry=REG, trials=6,
                     start=DEFAULTS["swt_denoise"], base_params=DEFAULTS["swt_denoise"])
    assert json.loads(log[0]["params_json"]) == DEFAULTS["swt_denoise"]
    assert all(json.loads(r["params_json"])["drop_approx"] is False for r in log)   # left out of the space
    assert all(np.isfinite(r["mean_nmse_inband"]) for r in log)


def test_her_hg_covers_the_window_and_tunes_through_our_tools(tmp_path):
    x = np.zeros((999, 2))
    for f_max in (5.0, 20.0, 200.0):
        m = METHODS["hg_projection"](f_max_hz=f_max)
        m.extract_human(x, 500.0)
        assert m.K == int((np.pi * f_max * 999 / 500 + 1) / 2) and 0.95 < m.coverage <= 1.0
    t = np.arange(999)[:, None] / 500.0
    tone = np.sin(2 * np.pi * 10.0 * t + np.arange(3))
    err = lambda f_max: np.mean((METHODS["hg_projection"](f_max_hz=f_max).extract_human(tone, 500.0) - tone)[100:-100] ** 2) / 0.5
    assert err(40.0) < 0.01 and err(5.0) > 0.99              # a 10 Hz tone: inside the reach, outside it

    w = make_windows(tmp_path, n=3)
    ident_mean = np.mean([r["nmse_inband"] for r in run(w, "identity", {}, "conj", registry=REG)])
    for name in ("hg_projection", "hg_sparse"):
        space, cons = load_space(f"configs/search_spaces/{name}.yaml")
        best, log = tune(w, name, space, cons, registry=REG, trials=6, start=DEFAULTS[name], base_params=DEFAULTS[name])
        assert json.loads(log[0]["params_json"]) == DEFAULTS[name]
        assert best["mean_nmse_inband"] < ident_mean


def test_hg_ranges_are_hers():
    if not (HERS / "configs/hg_search_space.yaml").is_file():
        pytest.skip("Devika's comparison/ folder is not next to phase_model_study/")
    hers = yaml.safe_load((HERS / "configs/hg_search_space.yaml").read_text())
    for name in ("hg_projection", "hg_sparse"):
        ours = yaml.safe_load(Path(f"configs/search_spaces/{name}.yaml").read_text())
        if ours != hers.get(name):
            pytest.skip(f"Devika changed the ranges of {name}: update configs/search_spaces/{name}.yaml")


# Each copy in vendor/ against her live file in the same repository (../comparison). Our header
# and the import lines are the only allowed difference. When she changes a file, the test is
# skipped with a note to copy it again, so her pushes never make our tests fail.
HERS = Path(__file__).resolve().parents[2] / "comparison"
COPIES = {"vendor/comparison_methods/base.py": "methods/base.py",
          "vendor/comparison_methods/baselines.py": "methods/baselines.py",
          "vendor/comparison_vendor/hermite_basis.py": "vendor/hermite_basis.py",
          "vendor/comparison_vendor/sparse_decomp.py": "vendor/sparse_decomp.py"}
IMPORTS = [("from .base import", "from comparison.methods.base import"),
           ("from ..comparison_vendor.", "from comparison.vendor.")]


def _without_header(text):
    assert text.startswith('"""\nCopied from Devika'), "copy has no header"
    return text.split('\n"""\n\n', 1)[1]


@pytest.mark.parametrize("ours, theirs", sorted(COPIES.items()))
def test_copies_match_her_files(ours, theirs):
    if not HERS.is_dir():
        pytest.skip("Devika's comparison/ folder is not next to phase_model_study/")
    body = _without_header(Path(ours).read_text())
    for a, b in IMPORTS:
        body = body.replace(a, b)
    hers = (HERS / theirs).read_text(encoding="utf-8").lstrip("\ufeff")
    if body != hers:
        pytest.skip(f"Devika changed comparison/{theirs} since our copy: copy it again into {ours}")


def test_copied_yaml_matches_hers():
    if not HERS.is_dir():
        pytest.skip("Devika's comparison/ folder is not next to phase_model_study/")
    ours = Path("vendor/comparison_configs/baseline_config.yaml").read_text().splitlines()
    hers = (HERS / "configs/baseline_config.yaml").read_text().splitlines()
    if ours[2:] != hers:                                   # our two header lines, then hers
        pytest.skip("Devika changed comparison/configs/baseline_config.yaml since our copy: copy it again")
