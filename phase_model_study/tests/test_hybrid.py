"""The wavelet + PCA hybrid (methods/hybrid.py)."""

import json

import numpy as np
import pytest

from benchmark.runner import run
from benchmark.tuner import load_space, tune
from methods.hybrid import SWTPCAHybrid
from methods.pca_family import PCADenoise
from methods.registry import DEFAULTS
from tests.test_benchmark import make_windows
from vendor.comparison_methods.baselines import SWTDenoise

FS = 500.0
SWT = dict(wavelet="db4", level=3, thr_scale=1.0, drop_approx=False)
PCA = dict(rule="noise_floor", n_components=2, energy=0.9, floor_scale=1.0, drop_first=False, scale="std")


def hybrid(order, swt=SWT, pca=PCA):
    return SWTPCAHybrid(order=order, **swt, **pca)


def _nmse(a, b):
    return np.linalg.norm(a - b) / np.linalg.norm(b)


@pytest.fixture
def noisy():
    return np.random.default_rng(0).standard_normal((999, 30))


def test_swt_first_with_every_component_kept_is_her_swt(noisy):
    keep_all = {**PCA, "rule": "count", "n_components": 30}
    np.testing.assert_allclose(hybrid("swt_first", pca=keep_all).extract_human(noisy, FS),
                               SWTDenoise(**SWT).extract_human(noisy, FS), atol=1e-12)


@pytest.mark.parametrize("order", ["swt_first", "pca_first"])
def test_with_the_swt_threshold_at_zero_it_is_our_pca(noisy, order):
    no_shrink = {**SWT, "thr_scale": 0.0}
    np.testing.assert_allclose(hybrid(order, swt=no_shrink).extract_human(noisy, FS),
                               PCADenoise(**PCA).extract_human(noisy, FS), atol=1e-10)


def test_pca_first_keeping_no_component_returns_the_column_means(noisy):
    out = hybrid("pca_first", pca={**PCA, "floor_scale": 50.0}).extract_human(noisy, FS)
    np.testing.assert_allclose(out, np.broadcast_to(noisy.mean(axis=0), noisy.shape), atol=1e-12)


def _cases():
    t = np.arange(1000) / FS
    gains = np.random.default_rng(9).uniform(0.5, 1.5, 30)
    yield "common sine", np.sin(2 * np.pi * 5 * t)[:, None] * gains, 0.5
    yield "step plus sine", (np.sin(2 * np.pi * 5 * t) + (t > 1.0))[:, None] * gains, 0.3


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_guide_sanity_never_much_worse_than_the_better_part(seed):
    """Methods guide 5.4. On these cases it is in fact better than both parts."""
    for name, clean, noise in _cases():
        x = clean + noise * np.random.default_rng(seed).standard_normal(clean.shape)
        better = min(_nmse(SWTDenoise(**SWT).extract_human(x, FS), clean),
                     _nmse(PCADenoise(**PCA).extract_human(x, FS), clean))
        for order in ("swt_first", "pca_first"):
            assert _nmse(hybrid(order).extract_human(x, FS), clean) < 1.1 * better, (name, order)


def test_bad_settings_are_refused():
    with pytest.raises(ValueError):
        hybrid("both")
    with pytest.raises(ValueError):
        hybrid("swt_first", swt={**SWT, "wavelet": "nope"})      # her SWT checks its own settings
    with pytest.raises(ValueError):
        hybrid("swt_first", pca={**PCA, "rule": "biggest"})       # our PCA checks its own
    with pytest.raises(ValueError):
        hybrid("swt_first").extract_human(np.zeros(10), FS)


def test_shape_kept_and_aux_ignored(noisy):
    m = SWTPCAHybrid(**DEFAULTS["swt_pca"])
    out = m.extract_human(noisy, FS)
    assert out.shape == noisy.shape
    np.testing.assert_array_equal(out, m.extract_human(noisy, FS, aux={"x": 1}))


def test_runs_and_tunes_through_our_tools(tmp_path):
    w = make_windows(tmp_path, n=3)
    assert all(np.isfinite(r["nmse_inband"]) for r in run(w, "swt_pca", DEFAULTS["swt_pca"], "conj",
                                                            registry="methods.registry"))
    space, cons = load_space("configs/search_spaces/swt_pca.yaml")
    best, log = tune(w, "swt_pca", space, cons, registry="methods.registry", trials=6,
                     start=DEFAULTS["swt_pca"], base_params=DEFAULTS["swt_pca"])
    assert json.loads(log[0]["params_json"]) == DEFAULTS["swt_pca"]
    for r in log:                                   # settings the space leaves out keep their start
        p = json.loads(r["params_json"])
        assert (p["rule"], p["scale"], p["drop_first"], p["drop_approx"]) == ("noise_floor", "std", False, False)
    assert all(np.isfinite(r["mean_nmse_inband"]) for r in log)
