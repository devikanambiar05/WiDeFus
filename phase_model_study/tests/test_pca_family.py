"""Our methods (methods/pca_family.py) and the combined registry (methods/registry.py)."""

import inspect
import json

import numpy as np
import pytest
import yaml

from benchmark.runner import load_defaults, run
from benchmark.tuner import load_space, tune
from methods.pca_family import PCADenoise, RobustPCA, SSADenoise, _soft, _svt, noise_floor, rpca_pcp
from methods.registry import DEFAULTS, METHODS, OURS
from tests.test_benchmark import make_windows
from vendor.comparison_registry import METHODS as HER_METHODS

FS = 500.0
REG = "methods.registry"
PCA = dict(rule="count", n_components=1, energy=0.9, floor_scale=1.0, drop_first=False, scale="none")


def _pca(**kw):
    return PCADenoise(**{**PCA, **kw})


def _nmse(a, b):
    return np.linalg.norm(a - b) / np.linalg.norm(b)


def _common_sine(seed=0, noise=0.3, t_len=1000, m=30):
    rng = np.random.default_rng(seed)
    t = np.arange(t_len) / FS
    sine = np.sin(2 * np.pi * 5 * t)
    gains = rng.uniform(0.5, 1.5, m)
    clean = sine[:, None] * gains
    return clean, clean + noise * rng.standard_normal((t_len, m))


# ---- PCA --------------------------------------------------------------------------------------

def test_pca_guide_sanity_common_sine_with_r1():
    clean, noisy = _common_sine()
    out = _pca(n_components=1).extract_human(noisy, FS)
    assert out.shape == noisy.shape
    assert _nmse(out, clean) < 0.1 < _nmse(noisy, clean)


@pytest.mark.parametrize("scale", ["none", "std"])
def test_pca_keeping_everything_returns_the_input(scale):
    x = np.random.default_rng(1).standard_normal((999, 30))
    np.testing.assert_allclose(_pca(n_components=30, scale=scale).extract_human(x, FS), x, atol=1e-10)
    np.testing.assert_allclose(_pca(rule="energy", energy=1.0, scale=scale).extract_human(x, FS), x, atol=1e-10)


def test_pca_rules_pick_the_expected_components():
    rng = np.random.default_rng(2)
    u, _ = np.linalg.qr(rng.standard_normal((500, 6)))
    v, _ = np.linalg.qr(rng.standard_normal((6, 6)))
    sv = np.array([8.0, 4.0, 2.0, 1.0, 0.5, 0.25])
    x = (u * sv) @ v.T                       # columns already have mean ~0; remove it exactly
    x -= x.mean(axis=0)
    _, s, vt = np.linalg.svd(x, full_matrices=False)
    share = np.cumsum(s ** 2) / np.sum(s ** 2)

    def rank_of(out):
        return int(np.linalg.matrix_rank(out - out.mean(axis=0), tol=1e-8))

    assert rank_of(_pca(n_components=2).extract_human(x, FS)) == 2
    k = int(np.searchsorted(share, 0.9) + 1)
    assert rank_of(_pca(rule="energy", energy=0.9).extract_human(x, FS)) == k
    # drop_first with a count keeps components 2 and 3: orthogonal to the first direction
    out = _pca(n_components=2, drop_first=True).extract_human(x, FS)
    assert rank_of(out) == 2
    assert np.allclose((out - out.mean(axis=0)) @ vt[0], 0, atol=1e-8)


def test_pca_noise_floor_finds_the_true_rank_and_adapts_to_noise():
    rng = np.random.default_rng(3)
    t_len, m = 999, 30
    basis = np.linalg.qr(rng.standard_normal((t_len, 3)))[0]
    mix = np.linalg.qr(rng.standard_normal((m, 3)))[0].T
    signal = (basis * np.array([60.0, 50.0, 40.0])) @ mix
    noise = rng.standard_normal((t_len, m))
    rule = _pca(rule="noise_floor")
    assert int(np.linalg.matrix_rank(rule.extract_human(signal + noise, FS) - (signal + noise).mean(0),
                                     tol=1e-6)) == 3
    # ten times more noise: the components sink below the floor and fewer are kept
    out = rule.extract_human(signal + 10 * noise, FS)
    assert np.linalg.matrix_rank(out - out.mean(0), tol=1e-6) < 3
    # the floor itself is w(beta) * median singular value
    sv = np.linalg.svd(noise, compute_uv=False)
    b = m / t_len
    assert noise_floor(sv, t_len, m) == pytest.approx((0.56 * b**3 - 0.95 * b**2 + 1.82 * b + 1.43) * np.median(sv))


def test_pca_std_scale_resists_one_very_noisy_subcarrier():
    clean, noisy = _common_sine(seed=4, noise=0.2)
    noisy[:, 0] += 20 * np.random.default_rng(5).standard_normal(noisy.shape[0])   # a faded subcarrier
    plain = _pca(n_components=1).extract_human(noisy, FS)
    scaled = _pca(n_components=1, scale="std").extract_human(noisy, FS)
    assert _nmse(scaled[:, 1:], clean[:, 1:]) < 0.1 < _nmse(plain[:, 1:], clean[:, 1:])


# ---- Robust PCA ------------------------------------------------------------------------------

def test_rpca_splits_low_rank_and_sparse():
    """Textbook case (square, rank 5, 5% spikes), where exact recovery is known to hold."""
    rng = np.random.default_rng(6)
    low = rng.standard_normal((200, 5)) @ rng.standard_normal((5, 200))
    spikes = np.zeros_like(low)
    idx = rng.random(low.shape) < 0.05
    spikes[idx] = rng.choice([-10.0, 10.0], idx.sum())
    l_hat, s_hat, its, ok = rpca_pcp(low + spikes, 1 / np.sqrt(200))
    assert ok and its < 20000
    assert np.linalg.norm(low + spikes - l_hat - s_hat) / np.linalg.norm(low + spikes) < 1e-6
    assert _nmse(l_hat, low) < 1e-4 and _nmse(s_hat, spikes) < 1e-4


def _pcp_reference(x, lam, iters=4000):
    """Fixed-penalty alternating directions run far past convergence."""
    mu = x.size / (4 * np.abs(x).sum())
    s = np.zeros_like(x)
    y = np.zeros_like(x)
    for _ in range(iters):
        low = _svt(x - s + y / mu, 1 / mu)
        s = _soft(x - low + y / mu, lam / mu)
        y += mu * (x - low - s)
    return low, s


def _pcp_objective(low, s, lam):
    return np.linalg.svd(low, compute_uv=False).sum() + lam * np.abs(s).sum()


@pytest.mark.parametrize("lam_scale", [0.5, 1.0, 2.0])
def test_rpca_reaches_the_optimum_on_noisy_low_rank_data(lam_scale):
    """Noise, not just spikes: the case where a solver that stops on L + S = x alone stopped
    early (inexact ALM at rho 1.5 gave objective 89.8 against the optimum 87.4)."""
    rng = np.random.default_rng(14)
    x = rng.standard_normal((400, 2)) @ rng.standard_normal((2, 30)) * 0.3 + rng.standard_normal((400, 30))
    lam = lam_scale / np.sqrt(400)
    low, s, _, ok = rpca_pcp(x, lam)
    ref_low, ref_s = _pcp_reference(x, lam)
    assert ok
    assert abs(_pcp_objective(low, s, lam) / _pcp_objective(ref_low, ref_s, lam) - 1) < 1e-6
    assert _nmse(low, ref_low) < 1e-2 if np.linalg.norm(ref_low) > 0 else np.linalg.norm(low) < 1e-6


def test_svt_matches_a_full_svd():
    rng = np.random.default_rng(15)
    for shape in ((300, 30), (30, 300), (40, 40)):
        a = rng.standard_normal(shape)
        tau = np.linalg.svd(a, compute_uv=False)[5]
        u, sv, vt = np.linalg.svd(a, full_matrices=False)
        np.testing.assert_allclose(_svt(a, tau), (u * np.maximum(sv - tau, 0)) @ vt, atol=1e-10)
        assert not np.any(_svt(a, 1e9))


def test_rpca_removes_burst_packets_that_pca_keeps():
    clean, noisy = _common_sine(seed=7, noise=0.05)
    rng = np.random.default_rng(8)
    rows = rng.choice(noisy.shape[0], 5, replace=False)
    bursty = noisy.copy()
    bursty[rows] += 15 * rng.standard_normal((5, noisy.shape[1]))     # whole packets hit
    r = RobustPCA(lam_scale=1.0)
    out = r.extract_human(bursty, FS)
    assert r.converged
    assert _nmse(out, clean) < 0.1
    assert _nmse(_pca(n_components=1).extract_human(bursty, FS), clean) > 2 * _nmse(out, clean)


def test_rpca_large_lambda_keeps_the_input():
    x = np.random.default_rng(9).standard_normal((400, 10))
    np.testing.assert_allclose(RobustPCA(lam_scale=100.0).extract_human(x, FS), x, atol=1e-5)


# ---- SSA --------------------------------------------------------------------------------------

def _ssa_brute(x, lag, k, joint):
    """Textbook SSA with an explicit trajectory matrix and loops, for checking."""
    n, m = x.shape
    kk = n - lag + 1
    mats = []
    for c in range(m):
        s = x[:, c] - x[:, c].mean()
        mats.append(np.array([s[j:j + lag] for j in range(kk)]))
    out = np.empty_like(x)
    if joint:
        _, _, vt = np.linalg.svd(np.vstack(mats), full_matrices=False)
    for c in range(m):
        if not joint:
            _, _, vt = np.linalg.svd(mats[c], full_matrices=False)
        r = mats[c] @ vt[:k].T @ vt[:k]
        for t in range(n):
            out[t, c] = np.mean([r[j, t - j] for j in range(max(0, t - lag + 1), min(kk, t + 1))])
        out[:, c] += x[:, c].mean()
    return out


@pytest.mark.parametrize("channels", ["each", "joint"])
def test_ssa_matches_the_textbook_method(channels):
    x = np.random.default_rng(10).standard_normal((120, 3))
    got = SSADenoise(win_s=17 / FS, n_components=3, channels=channels).extract_human(x, FS)
    np.testing.assert_allclose(got, _ssa_brute(x, 17, 3, channels == "joint"), atol=1e-10)


@pytest.mark.parametrize("channels", ["each", "joint"])
def test_ssa_keeping_every_component_returns_the_input(channels):
    x = np.random.default_rng(11).standard_normal((999, 5))
    np.testing.assert_allclose(SSADenoise(win_s=0.2, n_components=100, channels=channels).extract_human(x, FS),
                               x, atol=1e-10)


def test_ssa_sanity_two_sines_need_two_components_each():
    rng = np.random.default_rng(12)
    t = np.arange(1000) / FS
    clean = np.column_stack([np.sin(2 * np.pi * 3 * t) + 0.5 * np.sin(2 * np.pi * 20 * t + 1)] * 2)
    noisy = clean + 0.5 * rng.standard_normal(clean.shape)
    four = SSADenoise(win_s=0.4, n_components=4, channels="each").extract_human(noisy, FS)
    two = SSADenoise(win_s=0.4, n_components=2, channels="each").extract_human(noisy, FS)
    assert _nmse(four, clean) < 0.15 < _nmse(two, clean)


# ---- shared checks ----------------------------------------------------------------------------

def test_bad_settings_are_refused():
    with pytest.raises(ValueError):
        _pca(rule="biggest")
    with pytest.raises(ValueError):
        _pca(drop_first="false")             # a string would silently read as True
    with pytest.raises(ValueError):
        _pca(n_components=0)
    with pytest.raises(ValueError):
        _pca(n_components=2.5)
    with pytest.raises(ValueError):
        _pca(scale="max")
    with pytest.raises(ValueError):
        RobustPCA(lam_scale=0)
    with pytest.raises(ValueError):
        RobustPCA(lam_scale=float("inf"))
    with pytest.raises(ValueError):
        SSADenoise(win_s=0.5, n_components=2, channels="both")
    with pytest.raises(ValueError):
        SSADenoise(win_s=3.0, n_components=2, channels="each").extract_human(np.zeros((999, 2)), FS)
    for m in (_pca(), RobustPCA(1.0), SSADenoise(0.1, 2, "each")):
        with pytest.raises(ValueError):
            m.extract_human(np.zeros(10), FS)
        with pytest.raises(ValueError):
            m.extract_human(np.full((10, 2), np.nan), FS)


def test_aux_is_ignored_and_shape_is_kept():
    x = np.random.default_rng(13).standard_normal((999, 30))
    for name, cls in OURS.items():
        m = cls(**DEFAULTS[name])
        out = m.extract_human(x, FS)
        assert out.shape == x.shape
        np.testing.assert_array_equal(out, m.extract_human(x, FS, aux={"anything": 1}))


def test_registry_holds_hers_and_ours_with_matching_settings():
    assert set(HER_METHODS) <= set(METHODS) and set(OURS) <= set(METHODS)
    assert set(OURS) == {"pca_denoise", "robust_pca", "ssa_denoise", "swt_pca"}
    with open("configs/our_methods.yaml") as fh:
        assert {k: DEFAULTS[k] for k in OURS} == yaml.safe_load(fh)
    assert load_defaults(REG)["stft_mask"]["overlap"] == 0.75          # hers come through too
    for name, cls in OURS.items():
        params = set(inspect.signature(cls.__init__).parameters) - {"self"}
        assert set(DEFAULTS[name]) == params, name                       # every setting has a start
        space, _ = load_space(f"configs/search_spaces/{name}.yaml")
        assert set(space) <= params, name                                # no unknown settings


def test_our_methods_run_and_tune_through_our_tools(tmp_path):
    w = make_windows(tmp_path, n=3)
    ident = np.mean([r["nmse_inband"] for r in run(w, "identity", {}, "conj", registry=REG)])
    for name in OURS:
        rows = run(w, name, DEFAULTS[name], "conj", registry=REG)
        assert all(np.isfinite(r["nmse_inband"]) for r in rows)
        space, cons = load_space(f"configs/search_spaces/{name}.yaml")
        best, log = tune(w, name, space, cons, registry=REG, trials=4,
                         start=DEFAULTS[name], base_params=DEFAULTS[name])
        assert json.loads(log[0]["params_json"]) == DEFAULTS[name]
        assert all(np.isfinite(r["mean_nmse_inband"]) for r in log), name
        assert best["mean_nmse_inband"] <= ident * 1.5, name


def test_rpca_warns_when_it_does_not_converge(monkeypatch):
    import methods.pca_family as pf
    monkeypatch.setattr(pf, "rpca_pcp", lambda x, lam: (x, 0 * x, 20000, False))
    with pytest.warns(RuntimeWarning, match="no convergence"):
        RobustPCA(lam_scale=1.0).extract_human(np.ones((10, 3)) + np.arange(10)[:, None], FS)
