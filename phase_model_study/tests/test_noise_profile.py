"""Noise profile version 2 (experiments/noise_profile.py, core/noise_measures.py): it measures
back known impairments put in by core/impairments.py, and version 1 numbers are unchanged."""

import json
from pathlib import Path

import numpy as np
import pytest

from core import impairments as imp
from core import noise_measures as nm
from experiments import noise_profile as npf
from tests.test_noise_profile_helpers import FS, KNOWN, impaired, make_mock_recording

FROZEN_V1 = Path(__file__).parent / "frozen" / "noise_profile_v1_mock.json"


def _windows(x, seconds=2.0):
    w = int(seconds * FS)
    return [(x[i:i + w, :, 0], x[i:i + w, :, 1]) for i in range(0, len(x) - w + 1, w)]


def test_new_jump_and_burst_rules_match_version_1():
    rng = np.random.default_rng(0)
    n = int(20 * FS)
    H = (1 + 0.03 * rng.standard_normal((n, 30))) * np.exp(1j * rng.uniform(-np.pi, np.pi, (n, 1)))
    gain = np.ones(n)
    for t0, db in [(3, 1.5), (7, -2.0), (12, 1.2), (15.5, 3.0)]:
        gain[int(t0 * FS):] *= 10 ** (db / 20)
    H = H * gain[:, None]
    ev = nm.gain_jump_events(H, FS)
    assert [s for _, s in ev] == npf.gain_jumps(H, FS)
    assert np.allclose([t for t, _ in ev], [3, 7, 12, 15.5], atol=0.05)
    for seed in range(10):
        r = np.random.default_rng(seed)
        w = int(2 * FS)
        H1 = (1 + 0.03 * r.standard_normal((w, 30))).astype(complex)
        H2 = (1 + 0.03 * r.standard_normal((w, 30))).astype(complex)
        for p in r.choice(w, 3, replace=False):
            H1[p:p + r.integers(1, 3)] *= 1.3
        _, old = npf.window_measures(H1, H2, FS)
        new = nm.burst_events(np.abs(H1), FS)
        assert [(a, b) for a, b in old] == [(e[2], e[3]) for e in new]


def test_measures_recover_known_impairments():
    x, truth = impaired(90.0)
    rows = []
    for h1, h2 in _windows(x):
        a1, a2 = np.abs(h1), np.abs(h2)
        w1, d1, r1 = nm.gain_wobble(a1)
        w2, d2, r2 = nm.gain_wobble(a2)
        m, _ = npf.window_measures(h1, h2, FS)
        rows.append(dict(nr=(nm.white_noise_rel(a1) + nm.white_noise_rel(a2)) / 2, w=(w1 + w2) / 2,
                         corr=nm.wobble_correlation(d1, d2, r1, w1, r2, w2),
                         **nm.offset_measures(h1, h2, m["phase_white_rad"])))
    med = lambda k: np.nanmedian([r[k] for r in rows])
    assert med("nr") == pytest.approx(KNOWN["noise_rel"], rel=0.06)
    assert med("w") == pytest.approx(KNOWN["gain_wobble_rel"], rel=0.1)
    assert med("corr") == pytest.approx(KNOWN["gain_wobble_corr"], abs=0.1)
    assert med("slope_std_rx1") == pytest.approx(KNOWN["slope_std"], rel=0.1)
    assert med("independent_rad") == pytest.approx(KNOWN["independent_rad"], rel=0.3)
    assert med("common_R_rx1") < 0.1

    ev = [nm.gain_jump_events(x[:, :, a], FS) for a in (0, 1)]
    for a in (0, 1):
        # the rule merges steps less than 0.2 s apart (it looks 0.1 s to each side): count the same way
        t = np.sort([t0 for t0, _, ants in truth["jumps"] if a in ants])
        expected = 1 + int(np.sum(np.diff(t) > 2 * nm.JUMP_SIDE_S)) if len(t) else 0
        assert len(ev[a]) == expected
        found = np.array([t0 for t0, _ in ev[a]])
        assert all(np.min(np.abs(t - f)) < 0.1 for f in found)
    seen_both = np.mean(nm.match_events([t for t, _ in ev[0]], [t for t, _ in ev[1]], 0.3))
    true_both = np.mean([len(ants) == 2 for _, _, ants in truth["jumps"] if 0 in ants])
    assert seen_both == pytest.approx(true_both, abs=0.1)

    found = [0, 0]
    for h1, h2 in _windows(x):
        for a, h in ((0, h1), (1, h2)):
            found[a] += len(nm.burst_events(np.abs(h), FS, nm.BURST_MAX_MS, nm.BURST_LOCAL_PACKETS))
    for a in (0, 1):
        true = sum(a in ants for _, _, ants in truth["bursts"])
        assert abs(found[a] - true) <= max(2, 0.1 * true)


def test_nothing_is_invented_on_plain_noise():
    x, truth = impaired(30.0, params=dict(noise_rel=0.025, offsets=True))
    assert not truth["jumps"] and not truth["bursts"]
    for h1, h2 in _windows(x):
        m, _ = npf.window_measures(h1, h2, FS)
        assert nm.gain_wobble(np.abs(h1))[0] < 0.004
        assert nm.offset_measures(h1, h2, m["phase_white_rad"])["independent_rad"] < 0.004
        assert len(nm.burst_events(np.abs(h1), FS, nm.BURST_MAX_MS, nm.BURST_LOCAL_PACKETS)) <= 1
    assert nm.gain_jump_events(x[:, :, 0], FS) == []


@pytest.mark.parametrize("p", [0.0, 0.3, 0.5, 1.0])
def test_event_model_turns_antenna_counts_into_events(p):
    lam = 12.0
    f = 2 * p / (1 + p)                       # share of one antenna's events seen on both
    per_antenna = lam * (1 + p) / 2
    got_p, rates = npf.event_model(dict(share_of_antenna_events_seen_on_both=f,
                                        rate_per_min_per_antenna=dict(values={"a": per_antenna})))
    assert got_p == pytest.approx(p)
    assert rates["values"]["a"] == pytest.approx(lam)


def _same(a, b, path=""):
    if isinstance(a, dict):
        assert set(a) == set(b), path
        for k in a:
            _same(a[k], b[k], f"{path}.{k}")
    elif isinstance(a, list):
        assert len(a) == len(b), path
        for i, (u, v) in enumerate(zip(a, b)):
            _same(u, v, f"{path}[{i}]")
    elif isinstance(a, float):
        # not bit for bit: the mock is stored as float32, and numpy's sin/exp differ in the last
        # bit between CPUs, which moves some float32 roundings (seen: 2.5e-6 on a Ryzen laptop).
        # A real change to a version 1 measure moves it far more than 1e-4.
        assert b == pytest.approx(a, rel=1e-4, abs=1e-12), path
    else:
        assert a == b, path


def _profile_of(folder, seconds, seed, params):
    rec = folder / "mock.mat"
    make_mock_recording(rec, seconds, seed=seed, params=params)
    npf.main([str(rec), "--no-ratio", "--out-dir", str(folder / "out")])
    return json.loads((folder / "out" / "noise_profile.json").read_text())


@pytest.fixture(scope="module")
def mock_run(tmp_path_factory):
    folder = tmp_path_factory.mktemp("np_mock")
    return folder, _profile_of(folder, 60.0, 7, KNOWN)


def test_end_to_end_recipe_and_version_1_numbers_unchanged(mock_run):
    tmp_path, prof = mock_run

    frozen = json.loads(FROZEN_V1.read_text())          # output of the version 1 script, same mock
    for key in frozen:
        _same(frozen[key], prof[key], key)

    sim = prof["simulator"]
    assert sim["receiver_noise"]["noise_rel_per_recording"]["median"] == pytest.approx(0.025, rel=0.05)
    assert sim["gain_wobble"]["std_rel_per_recording"]["median"] == pytest.approx(0.015, rel=0.15)
    assert sim["gain_wobble"]["corr_between_antennas"] == pytest.approx(0.6, abs=0.15)
    assert sim["bursts"]["moves_conj_phase"] is False
    assert sim["per_packet_offsets"]["common_phase"].startswith("new and uniform")
    assert sim["per_packet_offsets"]["slope_std_rad_per_subcarrier"]["median"] == pytest.approx(0.02, rel=0.1)
    assert sim["packet_timing"]["packets_per_s"]["median"] == pytest.approx(FS, rel=0.01)
    w = sim["slow_wander"]["person_still"]
    grid = np.array(sim["slow_wander"]["grid_hz"])
    ratios = []
    for g in (4.0, 8.0, 16.0):                  # one band scatters on 60 s of data; their mean does not
        i = int(np.flatnonzero(grid == g)[0])
        assert w["phase_reliable"][i]
        ratios.append(w["phase_shared_psd"][i] / (2e-5 * (g / 2.0) ** -2))
    assert np.mean(ratios) == pytest.approx(1.0, abs=0.3)

    events = (tmp_path / "out" / "noise_profile_events.csv").read_text().splitlines()
    assert events[0].startswith("kind,file,person,room,antenna")
    assert any(",burst," in l or l.startswith("burst,") for l in events[1:])
    assert {"rx1", "rx2"} <= {l.split(",")[4] for l in events[1:]}


def test_heldout_recordings_are_refused(tmp_path):
    with pytest.raises(SystemExit, match="held-out"):
        npf.main([str(tmp_path / "wificsi1_exp061.mat"), "--out-dir", str(tmp_path / "out")])


def test_icdf_and_draws():
    rng = np.random.default_rng(0)
    x = rng.exponential(2.0, 20000)
    q = nm.icdf(x)
    assert len(q) == 21 and q[0] == x.min() and q[-1] == x.max()
    d = imp.draw_icdf(q, 20000, rng)
    assert np.median(d) == pytest.approx(np.median(x), rel=0.03)
    assert np.percentile(d, 90) == pytest.approx(np.percentile(x, 90), rel=0.03)
    assert nm.icdf([]) is None
    sizes = imp._sizes(nm.icdf(np.abs(rng.normal(0, 1, 5000)) + 1), 0.3)
    assert len(sizes) == 200 and np.mean(np.array(sizes) > 0) == pytest.approx(0.3)
    assert min(abs(v) for v in sizes) >= 1.0


def test_burst_phase_conversion():
    """A burst that also moves the phase is measured by conj_phase_jump and converted back."""
    r = np.random.default_rng(1)
    n, S, so, se = 400, 30, 0.05, 0.3
    burst = []
    for _ in range(200):
        ph = so * r.standard_normal((n, S))
        ph[200] += se * r.standard_normal(S)
        burst.append(nm.conj_phase_jump(np.exp(1j * ph), 200, 201))
    P = np.exp(1j * so * r.standard_normal((n, S)))
    ordinary = np.median([nm.conj_phase_jump(P, k, k + 1) for k in range(20, 380, 7)])
    prof = dict(simulator=dict(
        receiver_noise=dict(noise_rel_per_recording=dict(median=0.02)),
        gain_wobble=dict(std_rel_per_recording=dict(median=0.0), corr_between_antennas=None),
        gain_jumps=dict(rate_per_min_per_recording=dict(median=0.0), abs_size_db_icdf=None,
                        share_positive_events=None, shared_by_both_antennas=None),
        bursts=dict(rate_per_min_per_recording=dict(median=5.0), abs_size_rel_icdf=[0.2] * 21,
                    share_positive_events=1.0, shared_by_both_antennas=0.5, moves_conj_phase=True,
                    conj_phase_jump_rad=dict(burst=float(np.median(burst)), ordinary_packet=float(ordinary))),
        per_packet_offsets=dict(common_phase="new and uniform every packet", slope_std_rad_per_subcarrier={},
                                independent_rad={}),
        slow_wander=dict(grid_hz=list(nm.PSD_GRID_HZ), person_still={})))
    p = imp.params_from_profile(prof)
    assert p["burst_phase_rad"] == pytest.approx(se, rel=0.1)
    assert p["burst_sizes_rel"] == [0.2] * 200


def test_recipe_closes_the_loop(mock_run, tmp_path):
    """Measure the mock, build the simulator parameters from the recipe, simulate a new
    recording with them and measure it again: the recipe numbers come back."""
    _, a = mock_run
    p = imp.params_from_profile(a)
    for k in ("noise_rel", "gain_wobble_rel", "slope_std", "independent_rad"):
        assert p[k] == pytest.approx(KNOWN[k], rel=0.3), k
    assert p["offsets"] is True and p["burst_phase_rad"] == 0.0
    assert all(1.0 <= abs(v) <= 3.0 for v in p["jump_sizes_db"])
    pt = imp.packet_timing_from_profile(a)
    assert pt["rate_hz"] == pytest.approx(FS, rel=0.01) and pt["resolution_ms"] == pytest.approx(1.0)

    b = _profile_of(tmp_path, 90.0, 21, p)
    sa, sb = a["simulator"], b["simulator"]
    med = lambda s, *ks: _dig(s, ks)["median"]
    for ks in (("receiver_noise", "noise_rel_per_recording"), ("gain_wobble", "std_rel_per_recording"),
               ("per_packet_offsets", "slope_std_rad_per_subcarrier")):
        assert med(sb, *ks) == pytest.approx(med(sa, *ks), rel=0.1), ks
    assert sb["gain_wobble"]["corr_between_antennas"] == pytest.approx(sa["gain_wobble"]["corr_between_antennas"], abs=0.15)
    for kind, secs in (("gain_jumps", (60, 90)), ("bursts", (60, 90))):
        ra, rb = med(sa, kind, "rate_per_min_per_recording"), med(sb, kind, "rate_per_min_per_recording")
        tol = 3 * np.sqrt(ra / (secs[0] / 60) + ra / (secs[1] / 60)) + 1
        assert abs(rb - ra) < tol, kind
    wa, wb = sa["slow_wander"]["person_still"], sb["slow_wander"]["person_still"]
    ga = np.array(sa["slow_wander"]["grid_hz"])
    band = (ga >= 4) & (ga <= 16)
    ratio = np.array(wb["phase_shared_psd"])[band] / np.array(wa["phase_shared_psd"])[band]
    assert np.mean(ratio) == pytest.approx(1.0, abs=0.35)


def _dig(d, keys):
    for k in keys:
        d = d[k]
    return d


def test_colored_noise_follows_the_recipe_spectrum():
    rng = np.random.default_rng(3)
    grid = list(nm.PSD_GRID_HZ)
    psd = [1e-4, 2.5e-5, 6e-6, 1.5e-6, 0.0, 0.0, 0.0, 0.0, 0.0]      # nothing measurable from 32 Hz
    x = imp.colored_noise(int(200 * FS), FS, grid, psd, rng)
    got = nm.band_psd(x.reshape(-1, 1), FS)
    for g, want, have in zip(grid, psd, got):
        if 4 <= g <= 16:
            assert have == pytest.approx(want, rel=0.25), g
        if g >= 64:
            assert have < 1e-3 * psd[3], g
    assert np.all(imp.colored_noise(100, FS, grid, [0.0] * 9, rng) == 0)


@pytest.mark.parametrize("length", [1, 2, 4])
def test_burst_size_with_the_running_median(length):
    """Bursts of one or more packets, after a gain jump: found once each, with the right size
    (the running median of each burst packet is its reference, not the whole window's)."""
    rng = np.random.default_rng(5)
    n, S = 3000, 30
    A = 1 + 0.01 * rng.standard_normal((n, S))
    A[1500:] *= 10 ** (2.0 / 20)                       # a 2 dB gain jump in the middle
    starts = [400, 1200, 2100, 2700]
    for k, s0 in enumerate(starts):
        A[s0:s0 + length] *= 1.25 if k % 2 == 0 else 0.8
    ev = nm.burst_events(A, FS, nm.BURST_MAX_MS, nm.BURST_LOCAL_PACKETS)
    assert [(s, e) for s, e, *_ in ev] == [(s0, s0 + length) for s0 in starts]
    for k, (_, _, ms, size, signed) in enumerate(ev):
        assert size == pytest.approx(0.25 if k % 2 == 0 else 0.2, rel=0.05)
        assert signed == pytest.approx(0.25 if k % 2 == 0 else -0.2, rel=0.05)
        assert ms == pytest.approx(length / FS * 1e3)
