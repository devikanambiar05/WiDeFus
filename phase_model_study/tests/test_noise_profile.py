"""Noise profile version 2 (experiments/noise_profile.py, core/noise_measures.py): it measures
back known impairments put in by core/impairments.py, and version 1 numbers are unchanged."""

import json
from pathlib import Path

import numpy as np
import pytest

from core import impairments as imp
from core import noise_measures as nm
from experiments import noise_profile as npf
from tests.test_noise_profile_helpers import FS, GRID, KNOWN, REAL_LIKE, impaired, make_mock_recording, static_channel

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
        g = nm.gain_measures(a1, a2)
        m, _ = npf.window_measures(h1, h2, FS)
        rows.append(dict(nr=(nm.white_noise_rel(a1) + nm.white_noise_rel(a2)) / 2, w=g["wobble_rel"],
                         corr=g["wobble_corr"],
                         **nm.offset_measures(h1, h2, m["phase_white_rad"])))
    med = lambda k: np.nanmedian([r[k] for r in rows])
    assert med("nr") == pytest.approx(KNOWN["noise_rel"], rel=0.06)
    assert med("w") == pytest.approx(KNOWN["gain_wobble_rel"], rel=0.1)
    assert med("corr") == pytest.approx(KNOWN["gain_wobble_corr"], abs=0.1)
    assert med("slope_std_rx1") == pytest.approx(KNOWN["slope_std"], rel=0.1)
    assert med("independent_rad") == pytest.approx(KNOWN["independent_rad"], rel=0.3)
    assert med("common_R_rx1") < 0.1

    ev = nm.jump_events(x[:, :, 0], x[:, :, 1], FS)
    # the rule merges steps less than 0.2 s apart (it looks 0.1 s to each side): count the same way
    t = np.sort([t0 for t0, _, _ in truth["jumps"]])
    assert len(ev) == 1 + int(np.sum(np.diff(t) > 2 * nm.JUMP_SIDE_S))
    for t0, size, ants in truth["jumps"]:
        if np.sum(np.abs(t - t0) < 0.3) > 1:
            continue                                # two jumps this close share one measured step
        near = min(ev, key=lambda e: abs(e[0] - t0))
        assert abs(near[0] - t0) < 0.1 and near[1] == pytest.approx(size, abs=0.3)
        assert near[2] == ("both" if len(ants) == 2 else f"rx{ants[0] + 1}")

    found = [e for h1, h2 in _windows(x) for e in nm.single_antenna_bursts(np.abs(h1), np.abs(h2), FS)]
    for a in (0, 1):                               # bursts on both antennas are gain flicker, not bursts
        true = sum(ants == (a,) for _, _, ants in truth["bursts"])
        assert abs(sum(e[-1] == f"rx{a + 1}" for e in found) - true) <= max(2, 0.1 * true)


@pytest.mark.parametrize("share, gap", [(0.01, 1.1), (0.1, 1.2), (0.3, 1.15), (0.5, 1.3)])
def test_flicker_is_measured_and_does_not_leak_into_the_other_measures(share, gap):
    """The gain flicker of the real recordings: both antennas switch between two levels. Before it
    was measured on its own it was counted as hundreds of bursts per minute, as gain jumps and as
    wobble, with a wobble correlation stuck at 1."""
    p = dict(noise_rel=0.025, offsets=True, gain_wobble_rel=0.004, gain_wobble_corr=0.6, flicker_windows=[(share, gap)])
    x, _ = impaired(30.0, params=p)
    rows, bursts = [], []
    for h1, h2 in _windows(x):
        a1, a2 = np.abs(h1), np.abs(h2)
        g = nm.gain_measures(a1, a2)
        g["phase"] = nm.flicker_phase(h1 * np.conj(h2), g.pop("is_flicker"))
        g["noise"] = nm.white_noise_rel(a1)
        rows.append(g)
        bursts += nm.single_antenna_bursts(a1, a2, FS)
    med = lambda k: float(np.nanmedian([r[k] for r in rows]))
    assert med("flicker_share") == pytest.approx(share, rel=0.12, abs=0.003)
    assert med("flicker_gap_db") == pytest.approx(gap, rel=0.05)
    assert med("wobble_rel") == pytest.approx(0.004, rel=0.15)
    assert np.mean([r["wobble_corr"] for r in rows]) == pytest.approx(0.6, abs=0.12)
    assert med("noise") == pytest.approx(0.025, rel=0.05)
    assert med("phase") == pytest.approx(1.0, abs=0.1)               # gain does not move the phase
    assert len(bursts) <= 1
    assert nm.jump_events(x[:, :, 0], x[:, :, 1], FS) == []


def test_half_and_half_flicker_is_not_a_gain_jump():
    """With each level on about half the packets, a median hops between them. The version 1 rule
    counts the hops as jumps, the version 2 rule (block means) does not, and still finds a real one."""
    x, _ = impaired(60.0, params=dict(noise_rel=0.025, offsets=True, flicker_windows=[(0.48, 1.3)]))
    assert len(npf.gain_jumps(x[:, :, 0], FS)) > 10
    assert nm.jump_events(x[:, :, 0], x[:, :, 1], FS) == []
    x[int(31 * FS):] *= 10 ** (1.8 / 20)
    (t, size, ant), = nm.jump_events(x[:, :, 0], x[:, :, 1], FS)
    assert t == pytest.approx(31, abs=0.06) and size == pytest.approx(1.8, abs=0.2) and ant == "both"


def test_exact_copies_of_packets_are_left_out():
    """exp029 stores 38 % of its packets twice. The measures must be those without the copies."""
    x, _ = impaired(2.0, params=dict(noise_rel=0.025, offsets=True, independent_rad=0.01))
    rep = np.repeat(np.arange(len(x)), np.where(np.random.default_rng(2).random(len(x)) < 0.6, 2, 1))
    m, _ = npf.window_measures(x[:, :, 0], x[:, :, 1], FS)
    a, _ = npf.window_extra(x[:, :, 0], x[:, :, 1], FS, m["phase_white_rad"])
    y, fs = x[rep], FS * len(rep) / len(x)
    m, _ = npf.window_measures(y[:, :, 0], y[:, :, 1], fs)
    b, _ = npf.window_extra(y[:, :, 0], y[:, :, 1], fs, m["phase_white_rad"])
    assert a["repeat_share"] == 0 and b["repeat_share"] == pytest.approx(1 - len(x) / len(rep))
    for k in ("noise_rel_rx1", "noise_rel_rx2", "wobble_rel", "slope_std_rx1", "independent_rad", "shared_gain_std_db"):
        assert b[k] == pytest.approx(a[k], rel=1e-6), k
    assert np.allclose(a["spectra"]["phase_sub"], b["spectra"]["phase_sub"], rtol=1e-6, equal_nan=True)


def test_nothing_is_invented_on_plain_noise():
    x, truth = impaired(30.0, params=dict(noise_rel=0.025, offsets=True))
    assert not truth["jumps"] and not truth["bursts"]
    for h1, h2 in _windows(x):
        m, _ = npf.window_measures(h1, h2, FS)
        g = nm.gain_measures(np.abs(h1), np.abs(h2))
        assert g["flicker_share"] == 0 and g["wobble_rel"] < 0.002
        assert nm.offset_measures(h1, h2, m["phase_white_rad"])["independent_rad"] < 0.004
        assert len(nm.single_antenna_bursts(np.abs(h1), np.abs(h2), FS)) <= 1
    assert nm.jump_events(x[:, :, 0], x[:, :, 1], FS) == []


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


def _profile_of(folder, seconds, seed, params, n=1):
    recs = [folder / ("mock.mat" if i == 0 else f"mock{i}.mat") for i in range(n)]
    for i, rec in enumerate(recs):
        make_mock_recording(rec, seconds, seed=seed + i, params=params)
    npf.main([*map(str, recs), "--no-ratio", "--out-dir", str(folder / "out")])
    for rec in recs:                                    # about 100 MB per minute, not needed any more
        rec.unlink()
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
    assert sim["per_packet_offsets"]["common_std_rad_per_recording"] == {"mock.mat": None}        # uniform
    assert sim["per_packet_offsets"]["slope_std_rad_per_subcarrier"]["median"] == pytest.approx(0.02, rel=0.1)
    assert sim["packet_timing"]["packets_per_s"]["median"] == pytest.approx(FS, rel=0.01)
    events = (tmp_path / "out" / "noise_profile_events.csv").read_text().splitlines()
    assert events[0].startswith("kind,file,person,room,antenna")
    assert any(",burst," in l or l.startswith("burst,") for l in events[1:])
    assert {"both", "rx1", "rx2"} == {l.split(",")[4] for l in events[1:]}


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
        receiver_noise=dict(noise_rel_per_recording=dict(values=dict(a=0.02))),
        gain_wobble=dict(std_rel_per_recording=dict(values=dict(a=0.0)), corr_between_antennas=None),
        gain_flicker=dict(windows_per_recording={"a": [[0.0, 0.0]]}, redraw_every_s=2.0),
        gain_jumps=dict(rate_per_min_per_recording=dict(values=dict(a=0.0)), abs_size_db_icdf=None,
                        share_positive=None, shared_by_both_antennas=None),
        bursts=dict(rate_per_min_per_recording=dict(values=dict(a=5.0)), abs_size_rel_icdf=[0.2] * 21,
                    share_positive=1.0, moves_conj_phase=True,
                    conj_phase_jump_rad=dict(burst=float(np.median(burst)), ordinary_packet=float(ordinary))),
        per_packet_offsets=dict(common_std_rad_per_recording={"a": None}, slope_std_rad_per_subcarrier={},
                                independent_rad={}),
        slow_wander=dict(grid_hz=list(nm.PSD_GRID_HZ), psd_per_recording={"a": [0.0] * 9}, path_shares=None),
        recordings=dict(person_still=["a"], empty_room=[])))
    p = imp.params_from_profile(prof)
    assert p["burst_phase_rad"] == pytest.approx(se, rel=0.1)
    assert p["burst_sizes_rel"] == [0.2] * 200


@pytest.fixture(scope="module")
def real_like_run(tmp_path_factory):
    folder = tmp_path_factory.mktemp("np_real_like")
    return folder, _profile_of(folder, 120.0, 11, REAL_LIKE)


def test_recipe_closes_the_loop(real_like_run, tmp_path):
    """Measure a recording with the real kinds of noise, build the simulator parameters from the
    recipe, simulate a new recording with them and measure it again: the recipe comes back."""
    _, a = real_like_run
    p = imp.params_from_profile(a)
    for k in ("noise_rel", "gain_wobble_rel", "slope_std", "independent_rad"):
        assert p[k] == pytest.approx(REAL_LIKE[k], rel=0.3), k
    assert p["offsets"] is True and p["burst_phase_rad"] == 0.0 and p["burst_shared"] == 0.0
    assert a["simulator"]["gain_flicker"]["moves_conj_phase"] is False
    assert all(1.0 <= abs(v) <= 3.2 for v in p["jump_sizes_db"])
    pt = imp.packet_timing_from_profile(a)
    assert pt["rate_hz"] == pytest.approx(FS, rel=0.01) and pt["resolution_ms"] == pytest.approx(1.0)

    b = _profile_of(tmp_path, 160.0, 21, p)
    sa, sb = a["simulator"], b["simulator"]
    med = lambda s, *ks: _dig(s, ks)["median"]
    for ks in (("receiver_noise", "noise_rel_per_recording"), ("gain_wobble", "std_rel_per_recording"),
               ("per_packet_offsets", "slope_std_rad_per_subcarrier")):
        assert med(sb, *ks) == pytest.approx(med(sa, *ks), rel=0.15), ks
    power = lambda s: np.mean([q * (1 - q) * g ** 2 for f in s["gain_flicker"]["windows_per_recording"].values() for q, g in f])
    assert power(sb) == pytest.approx(power(sa), rel=0.35)           # each window draws its own flicker
    for kind in ("gain_jumps", "bursts"):
        ra, rb = med(sa, kind, "rate_per_min_per_recording"), med(sb, kind, "rate_per_min_per_recording")
        assert abs(rb - ra) < 3 * np.sqrt(ra / 2 + ra / 2.67) + 1, kind
    assert p["common_std_rad"] == pytest.approx(REAL_LIKE["common_std_rad"], abs=0.07)
    assert sb["per_packet_offsets"]["common_std_rad_per_recording"]["mock.mat"] == pytest.approx(p["common_std_rad"], abs=0.07)
    grid = np.array(nm.PSD_GRID_HZ)
    band = (grid >= 4) & (grid <= 16)
    psd = lambda s: np.array(s["slow_wander"]["psd_per_recording"]["mock.mat"], dtype=float)[band]
    assert np.mean(psd(sa) / np.array(REAL_LIKE["moving_psd"])[band]) == pytest.approx(1.0, abs=0.35)
    assert np.mean(psd(sb) / psd(sa)) == pytest.approx(1.0, abs=0.4)
    assert sa["slow_wander"]["path_shares"][0] > 0.45                 # a few patterns, not one per subcarrier


def test_moving_part_is_low_rank_and_not_ruled_by_a_faded_subcarrier():
    """A few moving reflections on a channel with one deep fade. The phase averaged over subcarriers
    is ruled by the faded one; the moving part and the median are not."""
    n, rng = int(2 * FS), np.random.default_rng(4)
    clean = static_channel()
    clean[12] *= 0.02
    p = dict(noise_rel=0.025, psd_grid_hz=GRID, moving_psd=REAL_LIKE["moving_psd"], moving_shares=[0.65, 0.25, 0.1])
    got, med, mean, shares = [], [], [], []
    for _ in range(20):
        x, _ = imp.apply_impairments(np.repeat(clean[None], n, axis=0), FS, rng, p)
        psd, sh = nm.moving_part(x[:, :, 0], x[:, :, 1], FS)
        got.append(psd)
        shares.append(sh)
        med.append(nm.spectra(x[:, :, 0], x[:, :, 1], FS)["phase_sub"])
        ph = np.unwrap(np.angle(x[:, :, 0] * np.conj(x[:, :, 1])), axis=0)
        mean.append(nm.band_psd(ph, FS))
    got, want = np.median(got, axis=0), np.array(p["moving_psd"])
    assert np.mean(got[1:3] / want[1:3]) == pytest.approx(1.0, abs=0.3)
    assert np.sum(np.median(shares, axis=0)) > 0.75
    assert np.median(mean, axis=0)[0] > 5 * np.median(med, axis=0)[0]


def test_uniform_and_partly_random_offsets():
    for std in (None, 0.8, 1.1):
        x, _ = impaired(8.0, params=dict(noise_rel=0.025, offsets=True, common_std_rad=std))
        R = np.median([nm.offset_measures(a, b, 0.03)["common_R_rx1"] for a, b in _windows(x)])
        got = npf.common_std(R)
        assert got is None if std is None else got == pytest.approx(std, abs=0.05)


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
