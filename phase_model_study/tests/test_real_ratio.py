"""Experiment 4: gain flicker, restless still periods and a too strong person do not fool it."""

import csv

import numpy as np
import pytest

from core.dynamic_ratio import (antenna_phase_check, calm_spread, dynamic_static_ratio, relative_spread,
                                remove_fast_gain)
from experiments import exp4_real_ratio as e4
from tools import make_mock_operanet as mock

FS = 1550.0


def flicker(n, share, gap_db, rng):
    return np.where(rng.random(n) < share, 10 ** (gap_db / 20), 1.0)


def test_fast_gain_is_removed_and_the_person_stays():
    rng = np.random.default_rng(0)
    t = np.arange(int(2 * FS)) / FS
    phase = np.linspace(0, 2, 30)
    person = 1 + 0.2 * np.cos(2 * np.pi * 15 * t[:, None] + phase)        # partly common to all subcarriers
    still = np.ones_like(person)
    noise = lambda: 1 + 0.01 * rng.standard_normal(person.shape)
    a, b = person * noise(), still * noise()
    truth = dynamic_static_ratio(a, b)
    ga, gb = a * flicker(len(t), 0.1, 1.2, rng)[:, None], b * flicker(len(t), 0.4, 1.2, rng)[:, None]
    fixed = dynamic_static_ratio(remove_fast_gain(ga, FS), remove_fast_gain(gb, FS))
    assert fixed == pytest.approx(truth, rel=0.05)
    assert abs(dynamic_static_ratio(ga, gb) / truth - 1) > 0.1           # as recorded it is off
    clean = dynamic_static_ratio(remove_fast_gain(a, FS), remove_fast_gain(b, FS))
    assert clean == pytest.approx(truth, rel=0.02)                        # no flicker: nothing to remove
    short = a[:20]
    assert np.array_equal(remove_fast_gain(short, FS), short)


@pytest.mark.parametrize("ratio", [0.1, 0.25])
def test_exp4_on_a_mock_recording_with_flicker(tmp_path, monkeypatch, ratio):
    """The whole script on the same mock recording with and without flicker."""
    write, runs = mock.write_table, {}
    monkeypatch.chdir(tmp_path)
    for on in (False, True):
        def spoiled(path, labels, links, fs, **kw):
            rng = np.random.default_rng(1)
            moving = np.isin(np.asarray(labels), ["walk", "sit"])
            g = np.where(moving, flicker(len(labels), 0.05, 1.2, rng), flicker(len(labels), 0.4, 1.2, rng))
            write(path, labels, {k: v * g[:, None] for k, v in links.items()} if on else links, fs, **kw)
        monkeypatch.setattr(mock, "write_table", spoiled)
        mock.build_array(tmp_path / f"m{on}.mat", ratio, fs=FS, noise=0.025)
        e4.main([str(tmp_path / f"m{on}.mat"), "--links", "tx1rx1", "tx1rx2"])
        rows = [r for r in csv.DictReader(open("results/exp4_real_ratio_windows.csv")) if r["activity"] == "walk"]
        runs[on] = {k: np.median([float(r[k]) for r in rows]) for k in ("r_main", "r_raw")}
    assert runs[False]["r_main"] == pytest.approx(runs[False]["r_raw"], rel=0.05)
    assert runs[True]["r_main"] == pytest.approx(runs[False]["r_raw"], rel=0.08)
    assert abs(runs[True]["r_raw"] / runs[False]["r_raw"] - 1) > abs(runs[True]["r_main"] / runs[False]["r_raw"] - 1)
    text = (tmp_path / "results" / "exp4_real_ratio_summary.txt").read_text()
    assert "gain flicker taken out" in text and "windows >= 1: 0 of" in text and "still person" in text
    assert "more than 90 deg: 0 of" in text


def test_noise_level_comes_from_the_calm_still_periods():
    rng = np.random.default_rng(0)
    t = np.arange(int(2 * FS)) / FS
    phase = np.linspace(0, 6, 30)
    make = lambda size, hz: (1 + size * np.cos(2 * np.pi * hz * t[:, None] + phase)) * (1 + 0.02 * rng.standard_normal((len(t), 30)))
    still = [make(s, 0.5) for s in (0, 0, 0.002, 0.003, 0.1, 0.15, 0.2, 0.2)]
    calm = calm_spread([relative_spread(x) for x in still])
    act = make(0.12, 10)
    assert dynamic_static_ratio(act, still[-1]) == 0                                  # restless: real motion is lost
    assert dynamic_static_ratio(act, still[-1], noise_rel=calm) == pytest.approx(0.12, rel=0.15)
    own = still[0]
    assert dynamic_static_ratio(act, own, noise_rel=relative_spread(own)) == pytest.approx(dynamic_static_ratio(act, own), rel=1e-3)
    assert dynamic_static_ratio(act, own, noise_rel=0.0) > dynamic_static_ratio(act, own)


def test_antenna_phase_tells_which_part_is_stronger():
    rng = np.random.default_rng(1)
    room = np.exp(1j * rng.uniform(0, 6, 30))
    person = np.exp(1j * rng.uniform(-np.pi, np.pi, (200, 1)))                          # a new place every window
    stab, dev = antenna_phase_check(room + 0.3 ** 2 * person)
    assert stab > 0.99 and dev.max() < np.degrees(np.arcsin(0.3 ** 2)) + 1
    stab, dev = antenna_phase_check(room + 3.0 ** 2 * person)
    assert stab < 0.3 and np.mean(dev > 90) > 0.3


def test_exp4_with_a_restless_reference(tmp_path, monkeypatch):
    """The still period next to the first walk is made restless: the old correction loses that walk."""
    write = mock.write_table
    monkeypatch.chdir(tmp_path)

    def restless(path, labels, links, fs, **kw):
        n = int(5 * fs)
        t = np.arange(n) / fs
        g = np.ones((len(labels), 30))
        g[:n] = 1 + 0.2 * np.cos(2 * np.pi * 0.5 * t[:, None] + np.linspace(0, 6, 30))
        write(path, labels, {k: v * g for k, v in links.items()}, fs, **kw)
    monkeypatch.setattr(mock, "write_table", restless)
    mock.build_array(tmp_path / "m.mat", 0.1, fs=FS, noise=0.02)
    e4.main([str(tmp_path / "m.mat"), "--links", "tx1rx1", "tx1rx2"])
    rows = [r for r in csv.DictReader(open("results/exp4_real_ratio_windows.csv")) if r["activity"] == "walk"]
    first, last = [r for r in rows if float(r["start_s"]) < 10], [r for r in rows if float(r["start_s"]) > 20]
    med = lambda g, k: np.median([float(r[k]) for r in g])
    assert med(first, "r_nearest") == 0 and med(first, "ref_restless") > 3
    assert med(first, "r_main") == pytest.approx(med(last, "r_main"), rel=0.25)
    assert 0.08 < med(first, "r_main") < 0.16
    assert med(first, "r_norm") > 0 and med(first, "r_upper") > med(first, "r_main")


def test_known_truth_script_runs(tmp_path):
    from pathlib import Path
    from experiments import check_ratio_estimator as chk
    profile = Path(__file__).resolve().parents[1] / "results" / "noise_profile.json"
    chk.main(["--profile", str(profile), "--recordings", "1", "--ratios", "0.2", "--out", str(tmp_path / "x.txt")])
    text = (tmp_path / "x.txt").read_text()
    assert "phase stability" in text and "3. antenna phase check" in text and "ratio 2.0 in every window" in text
