"""Tests for benchmark/tuner.py (T14) and the runner's pipeline handling."""

import json

import numpy as np
import pytest

from benchmark.runner import run
from benchmark.tuner import load_space, sample, satisfies, scorable, tune, tuning_subset
from tests.test_benchmark import make_windows

SPACE = {"f_lo": {"type": "float", "low": 0.5, "high": 15, "log": True},
         "f_hi": {"type": "float", "low": 25, "high": 200},
         "order": {"type": "choice", "values": [2, 4]},
         "constraints": ["f_lo < f_hi"]}


def space_file(tmp_path, space=SPACE):
    p = tmp_path / "space.json"
    p.write_text(json.dumps(space))
    return load_space(p)


def test_samples_stay_in_range_and_follow_constraints(tmp_path):
    space, cons = space_file(tmp_path)
    rng = np.random.default_rng(0)
    for _ in range(200):
        p = sample(space, cons, rng)
        assert 0.5 <= p["f_lo"] <= 15 and 25 <= p["f_hi"] <= 200 and p["order"] in (2, 4)
        assert satisfies(p, cons)


def test_same_seed_same_trials(tmp_path):
    space, cons = space_file(tmp_path)
    a = [sample(space, cons, np.random.default_rng(3)) for _ in range(3)]
    b = [sample(space, cons, np.random.default_rng(3)) for _ in range(3)]
    assert a == b


def test_bad_space_is_rejected(tmp_path):
    with pytest.raises(ValueError):
        space_file(tmp_path, {"x": {"type": "float", "low": 5, "high": 1}})
    with pytest.raises(ValueError):
        space_file(tmp_path, {"x": {"type": "float", "low": 0, "high": 1, "log": True}})


def test_subset_is_fixed_by_its_seed_only():
    w = [f"w{i}.npz" for i in range(50)]
    assert tuning_subset(w, 10, 0) == tuning_subset(list(reversed(w)), 10, 0)
    assert tuning_subset(w, 10, 0) != tuning_subset(w, 10, 1)


def test_tuner_finds_a_band_around_the_signal_and_beats_identity(tmp_path):
    windows = make_windows(tmp_path, n=4, noise=0.3)          # 20 Hz wobble + broadband noise
    space, cons = space_file(tmp_path)
    best, log = tune(windows, "bandpass", space, cons, trials=25, seed=0)
    ident = np.mean([float(r["nmse_inband"]) for r in run(windows, "identity", {}, "conj")])
    p = json.loads(best["params_json"])
    assert best["mean_nmse_inband"] < ident
    assert p["f_lo"] < 20 < p["f_hi"]
    assert len(log) == 25


def test_failed_trial_scores_inf_and_tuning_continues(tmp_path):
    windows = make_windows(tmp_path, n=2)
    space, cons = space_file(tmp_path, {"f_lo": {"type": "float", "low": 300, "high": 400},
                                        "f_hi": {"type": "float", "low": 500, "high": 600}})
    best, log = tune(windows, "bandpass", space, cons, trials=3)   # band above Nyquist: filter fails
    assert all(r["mean_nmse_inband"] == float("inf") and r["error"] for r in log)


def test_windows_without_motion_are_not_scorable(tmp_path):
    windows = make_windows(tmp_path, n=2)
    z = dict(np.load(windows[0]))
    z["theta_clean_conj"] = np.zeros_like(z["theta_clean_conj"])
    np.savez(windows[0], **z)
    assert scorable(windows, "conj", (1.0, 200.0)) == [windows[1]]


def test_runner_uses_500_hz_for_real_windows_with_packet_times(tmp_path):
    rng = np.random.default_rng(0)
    n = 3100
    t = np.sort(rng.uniform(0, 2.0, n))
    csi = (np.exp(1j * rng.uniform(-np.pi, np.pi, (1, 4, 2)))
           + 0.2 * np.exp(1j * (2 * np.pi * 20 * t)[:, None, None])) * np.exp(1j * rng.uniform(-np.pi, np.pi, (n, 1, 1)))
    p = tmp_path / "real.npz"
    np.savez(p, csi=csi.astype(np.complex64), t=t, fs=1550.0, label="walk", is_real=True,
             environment_id="room1", window_id="r0", split="dev", meta_json="{}")

    seen = {}

    from benchmark import reference

    class Spy(reference.IdentityMethod):
        def extract_human(self, theta, fs):
            seen["fs"], seen["shape"] = fs, theta.shape
            return theta

    reference.METHODS["spy"] = Spy
    try:
        row = run([p], "spy", {}, "conj")[0]
    finally:
        del reference.METHODS["spy"]
    assert seen["fs"] == 500.0 and abs(seen["shape"][0] - 999) <= 2
    assert row["nmse_inband"] == ""
