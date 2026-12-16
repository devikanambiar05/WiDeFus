"""Tests for benchmark/stats.py (T15)."""

import json

import numpy as np

from benchmark.stats import bootstrap_ci, holm, real_table, simulation_table


def sim_rows(means, n=60, n_env=6, noise=0.05, seed=0):
    rng = np.random.default_rng(seed)
    base = rng.uniform(0.3, 0.6, n)
    rows = []
    for m, shift in means.items():
        for i in range(n):
            rows.append(dict(method=m, params_json=json.dumps({}), pipeline="conj", round="1", split="val",
                             window_id=f"w{i}", env_id=f"env{i % n_env}",
                             nmse_inband=base[i] + shift + noise * rng.standard_normal()))
    return rows


def test_holm_matches_hand_calculation():
    adj = holm([0.01, 0.04, 0.03])
    np.testing.assert_allclose(adj, [0.03, 0.06, 0.06])


def test_bootstrap_interval_contains_mean():
    v = np.random.default_rng(1).normal(0.5, 0.1, 200)
    lo, hi = bootstrap_ci(v)
    assert lo < v.mean() < hi and hi - lo < 0.06


def test_clear_winner_is_not_tied():
    table, n = simulation_table(sim_rows({"good": 0.0, "bad": 0.3}), round_no=1, pipeline="conj")
    assert n == 60 and table[0]["method"] == "good"
    assert table[1]["tied_with_best"] is False and table[1]["p_holm"] < 0.05
    assert table[0]["ci_by"] == "environment"


def test_close_methods_are_tied():
    table, _ = simulation_table(sim_rows({"a": 0.0, "b": 0.01}))
    assert all(r["tied_with_best"] for r in table)


def test_unscored_windows_are_left_out_for_everyone():
    rows = sim_rows({"a": 0.0, "b": 0.1})
    rows[0]["nmse_inband"] = "nan"             # window w0 of method a has no score
    table, n = simulation_table(rows)
    assert n == 59


def real_rows(scores):
    rows = []
    for m, per in scores.items():
        for p, v in per.items():
            rows.append(dict(method=m, params_json="{}", pipeline="conj", feature_set="v2",
                             split_type="leave_one_person_out", fold=f"test_{p}", macro_f1=v, seed=0))
    return rows


def test_real_rule_needs_margin_and_three_persons():
    base = {"One": 0.30, "Two": 0.36, "Three": 0.27, "Six": 0.31}
    better = {k: v + 0.04 for k, v in base.items()}
    one_person = dict(base, One=0.50)                    # +0.05 mean, but only 1 of 4 higher
    t = {r["method"]: r for r in real_table(real_rows({"identity": base, "m1": better, "m2": one_person}))}
    assert t["m1"]["beats_baseline"] is True
    assert t["m2"]["beats_baseline"] is False and t["m2"]["persons_higher"] == 1
