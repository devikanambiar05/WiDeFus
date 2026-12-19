"""Tests for benchmark/classifier.py (K5) on synthetic real-style windows."""

import csv
import json

import numpy as np
import pytest

from benchmark.classifier import classify, features, proxy, read_manifest, process, ACTIVITIES
from benchmark.reference import IdentityMethod

FREQ = {"noactivity": None, "walk": 25.0, "sit": 8.0, "liedown": 3.0}


def make_set(folder, per_label=6, seed=0):
    """Two-antenna raw packets at uneven times; each activity is a person path at its own Doppler."""
    rng = np.random.default_rng(seed)
    rows = []
    for person, room in (("One", "1"), ("Two", "1"), ("Three", "2"), ("Six", "2")):
        rec = f"rec_{person}"
        for lab, fd in FREQ.items():
            for k in range(per_label):
                n = 3100
                t = np.sort(rng.uniform(0, 2.0, n))
                hs = np.exp(1j * rng.uniform(-np.pi, np.pi, (1, 8, 2)))
                csi = hs + 0.02 * (rng.standard_normal((n, 8, 2)) + 1j * rng.standard_normal((n, 8, 2)))
                if fd:
                    csi = csi + 0.2 * np.exp(1j * (2 * np.pi * fd * t)[:, None, None] + 1j * np.array([0, 0.7]))
                csi = csi * np.exp(1j * rng.uniform(-np.pi, np.pi, (n, 1, 1)))
                rel = f"{rec}_{lab}_{k}.npz"
                np.savez(folder / rel, csi=csi.astype(np.complex64), t=t, fs=1550.0, label=lab,
                         is_real=True, meta_json=json.dumps({}))
                rows.append(dict(path=rel, split="dev", recording=rec, person=person, room=room, label=lab))
    with open(folder / "manifest.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    return folder / "manifest.csv"


def test_features_are_fixed_length_and_finite():
    est = np.random.default_rng(0).standard_normal((999, 8))
    f = features(est)
    assert f.shape == (11,) and np.all(np.isfinite(f))


def test_classifier_separates_distinct_activities(tmp_path):
    rows = read_manifest(make_set(tmp_path))
    X, E, _ = process(rows, IdentityMethod(), "conj", 200.0, (2.0, 80.0))
    y = np.array([r["label"] for r in rows])
    res = classify(X, y, rows)
    kinds = {r["split_type"] for r in res}
    assert kinds == {"leave_one_person_out", "cross_room"}
    assert len([r for r in res if r["split_type"] == "leave_one_person_out"]) == 4
    assert np.mean([r["accuracy"] for r in res]) > 0.9
    assert np.mean([r["macro_f1"] for r in res]) > 0.9
    pr = proxy(rows, E)
    assert len(pr) == 4 and all(p["motion_vs_still"] > 3 for p in pr)


def test_no_person_is_in_both_train_and_test(tmp_path):
    from benchmark.classifier import folds
    rows = read_manifest(make_set(tmp_path, per_label=2))
    for kind, name, tr, te in folds(rows):
        train_p = {rows[i]["person"] for i in np.flatnonzero(tr)}
        test_p = {rows[i]["person"] for i in np.flatnonzero(te)}
        if kind == "leave_one_person_out":
            assert not train_p & test_p
        else:
            train_r = {rows[i]["room"] for i in np.flatnonzero(tr)}
            test_r = {rows[i]["room"] for i in np.flatnonzero(te)}
            assert not train_r & test_r


def test_proxy_reads_inf_when_still_windows_are_flattened():
    rows = [dict(recording="r", person="One", room="1", label=l) for l in ["noactivity"] * 3 + ["walk"] * 3]
    normal = proxy(rows, np.array([1.0, 2.0, 3.0, 20.0, 40.0, 60.0]))
    assert normal[0]["motion_vs_still"] == 20.0 and normal[0]["still_flat"] == 0.0
    flat = proxy(rows, np.array([0.0, 1e-30, 0.0, 20.0, 40.0, 60.0]))
    assert flat[0]["motion_vs_still"] == float("inf") and flat[0]["still_flat"] == 1.0
    some = proxy(rows, np.array([0.0, 2.0, 3.0, 20.0, 40.0, 60.0]))
    assert some[0]["motion_vs_still"] == 20.0 and some[0]["still_flat"] == pytest.approx(1 / 3)
