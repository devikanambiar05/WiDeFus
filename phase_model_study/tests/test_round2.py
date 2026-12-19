"""Round 2 on real data: benchmark/round2_real.py, held-out mode of the classifier, Round 2 tables."""

import csv
import json

import numpy as np
import pytest

from benchmark.classifier import classify, features, folds, read_manifest
from benchmark.round2_real import round1_settings, run
from benchmark.stats import heldout_table, pipeline_table
from tests.test_classifier import make_set

REG = "methods.registry"
TUNED = {"butterworth_bandpass": {"f_hi_hz": 60.0, "f_lo_hz": 2.0, "order": 4},
         "pca_denoise": {"drop_first": False, "energy": 0.9, "floor_scale": 1.3, "n_components": 2,
                         "rule": "noise_floor", "scale": "std"}}


def with_heldout(tmp_path):
    """make_set's four development persons, plus person Five (held out) made the same way."""
    manifest = make_set(tmp_path, per_label=4)
    sub = tmp_path / "h"
    sub.mkdir()
    extra = [r for r in csv.DictReader(open(make_set(sub, per_label=4, seed=1))) if r["person"] == "One"]
    for r in extra:
        r.update(person="Five", recording="rec_Five", split="heldout_final", path=f"h/{r['path']}")
    rows = list(csv.DictReader(open(manifest))) + extra
    with open(manifest, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    return manifest


def round1_dir(tmp_path):
    d = tmp_path / "round1" / "tuning"
    d.mkdir(parents=True)
    for m, p in TUNED.items():
        (d / f"{m}__conj__best.json").write_text(json.dumps({"params": p, "mean_nmse_inband_tuning": 0.5}))
    return tmp_path / "round1"


def rows_of(path):
    with open(path) as fh:
        return list(csv.DictReader(fh))


def test_settings_come_from_round1_and_a_missing_file_stops(tmp_path):
    r1 = round1_dir(tmp_path)
    s = round1_settings(r1, ["butterworth_bandpass", "pca_denoise"])
    assert list(s) == ["identity", "butterworth_bandpass", "pca_denoise"]
    assert s["identity"] == {} and s["pca_denoise"] == TUNED["pca_denoise"]
    with pytest.raises(SystemExit, match="stft_mask__conj__best.json"):
        round1_settings(r1, ["butterworth_bandpass", "stft_mask"])


def test_development_folds_refuse_heldout_windows_and_heldout_folds_train_on_dev_only(tmp_path):
    manifest = with_heldout(tmp_path)
    dev = read_manifest(manifest)
    assert {r["person"] for r in dev} == {"One", "Two", "Three", "Six"}       # Five is never read
    every = read_manifest(manifest, ("dev", "heldout_final", "heldout_extra"))
    with pytest.raises(ValueError, match="held-out windows"):
        list(folds(every))
    held = list(folds(every, heldout=True))
    assert [(k, n) for k, n, _, _ in held] == [("heldout", "heldout_final_Five")]
    _, _, tr, te = held[0]
    persons = np.array([r["person"] for r in every])
    assert set(persons[tr]) == {"One", "Two", "Three", "Six"} and set(persons[te]) == {"Five"}
    assert tr.sum() == len(dev) and not np.any(tr & te)


def test_classify_heldout_scores_only_the_heldout_person(tmp_path):
    manifest = with_heldout(tmp_path)
    every = read_manifest(manifest, ("dev", "heldout_final"))
    X = np.array([features(np.random.default_rng(i).standard_normal((999, 4))) for i in range(len(every))])
    y = np.array([r["label"] for r in every])
    out = classify(X, y, every, heldout=True)
    assert len(out) == 1 and out[0]["fold"] == "heldout_final_Five"
    assert out[0]["n_test"] == sum(r["person"] == "Five" for r in every)


def test_round2_development_run_resume_and_final(tmp_path, capsys):
    manifest = with_heldout(tmp_path)
    r1 = round1_dir(tmp_path)
    out = tmp_path / "round2"
    pipelines = ["conj", "amplitude"]
    run(manifest, r1, list(TUNED), REG, pipelines, [0], out)

    cls = rows_of(out / "classifier.csv")
    n_dev = len(read_manifest(manifest))
    combos = {(r["method"], r["pipeline"]) for r in cls}
    assert combos == {(m, p) for m in ["identity", *TUNED] for p in pipelines}
    for r in cls:
        assert json.loads(r["params_json"]) == ({} if r["method"] == "identity" else TUNED[r["method"]])
        assert r["split_type"] in ("leave_one_person_out", "cross_room")
        assert int(r["n_train"]) + int(r["n_test"]) == n_dev                   # Five not used
    prox = rows_of(out / "proxy.csv")
    assert {(r["method"], r["pipeline"]) for r in prox} == combos
    assert all(r["windows"] == "dev" and r["person"] != "Five" for r in prox)
    report = (out / "round2_real.md").read_text()
    assert "## All pipelines" in report and "## conj: per person" in report and "Held-out" not in report

    # a second run finds everything done and adds nothing
    capsys.readouterr()
    run(manifest, r1, list(TUNED), REG, pipelines, [0], out)
    assert capsys.readouterr().out.count("already done") == len(combos)
    assert len(rows_of(out / "classifier.csv")) == len(cls)

    # final run: held-out person scored, trained on the four development persons
    run(manifest, r1, list(TUNED), REG, pipelines, [0], out, final=True)
    held = [r for r in rows_of(out / "classifier.csv") if r["split_type"] == "heldout"]
    assert {(r["method"], r["pipeline"]) for r in held} == combos
    assert all(r["fold"] == "heldout_final_Five" and int(r["n_train"]) == n_dev for r in held)
    hprox = [r for r in rows_of(out / "proxy.csv") if r["windows"] == "heldout"]
    assert hprox and all(r["person"] == "Five" for r in hprox)
    assert "## Held-out persons" in (out / "round2_real.md").read_text()
    # the development tables do not change when held-out rows are added
    assert (out / "round2_real.md").read_text().split("## Held-out persons")[0].rstrip() == report.rstrip()


def test_final_run_without_heldout_windows_stops(tmp_path):
    manifest = make_set(tmp_path, per_label=2)
    with pytest.raises(SystemExit, match="include-heldout"):
        run(manifest, round1_dir(tmp_path), list(TUNED), REG, ["conj"], [0], tmp_path / "o", final=True)


def test_pipeline_and_heldout_tables():
    def lopo(method, pipeline, scores, params="{}"):
        return [dict(method=method, params_json=params, pipeline=pipeline, split_type="leave_one_person_out",
                     feature_set="v2", fold=f"test_{p}", macro_f1=str(v), accuracy="0.5")
                for p, v in zip(["One", "Two", "Three", "Six"], scores)]
    rows = (lopo("identity", "conj", [0.30, 0.30, 0.30, 0.30]) + lopo("a", "conj", [0.40, 0.40, 0.40, 0.20])
            + lopo("identity", "paper", [0.20, 0.20, 0.20, 0.20]) + lopo("a", "paper", [0.21, 0.21, 0.21, 0.21]))
    prox = [dict(method="a", params_json="{}", pipeline="conj", motion_vs_still=str(v), windows="dev")
            for v in (2.0, 4.0, 10.0)] + [dict(method="a", params_json="{}", pipeline="conj",
                                               motion_vs_still="99", windows="heldout")]
    t = pipeline_table(rows, prox, ["conj", "paper"])
    assert t[("a", "{}")]["conj"]["beats_baseline"] is True                  # +0.05, 3 of 4 higher
    assert t[("a", "{}")]["paper"]["beats_baseline"] is False                # +0.01 only
    assert t[("a", "{}")]["conj"]["proxy"] == 4.0                            # held-out proxy left out
    assert t[("identity", "{}")]["conj"]["beats_baseline"] == ""
    held = [dict(method="a", params_json="{}", pipeline="conj", split_type="heldout", feature_set="v2",
                 fold="heldout_final_Five", macro_f1=str(v), accuracy="0.5") for v in (0.2, 0.4)]
    h = heldout_table(rows + held)
    assert len(h) == 1 and h[0]["macro_f1"] == pytest.approx(0.3) and h[0]["seeds"] == 2


def test_stale_round1_settings_stop_before_any_work(tmp_path):
    manifest = make_set(tmp_path, per_label=2)
    r1 = round1_dir(tmp_path)
    (r1 / "tuning" / "robust_pca__conj__best.json").write_text(
        json.dumps({"params": {"lam_scale": 0.8, "rho": 1.5}}))          # rho no longer exists
    with pytest.raises(SystemExit, match="robust_pca"):
        run(manifest, r1, ["robust_pca"], REG, ["conj"], [0], tmp_path / "o")
    assert not (tmp_path / "o" / "classifier.csv").exists()
