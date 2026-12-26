"""benchmark/cloud_round1.py and tools/merge_results.py: the cloud run goes on after a stop,
does nothing twice, and its per-method results merge into one table."""

import csv
import json

import numpy as np
import pytest

from benchmark import cloud_round1 as cr
from benchmark import runner, tuner
from tools import merge_results
from tests.test_benchmark import make_windows


@pytest.fixture
def windows(tmp_path):
    w = tmp_path / "windows"
    w.mkdir()
    make_windows(w, n=3, noise=0.3)
    return w


def cloud(windows, out, *extra, methods=("identity", "butterworth_bandpass")):
    with pytest.raises(SystemExit) as e:
        cr.main(["--windows", str(windows), "--methods", *methods, "--trials", "3", "--out-dir", str(out), *extra])
    return e.value.code, json.loads((out / "status.json").read_text())


def rows(path):
    with open(path, newline="") as fh:
        return list(csv.DictReader(fh))


def test_all_methods_done_and_nothing_done_twice(windows, tmp_path):
    out = tmp_path / "cloud"
    code, status = cloud(windows, out)
    assert code == 0 and status["identity"] == status["butterworth_bandpass"] == "done"
    assert len(rows(out / "identity" / "results.csv")) == 3
    assert len(rows(out / "butterworth_bandpass" / "results.csv")) == 3
    assert "numpy" in status["_machine"]
    code, _ = cloud(windows, out)                      # again: already done, no new rows
    assert code == 0 and len(rows(out / "butterworth_bandpass" / "results.csv")) == 3
    assert len(rows(out / "identity" / "results.csv")) == 3


def test_time_limit_pauses_and_the_next_start_finishes(windows, tmp_path):
    code, status = cloud(windows, tmp_path / "a", "--max-minutes", "0")
    assert code == tuner.EXIT_PAUSED and status["butterworth_bandpass"] == "paused"
    code, status = cloud(windows, tmp_path / "a")
    assert code == 0 and status["butterworth_bandpass"] == "done"
    cloud(windows, tmp_path / "b")
    a = json.loads((tmp_path / "a" / "butterworth_bandpass" / "tuning" / "butterworth_bandpass__conj__best.json").read_text())
    b = json.loads((tmp_path / "b" / "butterworth_bandpass" / "tuning" / "butterworth_bandpass__conj__best.json").read_text())
    assert a["params"] == b["params"] and a["mean_nmse_inband_tuning"] == b["mean_nmse_inband_tuning"]


def test_a_method_without_search_space_fails_but_the_others_run(windows, tmp_path):
    code, status = cloud(windows, tmp_path / "a", methods=("no_such_method", "identity"))
    assert code == 1 and status["no_such_method"].startswith("failed") and status["identity"] == "done"


def test_merge_and_its_refusals(windows, tmp_path):
    out = tmp_path / "cloud"
    cloud(windows, out)
    files = [str(out / m / "results.csv") for m in ("identity", "butterworth_bandpass")]
    merge_results.main([*files, str(tmp_path / "missing.csv"), "--out", str(tmp_path / "all.csv")])
    merged = rows(tmp_path / "all.csv")
    assert len(merged) == 6 and {r["method"] for r in merged} == {"identity", "butterworth_bandpass"}
    with pytest.raises(SystemExit, match="also in"):
        merge_results.main([files[0], files[0], "--out", str(tmp_path / "dup.csv")])
    bad = tmp_path / "bad.csv"
    bad.write_text("a,b\n1,2\n")
    with pytest.raises(SystemExit, match="columns"):
        merge_results.main([str(bad), "--out", str(tmp_path / "x.csv")])


def test_data_key_follows_the_windows(windows):
    k = cr.data_key(windows)
    assert k == cr.data_key(windows) and len(k) == 16
    p = sorted(windows.glob("*.npz"))[0]
    z = dict(np.load(p))
    z["csi"] = z["csi"] * np.complex64(1.001)
    np.savez(p, **z)
    assert cr.data_key(windows) != k
    assert runner.list_windows(windows)
