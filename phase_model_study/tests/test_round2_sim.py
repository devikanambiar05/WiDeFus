"""benchmark/round2_sim.py: Round 2 on simulated windows."""

import csv
import json

import numpy as np
import pytest

from benchmark import round2_sim as r2
from benchmark import runner
from benchmark.round2_real import round1_settings
from tests.test_check_contract import make_set
from tests.test_round2 import REG, TUNED, round1_dir, rows_of

METHODS = list(TUNED)


def add_meta(manifest, change):
    """change(window_id, meta) edits meta_json of every window in place. The person's own path gets a
    known Doppler of 24 Hz (make_set's stand-in is the phase of the whole channel)."""
    for p in runner.list_windows(manifest):
        with np.load(p, allow_pickle=False) as z:
            d = {k: z[k] for k in z.files}
        meta = json.loads(str(d["meta_json"]))
        change(str(d["window_id"]), meta)
        d["meta_json"] = json.dumps(meta)
        d["true_hp_path_delta"] = np.full(d["true_hp_path_delta"].shape, 2 * np.pi * 24 / float(d["fs"]))
        np.savez(p, **d)


@pytest.fixture(scope="module")
def done(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("r2sim")
    man = make_set(tmp / "set", envs=4, hashes=False)
    def change(wid, m):
        m["flicker"] = "on" if wid.endswith("walking") else "off"
        if wid == "e1_arm_swing":
            m["mode"] = "paper"
    add_meta(man, change)
    rows, extra = r2.run(man, round1_dir(tmp), METHODS, REG, split="val", out_dir=tmp / "out", by=["flicker"])
    return tmp, man, rows, extra


def test_every_method_on_every_pipeline_with_round1_settings(done):
    tmp, man, rows, extra = done
    assert len(rows) == len(extra) == 4 * 3 * 4                      # windows x methods x pipelines
    assert {r["pipeline"] for r in rows} == set(r2.VARIANTS) and {str(r["round"]) for r in rows} == {"2"}
    for r in rows:
        assert json.loads(r["params_json"]) == TUNED.get(r["method"], {})
    direct = runner.run(runner.list_windows(man, "val"), "pca_denoise", TUNED["pca_denoise"], "conj", REG, round_no=2)
    mine = {r["window_id"]: float(r["nmse_inband"]) for r in rows if r["method"] == "pca_denoise" and r["pipeline"] == "conj"}
    assert mine == {r["window_id"]: pytest.approx(r["nmse_inband"], rel=1e-12) for r in direct}
    pure = runner.run(runner.list_windows(man, "val"), "pca_denoise", TUNED["pca_denoise"], "conj", REG, target="purity")
    got = {x["window_id"]: float(x["purity_nmse_inband"]) for x in extra if x["method"] == "pca_denoise" and x["pipeline"] == "conj"}
    assert got == {r["window_id"]: pytest.approx(r["nmse_inband"], rel=1e-12) for r in pure}
    assert all(x["purity_nmse_inband"] == "" for x in extra if x["pipeline"] != "conj")


def test_report_ranks_physical_windows_only(done):
    text = (done[0] / "out" / "round2_sim.md").read_text()
    head, paper = text.split("## Paper-model windows")
    assert head.count("Windows used (scored for every method): 3") == 4 and "method): 1" in paper
    assert "| off | 1 |" in head and "| on | 2 |" in head            # --by flicker, without the paper window
    assert "Doppler match" in head and "Purity" in head


def test_goes_on_after_a_stop_and_refuses_other_inputs(done, tmp_path, monkeypatch):
    tmp, man, rows, _ = done
    out, real, calls = tmp_path / "out", r2.score_cell, []

    def stops(*a):
        calls.append(a[1:4:2])
        if len(calls) == 4:
            raise KeyboardInterrupt
        return real(*a)
    monkeypatch.setattr(r2, "score_cell", stops)
    args = (man, tmp / "round1", METHODS, REG)
    with pytest.raises(KeyboardInterrupt):
        r2.run(*args, split="val", out_dir=out)
    again, _ = r2.run(*args, split="val", out_dir=out)
    assert len(calls) == 13                                          # 3 done, 1 cut off, 9 left
    drop = lambda rs: [{k: v for k, v in r.items() if k != "runtime_ms"} for r in rs]
    assert drop(again) == drop(rows)
    assert rows_of(out / "results.csv") == again

    other = round1_dir(tmp_path)
    f = other / "tuning" / "pca_denoise__conj__best.json"
    f.write_text(json.dumps({"params": {**TUNED["pca_denoise"], "n_components": 3}}))
    with pytest.raises(SystemExit, match="settings of pca_denoise"):
        r2.run(man, other, METHODS, REG, split="val", out_dir=out)
    with pytest.raises(SystemExit, match="the split"):
        r2.run(*args, split="test", out_dir=out)


def test_settings_from_the_merged_cloud_results(tmp_path):
    f = tmp_path / "results.csv"
    def write(extra=()):
        with open(f, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=runner.COLUMNS)
            w.writeheader()
            for m, p in list(TUNED.items()) + list(extra):
                w.writerow(dict(method=m, params_json=json.dumps(p, sort_keys=True), pipeline="conj", round=1))
    write()
    assert round1_settings(f, METHODS) == {"identity": {}, **TUNED}
    with pytest.raises(SystemExit, match="stft_mask"):
        round1_settings(f, ["stft_mask"])
    write([("pca_denoise", {"n_components": 5})])
    with pytest.raises(SystemExit, match="2 settings"):
        round1_settings(f, METHODS)


def test_slices_find_a_known_pattern():
    """Method a is better at low noise, b at high noise; ratio groups have the right edges."""
    rows, snr, ratio = [], {}, {}
    for i in range(40):
        w, s = f"w{i}", [10.0, 20.0, 30.0, 40.0][i % 4]
        snr[w], ratio[w] = s, [0.05, 0.1, 0.34, 0.35][i % 4]
        rows += [dict(method="a", window_id=w, nmse_inband=1 - s / 50), dict(method="b", window_id=w, nmse_inband=0.5)]
    rows.append(dict(method="a", window_id="only_a", nmse_inband=0.0))      # not scored for b: left out
    t = r2.slice_table(rows, snr, "snr_db")
    assert [g[1] for g in t] == ["10", "20", "30", "40"] and all(n == 10 for _, n in t.values())
    assert [min(m, key=m.get) for m, _ in t.values()] == ["b", "b", "a", "a"]
    assert "**0.200**" in r2.md_slices(t, "SNR", ["a", "b"])
    assert [g[1] for g in r2.slice_table(rows, ratio, "ratio")] == ["below 0.1", "0.1 to 0.2", "0.2 to 0.35", "0.35 and up"]
    fine = {f"w{i}": 10 + i / 2 for i in range(40)}
    assert [g[1] for g in r2.slice_table(rows, fine, "snr_db")] == ["10 to 15", "15 to 20", "20 to 25", "25 to 30"]


def test_doppler_match_on_a_known_speed(tmp_path):
    """A person at 24 Hz: the truth read from true_hp_path_delta is 24, and an output that swings at
    24 Hz has no error while one at 60 Hz is 36 Hz off."""
    fs, n = 500.0, 1000
    p = tmp_path / "w.npz"
    np.savez(p, fs=fs, true_hp_path_delta=np.full((n - 1, 3), -2 * np.pi * 24 / fs))
    fd, got_fs = r2.person_doppler_hz(p)
    assert got_fs == fs and np.allclose(fd, -24) and fd.shape == (n - 1,)
    t = np.arange(n - 1) / fs
    for f, err in ((24, 0), (60, 36)):
        assert r2.doppler_error_hz(np.sin(2 * np.pi * f * t)[:, None], fd, fs, f_hi=200) == pytest.approx(err, abs=1e-6)
