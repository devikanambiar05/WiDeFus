"""benchmark/check_contract.py (K-D3) passes a set that follows Contract v1 and catches each
kind of mistake a generator could make."""

import csv
import hashlib
import json
import shutil

import numpy as np
import pytest

from benchmark import check_contract as cc
from benchmark.pipelines import VARIANTS, make_theta
from experiments.method_testbed import FS, MOTIONS, make_window

ENV_SPLIT = {0: "train", 1: "val", 2: "val", 3: "test"}


def write_window(folder, env, motion, rng, split=None, **change):
    noisy, clean, meta = make_window(100 + env, motion, rng)
    meta["max_doppler_hz"] = 40.0
    wid = f"e{env}_{motion}"
    fields = dict(csi=noisy.astype(np.complex64), fs=FS, t=np.arange(noisy.shape[0]) / FS, label=motion,
                  environment_id=f"env{env}", window_id=wid, split=split or ENV_SPLIT[env], is_real=False,
                  still_flag=False, true_hp_path_delta=np.diff(np.unwrap(np.angle(clean[:, 0, 0]))),
                  meta_json=json.dumps(meta))
    for p in VARIANTS:
        fields[f"theta_clean_{p}"] = make_theta(clean, FS, p, cutoff_hz=200.0)
    for k, v in change.items():
        if v is None:
            fields.pop(k)
        else:
            fields[k] = v(fields) if callable(v) else v
    np.savez(folder / f"{wid}.npz", **fields)
    return f"{wid}.npz", fields["split"]


def make_set(folder, seed=0, envs=4, motions=MOTIONS[:2], change=None, hashes=True):
    """A Contract v1 set: windows, a manifest with splits by environment and sha256 per file.
    change: {window file name: {field: new value or function of the fields, or None to drop}}."""
    folder.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    rows = []
    for e in range(envs):
        for m in motions:
            name = f"e{e}_{m}.npz"
            rel, split = write_window(folder, e, m, rng, **(change or {}).get(name, {}))
            rows.append(dict(path=rel, split=split))
    with open(folder / "manifest.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["path", "split"] + (["sha256"] if hashes else []))
        w.writeheader()
        for r in rows:
            if hashes:
                r["sha256"] = hashlib.sha256((folder / r["path"]).read_bytes()).hexdigest()
            w.writerow(r)
    return folder / "manifest.csv"


def status(rep):
    return {k: v["status"] for k, v in rep.items.items()}


@pytest.fixture(scope="module")
def good(tmp_path_factory):
    man = make_set(tmp_path_factory.mktemp("good"))
    rep, rows, summary = cc.check_set(man, smoke=True, smoke_windows=2)
    return man, rep, rows, summary


def test_a_set_that_follows_the_contract_passes(good):
    _, rep, rows, summary = good
    s = status(rep)
    assert not rep.failed, rep.markdown("")
    assert all(s[c] == "PASS" for c in ("M1", "M2", "M3", "M4", "F1", "F2", "F3", "F4", "F5", "T1", "T2", "T3",
                                        "A1", "D1", "D2", "D3", "S1", "S2", "S3", "S4", "H1",
                                        "R1", "R2", "R3", "R4")), s
    assert s["S5"] == "WARN"                      # 4 val windows, fewer than a tuning subset
    assert summary["environments"] == 4 and summary["splits"] == {"train": 2, "val": 4, "test": 2}
    assert {r["pipeline"] for r in rows} == set(VARIANTS)


def _rerun(tmp_path, change, **kw):
    man = make_set(tmp_path / "set", change=change, **kw)
    rep, _, _ = cc.check_set(man, smoke=False)
    return status(rep), rep


W = "e1_walking.npz"
CASES = [
    ("F1", {W: {"label": None}}),                                                   # field missing
    ("F1", {W: {"label": np.array(["walk", "run"], dtype=object)}}),                 # needs pickle
    ("F2", {W: {"csi": lambda f: np.abs(f["csi"])}}),                                # not complex
    ("F2", {W: {"csi": lambda f: f["csi"][:, :, :1]}}),                              # one antenna
    ("F3", {W: {"t": lambda f: f["t"] * 1.01}}),                                     # not on 1/fs
    ("F4", {W: {"is_real": True}}),
    ("F4", {W: {"still_flag": 2}}),
    ("T1", {W: {"theta_clean_amplitude": None}}),
    ("T2", {W: {"theta_clean_conj": lambda f: f["theta_clean_conj"][1:]}}),
    ("T2", {W: {"true_hp_path_delta": lambda f: f["true_hp_path_delta"][:-5]}}),
    ("D1", {W: {"meta_json": "not json"}}),
    ("D2", {W: {"meta_json": json.dumps({"mode": "physical"})}}),
    ("S2", None),                                                                    # set below
    ("S3", {"e1_arm_swing.npz": {"split": "test"}}),                                 # env1 in two splits
    ("S4", {"e2_walking.npz": {"window_id": "e1_walking"}}),
]


@pytest.mark.parametrize("cid,change", CASES, ids=[f"{c}-{i}" for i, (c, _) in enumerate(CASES)])
def test_each_mistake_is_caught(tmp_path, cid, change):
    if cid == "S2":
        man = make_set(tmp_path / "set")
        rows = list(csv.DictReader(open(man)))
        rows[0]["split"] = "test" if rows[0]["split"] != "test" else "val"
        with open(man, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        s = status(cc.check_set(man, smoke=False)[0])
    else:
        s, _ = _rerun(tmp_path, change)
    assert s[cid] == "FAIL", s


def test_other_types_that_still_work_only_warn(tmp_path):
    s, _ = _rerun(tmp_path, {W: {"csi": lambda f: f["csi"].astype(np.complex128), "still_flag": 0}})
    assert s["F5"] == "WARN" and s["F2"] == "PASS" and s["F4"] == "PASS"


def test_target_with_antennas_swapped_or_shifted_fails_alignment(tmp_path):
    flip = {f"e{e}_{m}.npz": {"theta_clean_conj": lambda f: -f["theta_clean_conj"]}
            for e in range(4) for m in MOTIONS[:2]}
    s, rep = _rerun(tmp_path / "a", flip)
    assert s["A1"] == "FAIL", rep.items["A1"]
    shift = {f"e{e}_{m}.npz": {"theta_clean_conj": lambda f: np.roll(f["theta_clean_conj"], 10, axis=0)}
             for e in range(4) for m in MOTIONS[:2]}
    s, rep = _rerun(tmp_path / "b", shift)
    assert s["A1"] == "FAIL", rep.items["A1"]


def test_manifest_problems(tmp_path):
    man = make_set(tmp_path / "set")
    (tmp_path / "set" / "e0_walking.npz").unlink()
    s = status(cc.check_set(man, smoke=False)[0])
    assert s["M2"] == "FAIL"
    man = make_set(tmp_path / "set2")
    text = man.read_text().replace("e3_walking.npz", str((tmp_path / "set2" / "e3_walking.npz").resolve()))
    lines = text.splitlines()
    lines[1] = lines[1][:-64] + "0" * 64                 # a wrong hash
    man.write_text("\n".join(lines) + "\n")
    s = status(cc.check_set(man, smoke=False)[0])
    assert s["M3"] == "WARN" and s["M4"] == "FAIL"
    man = make_set(tmp_path / "set3", hashes=False)
    assert status(cc.check_set(man, smoke=False)[0])["M4"] == "WARN"
    s = status(cc.check_set(tmp_path / "set3", smoke=False)[0])  # a folder, no manifest
    assert s["M1"] == "FAIL"


def test_the_same_csi_twice_is_caught_and_across_splits_fails(tmp_path):
    man = make_set(tmp_path / "set")
    folder = tmp_path / "set"
    z = dict(np.load(folder / "e1_walking.npz"))
    z.update(window_id="copy", environment_id="env3", split="test")
    np.savez(folder / "copy.npz", **z)
    with open(man, "a", newline="") as fh:
        fh.write(f"copy.npz,test,{hashlib.sha256((folder / 'copy.npz').read_bytes()).hexdigest()}\r\n")
    assert status(cc.check_set(man, smoke=False)[0])["H1"] == "FAIL"


def test_reproducibility_against_a_second_run(tmp_path):
    a = make_set(tmp_path / "a", seed=0)
    b = make_set(tmp_path / "b", seed=0)
    c = make_set(tmp_path / "c", seed=1)
    assert status(cc.check_set(a, against=b, smoke=False)[0])["H2"] == "PASS"
    assert status(cc.check_set(a, against=c, smoke=False)[0])["H2"] == "FAIL"


def test_command_line_writes_the_report_and_exit_code(tmp_path, good):
    man = good[0]
    with pytest.raises(SystemExit) as e:
        cc.main(["--windows", str(man), "--out", str(tmp_path / "rep"), "--smoke-windows", "1"])
    assert e.value.code == 0
    assert "Overall: **PASS**" in (tmp_path / "rep" / "contract_report.md").read_text()
    assert json.loads((tmp_path / "rep" / "contract_report.json").read_text())["failed"] is False
    assert (tmp_path / "rep" / "smoke_results.csv").exists()
    bad = tmp_path / "bad"
    shutil.copytree(man.parent, bad)
    (bad / "e0_walking.npz").unlink()
    with pytest.raises(SystemExit) as e:
        cc.main(["--windows", str(bad / "manifest.csv"), "--out", str(tmp_path / "rep2"), "--no-smoke"])
    assert e.value.code == 1
