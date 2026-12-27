"""experiments/check_simulator_realism.py (K-D2): a set simulated from the recipe passes, and
the usual mistakes (noise per sample not scaled to 500 Hz, no flicker, no jumps, a narrow ratio range)
are found, with the right correction."""

import copy
import json

import numpy as np
import pytest

from core import impairments as imp
from experiments import check_simulator_realism as csr
from tests.test_noise_profile_helpers import static_channel

FS_SIM = 500.0


@pytest.fixture(scope="module")
def profile(tmp_path_factory):
    from tests.test_noise_profile import _profile_of
    from tests.test_noise_profile_helpers import REAL_LIKE
    prof = _profile_of(tmp_path_factory.mktemp("prof"), 60.0, 11, REAL_LIKE, n=6)    # each has its own moving reflections
    prof["moving_static_ratio"] = dict(all=dict(p10=0.05, median=0.16, p90=0.45, n=100), max=1.2,
                                       share_at_least_1=0.002)
    return prof


def make_sim_set(folder, params, n_still=120, ratios=np.linspace(0.04, 0.5, 20), seed=0):
    folder.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    clean = np.repeat(static_channel()[None], int(2 * FS_SIM), axis=0)
    for i in range(n_still + len(ratios)):
        noisy, _ = imp.apply_impairments(clean, FS_SIM, rng, params)
        still = i < n_still
        meta = dict(mode="physical", snr_db=20, offset_model="per_packet", seed=i,
                    ratio=None if still else float(ratios[i - n_still]))
        np.savez(folder / f"w{i}.npz", csi=noisy.astype(np.complex64), fs=FS_SIM,
                 t=np.arange(len(noisy)) / FS_SIM, label="none" if still else "walking",
                 environment_id=f"env{i % 4}", window_id=f"w{i}", split="val", is_real=False,
                 still_flag=still, meta_json=json.dumps(meta))
    return folder


def run(profile, tmp_path, folder):
    pf = tmp_path / "profile.json"
    pf.write_text(json.dumps(profile))
    return csr.main(["--windows", str(folder), "--profile", str(pf), "--out", str(tmp_path / "rep")])


def verdicts(res):
    return {r["name"]: r["verdict"] for r in res["rows"]}


def test_a_set_made_from_the_recipe_at_500_hz_passes(profile, tmp_path):
    res = run(profile, tmp_path, make_sim_set(tmp_path / "sim", imp.params_from_profile(profile, fs=FS_SIM)))
    v = verdicts(res)
    off = {k: x for k, x in v.items() if x != "OK"}
    assert not off, off
    assert res["suggestions"] == []
    assert res["per_sample_scale"] == pytest.approx(np.sqrt(500 / 1550), rel=0.01)
    assert "Suggested corrections" in (tmp_path / "rep" / "realism_report.md").read_text()


def test_noise_not_scaled_to_500_hz_is_found_with_its_correction(profile, tmp_path):
    p = imp.params_from_profile(profile)                     # per packet values used per sample
    res = run(profile, tmp_path, make_sim_set(tmp_path / "sim", p))
    v = verdicts(res)
    assert v["amp_sub 64 Hz"] == "too high" and v["receiver noise_rel"] == "too high"
    s = [x for x in res["suggestions"] if x.startswith("receiver noise")]
    assert s and float(s[0].split("multiply it by ")[1]) == pytest.approx(np.sqrt(500 / 1550), abs=0.08)


def test_missing_jumps_and_a_narrow_ratio_range_are_found(profile, tmp_path):
    p = dict(imp.params_from_profile(profile, fs=FS_SIM), jump_rate_per_min=0.0)
    res = run(profile, tmp_path, make_sim_set(tmp_path / "sim", p, n_still=200, ratios=np.linspace(0.1, 0.3, 20)))
    v = verdicts(res)
    assert v["gain jumps per minute"] == "too few"
    assert v["moving/static ratio p10 / median / p90"] == "narrower than real"
    assert any("no gain jumps" in s for s in res["suggestions"])


def test_missing_flicker_is_found(profile, tmp_path):
    p = dict(imp.params_from_profile(profile, fs=FS_SIM), flicker_windows=[])
    res = run(profile, tmp_path, make_sim_set(tmp_path / "sim", p))
    v = verdicts(res)
    assert v["gain shared by both antennas, std in dB"] == "too low" and v["amp_common 64 Hz"] == "too low"
    assert v["phase_sub 64 Hz"] == "OK"
    assert any("gain_flicker" in x for x in res["suggestions"])


def test_no_still_windows_or_an_old_profile_is_refused(profile, tmp_path):
    folder = make_sim_set(tmp_path / "sim", imp.params_from_profile(profile, fs=FS_SIM), n_still=0)
    with pytest.raises(SystemExit, match="still windows"):
        run(profile, tmp_path, folder)
    old = copy.deepcopy(profile)
    old.pop("simulator")
    with pytest.raises(SystemExit, match="version 2"):
        run(old, tmp_path, folder)
