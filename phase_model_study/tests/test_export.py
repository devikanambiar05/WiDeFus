"""Tests for tools/export_operanet_windows.py (K4) on a mock OPERAnet file."""

import csv
import subprocess
import sys

import numpy as np

from benchmark.pipelines import make_theta
from tools.export_operanet_windows import packet_times


def test_packet_times_undo_1ms_stamps_and_keep_gaps():
    fs, n = 1550, 6000
    true = np.arange(n) / fs
    true[3000:] += 0.020                       # 20 ms of lost packets
    stamps = np.floor(true * 1000) / 1000      # OPERAnet-style 1 ms stamps
    t, n_gaps = packet_times(stamps)
    assert n_gaps == 1
    assert np.max(np.abs(t - (true - true[0]))) < 1e-5
    assert np.all(np.diff(t) > 0)


def test_export_round_trip(tmp_path):
    mock = tmp_path / "mock.mat"
    subprocess.run([sys.executable, "-m", "tools.make_mock_operanet", "array", "--ratio", "0.3",
                    "--out", str(mock)], check=True, capture_output=True)
    out = tmp_path / "win"
    subprocess.run([sys.executable, "-m", "tools.export_operanet_windows", str(mock), "--out", str(out)],
                   check=True, capture_output=True)
    rows = list(csv.DictReader(open(out / "manifest.csv")))
    assert rows and all(r["split"] == "dev" for r in rows)
    walk = [r for r in rows if r["label"] == "walk"][0]
    z = np.load(out / walk["path"])
    assert z["csi"].shape[1:] == (30, 2) and bool(z["is_real"])
    th = make_theta(z["csi"], float(z["fs"]), "conj", cutoff_hz=200.0, t=z["t"])
    p = (np.abs(np.fft.rfft(th - th.mean(0), axis=0)) ** 2).sum(axis=1)
    f = np.fft.rfftfreq(th.shape[0], 1 / 500.0)
    assert abs(f[1:][np.argmax(p[1:])] - 19.0) < 2.0     # mock walk: 1 m/s path change at 5.745 GHz
