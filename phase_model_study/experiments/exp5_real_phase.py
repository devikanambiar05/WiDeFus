"""
Experiment 5 (real data, OPERAnet): phase checks.

Status: only test A is used. Tests B and C had design errors and are replaced by
experiments/exp5b_diagnostics.py (see FINDINGS.md, section "Corrections"). The code for B and C
is kept so the old numbers can be reproduced, but they are not reported.

A. Do per-packet phase offsets cancel when you take phase differences over time?
   WiDeFus (Eq. 7-8) assumes they do. On still periods (nobody moving) we measure the spread of
   the packet-to-packet phase difference:
     raw      : one antenna, the signal WiDeFus feeds into its Hermite step
     cleaned  : antenna-pair product H_rx1 * conj(H_rx2) (same transmitter), which cancels any
                offset common to both antennas
   Rule fixed before running: the paper's claim fails if the raw spread is > 1 rad while the
   cleaned spread is < 0.3 rad.

B. (superseded) Implied walking speed from counting turns of the static-removed cleaned phase.
C. (superseded) Share of walking power inside the low-order Hermite band, measured on the phase.

Run from phase_model_study/ (two receive antennas of one transmitter are enough):
    python -m experiments.exp5_real_phase data/wificsi1_exp002.mat data/wificsi1_exp003.mat \
        data/wificsi1_exp056.mat
Options: --pair tx1rx1 tx1rx2  --win 2.0  --hop 1.0
Outputs: results/exp5_real_phase_still.csv, results/exp5_real_phase_activity.csv,
         results/exp5_real_phase_summary.txt, figures/exp5_real_phase.png
"""

import argparse
import csv
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from core.operanet_loader import load_operanet, estimate_sampling_rate
from core.hermite_basis import generate_hermite_basis
from experiments.exp4_real_ratio import label_runs, IDLE_LABELS

DOPP_HZ = (5.0, 60.0)  # Doppler band of whole-body motion at 5 GHz (walking ~10-40 Hz)
HIGH_HZ = 120.0        # spectra kept up to here
K_HG = 20
SIGMA_PER_SAMPLE = 100.0 / 999.0   # Devika's sigma = 100 for a 999-sample window, scaled
FGRID = np.arange(0.0, HIGH_HZ, 0.5)
WAVELENGTH = 3e8 / 5.745e9             # OPERAnet WiFi: 5 GHz channel 149   # common frequency grid (files differ slightly in packet rate)


def wrapped_diff(Z):
    """Packet-to-packet phase difference without unwrapping: angle(Z[t+1] * conj(Z[t]))."""
    return np.angle(Z[1:] * np.conj(Z[:-1]))


def circ_std(x, axis=0):
    """Circular standard deviation (rad) of wrapped angles."""
    R = np.abs(np.mean(np.exp(1j * x), axis=axis))
    return np.sqrt(-2.0 * np.log(np.clip(R, 1e-12, 1.0)))


def psd(x, fs):
    """Mean power spectral density over channels of a (T, M) real signal (mean removed).
    Normalised by length so windows of different length are comparable."""
    x = x - x.mean(axis=0, keepdims=True)
    w = np.hanning(x.shape[0])[:, None]
    F = np.fft.rfft(x * w, axis=0)
    f = np.fft.rfftfreq(x.shape[0], 1 / fs)
    return f, np.mean(np.abs(F) ** 2, axis=1) / (fs * np.sum(w ** 2))


def p2p_unwrapped(Z, fs):
    """Peak-to-peak of the unwrapped phase over time, median over channels.
    The phase is low-passed at 60 Hz first (walking Doppler is below ~40 Hz), so packet noise
    alone does not create a fake 'wobble'."""
    from scipy.signal import butter, filtfilt
    ph = np.unwrap(np.angle(Z), axis=0)
    b, a = butter(4, min(60.0 / (fs / 2), 0.99))
    ph = filtfilt(b, a, ph, axis=0)
    return float(np.median(ph.max(axis=0) - ph.min(axis=0)))


def hg_band_edge(n, fs):
    """Frequency (Hz) below which K_HG Hermite modes with the scaled sigma hold 95% of their energy."""
    H = generate_hermite_basis(n, num_basis=K_HG, sigma=SIGMA_PER_SAMPLE * n)
    F = np.sum(np.abs(np.fft.rfft(H, axis=0)) ** 2, axis=1)
    f = np.fft.rfftfreq(n, 1 / fs)
    return float(f[np.searchsorted(np.cumsum(F) / F.sum(), 0.95)])


def unwrapped_phase(Z):
    return np.unwrap(np.angle(Z), axis=0)


def hg_capture(x, H):
    """Fraction of (mean-removed) energy of x kept by a least-squares projection on H."""
    x = x - x.mean(axis=0, keepdims=True)
    c, *_ = np.linalg.lstsq(H, x, rcond=None)
    return float(np.sum((H @ c) ** 2) / max(np.sum(x ** 2), 1e-20))


def analyse_file(path, pair, win_s, hop_s):
    print(f"\n=== {path}")
    tx = pair[0][:3]
    d = load_operanet(path, links=list(pair))
    fs, how = estimate_sampling_rate(d["timestamp_raw"])
    print(f"  sampling rate: {fs:.1f} packets/s ({how})")
    H1 = d["csi"][:, 0, :]
    H2 = d["csi"][:, 1, :]
    P = H1 * np.conj(H2)                     # antenna-pair product: common offsets cancel
    room = d["room_no"][0] if d["room_no"] is not None else ""
    runs = label_runs(d["activity"])
    win, hop = int(win_s * fs), int(hop_s * fs)
    idle_runs = [r for r in runs if r[2] in IDLE_LABELS and r[1] - r[0] >= int(1.0 * fs)]
    act_runs = [r for r in runs if r[2] not in IDLE_LABELS and r[2] is not None
                and r[1] - r[0] >= win + 1]

    _basis = {}
    def basis(n):
        if n not in _basis:
            _basis[n] = generate_hermite_basis(n, num_basis=K_HG, sigma=SIGMA_PER_SAMPLE * n)
        return _basis[n]

    idle_rows, act_rows, spectra = [], [], {"walk": [], "idle": []}
    freq = None

    def idle_window(run):
        n = min(win, run[1] - run[0])
        m = (run[0] + run[1]) // 2
        return slice(m - n // 2, m - n // 2 + n)

    # ---- Test A on still periods
    for r in idle_runs:
        sl = idle_window(r)
        raw = circ_std(wrapped_diff(H1[sl]))
        cln = circ_std(wrapped_diff(P[sl]))
        idle_rows.append(dict(file=Path(path).name, room=room, start_s=round(sl.start / fs, 2),
                              raw_spread=float(np.median(raw)), cleaned_spread=float(np.median(cln)),
                              still_p2p=p2p_unwrapped(P[sl], fs)))

    # ---- Tests B and C on activity windows
    f_hg = hg_band_edge(win, fs)
    print(f"  low-order Hermite band edge (K={K_HG}, 2 s window): {f_hg:.1f} Hz")
    for s_, e, lab in act_runs:
        centre = (s_ + e) / 2
        ref = min(idle_runs, key=lambda r: abs((r[0] + r[1]) / 2 - centre)) if idle_runs else None
        for w0 in range(s_, e - win, hop):
            sl = slice(w0, w0 + win)
            row = dict(file=Path(path).name, room=room, activity=lab, start_s=round(w0 / fs, 2),
                       raw_spread=float(np.median(circ_std(wrapped_diff(H1[sl])))),
                       measured_p2p=p2p_unwrapped(P[sl], fs),
                       static_removed_p2p=p2p_unwrapped(P[sl] - P[sl].mean(axis=0, keepdims=True), fs),
                       hg_band_edge_hz=f_hg)
            if ref is not None:
                f, Sw = psd(unwrapped_phase(P[sl]), fs)
                Si = np.interp(f, *psd(unwrapped_phase(P[idle_window(ref)]), fs))
                d_band = (f >= DOPP_HZ[0]) & (f <= DOPP_HZ[1])
                row["doppler_band_rise"] = float(Sw[d_band].mean() / max(Si[d_band].mean(), 1e-30))
                excess = np.clip(Sw - Si, 0, None)
                tot = excess[f <= DOPP_HZ[1]].sum()
                row["motion_share_in_hg_band"] = float(excess[f <= f_hg].sum() / tot) if tot > 0 else np.nan
                lowcut = f > 0.5                                  # ignore the DC/drift bin
                sel = lowcut & (f <= DOPP_HZ[1])
                row["motion_peak_hz"] = float(f[sel][np.argmax(excess[sel])]) if tot > 0 else np.nan
                if lab == "walk":
                    spectra["walk"].append(np.interp(FGRID, f, Sw))
                    spectra["idle"].append(np.interp(FGRID, f, Si))
            act_rows.append(row)

    # one walking spectrogram for the figure (static-removed product, Doppler visible)
    spec = None
    walk_runs = [r for r in act_runs if r[2] == "walk"]
    if walk_runs:
        s0, e0, _ = max(walk_runs, key=lambda r: r[1] - r[0])
        seg = P[s0:min(e0, s0 + int(6 * fs))]
        Z = (seg - seg.mean(axis=0, keepdims=True))
        Z = Z / np.maximum(np.abs(Z).mean(axis=0, keepdims=True), 1e-12)
        nper, step = 256, 32
        frames = range(0, len(Z) - nper, step)
        win_h = np.hanning(nper)[:, None]
        S = np.array([np.mean(np.abs(np.fft.fftshift(np.fft.fft(Z[i:i + nper] * win_h, axis=0), axes=0)) ** 2, axis=1)
                      for i in frames]).T
        fz = np.fft.fftshift(np.fft.fftfreq(nper, 1 / fs))
        spec = (fz, np.arange(len(S[0])) * step / fs, 10 * np.log10(S + 1e-12), room)

    print(f"  still periods: {len(idle_rows)}, activity windows: {len(act_rows)}")
    return idle_rows, act_rows, spectra, freq, spec


def summarise(idle_rows, act_rows, out_txt):
    L = []
    med = lambda v: float(np.nanmedian(v)) if len(v) else float("nan")
    L.append("=== A. do per-packet phase offsets cancel over time? (still periods) ===")
    for room in sorted({r["room"] for r in idle_rows}):
        g = [r for r in idle_rows if r["room"] == room]
        raw, cln = med([r["raw_spread"] for r in g]), med([r["cleaned_spread"] for r in g])
        verdict = "paper's claim FAILS" if (raw > 1.0 and cln < 0.3) else "not decisive"
        L.append(f"room {room}: n={len(g):3d}  raw spread {raw:.2f} rad   cleaned spread {cln:.3f} rad   -> {verdict}")

    keys = sorted({(r["room"], r["activity"]) for r in act_rows})
    L.append("\n=== B. is the motion still recoverable after cleaning? (sanity check) ===")
    L.append(f"{'room / activity':<26}{'n':>5}{'measured p2p (rad)':>20}{'static-removed p2p':>20}{'implied path speed':>20}")
    for k in keys:
        g = [r for r in act_rows if (r["room"], r["activity"]) == k]
        sp = med([r["static_removed_p2p"] for r in g])
        L.append(f"{'room ' + k[0] + ' / ' + k[1]:<26}{len(g):>5}"
                 f"{med([r['measured_p2p'] for r in g]):>20.2f}{sp:>20.1f}"
                 f"{sp / (2 * np.pi) * WAVELENGTH / 2.0:>17.2f} m/s")
    walk = [r for r in act_rows if r["activity"] == "walk"]
    if idle_rows:
        L.append(f"(still periods, same measure: {med([r['still_p2p'] for r in idle_rows]):.2f} rad = noise floor)")
    if walk:
        sp = med([r["static_removed_p2p"] for r in walk])
        v = sp / (2 * np.pi) * WAVELENGTH / 2.0
        L.append(f"walking overall: static-removed phase turns {sp / (2 * np.pi):.0f} times in 2 s -> "
                 f"path speed {v:.2f} m/s -> " + ("PLAUSIBLE" if 0.3 <= v <= 3 else "IMPLAUSIBLE - check data"))

    L.append("\n=== C. where does the motion-induced phase power sit? ===")
    if act_rows:
        L.append(f"(low-order Hermite band = 0 to {med([r['hg_band_edge_hz'] for r in act_rows]):.1f} Hz)")
    L.append(f"{'room / activity':<26}{'n':>5}{'5-60 Hz rise':>14}{'share in HG band':>18}{'peak Hz':>9}")
    for k in keys:
        g = [r for r in act_rows if (r["room"], r["activity"]) == k]
        L.append(f"{'room ' + k[0] + ' / ' + k[1]:<26}{len(g):>5}"
                 f"{med([r.get('doppler_band_rise', np.nan) for r in g]):>13.1f}x"
                 f"{med([r.get('motion_share_in_hg_band', np.nan) for r in g]):>18.2f}"
                 f"{med([r.get('motion_peak_hz', np.nan) for r in g]):>9.1f}")
    if walk:
        rise = med([r.get("doppler_band_rise", np.nan) for r in walk])
        share = med([r.get("motion_share_in_hg_band", np.nan) for r in walk])
        if not rise >= 3:
            verdict = "NOT DECISIVE (walking does not clearly raise the Doppler band)"
        elif share < 0.3:
            verdict = "AS PREDICTED (motion sits above what the low-order Hermite step keeps)"
        else:
            verdict = "NOT as predicted (motion sits inside the Hermite band)"
        L.append(f"walking overall: Doppler band raised {rise:.1f}x, {100 * share:.0f}% of motion power "
                 f"inside the Hermite band -> {verdict}")

    text = "\n".join(L)
    Path(out_txt).write_text(text + "\n")
    print("\n" + text)


def figure(idle_rows, act_rows, spectra_all, freq, specs, out_png):
    fig, ax = plt.subplots(2, 2, figsize=(13, 8.5), constrained_layout=True)
    a = ax[0, 0]
    bins = np.linspace(0, np.pi, 41)
    a.hist([r["raw_spread"] for r in idle_rows], bins=bins, alpha=0.7, label="raw (one antenna) - WiDeFus input")
    a.hist([r["cleaned_spread"] for r in idle_rows], bins=bins, alpha=0.7, label="antenna-pair cleaned")
    a.set_xlabel("spread of packet-to-packet phase difference, nobody moving (rad)")
    a.set_ylabel("still periods")
    a.set_title("A. Do phase offsets cancel over time? (nobody moving)")
    a.legend(fontsize=8)

    a = ax[0, 1]
    for room, sp in spectra_all.items():
        if sp["walk"]:
            w, i = np.mean(sp["walk"], axis=0), np.mean(sp["idle"], axis=0)
            a.semilogy(freq, w, lw=1.2, label=f"room {room}: walking")
            a.semilogy(freq, i, lw=0.8, ls="--", label=f"room {room}: still")
    edge = np.nanmedian([r["hg_band_edge_hz"] for r in act_rows]) if act_rows else 5.0
    a.axvspan(0, edge, color="tab:blue", alpha=0.08, label=f"low-order Hermite band (0-{edge:.0f} Hz)")
    a.set_xlim(0, HIGH_HZ)
    a.set_xlabel("Hz")
    a.set_ylabel("power of cleaned phase")
    a.set_title("C. Where does walking add phase power?")
    a.legend(fontsize=8)

    a = ax[1, 0]
    walk = [r for r in act_rows if r["activity"] == "walk"]
    if walk:
        a.boxplot([[r["measured_p2p"] for r in walk], [r["static_removed_p2p"] for r in walk]])
        a.set_xticks([1, 2], ["measured phase", "static removed"])
        a.axhline(2 * np.pi, color="k", ls=":", lw=1)
        a.text(1.5, 2 * np.pi * 1.1, "one full turn", fontsize=8)
        a.set_yscale("log")
        a.set_ylabel("peak-to-peak phase in a 2 s walking window (rad)")
    a.set_title("B. Measured phase vs static-removed phase (walking)")

    a = ax[1, 1]
    if specs:
        fz, tt, S, room = specs[0]
        m = np.abs(fz) <= 100
        im = a.pcolormesh(tt, fz[m], S[m], shading="auto", cmap="magma")
        a.set_ylabel("Doppler (Hz)")
        a.set_xlabel("time (s)")
        a.set_title(f"Static-removed cleaned phase while walking (room {room})")
        fig.colorbar(im, ax=a, label="dB")
    fig.savefig(out_png, dpi=140)
    print(f"wrote {out_png}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+")
    ap.add_argument("--pair", nargs=2, default=["tx1rx1", "tx1rx2"],
                    help="two links of the SAME transmitter, e.g. tx1rx1 tx1rx2")
    ap.add_argument("--win", type=float, default=2.0)
    ap.add_argument("--hop", type=float, default=1.0)
    args = ap.parse_args()
    if args.pair[0][:3] != args.pair[1][:3]:
        raise SystemExit("--pair must be two receive antennas of the same transmitter")

    Path("results").mkdir(exist_ok=True)
    Path("figures").mkdir(exist_ok=True)
    idle_all, act_all, spectra_all, specs, freq = [], [], {}, [], None
    for f in args.files:
        ir, ar, sp, fr, spec = analyse_file(f, args.pair, args.win, args.hop)
        idle_all += ir
        act_all += ar
        room = ar[0]["room"] if ar else (ir[0]["room"] if ir else "?")
        prev = spectra_all.setdefault(room, {"walk": [], "idle": []})
        freq = FGRID
        prev["walk"] += sp["walk"]
        prev["idle"] += sp["idle"]
        if spec is not None:
            specs.append(spec)

    for name, rows in (("still", idle_all), ("activity", act_all)):
        if rows:
            keys = sorted({k for r in rows for k in r})
            with open(f"results/exp5_real_phase_{name}.csv", "w", newline="") as fh:
                w = csv.DictWriter(fh, fieldnames=keys)
                w.writeheader()
                w.writerows(rows)
    summarise(idle_all, act_all, "results/exp5_real_phase_summary.txt")
    figure(idle_all, act_all, spectra_all, freq, specs, "figures/exp5_real_phase.png")


if __name__ == "__main__":
    main()
