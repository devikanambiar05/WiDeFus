"""
Experiment 5b (real data, OPERAnet): corrected follow-up to Experiment 5.

Why it exists (FINDINGS.md, section "Corrections"): in Experiment 5, test B counted turns of the
static-removed antenna-pair phase. After antenna-pair cleaning the person shows up as two equal
terms rotating in opposite directions (+f and -f), a standing wave, so there is no net rotation to
count, and with realistic noise a still period scores higher than walking. Test C was measured on
the phase instead of the phase difference that the Hermite step receives, and even when corrected
it cannot tell our model from the paper's (it reads 21.7 % in the paper's own idealised world,
under its 30 % threshold). C is dropped as a test.

Checks in this script (rules fixed before running on real data):

B'. Speed from the Doppler spectrum. A sanity check of the data and the cleaning, not a test of
    the ratio. Static-removed antenna-pair product -> two-sided power spectrum -> minus the nearest
    still spectrum -> folded to |f| -> median frequency of the excess in 2-100 Hz -> speed =
    f x wavelength (rate of change of the reflection path length).
    A window counts as clear motion if its excess is >= THRESHOLD x the still power in 2-100 Hz.
    THRESHOLD = 3, or the 95th percentile of still-vs-still comparisons if that is higher.
    Pass if the median walking speed over clear-motion windows is 0.3-3 m/s.

C'. Descriptive only: share of the motion-induced power of the cleaned phase difference (what the
    Hermite step receives) inside the low-order Hermite band. Read together with Experiment 4.

D.  Descriptive only: does walking raise the slow band (below the Hermite band edge) of the
    amplitude as well as the phase? If both rise a lot, that fits the person moving or blocking
    the room's static paths, which our simple model leaves out.

Run from phase_model_study/:
    python -m experiments.exp5b_diagnostics data/wificsi1_exp002.mat data/wificsi1_exp003.mat \
        data/wificsi1_exp056.mat
Outputs: results/exp5b_windows.csv, results/exp5b_summary.txt, figures/exp5b_diagnostics.png
"""

import argparse
import csv
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from core.operanet_loader import load_operanet, estimate_sampling_rate
from experiments.exp4_real_ratio import label_runs, IDLE_LABELS
from experiments.exp5_real_phase import (wrapped_diff, unwrapped_phase, psd, hg_band_edge,
                                         WAVELENGTH)

THRESHOLD_MIN = 3.0
DOPP_BAND = (2.0, 100.0)
C_TOP_HZ = 60.0
PLAUSIBLE = (0.3, 3.0)


# ----------------------------------------------------------------------------- spectra
def two_sided_psd(Z, fs):
    """Two-sided PSD (mean over channels) of the static-removed complex signal; frequencies sorted."""
    Z = Z - Z.mean(axis=0, keepdims=True)
    w = np.hanning(len(Z))[:, None]
    F = np.fft.fftshift(np.fft.fft(Z * w, axis=0), axes=0)
    f = np.fft.fftshift(np.fft.fftfreq(len(Z), 1 / fs))
    return f, np.mean(np.abs(F) ** 2, axis=1) / (fs * np.sum(w ** 2))


def doppler_speed(Pw, Pi, fs):
    """Median |f| of the excess Doppler power (moving minus still) -> path speed; and detection ratio."""
    f, Sw = two_sided_psd(Pw, fs)
    fi, Si = two_sided_psd(Pi, fs)
    Si = np.interp(f, fi, Si)
    af = np.abs(f)
    band = (af >= DOPP_BAND[0]) & (af <= DOPP_BAND[1])
    ex = np.clip(Sw - Si, 0, None)[band]
    ratio = float(ex.sum() / max(Si[band].sum(), 1e-30))
    if ex.sum() <= 0:
        return np.nan, ratio
    order = np.argsort(af[band])
    c = np.cumsum(ex[order])
    f_med = af[band][order][np.searchsorted(c, c[-1] / 2)]
    return float(f_med * WAVELENGTH), ratio


def share_in_band(sig_w, sig_i, fs, edge, top=C_TOP_HZ):
    f, Sw = psd(sig_w, fs)
    fi, Si = psd(sig_i, fs)
    Si = np.interp(f, fi, Si)
    ex = np.clip(Sw - Si, 0, None)
    tot = ex[f <= top].sum()
    return float(ex[f <= edge].sum() / tot) if tot > 0 else np.nan


def slow_rise(sig_w, sig_i, fs, edge):
    """How much walking raises the slow band (0.5 Hz .. edge) over still, power ratio."""
    f, Sw = psd(sig_w, fs)
    fi, Si = psd(sig_i, fs)
    Si = np.interp(f, fi, Si)
    b = (f >= 0.5) & (f <= edge)
    return float(Sw[b].mean() / max(Si[b].mean(), 1e-30))


# ----------------------------------------------------------------------------- per file
def analyse_file(path, pair, win_s, hop_s):
    print(f"\n=== {path}")
    d = load_operanet(path, links=list(pair))
    fs, how = estimate_sampling_rate(d["timestamp_raw"])
    print(f"  sampling rate: {fs:.1f} packets/s ({how})")
    H1, H2 = d["csi"][:, 0, :], d["csi"][:, 1, :]
    P = H1 * np.conj(H2)
    A = np.abs(H1)
    room = d["room_no"][0] if d["room_no"] is not None else ""
    runs = label_runs(d["activity"])
    win, hop = int(win_s * fs), int(hop_s * fs)
    idle_runs = [r for r in runs if r[2] in IDLE_LABELS and r[1] - r[0] >= int(1.0 * fs)]
    act_runs = [r for r in runs if r[2] not in IDLE_LABELS and r[2] is not None
                and r[1] - r[0] >= win + 1]
    edge = hg_band_edge(win, fs)

    def idle_slice(run):
        n = min(win, run[1] - run[0])
        m = (run[0] + run[1]) // 2
        return slice(m - n // 2, m - n // 2 + n)

    # still-vs-still: two halves of each still period >= 2 s
    null = []
    for s, e, _ in idle_runs:
        if e - s >= 2 * int(fs):
            m = (s + e) // 2
            _, ratio = doppler_speed(P[s:m], P[m:e], fs)
            null.append(ratio)

    rows = []
    for s, e, lab in act_runs:
        if not idle_runs:
            break
        centre = (s + e) / 2
        ref = idle_slice(min(idle_runs, key=lambda r: abs((r[0] + r[1]) / 2 - centre)))
        for w0 in range(s, e - win, hop):
            sl = slice(w0, w0 + win)
            v, ratio = doppler_speed(P[sl], P[ref], fs)
            rows.append(dict(
                file=Path(path).name, room=room, activity=lab, start_s=round(w0 / fs, 2),
                speed_mps=v, detect_ratio=ratio, hg_edge_hz=edge,
                share_phase=share_in_band(unwrapped_phase(P[sl]), unwrapped_phase(P[ref]), fs, edge),
                share_phase_diff=share_in_band(wrapped_diff(P[sl]), wrapped_diff(P[ref]), fs, edge),
                slow_rise_phase=slow_rise(unwrapped_phase(P[sl]), unwrapped_phase(P[ref]), fs, edge),
                slow_rise_amp=slow_rise(A[sl] / A[sl].mean(axis=0), A[ref] / A[ref].mean(axis=0), fs, edge),
            ))
    print(f"  activity windows: {len(rows)}; still-vs-still checks: {len(null)}")
    return rows, null


# ----------------------------------------------------------------------------- summary
def summarise(rows, null, out_txt):
    med = lambda v: float(np.nanmedian(v)) if len(v) else float("nan")
    thr = THRESHOLD_MIN
    L = ["=== still-vs-still check (how big the 'motion' ratio gets with nobody moving) ==="]
    if null:
        p95 = float(np.percentile(null, 95))
        thr = max(THRESHOLD_MIN, p95)
        L.append(f"n={len(null)}  median {np.median(null):.2f}  95th percentile {p95:.2f}  "
                 f"-> clear-motion threshold = {thr:.2f}")
    keys = sorted({(r["room"], r["activity"]) for r in rows})

    L.append("\n=== B'. speed from the Doppler spectrum (clear-motion windows only) ===")
    L.append(f"{'room / activity':<26}{'windows':>8}{'clear':>7}{'median speed':>14}{'IQR':>18}")
    for k in keys:
        g = [r for r in rows if (r["room"], r["activity"]) == k]
        c = [r["speed_mps"] for r in g if r["detect_ratio"] >= thr and np.isfinite(r["speed_mps"])]
        iqr = f"[{np.percentile(c, 25):.2f}, {np.percentile(c, 75):.2f}]" if c else "-"
        L.append(f"{'room ' + k[0] + ' / ' + k[1]:<26}{len(g):>8}{len(c):>7}"
                 f"{(f'{med(c):.2f} m/s' if c else '-'):>14}{iqr:>18}")
    walk = [r["speed_mps"] for r in rows if r["activity"] == "walk"
            and r["detect_ratio"] >= thr and np.isfinite(r["speed_mps"])]
    if walk:
        v = med(walk)
        ok = PLAUSIBLE[0] <= v <= PLAUSIBLE[1]
        L.append(f"walking overall: {v:.2f} m/s from {len(walk)} clear windows -> "
                 + ("PLAUSIBLE (B' passes)" if ok else "IMPLAUSIBLE (B' fails - check data/cleaning)"))
    else:
        L.append("walking overall: no clear-motion windows -> B' NOT DECISIVE")

    L.append("\n=== C'. descriptive: share of motion-induced power inside the low-order Hermite band ===")
    if rows:
        L.append(f"(band 0-{med([r['hg_edge_hz'] for r in rows]):.1f} Hz; phase difference = what the "
                 f"Hermite step receives; phase = Experiment 5's original, wrong-domain number)")
    L.append(f"{'room / activity':<26}{'phase difference':>18}{'phase (orig.)':>16}")
    for k in keys:
        g = [r for r in rows if (r["room"], r["activity"]) == k]
        L.append(f"{'room ' + k[0] + ' / ' + k[1]:<26}{100 * med([r['share_phase_diff'] for r in g]):>17.0f}%"
                 f"{100 * med([r['share_phase'] for r in g]):>15.0f}%")

    L.append("\n=== D. descriptive: does walking also change the SLOW band of the amplitude? ===")
    L.append("(power ratio walking / still in 0.5 Hz .. band edge; ~1 = no slow change)")
    L.append(f"{'room / activity':<26}{'amplitude':>11}{'phase':>9}")
    for k in keys:
        g = [r for r in rows if (r["room"], r["activity"]) == k]
        L.append(f"{'room ' + k[0] + ' / ' + k[1]:<26}{med([r['slow_rise_amp'] for r in g]):>10.1f}x"
                 f"{med([r['slow_rise_phase'] for r in g]):>8.1f}x")
    w = [r for r in rows if r["activity"] == "walk"]
    if w:
        a, p = med([r["slow_rise_amp"] for r in w]), med([r["slow_rise_phase"] for r in w])
        note = ("both rise strongly -> consistent with the person moving/blocking the 'static' paths"
                if a > 3 and p > 3 else "no strong joint slow rise -> cause of the slow phase change unclear")
        L.append(f"walking overall: amplitude {a:.1f}x, phase {p:.1f}x -> {note}")
    text = "\n".join(L)
    Path(out_txt).write_text(text + "\n")
    print("\n" + text)
    return thr


def figure(rows, null, thr, out_png):
    fig, ax = plt.subplots(2, 2, figsize=(13, 8.5), constrained_layout=True)
    acts = sorted({r["activity"] for r in rows})
    a = ax[0, 0]
    data = [[r["speed_mps"] for r in rows if r["activity"] == k and r["detect_ratio"] >= thr
             and np.isfinite(r["speed_mps"])] for k in acts]
    keep = [i for i, d_ in enumerate(data) if d_]
    if keep:
        a.boxplot([data[i] for i in keep])
        a.set_xticks(range(1, len(keep) + 1), [acts[i] for i in keep], rotation=20)
    a.axhspan(*PLAUSIBLE, color="tab:green", alpha=0.08, label="plausible walking range")
    a.set_ylabel("path speed from Doppler spectrum (m/s)")
    a.set_title("B'. Speed from the Doppler spectrum (clear-motion windows)")
    a.legend(fontsize=8)

    a = ax[0, 1]
    bins = np.logspace(-2, 4, 50)
    a.hist([r["detect_ratio"] for r in rows if r["activity"] == "walk"], bins=bins, alpha=0.6, label="walking vs still")
    if null:
        a.hist(null, bins=bins, alpha=0.6, label="still vs still (nobody moving)")
    a.axvline(thr, color="k", ls=":", lw=1, label=f"threshold {thr:.1f}")
    a.set_xscale("log")
    a.set_xlabel("excess Doppler power / still power (2-100 Hz)")
    a.set_ylabel("windows")
    a.set_title("Is there clear motion in the Doppler band?")
    a.legend(fontsize=8)

    a = ax[1, 0]
    x = np.arange(len(acts))
    a.bar(x - 0.2, [100 * np.nanmedian([r["share_phase_diff"] for r in rows if r["activity"] == k]) for k in acts],
          0.4, label="phase difference (Hermite input)")
    a.bar(x + 0.2, [100 * np.nanmedian([r["share_phase"] for r in rows if r["activity"] == k]) for k in acts],
          0.4, label="phase (Exp 5 original)")
    a.set_xticks(x, acts, rotation=20)
    a.set_ylabel("% of motion power inside Hermite band")
    a.set_title("C'. Descriptive only (not a test)")
    a.legend(fontsize=8)

    a = ax[1, 1]
    for k in acts:
        g = [r for r in rows if r["activity"] == k]
        a.scatter([r["slow_rise_amp"] for r in g], [r["slow_rise_phase"] for r in g], s=8, alpha=0.5, label=k)
    a.set_xscale("log"); a.set_yscale("log")
    a.axvline(1, color="k", lw=0.5); a.axhline(1, color="k", lw=0.5)
    a.set_xlabel("slow-band rise in amplitude (walking/still)")
    a.set_ylabel("slow-band rise in phase")
    a.set_title("D. Slow changes: amplitude vs phase")
    a.legend(fontsize=7, markerscale=2)
    fig.savefig(out_png, dpi=140)
    print(f"wrote {out_png}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+")
    ap.add_argument("--pair", nargs=2, default=["tx1rx1", "tx1rx2"])
    ap.add_argument("--win", type=float, default=2.0)
    ap.add_argument("--hop", type=float, default=1.0)
    args = ap.parse_args()
    Path("results").mkdir(exist_ok=True)
    Path("figures").mkdir(exist_ok=True)
    rows, null = [], []
    for f in args.files:
        r, n = analyse_file(f, args.pair, args.win, args.hop)
        rows += r
        null += n
    if not rows:
        print("no activity windows analysed")
        return
    with open("results/exp5b_windows.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    thr = summarise(rows, null, "results/exp5b_summary.txt")
    figure(rows, null, thr, "figures/exp5b_diagnostics.png")


if __name__ == "__main__":
    main()
