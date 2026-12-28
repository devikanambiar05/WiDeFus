"""
Experiment 4 (real data, OPERAnet): how strong is the moving part of the channel compared with
the static part?

Experiment 2 shows that the WiDeFus additive-phase assumption only holds when
(moving part) / (static part) is above about 1. This script measures that ratio on real
Intel 5300 CSI. It is the main real-data test.

Method (amplitude only, so per-packet phase offsets have no effect):
  * split each recording into runs with the same activity label
  * reference = nearest 'noactivity' or 'background' run (person still) in the same recording
  * every 2 s window of an activity run gives one ratio estimate (core/dynamic_ratio.py)
  * noise widens the amplitude swing, so a noise level is subtracted. A person who is "still" can
    move a little, and subtracting that wipes out real motion. So the noise level comes from the calm
    still periods of the recording (25th percentile over all of them), not from the nearest one
  * five versions:
      main         gain flicker taken out (remove_fast_gain), calm noise level subtracted
      upper        as main, but no noise subtracted at all: cannot give false zeros, reads high
      normalised   as main, but every packet divided by its whole level: no gain effect of any kind,
                   but it also takes out a part of the person, so it is a lower bound
      nearest      gain flicker taken out, spread of the nearest still period subtracted
      raw          amplitude as recorded, spread of the nearest still period subtracted (the first
                   version of this experiment)
  * still person: the same estimator on two halves of a still period
  * antenna phase check: with the person in the room during the reference, a ratio above 1 can read
    below 1, so the count of windows >= 1 proves nothing alone. The phase between two receive
    antennas tells which part is stronger (core/dynamic_ratio.py, antenna_phase_check)
Checked against known truth in experiments/check_ratio_estimator.py.

Run from phase_model_study/:
    python -m experiments.exp4_real_ratio data/wificsi1_exp002.mat data/wificsi1_exp003.mat
Options: --links tx1rx1 tx1rx2 ...  (default: all 9)  --win 2.0  --hop 1.0
         --ref background.mat       (only for recordings without 'noactivity' periods)
Outputs: results/exp4_real_ratio_windows.csv, results/exp4_real_ratio_summary.txt,
         figures/exp4_real_ratio.png
"""

import argparse
import csv
from collections import defaultdict
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from core.operanet_loader import load_operanet, estimate_sampling_rate
from core.dynamic_ratio import antenna_phase_check, calm_spread, dynamic_static_ratio, relative_spread, remove_fast_gain

IDLE_LABELS = {"noactivity", "background"}


def label_runs(labels):
    """Contiguous runs of identical labels -> list of (start, end_exclusive, label)."""
    labels = np.asarray(labels, dtype=object)
    change = np.flatnonzero(labels[1:] != labels[:-1]) + 1
    starts = np.r_[0, change]
    ends = np.r_[change, len(labels)]
    return [(int(s), int(e), labels[s]) for s, e in zip(starts, ends)]


def per_packet_normalise(A):
    """Divide each packet by its RMS amplitude (memory-light: no float64 copy of A)."""
    p = np.sqrt(np.einsum("ij,ij->i", A, A) / A.shape[1]).astype(np.float32)
    return A / np.maximum(p, 1e-12)[:, None]


def load_reference(path, links):
    """Amplitude of a background / empty-room recording, used only if a file has no still period."""
    d = load_operanet(path, links=links, verbose=False)
    N, L, S = d["csi"].shape
    A = np.abs(d["csi"]).reshape(N, L * S).astype(np.float32)
    valid = np.isfinite(A).all(axis=1) & (A.sum(axis=1) > 0)
    return A[valid], d["link_names"]


def antenna_pair(link_names):
    """Indices of the first two links that share a transmitter, or None."""
    for i, a in enumerate(link_names):
        for j in range(i + 1, len(link_names)):
            if a.split("rx")[0] == link_names[j].split("rx")[0]:
                return i, j
    return None


def analyse_file(path, links, win_s, hop_s, min_idle_s, fs_override=None, ref=None):
    print(f"\n=== {path}")
    d = load_operanet(path, links=links)
    fs, how = (fs_override, "given") if fs_override else estimate_sampling_rate(d["timestamp_raw"])
    print(f"  sampling rate: {fs:.1f} packets/s ({how})")

    N, L, S = d["csi"].shape
    A = np.abs(d["csi"]).reshape(N, L * S).astype(np.float32)
    pair = antenna_pair(d["link_names"])
    P = d["csi"][:, pair[0]] * np.conj(d["csi"][:, pair[1]]) if pair else None
    del d["csi"]                                   # free ~1 GB before the next step
    valid = np.isfinite(A).all(axis=1) & (A.sum(axis=1) > 0)
    print(f"  invalid/empty packets dropped from windows: {int((~valid).sum())}")
    A[~valid] = 1.0
    An = per_packet_normalise(A)

    runs = label_runs(d["activity"])
    win, hop, min_idle = int(win_s * fs), int(hop_s * fs), int(min_idle_s * fs)
    idle_runs = [r for r in runs if r[2] in IDLE_LABELS and r[1] - r[0] >= min_idle]
    act_runs = [r for r in runs if r[2] not in IDLE_LABELS and r[2] is not None
                and r[1] - r[0] >= int(1.0 * fs)]
    print(f"  runs: {len(runs)} total, {len(idle_runs)} usable still periods, "
          f"{len(act_runs)} usable activity periods")
    ref_A = ref_An = None
    if not idle_runs:
        if ref is None:
            print("  WARNING: no still period >= min-idle seconds and no --ref recording: skipping file")
            print("     (re-run with --ref <background recording of the same room>, e.g. exp019)")
            return [], []
        if ref[1] != d["link_names"]:
            print("  WARNING: --ref recording has different links: skipping file")
            return [], []
        mid = len(ref[0]) // 2
        ref_A = ref[0][max(0, mid - win // 2): mid + win // 2]
        ref_An = per_packet_normalise(ref_A.copy())
        print(f"  no still period in this file -> using --ref background recording as reference")

    def idle_segment(run):
        s, e, _ = run
        if e - s > win:                      # central part of the still period
            mid = (s + e) // 2
            s, e = mid - win // 2, mid + win // 2
        idx = np.arange(s, e)
        return idx[valid[idx]]

    # how much the amplitude of a still person spreads, per still period; the calm ones give the noise level
    still, still_n = [], []
    for seg in ([idle_segment(r) for r in idle_runs] if idle_runs else [None]):
        E, En = (ref_A, ref_An) if seg is None else (A[seg], An[seg])
        if len(E) >= 100:
            still.append(relative_spread(remove_fast_gain(E, fs)))
            still_n.append(relative_spread(En))
    if not still:
        print("  WARNING: no still period with enough valid packets: skipping file")
        return [], []
    calm, calm_n = calm_spread(still), calm_spread(still_n)
    print(f"  amplitude spread of still periods: calm {np.median(calm):.3f}, "
          f"typical {np.median(still):.3f}, restless (p90) {np.median(np.percentile(still, 90, axis=0)):.3f}")

    rows, floor, phase_means = [], [], []
    person = d["person_id"][0] if d["person_id"] is not None else ""
    room = d["room_no"][0] if d["room_no"] is not None else ""

    # still person: estimator on two halves of the same still period
    for s, e, _ in idle_runs:
        if e - s >= 2 * int(fs):
            m = (s + e) // 2
            a, b = np.arange(s, m), np.arange(m, e)
            a, b = a[valid[a]], b[valid[b]]
            if len(a) > 100 and len(b) > 100:
                Fb, Fa = remove_fast_gain(A[b], fs), remove_fast_gain(A[a], fs)
                floor.append((dynamic_static_ratio(Fb, Fa, noise_rel=calm), dynamic_static_ratio(Fb, Fa)))

    for s, e, lab in act_runs:
        centre = (s + e) / 2
        if idle_runs:
            near = min(idle_runs, key=lambda r: abs((r[0] + r[1]) / 2 - centre))
            ref_idx = idle_segment(near)
            if len(ref_idx) < 100:
                continue
            R, Rn, gap = A[ref_idx], An[ref_idx], abs((near[0] + near[1]) / 2 - centre) / fs
        else:
            R, Rn, gap = ref_A, ref_An, float("nan")
        Rf = remove_fast_gain(R, fs)
        ref_spread = float(np.median(relative_spread(Rf) / np.maximum(calm, 1e-12)))
        starts = list(range(s, max(s + 1, e - win + 1), hop)) if e - s >= win else [s]
        for w0 in starts:
            idx = np.arange(w0, min(w0 + win, e))
            idx = idx[valid[idx]]
            if len(idx) < 100:
                continue
            Af = remove_fast_gain(A[idx], fs)
            r_fix = dynamic_static_ratio(Af, Rf, per_channel=True, noise_rel=calm).reshape(L, S)
            row = dict(file=Path(path).name, room=room, person=person, activity=lab,
                       start_s=round(w0 / fs, 3), dur_s=round(len(idx) / fs, 3),
                       ref_gap_s=round(gap, 1), ref_restless=round(ref_spread, 3),
                       r_main=float(np.median(r_fix)),
                       r_upper=dynamic_static_ratio(Af, Rf, noise_rel=0.0),
                       r_norm=dynamic_static_ratio(An[idx], Rn, noise_rel=calm_n),
                       r_nearest=dynamic_static_ratio(Af, Rf),
                       r_raw=dynamic_static_ratio(A[idx], R))
            for li, ln in enumerate(d["link_names"]):
                row[f"r_{ln}"] = float(np.median(r_fix[li]))
            rows.append(row)
            if pair:
                phase_means.append(P[idx].mean(axis=0))
    if phase_means:
        stability, dev = antenna_phase_check(phase_means)
        print(f"  antenna phase over the activity windows: stability {stability:.3f}")
        for row, x in zip(rows, dev):
            row.update(ant_stability=round(stability, 4), ant_dev_deg=round(float(x), 2))
    print(f"  analysed windows: {len(rows)}; still-person checks: {len(floor)}")
    return rows, floor


def summarise(rows, floor, out_txt):
    lines = []
    def q(v):
        v = np.asarray(v)
        return np.percentile(v, 25), np.median(v), np.percentile(v, 75)

    lines.append("=== moving/static ratio on REAL data (median [IQR]); fraction of windows >= 1 ===")
    lines.append("    (WiDeFus' assumption needs ~1 or more; our simulation fails it below ~0.5)")
    lines.append("    a true ratio above 1 can read 0.4 to 0.9 here, so see the antenna phase check below too")
    lines.append("    main = gain flicker taken out, noise level of the calm still periods subtracted;")
    lines.append("           reads about 10 to 30% HIGH = in the paper's favour")
    lines.append("    upper = as main, nothing subtracted: reads high, no false zeros")
    lines.append("    normalised = lower bound (no gain effect of any kind, but also takes out a part of the person)")
    groups = defaultdict(list)
    for r in rows:
        groups[(r["file"], r["activity"])].append(r)
        groups[("ALL", r["activity"])].append(r)
    groups[("ALL", "all activities")] = rows
    keys, names = ("r_main", "r_upper", "r_norm"), ("main", "upper", "normalised")
    lines.append(f"{'file / activity':<36}{'n':>6}" + "".join(f"{k:>24}{'>=1':>7}" for k in names))
    for k in sorted(groups, key=lambda x: (x[0] == "ALL", x[1] == "all activities", x)):
        g = groups[k]
        cells = ""
        for key in keys:
            v = np.array([x[key] for x in g])
            lo, med, hi = q(v)
            cells += f"{f'{med:.3f} [{lo:.3f},{hi:.3f}]':>24}{np.mean(v >= 1):>7.4f}"
        lines.append(f"{k[0] + ' / ' + str(k[1]):<36}{len(g):>6}{cells}")
    lines.append("\nall windows:")
    for key, name in zip(keys + ("r_nearest", "r_raw"), names + ("nearest", "raw")):
        v = np.array([r[key] for r in rows])
        p10, med, p90, p99 = np.percentile(v, [10, 50, 90, 99])
        lines.append(f"  {name:<11} p10 {p10:.3f}  median {med:.3f}  p90 {p90:.3f}  p99 {p99:.3f}  max {v.max():.3f}  "
                     f"windows >= 1: {int((v >= 1).sum())} of {len(v)}  windows at 0: {np.mean(v == 0):.1%}")
    lines.append("  (nearest, raw = the spread of the nearest still period subtracted; raw also keeps the flicker)")
    rest = np.array([r["ref_restless"] for r in rows])
    main_r, near_r = (np.array([r[k] for r in rows]) for k in ("r_main", "r_nearest"))
    lines.append("\nis the nearest still period restless? (its spread / the calm spread of the recording)")
    for name, m in (("nearest reads 0", near_r == 0), ("nearest reads above 0", near_r > 0)):
        if m.any():
            lines.append(f"  windows where {name:<22} n {int(m.sum()):>5}  restless {np.median(rest[m]):.2f}x  "
                         f"main median {np.median(main_r[m]):.3f}  main at 0: {np.mean(main_r[m] == 0):.1%}")
    if floor:
        f = np.array(floor)
        lines.append(f"\nstill person (two halves of a still period): main median {np.median(f[:, 0]):.3f}, "
                     f"p90 {np.percentile(f[:, 0], 90):.3f}; nearest median {np.median(f[:, 1]):.3f}, "
                     f"p90 {np.percentile(f[:, 1], 90):.3f}  (activity should sit clearly above)")
    if rows and "ant_dev_deg" in rows[0]:
        dev = np.array([r["ant_dev_deg"] for r in rows])
        lines.append("\nis the room or the person stronger? (phase between two antennas, independent of the ratio above)")
        lines.append("  stability per recording, 1 = fixed = room stronger:  " + "  ".join(
            f"{f.replace('wificsi1_', '').replace('.mat', '')}={[r['ant_stability'] for r in rows if r['file'] == f][0]:.3f}"
            for f in sorted({r["file"] for r in rows})))
        lines.append(f"  distance of a window from the recording's usual phase: median {np.median(dev):.1f} deg, "
                     f"p90 {np.percentile(dev, 90):.1f}, p99 {np.percentile(dev, 99):.1f}; "
                     f"more than 90 deg: {int((dev > 90).sum())} of {len(dev)} windows")
        lines.append("  (what these numbers mean for known ratios: results/check_ratio_estimator.txt)")
    link_keys = [k for k in rows[0] if k.startswith("r_tx")] if rows else []
    if link_keys:
        lines.append("\nper tx-rx link (median main ratio over all windows):")
        lines.append("  " + "  ".join(f"{k[2:]}={np.median([r[k] for r in rows]):.3f}" for k in link_keys))
    text = "\n".join(lines)
    Path(out_txt).write_text(text + "\n")
    print("\n" + text)


def figure(rows, out_png):
    main_r = np.array([r["r_main"] for r in rows])
    upper = np.array([r["r_upper"] for r in rows])
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.5), constrained_layout=True)
    bins = np.logspace(-2.5, 1, 50)
    ax[0].hist(main_r, bins=bins, alpha=0.6, label="main (flicker out, calm noise level subtracted)")
    ax[0].hist(upper, bins=bins, histtype="step", color="k", lw=1, label="upper (no noise subtracted)")
    ax[0].axvline(1.0, color="k", ls=":", lw=1)
    ax[0].set_xscale("log")
    ax[0].set_xlabel("moving / static ratio (estimated from |H|)")
    ax[0].set_ylabel("number of 2 s windows")
    ax[0].set_title("Real OPERAnet data")
    ax[0].legend()

    sim = Path("results/exp2_amplitude_ratio.csv")
    if sim.exists():
        rs = list(csv.DictReader(open(sim)))
        xs = sorted({float(r["true_ratio"]) for r in rs})
        amps = sorted({float(r["hp_amplitude"]) for r in rs})
        x = [np.mean([float(r["true_ratio"]) for r in rs if float(r["hp_amplitude"]) == a]) for a in amps]
        y = [np.mean([float(r["widefus_cos"]) for r in rs if float(r["hp_amplitude"]) == a]) for a in amps]
        yb = [np.mean([float(r["static_removed_cos"]) for r in rs if float(r["hp_amplitude"]) == a]) for a in amps]
        ax[1].semilogx(x, y, "o-", label="WiDeFus (simulation, Exp 2)")
        ax[1].semilogx(x, yb, "s--", label="static-removed baseline (simulation)")
        lo, med, hi = np.percentile(main_r, [25, 50, 75])
        ax[1].axvspan(lo, hi, color="tab:red", alpha=0.15, label="real data, IQR")
        ax[1].axvline(med, color="tab:red", lw=1.5, label=f"real data median = {med:.2f}")
        ax[1].axvline(1.0, color="k", ls=":", lw=1)
        ax[1].set_xlabel("moving / static ratio")
        ax[1].set_ylabel("cosine with true human-path phase")
        ax[1].set_ylim(-0.1, 1.05)
        ax[1].grid(alpha=0.3, which="both")
        ax[1].legend(fontsize=8)
        ax[1].set_title("Where real data sits on the simulated curve")
    else:
        ax[1].text(0.1, 0.5, "run experiments.exp2_amplitude_ratio first\nto draw the simulated curve")
    fig.savefig(out_png, dpi=140)
    print(f"wrote {out_png}")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+")
    ap.add_argument("--links", nargs="*", default=None)
    ap.add_argument("--win", type=float, default=2.0)
    ap.add_argument("--hop", type=float, default=1.0)
    ap.add_argument("--min-idle", type=float, default=1.0)
    ap.add_argument("--fs", type=float, default=None, help="override sampling rate")
    ap.add_argument("--ref", default=None,
                    help="background/empty-room recording of the same room (used only for files "
                         "without 'noactivity' periods)")
    args = ap.parse_args(argv)
    ref = load_reference(args.ref, args.links) if args.ref else None

    Path("results").mkdir(exist_ok=True)
    Path("figures").mkdir(exist_ok=True)
    rows, floor = [], []
    for f in args.files:
        r, fl = analyse_file(f, args.links, args.win, args.hop, args.min_idle, args.fs, ref)
        rows += r
        floor += fl
    if not rows:
        print("no windows analysed - check the label output above")
        return
    keys = list(rows[0].keys())
    with open("results/exp4_real_ratio_windows.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    summarise(rows, floor, "results/exp4_real_ratio_summary.txt")
    figure(rows, "figures/exp4_real_ratio.png")


if __name__ == "__main__":
    main()
