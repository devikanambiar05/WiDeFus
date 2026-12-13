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
  * two versions: raw amplitude, and amplitude normalised per packet (guards against the NIC's
    automatic gain control making the channel look more dynamic than it is)
  * noise floor: the same estimator on two halves of a still period (should be close to 0)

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
from core.dynamic_ratio import dynamic_static_ratio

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


def analyse_file(path, links, win_s, hop_s, min_idle_s, fs_override=None, ref=None):
    print(f"\n=== {path}")
    d = load_operanet(path, links=links)
    fs, how = (fs_override, "given") if fs_override else estimate_sampling_rate(d["timestamp_raw"])
    print(f"  sampling rate: {fs:.1f} packets/s ({how})")

    N, L, S = d["csi"].shape
    A = np.abs(d["csi"]).reshape(N, L * S).astype(np.float32)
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

    rows, floor = [], []
    person = d["person_id"][0] if d["person_id"] is not None else ""
    room = d["room_no"][0] if d["room_no"] is not None else ""

    # noise floor: estimator on two halves of the same still period
    for s, e, _ in idle_runs:
        if e - s >= 2 * int(fs):
            m = (s + e) // 2
            a, b = np.arange(s, m), np.arange(m, e)
            a, b = a[valid[a]], b[valid[b]]
            if len(a) > 100 and len(b) > 100:
                floor.append(dynamic_static_ratio(A[b], A[a]))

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
        starts = list(range(s, max(s + 1, e - win + 1), hop)) if e - s >= win else [s]
        for w0 in starts:
            idx = np.arange(w0, min(w0 + win, e))
            idx = idx[valid[idx]]
            if len(idx) < 100:
                continue
            r_ch = dynamic_static_ratio(A[idx], R, per_channel=True).reshape(L, S)
            r_norm = dynamic_static_ratio(An[idx], Rn)
            row = dict(file=Path(path).name, room=room, person=person, activity=lab,
                       start_s=round(w0 / fs, 3), dur_s=round(len(idx) / fs, 3),
                       ref_gap_s=round(gap, 1),
                       r_raw=float(np.median(r_ch)), r_norm=float(r_norm))
            for li, ln in enumerate(d["link_names"]):
                row[f"r_{ln}"] = float(np.median(r_ch[li]))
            rows.append(row)
    print(f"  analysed windows: {len(rows)}; noise-floor checks: {len(floor)}")
    return rows, floor


def summarise(rows, floor, out_txt):
    lines = []
    def q(v):
        v = np.asarray(v)
        return np.percentile(v, 25), np.median(v), np.percentile(v, 75)

    lines.append("=== moving/static ratio on REAL data (median [IQR]); fraction of windows >= 1 ===")
    lines.append("    (WiDeFus' assumption needs ~1 or more; our simulation fails it below ~0.5)")
    lines.append("    raw = main estimate (validated on mock data, reads slightly HIGH = in the paper's favour)")
    lines.append("    normalised = lower bound (removes gain-control jumps, but also reads ~35-50% low)")
    groups = defaultdict(list)
    for r in rows:
        groups[(r["file"], r["activity"])].append(r)
    groups[("ALL", "all activities")] = rows
    lines.append(f"{'file / activity':<44}{'n':>5}{'raw ratio':>24}{'>=1':>6}{'normalised':>24}{'>=1':>6}")
    for k in sorted(groups, key=lambda x: (x[0] == "ALL", x)):
        g = groups[k]
        raw = [x["r_raw"] for x in g]
        nor = [x["r_norm"] for x in g]
        a, b = q(raw), q(nor)
        lines.append(f"{k[0] + ' / ' + str(k[1]):<44}{len(g):>5}"
                     f"{a[1]:>10.3f} [{a[0]:.3f},{a[2]:.3f}]"
                     f"{np.mean(np.array(raw) >= 1):>6.2f}"
                     f"{b[1]:>10.3f} [{b[0]:.3f},{b[2]:.3f}]"
                     f"{np.mean(np.array(nor) >= 1):>6.2f}")
    if floor:
        lines.append(f"\nnoise floor (still vs still): median {np.median(floor):.3f}, "
                     f"max {np.max(floor):.3f}  (activity ratios should sit clearly above this)")
    link_keys = [k for k in rows[0] if k.startswith("r_tx")] if rows else []
    if link_keys:
        lines.append("\nper tx-rx link (median raw ratio over all windows):")
        lines.append("  " + "  ".join(f"{k[2:]}={np.median([r[k] for r in rows]):.3f}" for k in link_keys))
    text = "\n".join(lines)
    Path(out_txt).write_text(text + "\n")
    print("\n" + text)


def figure(rows, out_png):
    raw = np.array([r["r_raw"] for r in rows])
    nor = np.array([r["r_norm"] for r in rows])
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.5), constrained_layout=True)
    bins = np.logspace(-2.5, 1, 50)
    ax[0].hist(raw, bins=bins, alpha=0.6, label="raw amplitude")
    ax[0].hist(nor, bins=bins, alpha=0.6, label="per-packet normalised")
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
        lo, med, hi = np.percentile(raw, [25, 50, 75])
        ax[1].axvspan(lo, hi, color="tab:red", alpha=0.15, label="real data, IQR (raw)")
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


def main():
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
    args = ap.parse_args()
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
