"""
Noise profile of real OPERAnet CSI, for Devika's simulator v2 (hand-off H1).

Every number comes from periods with nobody moving: empty-room recordings ('background') and
the still periods ('noactivity') inside activity recordings. The one exception is the
moving/static ratio, which compares activity windows with the nearest still period (as in Exp 4).

What is measured (all per 2 s window unless stated, antenna pair tx1rx1 / tx1rx2):

  amp_white_rel     packet-to-packet amplitude noise / mean amplitude, from std(diff(A)) / sqrt(2).
                    Using differences ignores slow drift. snr_db = -20 log10(amp_white_rel).
  phase_white_rad   packet-to-packet phase noise of the two-antenna product P = H1 conj(H2),
                    circular std of the phase step / sqrt(2). Per-packet offsets cancel in P.
  amp_drift_rel     slow amplitude wander inside the window: std of 0.25 s block means / mean.
  phase_drift_rad   slow phase wander of P inside the window: std of 0.25 s block means (rad).
  gain jumps        sudden steps of the overall level (all subcarriers together): the median of the
                    0.1 s after a point minus the 0.1 s before it, in dB, counted when the step
                    is above max(1 dB, 6 x the usual level noise). Reported as events per minute
                    of still time, and the step sizes.
  bursts            packets where at least half the subcarriers sit more than 6 robust sigmas from
                    the window median. Reported as events per minute, length in ms, and size
                    (median relative deviation during the burst).
  packet timing     packet rate, and gaps of more than 10 ms in the timestamps (lost packets),
                    as events per minute and gap length. Timestamps have 1 ms resolution.
  ratio             moving/static amplitude ratio of 2 s activity windows (Exp 4 estimator,
                    raw version), per activity.

Held-out data stays out: do not pass person Five (exp033, exp061) or Seven (exp057).

Run from phase_model_study/:
    python -m experiments.noise_profile data/wificsi1_exp001.mat data/wificsi1_exp019.mat \\
        data/wificsi1_exp055.mat data/wificsi1_exp018.mat ...
Outputs: results/noise_profile.json, results/noise_profile_windows.csv,
         results/noise_profile_ratio_windows.csv
"""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from core.operanet_loader import load_operanet, estimate_sampling_rate
from experiments.exp4_real_ratio import label_runs, IDLE_LABELS, analyse_file as ratio_windows

WIN_S = 2.0
TRIM_S = 0.5          # skip the edges of each still period (label boundaries are not exact)
BLOCK_S = 0.25        # block length for the slow-drift measures
JUMP_SIDE_S = 0.1     # median level over this long before and after a candidate step
BURST_Z = 6.0
GAP_S = 0.010
# Empty-room recordings have no room column. Rooms from the OPERAnet paper (exp001-054 room 1, exp055-061 room 2).
BACKGROUND_ROOM = {"wificsi1_exp001.mat": "1", "wificsi1_exp019.mat": "1", "wificsi1_exp055.mat": "2"}


def circ_std(x, axis=0):
    R = np.abs(np.mean(np.exp(1j * x), axis=axis))
    return np.sqrt(-2.0 * np.log(np.clip(R, 1e-12, 1.0)))


def window_measures(H1, H2, fs):
    """H1, H2: (n, S) complex CSI of one still window."""
    A = np.abs(H1).astype(np.float64)
    mA = A.mean(axis=0)
    amp_white = np.median(np.std(np.diff(A, axis=0), axis=0) / np.sqrt(2) / mA)

    P = H1 * np.conj(H2)
    step = np.angle(P[1:] * np.conj(P[:-1]))
    phase_white = np.median(circ_std(step, axis=0) / np.sqrt(2))

    b = max(int(BLOCK_S * fs), 2)
    nb = len(A) // b
    Ab = A[: nb * b].reshape(nb, b, -1).mean(axis=1)
    amp_drift = np.median(Ab.std(axis=0) / mA)
    ph = np.unwrap(np.angle(P), axis=0)
    phb = ph[: nb * b].reshape(nb, b, -1).mean(axis=1)
    phase_drift = np.median(phb.std(axis=0))

    med = np.median(A, axis=0)
    mad = 1.4826 * np.median(np.abs(A - med), axis=0)
    z = np.abs(A - med) / np.maximum(mad, 1e-12)
    bad = (z > BURST_Z).mean(axis=1) >= 0.5
    bursts = []
    if bad.any():
        edges = np.flatnonzero(np.diff(np.r_[0, bad.astype(int), 0]))
        for s, e in zip(edges[::2], edges[1::2]):
            size = float(np.median(np.abs(A[s:e] - med) / np.maximum(med, 1e-12)))
            bursts.append(((e - s) / fs * 1e3, size))
    return dict(amp_white_rel=float(amp_white), phase_white_rad=float(phase_white),
                amp_drift_rel=float(amp_drift), phase_drift_rad=float(phase_drift)), bursts


def gain_jumps(H1, fs):
    """Sudden steps of the overall level over one still run. Returns step sizes in dB."""
    g = 20 * np.log10(np.maximum(np.abs(H1).mean(axis=1), 1e-12))
    b = max(int(0.05 * fs), 1)
    nb = len(g) // b
    if nb < 8:
        return []
    gb = np.median(g[: nb * b].reshape(nb, b), axis=1)
    k = max(int(JUMP_SIDE_S / 0.05), 1)
    sigma = 1.4826 * np.median(np.abs(np.diff(gb) - np.median(np.diff(gb))))
    thr = max(1.0, 6 * sigma)
    steps = np.array([np.median(gb[i:i + k]) - np.median(gb[i - k:i]) for i in range(k, nb - k + 1)])
    out, i = [], 0
    while i < len(steps):
        if abs(steps[i]) > thr:
            j = min(i + 2 * k, len(steps))
            peak = steps[i:j][np.argmax(np.abs(steps[i:j]))]
            out.append(float(peak))
            i = j
        else:
            i += 1
    return out


def clock_seconds(ts):
    t = np.empty(len(ts))
    for i, s in enumerate(ts):
        hh, mm, ss = str(s).strip().split(":")[-3:]
        t[i] = int(hh) * 3600 + int(mm) * 60 + float(ss)
    return t


def analyse(path, pair):
    print(f"\n=== {path}", flush=True)
    d = load_operanet(path, links=pair, verbose=False)
    fs, how = estimate_sampling_rate(d["timestamp_raw"])
    H = d["csi"]
    valid = np.empty(len(H), dtype=bool)
    for c in range(0, len(H), 200_000):            # in chunks, to keep memory low on 2 GB files
        h = H[c:c + 200_000]
        valid[c:c + 200_000] = np.isfinite(h).all(axis=(1, 2)) & (np.abs(h).sum(axis=(1, 2)) > 0)
    runs = label_runs(d["activity"])
    win, trim = int(WIN_S * fs), int(TRIM_S * fs)
    person = d["person_id"][0] if d["person_id"] is not None else "none (empty room)"
    room = d["room_no"][0] if d["room_no"] is not None else BACKGROUND_ROOM.get(Path(path).name, "")
    print(f"  {fs:.0f} packets/s ({how}), person {person}, room {room or '?'}", flush=True)

    rows, bursts, jumps, still_s = [], [], [], 0.0
    for s, e, lab in runs:
        if lab not in IDLE_LABELS or e - s < win + 2 * trim:
            continue
        s, e = s + trim, e - trim
        idx = np.arange(s, e)
        idx = idx[valid[idx]]
        still_s += len(idx) / fs
        jumps += gain_jumps(H[idx, 0], fs)
        for w0 in range(0, len(idx) - win + 1, win):
            w = idx[w0:w0 + win]
            m, b = window_measures(H[w, 0], H[w, 1], fs)
            m.update(file=Path(path).name, person=person, room=room, label=lab,
                     start_s=round(w[0] / fs, 2), n_bursts=len(b))
            rows.append(m)
            bursts += b

    timing = {}
    if d["timestamp_raw"] is not None:
        try:
            t = clock_seconds(d["timestamp_raw"])
            gaps = np.diff(t)
            gaps = gaps[(gaps > GAP_S) & (gaps < 60)]
            span_min = (t[-1] - t[0]) / 60
            timing = dict(packets_per_s=float(fs), gaps_per_min=float(len(gaps) / max(span_min, 1e-9)),
                          gap_ms_median=float(np.median(gaps) * 1e3) if len(gaps) else 0.0,
                          gap_ms_p90=float(np.percentile(gaps, 90) * 1e3) if len(gaps) else 0.0)
        except Exception as ex:   # unusual timestamp format: report and carry on
            timing = dict(packets_per_s=float(fs), note=f"timestamps not parsed: {ex}")
    del d, H

    print(f"  still time used: {still_s:.0f} s, windows: {len(rows)}, bursts: {len(bursts)}, "
          f"gain jumps: {len(jumps)}", flush=True)
    return dict(rows=rows, bursts=bursts, jumps=jumps, still_s=still_s, timing=timing,
                person=person, room=room)


def spread(x):
    x = np.asarray([v for v in x if np.isfinite(v)], dtype=float)
    if len(x) == 0:
        return dict(n=0)
    return dict(n=int(len(x)), median=float(np.median(x)), p10=float(np.percentile(x, 10)),
                p90=float(np.percentile(x, 90)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+")
    ap.add_argument("--pair", nargs=2, default=["tx1rx1", "tx1rx2"])
    ap.add_argument("--no-ratio", action="store_true", help="skip the moving/static ratio part")
    args = ap.parse_args()

    held_out = {"wificsi1_exp033.mat", "wificsi1_exp061.mat", "wificsi1_exp057.mat"}
    bad = [f for f in args.files if Path(f).name in held_out]
    if bad:
        raise SystemExit(f"held-out recordings passed (persons Five and Seven): {bad}. Leave them out.")

    Path("results").mkdir(exist_ok=True)
    per_file, all_rows, all_bursts, all_jumps, still_total = {}, [], [], [], 0.0
    ratios = []
    for f in args.files:
        r = analyse(f, args.pair)
        all_rows += r["rows"]
        all_bursts += r["bursts"]
        all_jumps += r["jumps"]
        still_total += r["still_s"]
        per_file[Path(f).name] = dict(
            person=r["person"], room=r["room"], still_s=round(r["still_s"], 1), timing=r["timing"],
            amp_white_rel=spread([x["amp_white_rel"] for x in r["rows"]]),
            phase_white_rad=spread([x["phase_white_rad"] for x in r["rows"]]),
            gain_jumps_per_min=len(r["jumps"]) / max(r["still_s"] / 60, 1e-9),
            bursts_per_min=len(r["bursts"]) / max(r["still_s"] / 60, 1e-9))
        if not args.no_ratio and r["person"] != "none (empty room)":
            win_rows, _ = ratio_windows(f, args.pair, WIN_S, 1.0, 1.0)
            ratios += win_rows

    still_min = max(still_total / 60, 1e-9)
    amp_white = [x["amp_white_rel"] for x in all_rows]
    empty = [x for x in all_rows if x["person"].startswith("none")]
    still_person = [x for x in all_rows if not x["person"].startswith("none")]

    def group(rows):
        return {k: spread([x[k] for x in rows]) for k in
                ("amp_white_rel", "phase_white_rad", "amp_drift_rel", "phase_drift_rad")}
    profile = dict(
        source=dict(files=[Path(f).name for f in args.files], antenna_pair=args.pair,
                    still_minutes=round(still_total / 60, 1), windows=len(all_rows),
                    note="still periods only; held-out persons Five and Seven excluded"),
        white_noise=dict(amp_rel=spread(amp_white),
                         snr_db=spread([-20 * np.log10(v) for v in amp_white if v > 0]),
                         conj_phase_rad=spread([x["phase_white_rad"] for x in all_rows])),
        slow_drift=dict(window_s=WIN_S, block_s=BLOCK_S,
                        amp_rel=spread([x["amp_drift_rel"] for x in all_rows]),
                        conj_phase_rad=spread([x["phase_drift_rad"] for x in all_rows])),
        gain_jumps=dict(per_min=len(all_jumps) / still_min, size_db=spread(np.abs(all_jumps)),
                        threshold="max(1 dB, 6 x level noise)"),
        bursts=dict(per_min=len(all_bursts) / still_min,
                    length_ms=spread([b[0] for b in all_bursts]),
                    size_rel=spread([b[1] for b in all_bursts])),
        by_condition=dict(
            empty_room=group(empty),
            person_still=group(still_person),
            note="empty room = receiver noise only; person still = adds breathing and small "
                 "body movements. A simulator should use empty_room as its noise floor and "
                 "person_still for the extra slow wander while the person is not moving."),
        packet_timing={k: v["timing"] for k, v in per_file.items()},
        per_file=per_file,
    )
    if ratios:
        acts = sorted({r["activity"] for r in ratios})
        rr = np.array([r["r_raw"] for r in ratios])
        profile["moving_static_ratio"] = dict(
            all=spread(rr), max=float(rr.max()), share_at_least_1=float((rr >= 1).mean()),
            windows_at_least_1=int((rr >= 1).sum()),
            by_activity={a: spread([r["r_raw"] for r in ratios if r["activity"] == a]) for a in acts},
            note="Exp 4 raw estimator, 2 s windows vs nearest still period")

    with open("results/noise_profile.json", "w") as fh:
        json.dump(profile, fh, indent=2)
    if ratios:
        with open("results/noise_profile_ratio_windows.csv", "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(ratios[0].keys()))
            w.writeheader()
            w.writerows(ratios)
    if all_rows:
        with open("results/noise_profile_windows.csv", "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(all_rows[0].keys()))
            w.writeheader()
            w.writerows(all_rows)

    p = profile
    print("\n==== noise profile (still periods) ====")
    print(f"still time: {p['source']['still_minutes']} min, windows: {p['source']['windows']}")
    for name, s in [("amp white noise (rel)", p["white_noise"]["amp_rel"]),
                    ("SNR (dB)", p["white_noise"]["snr_db"]),
                    ("conj phase white noise (rad)", p["white_noise"]["conj_phase_rad"]),
                    ("amp slow drift (rel)", p["slow_drift"]["amp_rel"]),
                    ("conj phase slow drift (rad)", p["slow_drift"]["conj_phase_rad"])]:
        if s.get("n"):
            print(f"  {name:30s} median {s['median']:.4g}  (p10 {s['p10']:.4g}, p90 {s['p90']:.4g})")
    for cond in ("empty_room", "person_still"):
        g = p["by_condition"][cond]
        if g["amp_white_rel"].get("n"):
            print(f"  [{cond}] amp white {g['amp_white_rel']['median']:.4g}, conj phase white "
                  f"{g['phase_white_rad']['median']:.4g} rad, amp drift {g['amp_drift_rel']['median']:.4g}, "
                  f"conj phase drift {g['phase_drift_rad']['median']:.4g} rad")
    print(f"  gain jumps: {p['gain_jumps']['per_min']:.2f} per min, size {p['gain_jumps']['size_db']}")
    print(f"  bursts: {p['bursts']['per_min']:.2f} per min, length ms {p['bursts']['length_ms']}")
    if ratios:
        s = p["moving_static_ratio"]["all"]
        print(f"  moving/static ratio: median {s['median']:.3f} (p10 {s['p10']:.3f}, p90 {s['p90']:.3f}), "
              f"n={s['n']}, max {p['moving_static_ratio']['max']:.3f}, "
              f"windows >= 1: {p['moving_static_ratio']['windows_at_least_1']}")
    print("written: results/noise_profile.json, results/noise_profile_windows.csv, results/noise_profile_ratio_windows.csv")


if __name__ == "__main__":
    main()
