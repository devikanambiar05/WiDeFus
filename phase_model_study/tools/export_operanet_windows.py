"""
Cut OPERAnet recordings into 2 s window files for the benchmark (task K4, Contract v1).

Each window keeps the RAW packets of one antenna pair (tx1rx1, tx1rx2) plus a time for every
packet. Nothing is resampled here: resampling has to happen inside the pipeline, after the
per-packet step (see benchmark/pipelines.py), or the per-packet phase errors stop cancelling.

Packet times. OPERAnet timestamps only have 1 ms resolution, so at about 1550 packets/s several
packets share one stamp. Within a stretch with no lost packets the card sends at a steady rate,
so each stretch gets a straight-line fit of stamp against packet number. A stamp jump of more than
5 ms starts a new stretch (lost packets), so gaps are kept, not smeared.

Window file fields (Contract v1, real-data version):
    csi           complex64 (T, 30, 2)   raw packets, antennas rx1 and rx2 of tx1
    t             float64 (T,)            packet times in seconds from the window start
    fs            float                   average packet rate of the window (not a uniform grid)
    label         activity, or 'background' for empty-room recordings
    environment_id  room ('room1', 'room2')
    window_id, split, is_real (True), still_flag
    meta_json     person, room, recording, start time, packet count, gaps, antenna pair
No targets: real data is scored by the classifier and the motion-band proxy, not NMSE.

Splits, from the ranking rule: persons One, Two, Three, Six and empty rooms -> 'dev';
person Five -> 'heldout_final'; Seven -> 'heldout_extra'. Held-out recordings are only
exported with --include-heldout.

Run from phase_model_study/:
    python -m tools.export_operanet_windows data/wificsi1_exp0{01,19,55,18,29,30,31,32,56,58,59,60}.mat \\
        --out ~/research/data/operanet_windows --dry-run      # count windows and disk space first
    (same without --dry-run to write them)
Writes <out>/<recording>/<window_id>.npz and <out>/manifest.csv (column 'path' relative to <out>).
"""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from core.operanet_loader import load_operanet
from experiments.exp4_real_ratio import label_runs, IDLE_LABELS

PAIR = ["tx1rx1", "tx1rx2"]
WIN_S, TRIM_S = 2.0, 0.5
GAP_S = 0.005
HELD_OUT = {"Five": "heldout_final", "Seven": "heldout_extra"}
BACKGROUND_ROOM = {"exp_001": "1", "exp_019": "1", "exp_055": "2"}


def clock_seconds(ts):
    t = np.empty(len(ts))
    for i, s in enumerate(ts):
        hh, mm, ss = str(s).strip().split(":")[-3:]
        t[i] = int(hh) * 3600 + int(mm) * 60 + float(ss)
    return t


def packet_times(stamps):
    """1 ms stamps -> smooth packet times. Straight-line fit per stretch between gaps > GAP_S."""
    stamps = np.asarray(stamps, dtype=float)
    stamps = stamps - stamps[0]
    if np.any(np.diff(stamps) < -1.0):            # clock went backwards (e.g. midnight): give up
        raise ValueError("timestamps go backwards")
    cuts = np.flatnonzero(np.diff(stamps) > GAP_S) + 1
    t = np.empty_like(stamps)
    for s, e in zip(np.r_[0, cuts], np.r_[cuts, len(stamps)]):
        idx = np.arange(e - s)
        if e - s >= 3:
            b, a = np.polyfit(idx, stamps[s:e], 1)
            t[s:e] = a + b * idx
        else:
            t[s:e] = stamps[s:e]
    # keep strictly increasing (a fit can touch the next stretch's first stamp)
    for i in range(1, len(t)):
        if t[i] <= t[i - 1]:
            t[i] = t[i - 1] + 1e-6
    return t - t[0], len(cuts)


def windows_of(rec, win_s=WIN_S, hop_s=WIN_S, trim_s=TRIM_S):
    """Yield (start_row, end_row, label) for whole windows inside single-label runs."""
    t_all = rec["t_all"]
    for s, e, lab in label_runs(rec["activity"]):
        t0, t1 = t_all[s] + trim_s, t_all[e - 1] - trim_s
        w0 = t0
        while w0 + win_s <= t1:
            a = int(np.searchsorted(t_all, w0))
            b = int(np.searchsorted(t_all, w0 + win_s))
            yield a, b, lab
            w0 += hop_s


def load_recording(path):
    d = load_operanet(path, links=PAIR, verbose=False)
    exp = str(d["exp_no"][0]) if d["exp_no"] is not None else Path(path).stem
    person = str(d["person_id"][0]) if d["person_id"] is not None else "none"
    room = str(d["room_no"][0]) if d["room_no"] is not None else BACKGROUND_ROOM.get(exp, "")
    stamps = clock_seconds(d["timestamp_raw"])
    t_all, n_gaps = packet_times(stamps)
    csi = np.transpose(d["csi"], (0, 2, 1))       # (N, links, 30) -> (N, 30, 2 antennas)
    return dict(csi=csi, activity=np.asarray(d["activity"], dtype=object), t_all=t_all,
                exp=exp, person=person, room=room, n_gaps=n_gaps, name=Path(path).stem)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+")
    ap.add_argument("--out", required=True)
    ap.add_argument("--hop", type=float, default=WIN_S, help="seconds between window starts")
    ap.add_argument("--include-heldout", action="store_true")
    ap.add_argument("--dry-run", action="store_true", help="count windows and size, write nothing")
    args = ap.parse_args()

    out = Path(args.out).expanduser()
    manifest, total_bytes = [], 0
    for f in args.files:
        rec = load_recording(f)
        split = HELD_OUT.get(rec["person"], "dev")
        if split != "dev" and not args.include_heldout:
            print(f"{rec['name']}: person {rec['person']} is held out, skipped (use --include-heldout)")
            continue
        fs_rec = (len(rec["t_all"]) - 1) / rec["t_all"][-1]
        kept = skipped = 0
        for a, b, lab in windows_of(rec, hop_s=args.hop):
            csi = rec["csi"][a:b]
            t = rec["t_all"][a:b]
            span = t[-1] - t[0] if b - a > 1 else 0.0
            ok_csi = np.isfinite(csi).all() and (np.abs(csi).sum(axis=(1, 2)) > 0).all()
            max_gap = float(np.max(np.diff(t))) if b - a > 1 else np.inf
            if not ok_csi or b - a < 0.8 * WIN_S * fs_rec or max_gap > 0.05 or span < 0.95 * WIN_S:
                skipped += 1
                continue
            wid = f"{rec['exp']}_{t[0] + rec['t_all'][0]:08.2f}s"
            rel = Path(rec["name"]) / f"{wid}.npz"
            fs_win = (b - a - 1) / span
            meta = dict(person=rec["person"], room=rec["room"], recording=rec["name"],
                        start_s=round(float(t[0]), 3), n_packets=int(b - a), max_gap_ms=round(max_gap * 1e3, 2),
                        antenna_pair=PAIR, mode="real", snr_db="", offset_model="real", ratio="", seed="")
            row = dict(path=str(rel), split=split, recording=rec["name"], person=rec["person"],
                       room=rec["room"], label=lab, still_flag=lab in IDLE_LABELS,
                       start_s=round(float(t[0]), 3), n_packets=int(b - a), fs=round(fs_win, 1))
            total_bytes += csi.nbytes + t.nbytes
            kept += 1
            manifest.append(row)
            if not args.dry_run:
                (out / rec["name"]).mkdir(parents=True, exist_ok=True)
                np.savez(out / rel, csi=csi.astype(np.complex64), t=(t - t[0]).astype(np.float64),
                         fs=fs_win, label=lab, environment_id=f"room{rec['room']}", window_id=wid,
                         split=split, is_real=True, still_flag=lab in IDLE_LABELS,
                         meta_json=json.dumps(meta))
        print(f"{rec['name']}: person {rec['person']}, room {rec['room']}, {fs_rec:.0f} packets/s, "
              f"{rec['n_gaps']} gaps > {GAP_S * 1e3:.0f} ms, windows kept {kept}, skipped {skipped}", flush=True)
        del rec

    labels = {}
    for r in manifest:
        labels[r["label"]] = labels.get(r["label"], 0) + 1
    print(f"\nwindows: {len(manifest)}  by label: {labels}")
    print(f"size on disk: about {total_bytes / 1e9:.2f} GB")
    if args.dry_run:
        print("dry run: nothing written")
        return
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "manifest.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(manifest[0].keys()))
        w.writeheader()
        w.writerows(manifest)
    print(f"written: {out}/manifest.csv and {len(manifest)} window files")


if __name__ == "__main__":
    main()
