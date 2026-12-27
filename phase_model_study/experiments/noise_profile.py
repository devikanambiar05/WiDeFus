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

Version 2 (26 Dec 2026) adds, for the simulator hand-off (K-D1), using core/noise_measures.py:
  receiver noise from each antenna's amplitude after taking out the common per-packet change
  (the recipe's noise_rel), the gain flicker (the receiver switches between gain levels about
  1 dB apart from packet to packet, on both antennas at once) and whether it moves the two-antenna
  phase, the small gain wobble left without it, gain jumps and single-antenna bursts, each event
  counted once, exact copies of packets (skipped), spectra of the slow wander (2 to 512 Hz), per-packet offset
  statistics of each antenna, and pooled packet-timing numbers. All of it goes to new keys
  ("extra", "simulator") and new files; every number of version 1 is computed as before.
  The "simulator" part is the recipe for Devika's simulator v2 (docs/noise_profile.md, reference
  implementation core/impairments.py).

Held-out data stays out: do not pass person Five (exp033, exp061) or Seven (exp057).

Run from phase_model_study/:
    python -m experiments.noise_profile data/wificsi1_exp001.mat data/wificsi1_exp019.mat \\
        data/wificsi1_exp055.mat data/wificsi1_exp018.mat ...
Outputs: results/noise_profile.json, results/noise_profile_windows.csv,
         results/noise_profile_ratio_windows.csv, and (version 2) results/noise_profile_extra.csv
         (new per-window measures) and results/noise_profile_events.csv (every jump and burst)
"""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from core import noise_measures as nm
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


def window_extra(H1, H2, fs, phase_white_rad):
    """Version 2 measures of one still window (core/noise_measures.py). Returns (scalars and
    spectra, burst events). Exact copies of packets are left out first, and the rate lowered to match."""
    new = nm.new_packets(H1, H2)
    row = np.flatnonzero(new)
    H1, H2, fs = H1[new], H2[new], fs * float(new.mean())
    A1, A2 = np.abs(H1).astype(np.float64), np.abs(H2).astype(np.float64)
    P = H1 * np.conj(H2)
    x = dict(repeat_share=float(1 - new.mean()), noise_rel_rx1=nm.white_noise_rel(A1), noise_rel_rx2=nm.white_noise_rel(A2))
    g = nm.gain_measures(A1, A2)
    x["flicker_phase_ratio"] = nm.flicker_phase(P, g.pop("is_flicker"))
    x.update(g)
    if not new.all():          # copies have no phase step and pull the version 1 value down
        step = np.angle(P[1:] * np.conj(P[:-1]))
        phase_white_rad = float(np.median(circ_std(step, axis=0) / np.sqrt(2)))
    x.update(nm.offset_measures(H1, H2, phase_white_rad))
    ordinary = [nm.conj_phase_jump(P, k, k + 1) for k in np.linspace(10, len(P) - 11, 5).astype(int)]
    x["conj_phase_jump_ordinary"] = float(np.median(ordinary))
    events = [dict(kind="burst", antenna=ant, packet=int(row[s]), size=signed, length_ms=ms,
                   conj_phase_jump=nm.conj_phase_jump(P, s, e))
              for s, e, ms, size, signed, ant in nm.single_antenna_bursts(A1, A2, fs)]
    x["n_bursts"] = len(events)
    x["spectra"] = nm.spectra(H1, H2, fs)
    x["moving_shares"] = nm.moving_part(H1, H2, fs)[1]
    return x, events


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
    extra, events = [], []
    fname = Path(path).name
    for s, e, lab in runs:
        if lab not in IDLE_LABELS or e - s < win + 2 * trim:
            continue
        s, e = s + trim, e - trim
        idx = np.arange(s, e)
        idx = idx[valid[idx]]
        still_s += len(idx) / fs
        jumps += gain_jumps(H[idx, 0], fs)
        # version 2: each jump once, with its time and the antennas it is on
        ev = nm.jump_events(H[idx, 0], H[idx, 1], fs)
        for t, size, ant in ev:
            events.append(dict(kind="jump", file=fname, person=person, room=room, antenna=ant,
                               t_s=round(idx[0] / fs + t, 3), size=size, length_ms="", conj_phase_jump=""))
        for w0 in range(0, len(idx) - win + 1, win):
            w = idx[w0:w0 + win]
            m, b = window_measures(H[w, 0], H[w, 1], fs)
            m.update(file=fname, person=person, room=room, label=lab,
                     start_s=round(w[0] / fs, 2), n_bursts=len(b))
            rows.append(m)
            bursts += b
            x, ev_b = window_extra(H[w, 0], H[w, 1], fs, m["phase_white_rad"])
            # a level step inside the window would show up as slow amplitude wander: such
            # windows are left out of the wander spectra (extra_summary)
            lo, hi = w0 / fs - JUMP_SIDE_S, (w0 + win) / fs + JUMP_SIDE_S
            x["has_jump"] = any(lo <= t <= hi for t, *_ in ev)
            x.update(file=fname, person=person, room=room, label=lab, start_s=m["start_s"])
            extra.append(x)
            for e_ in ev_b:
                e_.update(file=fname, person=person, room=room, t_s=round(w[0] / fs + e_.pop("packet") / fs, 4))
                events.append(e_)

    timing, gap_list, stamps = {}, [], {}
    if d["timestamp_raw"] is not None:
        try:
            t = clock_seconds(d["timestamp_raw"])
            gaps = np.diff(t)
            steps = gaps.copy()
            gaps = gaps[(gaps > GAP_S) & (gaps < 60)]
            span_min = (t[-1] - t[0]) / 60
            timing = dict(packets_per_s=float(fs), gaps_per_min=float(len(gaps) / max(span_min, 1e-9)),
                          gap_ms_median=float(np.median(gaps) * 1e3) if len(gaps) else 0.0,
                          gap_ms_p90=float(np.percentile(gaps, 90) * 1e3) if len(gaps) else 0.0)
            gap_list = [float(g * 1e3) for g in gaps]
            pos = steps[steps > 0]
            stamps = dict(resolution_ms=float(np.min(pos) * 1e3) if len(pos) else float("nan"),
                          share_same_stamp=float(np.mean(steps == 0)),
                          lost_time_share=float(np.sum(gaps) / max(t[-1] - t[0], 1e-9)))
        except Exception as ex:   # unusual timestamp format: report and carry on
            timing = dict(packets_per_s=float(fs), note=f"timestamps not parsed: {ex}")
    del d, H

    print(f"  still time used: {still_s:.0f} s, windows: {len(rows)}, bursts: {len(bursts)}, "
          f"gain jumps: {len(jumps)}", flush=True)
    return dict(rows=rows, bursts=bursts, jumps=jumps, still_s=still_s, timing=timing,
                person=person, room=room, extra=extra, events=events, gap_list=gap_list, stamps=stamps)


def spread(x):
    x = np.asarray([v for v in x if np.isfinite(v)], dtype=float)
    if len(x) == 0:
        return dict(n=0)
    return dict(n=int(len(x)), median=float(np.median(x)), p10=float(np.percentile(x, 10)),
                p90=float(np.percentile(x, 90)))


def _is_empty(x):
    return str(x.get("person", "")).startswith("none")


def _per_recording(values_by_file):
    """{file: value} plus its quantiles over recordings."""
    vals = {f: v for f, v in values_by_file.items() if v is not None and np.isfinite(v)}
    return dict(values=vals, **nm.quantiles(list(vals.values())))


def flicker_windows(rows, most=40):
    """The flicker of a recording as up to `most` [share, gap_db] pairs, one per still window,
    evenly spaced from its calmest to its most flickering window. Share and gap stay together."""
    pairs = [(x["flicker_share"], x["flicker_gap_db"]) if x["flicker_share"] > 0 else (0.0, 0.0) for x in rows]
    pairs.sort(key=lambda a: a[0] * (1 - a[0]) * a[1] ** 2)
    if len(pairs) > most:
        pairs = [pairs[int(i)] for i in (np.arange(most) + 0.5) * len(pairs) / most]
    return [[round(a, 5), round(b, 3)] for a, b in pairs]


def extra_summary(v2):
    """Version 2 measurements, summarised. Per-window values by condition (empty room, person
    still), per-recording medians, event rates and shares, spectra and timing."""
    X, ev = v2["extra"], v2["events"]
    files = list(v2["still_s"])
    groups = dict(empty_room=[x for x in X if _is_empty(x)], person_still=[x for x in X if not _is_empty(x)])
    scal = ["repeat_share", "noise_rel_rx1", "noise_rel_rx2", "flicker_steps", "flicker_share", "flicker_gap_db",
            "flicker_phase_ratio", "shared_gain_std_db", "wobble_rel", "wobble_corr",
            "common_R_rx1", "common_R_rx2", "slope_std_rx1", "slope_std_rx2", "independent_rad",
            "conj_phase_jump_ordinary"]
    out = dict(windows={g: {k: nm.quantiles([x[k] for x in rows]) for k in scal} for g, rows in groups.items()})

    def per_file_median(key_fn):
        return {f: (float(np.median([key_fn(x) for x in X if x["file"] == f]))
                    if any(x["file"] == f for x in X) else None) for f in files}
    out["noise_rel_per_recording"] = _per_recording(per_file_median(lambda x: (x["noise_rel_rx1"] + x["noise_rel_rx2"]) / 2))
    out["wobble_rel_per_recording"] = _per_recording(per_file_median(lambda x: x["wobble_rel"]))
    out["repeat_share_per_recording"] = _per_recording(per_file_median(lambda x: x["repeat_share"]))

    def wobble_corr(f):        # shared power over all power, not a median of noisy window ratios
        w = [(x["wobble_rel"] ** 2, x["wobble_corr"]) for x in X if x["file"] == f and np.isfinite(x["wobble_corr"])]
        return float(sum(a * c for a, c in w) / sum(a for a, _ in w)) if w else None
    out["wobble_corr_per_recording"] = _per_recording({f: wobble_corr(f) for f in files})
    out["flicker_windows"] = {f: flicker_windows([x for x in X if x["file"] == f]) for f in files}

    for kind in ("jump", "burst"):
        e = [x for x in ev if x["kind"] == kind]
        rates = {f: sum(x["file"] == f for x in e) / max(v2["still_s"][f] / 60, 1e-9) for f in files}
        d = dict(rate_per_min=_per_recording(rates),
                 share_on_both_antennas=float(np.mean([x["antenna"] == "both" for x in e])) if e else None,
                 size=nm.quantiles([x["size"] for x in e]),
                 abs_size=nm.quantiles([abs(x["size"]) for x in e]),
                 abs_size_icdf=nm.icdf([abs(x["size"]) for x in e]),
                 share_positive=float(np.mean([x["size"] > 0 for x in e])) if e else None,
                 n=len(e))
        if kind == "burst":
            d["length_ms"] = nm.quantiles([x["length_ms"] for x in e])
            d["conj_phase_jump"] = nm.quantiles([x["conj_phase_jump"] for x in e])
        out[f"{kind}s"] = d
    def calm(rows):     # windows without a gain jump; all windows if every one has a jump
        c = [x for x in rows if not x.get("has_jump")]
        return c or rows
    out["spectra"] = {g: {k: nm.median_spectrum([x["spectra"] for x in calm(rows)], k)
                          for k in ("phase_sub", "phase_common", "amp_sub", "amp_common", "moving")}
                      for g, rows in groups.items()}
    out["moving_per_recording"] = {f: nm.median_spectrum([x["spectra"] for x in calm([x for x in X if x["file"] == f])], "moving")
                                   for f in files}
    shares = [x["moving_shares"] for x in X if x["moving_shares"]]
    out["moving_shares"] = [float(v) for v in np.median(shares, axis=0)] if shares else None
    out["common_R_per_recording"] = _per_recording(per_file_median(lambda x: (x["common_R_rx1"] + x["common_R_rx2"]) / 2))
    out["spectra"]["windows_used"] = {g: len(calm(rows)) for g, rows in groups.items()}
    out["spectra"]["grid_hz"] = list(nm.PSD_GRID_HZ)
    out["timing"] = dict(packets_per_s=_per_recording({f: v2["timing"][f].get("packets_per_s") for f in files}),
                         gaps_per_min=_per_recording({f: v2["timing"][f].get("gaps_per_min") for f in files}),
                         gap_ms=nm.quantiles(v2["gaps"]), gap_ms_icdf=nm.icdf(v2["gaps"]),
                         lost_time_share=_per_recording({f: v2["stamps"][f].get("lost_time_share") for f in files}),
                         resolution_ms=_per_recording({f: v2["stamps"][f].get("resolution_ms") for f in files}),
                         share_same_stamp=_per_recording({f: v2["stamps"][f].get("share_same_stamp") for f in files}))
    return out


def _moving(spec, margin=1.5):
    """The measured moving spectrum without its noise floor (the median of the bands from 128 Hz up,
    where nothing else is left). Only bands at least `margin` times the floor count: below that the
    difference is mostly estimation noise, and they are set to 0."""
    if not spec:
        return None
    v = np.array([np.nan if x is None else x for x in spec], dtype=float)
    with np.errstate(all="ignore"):
        floor = np.nanmedian(v[np.array(nm.PSD_GRID_HZ) >= 128])
        out = np.where(v >= margin * floor, v - floor, 0.0)
    return [None if not np.isfinite(x) else float(x) for x in np.where(np.isfinite(v), out, np.nan)]


def common_std(R):
    """Std of the per-packet common phase from the resultant length R of its packet-to-packet step.
    A normal angle of std s has a step of variance 2 s^2, so R = exp(-s^2). Below R = 0.1 it can not
    be told from uniform: None."""
    return float(np.sqrt(-np.log(R))) if R >= 0.1 else None


def simulator_recipe(profile):
    """The hand-off for simulator v2: each impairment as what to apply, where, how often and how
    big, every value taken from the measurements above (none typed in). docs/noise_profile.md
    explains each entry; core/impairments.py applies them."""
    x = profile["extra"]
    jumps, bursts = x["jumps"], x["bursts"]
    nr = x["noise_rel_per_recording"]
    snr = {f: float(-10 * np.log10(2 * v ** 2)) for f, v in nr["values"].items() if v > 0}
    win = x["windows"]
    burst_jump = bursts["conj_phase_jump"].get("median")
    ordinary = win["person_still"]["conj_phase_jump_ordinary"].get("median") or win["empty_room"]["conj_phase_jump_ordinary"].get("median")
    flick_phase = [win[g]["flicker_phase_ratio"].get("median") for g in ("person_still", "empty_room")]
    flick_phase = [v for v in flick_phase if v is not None]
    return dict(
        how_to_use="docs/noise_profile.md; reference implementation core/impairments.py. Draw one recording per "
                   "simulated environment and take all its values: recordings differ, and their medians mix them",
        recordings=dict(empty_room=[f for f in x["flicker_windows"] if profile["per_file"][f]["person"].startswith("none")],
                        person_still=[f for f in x["flicker_windows"] if not profile["per_file"][f]["person"].startswith("none")]),
        receiver_noise=dict(
            model="complex white Gaussian s (N(0,1) + j N(0,1)), added per antenna, packet and subcarrier; "
                  "s = noise_rel x median over subcarriers of the mean |H|, the same s on every subcarrier",
            noise_rel_per_recording=nr, snr_db_per_recording=_per_recording(snr),
            snr_definition="SNR = |H|^2 / (2 s^2), total noise power; the version 1 'snr_db' is 3 dB higher"),
        gain_flicker=dict(
            model="the receiver switches between two gain levels gap_db apart. For every "
                  "redraw_every_s of data draw one [share, gap_db] pair from windows_per_recording; then "
                  "every packet, independently, is on the upper level with probability share. The same "
                  "gain on all subcarriers and on BOTH antennas",
            windows_per_recording=x["flicker_windows"], redraw_every_s=WIN_S,
            share={g: win[g]["flicker_share"] for g in win}, gap_db={g: win[g]["flicker_gap_db"] for g in win},
            moves_conj_phase=bool(max(flick_phase) > 1.5) if flick_phase else None,
            phase_step_ratio=win["person_still"]["flicker_phase_ratio"],
            detection_floor_db=nm.FLICKER_MIN_DB,
            note="more than two levels are common in real data; the pair keeps their total power, not their exact levels"),
        gain_wobble=dict(
            model="what is left without the flicker: per packet, multiply every subcarrier of an antenna by "
                  "(1 + e), e ~ N(0, std_rel); e of the two antennas correlated by corr_between_antennas",
            std_rel_per_recording=x["wobble_rel_per_recording"],
            corr_between_antennas=x["wobble_corr_per_recording"].get("median")),
        gain_jumps=dict(
            model="Poisson events at rate_per_min; at each, the level (all subcarriers) steps by size_db and "
                  "stays, on both antennas with probability shared_by_both_antennas, else on one of them",
            rate_per_min_per_recording=jumps["rate_per_min"],
            size_db=jumps["size"], abs_size_db=jumps["abs_size"], share_positive=jumps["share_positive"],
            abs_size_db_icdf=jumps["abs_size_icdf"], shared_by_both_antennas=jumps["share_on_both_antennas"],
            detection_floor_db=1.0,
            note="steps under max(1 dB, 6 x the level noise) are not detected, so real small steps may be more common"),
        bursts=dict(
            model="single packets off by size_rel (with sign) on all subcarriers of ONE antenna, Poisson at "
                  "rate_per_min. Changes on both antennas are gain_flicker",
            rate_per_min_per_recording=bursts["rate_per_min"],
            size_rel=bursts["size"], length_ms=bursts.get("length_ms"),
            abs_size_rel_icdf=bursts["abs_size_icdf"], share_positive=bursts["share_positive"],
            conj_phase_jump_rad=dict(burst=burst_jump, ordinary_packet=ordinary),
            moves_conj_phase=(None if burst_jump is None or ordinary is None else bool(burst_jump > 2 * ordinary)),
            note="detected above 6 robust sigmas on at least half the subcarriers; smaller bursts are not seen"),
        slow_wander=dict(
            model="a few weak reflections move slowly (breathing, small movements). On each antenna add "
                  "3 paths with random lengths (4 to 12 m) and random phases, whose complex gain wanders "
                  "with the spectrum psd / 2, split over the paths by path_shares. psd is power per Hz "
                  "relative to the antenna's mean static power; half of it goes to each antenna",
            grid_hz=list(nm.PSD_GRID_HZ),
            psd_per_recording={f: _moving(v) for f, v in x["moving_per_recording"].items()},
            path_shares=x["moving_shares"],
            block_std=profile["by_condition"],
            note="measured on the two-antenna product; 0 means not measurable above the noise. Below 2 Hz nothing is "
                 "measured: the 2 Hz value is held"),
        per_packet_offsets=dict(
            common_phase="new every packet, the same on both antennas. Spread around a slowly drifting value: a normal "
                         "angle with std common_std_rad, or uniform where that is null",
            common_R_per_recording=x["common_R_per_recording"],
            common_std_rad_per_recording={f: common_std(v) for f, v in x["common_R_per_recording"]["values"].items()},
            slope_std_rad_per_subcarrier=win["person_still"]["slope_std_rx1"],
            independent_rad=win["empty_room"]["independent_rad"] if win["empty_room"]["independent_rad"].get("n")
            else win["person_still"]["independent_rad"],
            note="the slow drift is left out: it cancels in the two-antenna product and is small next to the spread"),
        packet_timing=dict(x["timing"], repeat_share_per_recording=x["repeat_share_per_recording"]),
        moving_static_ratio=profile.get("moving_static_ratio"),
    )


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+")
    ap.add_argument("--pair", nargs=2, default=["tx1rx1", "tx1rx2"])
    ap.add_argument("--no-ratio", action="store_true", help="skip the moving/static ratio part")
    ap.add_argument("--out-dir", default="results", help="where the outputs go (tests use a temporary folder)")
    args = ap.parse_args(argv)

    held_out = {"wificsi1_exp033.mat", "wificsi1_exp061.mat", "wificsi1_exp057.mat"}
    bad = [f for f in args.files if Path(f).name in held_out]
    if bad:
        raise SystemExit(f"held-out recordings passed (persons Five and Seven): {bad}. Leave them out.")

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    per_file, all_rows, all_bursts, all_jumps, still_total = {}, [], [], [], 0.0
    ratios = []
    v2 = dict(extra=[], events=[], gaps=[], stamps={}, still_s={}, timing={})
    for f in args.files:
        r = analyse(f, args.pair)
        v2["extra"] += r["extra"]
        v2["events"] += r["events"]
        v2["gaps"] += r["gap_list"]
        v2["stamps"][Path(f).name] = r["stamps"]
        v2["still_s"][Path(f).name] = r["still_s"]
        v2["timing"][Path(f).name] = r["timing"]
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

    profile["extra"] = extra_summary(v2)
    profile["simulator"] = simulator_recipe(profile)
    profile["version"] = 2
    profile["read_this"] = ("Use the 'simulator' section. The version 1 keys 'gain_jumps' and 'bursts' are kept as they "
                            "were, but most of what they count is the gain flicker (FINDINGS.md section 16).")

    with open(out / "noise_profile.json", "w") as fh:
        json.dump(profile, fh, indent=2)
    if v2["extra"]:
        cols = [k for k in v2["extra"][0] if k not in ("spectra", "moving_shares")]
        with open(out / "noise_profile_extra.csv", "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=cols, extrasaction="ignore")
            w.writeheader()
            w.writerows(v2["extra"])
    with open(out / "noise_profile_events.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["kind", "file", "person", "room", "antenna", "t_s", "size",
                                           "length_ms", "conj_phase_jump"])
        w.writeheader()
        w.writerows(v2["events"])
    if ratios:
        with open(out / "noise_profile_ratio_windows.csv", "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(ratios[0].keys()))
            w.writeheader()
            w.writerows(ratios)
    if all_rows:
        with open(out / "noise_profile_windows.csv", "w", newline="") as fh:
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
    sim = p["simulator"]
    print("\n==== simulator recipe (version 2) ====")
    print(f"  receiver noise_rel: {sim['receiver_noise']['noise_rel_per_recording']}")
    sh, gap = sim["gain_flicker"]["share"], sim["gain_flicker"]["gap_db"]
    for g in ("empty_room", "person_still"):
        if sh[g].get("n"):
            print(f"  gain flicker [{g}]: share of packets on the other level median {sh[g]['median']:.3f} "
                  f"(p10 {sh[g]['p10']:.3f}, p90 {sh[g]['p90']:.3f}), gap {gap[g].get('median', float('nan')):.2f} dB")
    print(f"  gain flicker, phase effect {sim['gain_flicker']['moves_conj_phase']} (phase step ratio "
          f"{sim['gain_flicker']['phase_step_ratio'].get('median')})")
    print(f"  gain wobble left: {sim['gain_wobble']['std_rel_per_recording']}, shared corr "
          f"{sim['gain_wobble']['corr_between_antennas']}")
    print(f"  gain jumps: rate/min {sim['gain_jumps']['rate_per_min_per_recording']}, shared "
          f"{sim['gain_jumps']['shared_by_both_antennas']}")
    print(f"  single-antenna bursts: rate/min {sim['bursts']['rate_per_min_per_recording']}")
    print(f"  repeated packets: {sim['packet_timing']['repeat_share_per_recording'].get('values')}")
    print(f"  offset spread per packet, rad (None = uniform): {sim['per_packet_offsets']['common_std_rad_per_recording']}")
    print(f"  slow wander, patterns: {sim['slow_wander']['path_shares']}")
    for f, v in sim["slow_wander"]["psd_per_recording"].items():
        print(f"    {f}: " + " ".join("-" if q is None else f"{q:.1e}" for q in v[:6]) + "  (2 to 64 Hz)")
    print(f"written to {out}/: noise_profile.json, noise_profile_windows.csv, noise_profile_ratio_windows.csv,")
    print("         noise_profile_extra.csv, noise_profile_events.csv")


if __name__ == "__main__":
    main()
