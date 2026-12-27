"""
Simulator realism check (K-D2): do the still windows of a simulated set look like real OPERAnet
still periods? Compares Devika's simulator v2 output with results/noise_profile.json (version 2),
measured with the same functions (core/noise_measures.py) and the same rules.

What is compared, and why this way:

  spectra    noise and slow wander per Hz, 2 to 128 Hz, for the two-antenna phase and the
             relative amplitude, of the median subcarrier and of all together, and the slow
             change of the channel itself ("moving"). This is what the
             methods see after the pipeline, and it does not depend on the rate the simulator
             works at (a 500 Hz simulator needs less noise per sample than real 1550 packets/s
             data for the same noise per Hz, docs/noise_profile.md). This part decides.
             High bands (64, 128 Hz) are the white floor: receiver noise on amp_sub and
             phase_sub, gain flicker and wobble on amp_common, per-antenna phase on phase_common.
             Low bands (2 to 16 Hz) are the slow wander.
  per sample receiver noise, the gain changes both antennas share (flicker and wobble together),
             phase slope and per-antenna phase, compared with the real value scaled to the
             simulator's rate (sqrt(fs / packet rate)). For reference: the spectra decide.
  events     gain jumps and single-antenna bursts per minute, the share of jumps on both
             antennas, and their sizes
  ratio      moving/static ratio of the moving windows (meta_json 'ratio') against the
             real distribution

Limits: real numbers come from 62.7 still minutes of 4 persons in 2 rooms; jumps under 1 dB and
small bursts are not detected on either side; the simulator's 'ratio' and the real estimator
(Exp 4) are not the same measure, so the ratio row is a coverage check, not a match.

Run from phase_model_study/:
    python -m experiments.check_simulator_realism --windows path/to/manifest.csv \\
        --profile results/noise_profile.json --out results/realism_check
Writes realism_report.md and realism_report.json.
"""

import argparse
import json
from pathlib import Path

import numpy as np

from benchmark.check_contract import read_manifest
from core import noise_measures as nm
from experiments.noise_profile import window_extra, window_measures

SPECTRA = ("phase_sub", "phase_common", "amp_sub", "amp_common", "moving")
SPEC_TOL_DB = 3.0          # a factor 2 in power
COMMON_TOL_DB = 5.0        # for all subcarriers together: depends on how the few moving reflections happen to add
                           # up over the subcarriers, and on the flicker, which differs a lot between windows.
                           # Also for the 2 Hz band, the edge of what a 2 s window can show: sets made from the
                           # recipe itself read 3 to 5 dB low there in amplitude
SCALAR_TOL = 0.2           # 20 %
SHARE_TOL = 0.15
PHASE_FLOOR_RAD = 0.002    # per-antenna phase below this is not measurable: nothing to compare
RATIO_FLOOR = 0.05         # the real estimator returns 0 for ratios it can not see; do not ask for less
SIZE_TOL = 0.3
RATE_FACTOR = 1.5


def load_still(src):
    """(H, fs, meta) of every simulated still window, and the ratios of the moving ones."""
    rows, _, _ = read_manifest(src)
    still, ratios = [], []
    for r in rows:
        p = Path(r["path"])
        if not p.exists():
            continue
        with np.load(p, allow_pickle=False) as z:
            if "is_real" in z.files and bool(z["is_real"]):
                continue
            meta = json.loads(str(z["meta_json"])) if "meta_json" in z.files else {}
            if "still_flag" in z.files and bool(z["still_flag"]):
                still.append((np.asarray(z["csi"]), float(z["fs"]), p.name))
            elif isinstance(meta.get("ratio"), (int, float)):
                ratios.append(float(meta["ratio"]))
    return still, ratios


def measure(still):
    """The noise profile's measures on simulated still windows."""
    X, jumps, bursts, seconds, jump_seconds = [], [], [], 0.0, 0.0
    for csi, fs, name in still:
        H1, H2 = csi[:, :, 0].astype(np.complex128), csi[:, :, 1].astype(np.complex128)
        m, _ = window_measures(H1, H2, fs)
        x, ev = window_extra(H1, H2, fs, m["phase_white_rad"])
        J = nm.jump_events(csi[:, :, 0], csi[:, :, 1], fs)
        jumps += [dict(antenna=ant, size=size) for _, size, ant in J]
        x["has_jump"] = bool(J)
        bursts += [dict(antenna=e["antenna"], size=e["size"]) for e in ev]
        x["fs"] = fs
        X.append(x)
        dur = len(csi) / fs
        seconds += dur
        jump_seconds += max(dur - 2 * nm.JUMP_SIDE_S, 0.0)    # steps at the very edges are not seen
    return X, jumps, bursts, seconds, jump_seconds


def _events(ev, seconds):
    return dict(rate=len(ev) / max(seconds / 60, 1e-9), n=len(ev),
                shared=float(np.mean([e["antenna"] == "both" for e in ev])) if ev else None,
                abs_size=float(np.median([abs(e["size"]) for e in ev])) if ev else None)


def _db(a, b):
    return float(10 * np.log10(a / b)) if a and b and a > 0 and b > 0 else None


def compare(profile, X, jumps, bursts, seconds, jump_seconds, ratios, condition):
    sim, extra = profile["simulator"], profile["extra"]
    fs = float(np.median([x["fs"] for x in X]))
    rate_real = sim["packet_timing"]["packets_per_s"]["median"]
    k = float(np.sqrt(fs / rate_real))
    out = dict(fs_sim=fs, packet_rate_real=rate_real, per_sample_scale=k, still_windows=len(X),
               still_minutes=seconds / 60, condition=condition, rows=[], suggestions=[])
    rows, sugg = out["rows"], out["suggestions"]

    def row(group, name, real, simv, verdict, note=""):
        rows.append(dict(group=group, name=name, real=real, sim=simv, verdict=verdict, note=note))

    # spectra
    grid = np.array(nm.PSD_GRID_HZ)
    use = [i for i, g in enumerate(grid) if g * np.sqrt(2) <= min(0.45 * fs, 190.0)]
    calm = [x for x in X if not x["has_jump"]] or X
    real_spec = extra["spectra"][condition]
    if not all(real_spec.get(key) for key in SPECTRA):
        raise SystemExit(f"the profile has no {condition} windows; use --condition "
                         f"{'empty_room' if condition == 'person_still' else 'person_still'}")
    for key in SPECTRA:
        s_med = nm.median_spectrum([x["spectra"] for x in calm], key)
        for i in use:
            r, s = real_spec[key][i], s_med[i] if i < len(s_med) else None
            d = _db(s, r)
            wide = key.endswith("_common") or grid[i] <= 2
            ok = d is not None and abs(d) <= (COMMON_TOL_DB if wide else SPEC_TOL_DB)
            row("spectrum", f"{key} {grid[i]:g} Hz", r, s, "OK" if ok else ("too high" if d and d > 0 else "too low"),
                "" if d is None else f"{d:+.1f} dB")
    # what the high and low bands say, in recipe terms
    hi = [i for i in use if grid[i] >= 64]
    lo = [i for i in use if grid[i] <= 16]

    def band_db(key, idx):
        s_med = nm.median_spectrum([x["spectra"] for x in calm], key)
        v = [_db(s_med[i], real_spec[key][i]) for i in idx]
        v = [x for x in v if x is not None]
        return float(np.median(v)) if v else None
    for key, what in (("amp_sub", "receiver noise (noise_rel)"), ("amp_common", "per-packet gain (gain_flicker gap_db and gain_wobble)"),
                      ("phase_common", "per-antenna phase (independent_rad)")):
        d = band_db(key, hi)
        if d is not None and abs(d) > (COMMON_TOL_DB if key.endswith("_common") else SPEC_TOL_DB):
            sugg.append(f"{what}: the white floor of {key} is {d:+.1f} dB off; multiply it by "
                        f"{10 ** (-d / 20):.2f}")
    wander = [_db(nm.median_spectrum([x["spectra"] for x in calm], "moving")[i], real_spec["moving"][i]) for i in lo]
    wander = [d for d in wander if d is not None]
    if wander and abs(np.median(wander)) > SPEC_TOL_DB:
        d = float(np.median(wander))
        sugg.append(f"slow wander (slow_wander psd): {d:+.1f} dB off at 2 to 16 Hz; multiply the amplitude of the moving "
                    f"paths by {10 ** (-d / 20):.2f}")

    # per sample
    def scalar(name, real, key, scale, floor=0.0):
        vals = [x[key] for x in X if np.isfinite(x.get(key, np.nan))]
        s = float(np.median(vals)) if vals else None
        want = None if real is None else real * scale
        ok = s is not None and want is not None and (abs(s - want) <= SCALAR_TOL * want or max(s, want) < floor)
        row("per sample", name, want, s, "OK" if ok else ("too high" if s and want is not None and s > want else "too low"),
            f"real {real:.4g} x {scale:.2f}" if real is not None and scale != 1 else "")
    nr = [x for x in X]
    for x in nr:
        x["noise_rel"] = (x["noise_rel_rx1"] + x["noise_rel_rx2"]) / 2
    scalar("receiver noise_rel", sim["receiver_noise"]["noise_rel_per_recording"]["median"], "noise_rel", k)
    scalar("gain shared by both antennas, std in dB", extra["windows"][condition]["shared_gain_std_db"].get("median"),
           "shared_gain_std_db", k)
    scalar("phase slope std", sim["per_packet_offsets"]["slope_std_rad_per_subcarrier"].get("median"), "slope_std_rx1", k)
    scalar("per-antenna phase", sim["per_packet_offsets"]["independent_rad"].get("median"), "independent_rad", k, PHASE_FLOOR_RAD)
    names = sim["recordings"][condition]
    real_R = [sim["per_packet_offsets"]["common_R_per_recording"]["values"][f] for f in names]
    cr = float(np.median([x["common_R_rx1"] for x in X]))
    row("per sample", "common phase new every packet (step resultant)", f"{min(real_R):.2f} to {max(real_R):.2f}", cr,
        "OK" if cr <= max(max(real_R) + 0.05, 0.1) else "too regular", "0 is uniform, 1 is no offset")

    # events
    for kind, ev, secs, key in (("gain jumps", jumps, jump_seconds, "gain_jumps"), ("bursts", bursts, seconds, "bursts")):
        real = sim[key]
        r_rate = float(np.mean([real["rate_per_min_per_recording"]["values"][f] for f in names]))   # each recording as often
        e = _events(ev, secs)
        expect = r_rate * secs / 60
        n_events = e["rate"] * secs / 60
        off = (abs(n_events - expect) > 3 * np.sqrt(max(expect, 1)) + 1 and
               not (1 / RATE_FACTOR <= (e["rate"] / r_rate if r_rate else np.inf) <= RATE_FACTOR))
        row("events", f"{kind} per minute", r_rate, e["rate"],
            "OK" if not off else ("too many" if e["rate"] > r_rate else "too few"), f"{e['n']} found")
        if key == "gain_jumps" and e["shared"] is not None and real["shared_by_both_antennas"] is not None:
            q = real["shared_by_both_antennas"]                # few events: allow for chance as well
            okp = abs(e["shared"] - q) <= max(SHARE_TOL, 3 * np.sqrt(q * (1 - q) / e["n"]))
            row("events", f"{kind} on both antennas", real["shared_by_both_antennas"], e["shared"], "OK" if okp else "differs")
        icdf = real.get("abs_size_db_icdf") if key == "gain_jumps" else real.get("abs_size_rel_icdf")
        if icdf and e["abs_size"] is not None:
            want = icdf[10] * (k if key == "bursts" else 1.0)
            oks = abs(e["abs_size"] / want - 1) <= SIZE_TOL
            row("events", f"{kind} median size", want, e["abs_size"], "OK" if oks else
                ("too big" if e["abs_size"] > want else "too small"),
                "dB" if key == "gain_jumps" else f"relative, real x {k:.2f}")
        if off:
            sugg.append(f"{kind}: {e['rate']:.1f} per minute in simulation, {r_rate:.1f} in real data")
    if not jumps and np.mean([sim["gain_jumps"]["rate_per_min_per_recording"]["values"][f] for f in names]) > 0:
        sugg.append("no gain jumps in the simulated still windows; add them (docs/noise_profile.md, gain_jumps)")
    if sim["gain_flicker"].get("moves_conj_phase") is False:
        out["note_flicker"] = "the real gain flicker is amplitude only (it does not move the two-antenna phase)"

    # moving/static ratio
    real_ratio = profile.get("moving_static_ratio")
    if ratios and real_ratio:
        q = np.percentile(ratios, [10, 50, 90])
        ra = real_ratio["all"]
        lo_s, hi_s = float(np.min(ratios)), float(np.max(ratios))
        cover = lo_s <= max(ra["p10"], RATIO_FLOOR) and hi_s >= ra["p90"]       # the simulated range spans the real middle 80 %
        row("ratio", "moving/static ratio p10 / median / p90", f"{ra['p10']:.3f} / {ra['median']:.3f} / {ra['p90']:.3f}",
            f"{q[0]:.3f} / {q[1]:.3f} / {q[2]:.3f}", "OK" if cover else "narrower than real",
            f"simulated range {lo_s:.3f} to {hi_s:.3f}; real max {real_ratio['max']:.2f}, share >= 1: "
            f"{real_ratio['share_at_least_1']:.4f}; simulated share >= 1: {np.mean(np.array(ratios) >= 1):.3f}")
        if not cover:
            sugg.append(f"moving/static ratio: simulated range is {lo_s:.2f} to {hi_s:.2f}, real p10 to p90 is "
                        f"{ra['p10']:.2f} to {ra['p90']:.2f}; widen the sampling range to cover it")
    elif not ratios:
        row("ratio", "moving/static ratio", None, None, "not checked", "no moving window with meta_json 'ratio'")
    return out


def markdown(res, src):
    def f(v):
        if v is None:
            return ""
        if isinstance(v, bool):
            return "yes" if v else "no"
        if isinstance(v, float):
            return f"{v:.3g}"
        return str(v)
    n_off = sum(r["verdict"] not in ("OK", "not checked") for r in res["rows"])
    lines = [f"# Simulator realism check of {src}", "",
             f"{res['still_windows']} still windows ({res['still_minutes']:.1f} min) at {res['fs_sim']:g} Hz, "
             f"against real still periods ({res['condition'].replace('_', ' ')}) "
             f"(packet rate {res['packet_rate_real']:.0f}/s; per-sample values scaled by {res['per_sample_scale']:.2f}).",
             "", f"{n_off} of {len(res['rows'])} rows off.", "",
             "| Group | Quantity | Real | Simulated | Verdict | Note |", "|---|---|---|---|---|---|"]
    for r in res["rows"]:
        lines.append(f"| {r['group']} | {r['name']} | {f(r['real'])} | {f(r['sim'])} | {r['verdict']} | {r['note']} |")
    lines += ["", "## Suggested corrections", ""]
    lines += [f"- {s}" for s in res["suggestions"]] or ["- none"]
    if res.get("note_flicker"):
        lines += ["", f"Note: {res['note_flicker']}."]
    return "\n".join(lines) + "\n"


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--windows", required=True, help="manifest.csv of the simulated set (or a folder)")
    ap.add_argument("--profile", default="results/noise_profile.json")
    ap.add_argument("--condition", choices=["person_still", "empty_room"], default="person_still")
    ap.add_argument("--out", default="results/realism_check")
    args = ap.parse_args(argv)

    profile = json.loads(Path(args.profile).read_text())
    if profile.get("version") != 2 or "gain_flicker" not in profile.get("simulator", {}):
        raise SystemExit(f"{args.profile} is not a version 2 noise profile with the gain flicker; rerun experiments.noise_profile")
    still, ratios = load_still(args.windows)
    if not still:
        raise SystemExit("no simulated still windows (still_flag true) in the set; the check needs them")
    X, jumps, bursts, secs, jsecs = measure(still)
    res = compare(profile, X, jumps, bursts, secs, jsecs, ratios, args.condition)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    text = markdown(res, args.windows)
    (out / "realism_report.md").write_text(text)
    (out / "realism_report.json").write_text(json.dumps(res, indent=2, default=float))
    print(text)
    print(f"written: {out}/realism_report.md, realism_report.json")
    return res


if __name__ == "__main__":
    main()
