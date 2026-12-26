"""
Simulator realism check (K-D2): do the still windows of a simulated set look like real OPERAnet
still periods? Compares Devika's simulator v2 output with results/noise_profile.json (version 2),
measured with the same functions (core/noise_measures.py) and the same rules.

What is compared, and why this way:

  spectra    noise and slow wander per Hz, 2 to 128 Hz, for the two-antenna phase and the
             relative amplitude, per subcarrier and their subcarrier mean. This is what the
             methods see after the pipeline, and it does not depend on the rate the simulator
             works at (a 500 Hz simulator needs less noise per sample than real 1550 packets/s
             data for the same noise per Hz, docs/noise_profile.md). This part decides.
             High bands (64, 128 Hz) are the white floor: receiver noise on amp_sub and
             phase_sub, gain wobble on amp_common, per-antenna phase on phase_common.
             Low bands (2 to 16 Hz) are the slow wander.
  per sample receiver noise, gain wobble, phase slope and per-antenna phase, compared with
             the real value scaled to the simulator's rate (sqrt(fs / packet rate)); the
             wobble correlation between antennas as it is. For reference: the spectra decide.
  events     gain jumps and bursts per minute (as events, after the conversion of
             docs/noise_profile.md), the share on both antennas, and their sizes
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
from experiments.noise_profile import event_model, window_extra, window_measures

SPECTRA = ("phase_sub", "phase_common", "amp_sub", "amp_common")
SPEC_TOL_DB = 3.0          # a factor 2 in power
SCALAR_TOL = 0.2           # 20 %
SHARE_TOL = 0.15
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
        J = [nm.gain_jump_events(csi[:, :, a], fs) for a in (0, 1)]
        for a, other in ((0, 1), (1, 0)):
            shared = nm.match_events([t for t, _ in J[a]], [t for t, _ in J[other]], 3 * nm.JUMP_SIDE_S)
            jumps += [dict(antenna=a, size=s, shared=sh) for (_, s), sh in zip(J[a], shared)]
        x["has_jump"] = bool(J[0] or J[1])
        bursts += [dict(antenna=e["antenna"], size=e["size"], shared=e["shared"]) for e in ev]
        x["fs"] = fs
        X.append(x)
        dur = len(csi) / fs
        seconds += dur
        jump_seconds += max(dur - 2 * nm.JUMP_SIDE_S, 0.0)    # steps at the very edges are not seen
    return X, jumps, bursts, seconds, jump_seconds


def _events(ev, seconds):
    """Per-antenna counts to events, as in the noise profile (p = f / (2 - f), rate = 2 r / (1 + p))."""
    per_ant = len(ev) / 2 / max(seconds / 60, 1e-9)
    f = float(np.mean([e["shared"] for e in ev])) if ev else None
    p, rate = event_model(dict(share_of_antenna_events_seen_on_both=f,
                               rate_per_min_per_antenna=dict(values={"sim": per_ant})))
    rate = rate["values"]["sim"] if p is not None else per_ant
    once = [e for e in ev if e["antenna"] in (0, "rx1") or not e["shared"]]
    size = float(np.median([abs(e["size"]) for e in once])) if once else None
    return dict(rate=rate, shared=p, abs_size=size, n=len(ev))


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
            ok = d is not None and abs(d) <= SPEC_TOL_DB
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
    for key, what in (("amp_sub", "receiver noise (noise_rel)"), ("amp_common", "gain wobble (gain_wobble_rel)"),
                      ("phase_common", "per-antenna phase (independent_rad)")):
        d = band_db(key, hi)
        if d is not None and abs(d) > SPEC_TOL_DB:
            sugg.append(f"{what}: the white floor of {key} is {d:+.1f} dB off; multiply it by "
                        f"{10 ** (-d / 20):.2f}")
    w = sim["slow_wander"][condition]
    for i in lo:
        d = _db(nm.median_spectrum([x["spectra"] for x in calm], "phase_common")[i], real_spec["phase_common"][i])
        if d is not None and abs(d) > SPEC_TOL_DB and w.get("phase_reliable", [False] * 9)[i]:
            sugg.append(f"slow phase wander at {grid[i]:g} Hz is {d:+.1f} dB off; scale the shared phase "
                        f"wander spectrum there by {10 ** (-d / 10):.2f}")

    # per sample
    def scalar(name, real, key, scale):
        vals = [x[key] for x in X if np.isfinite(x.get(key, np.nan))]
        s = float(np.median(vals)) if vals else None
        want = None if real is None else real * scale
        ok = s is not None and want and abs(s / want - 1) <= SCALAR_TOL
        row("per sample", name, want, s, "OK" if ok else ("too high" if s and want and s > want else "too low"),
            f"real {real:.4g} x {scale:.2f}" if real is not None and scale != 1 else "")
    nr = [x for x in X]
    for x in nr:
        x["noise_rel"] = (x["noise_rel_rx1"] + x["noise_rel_rx2"]) / 2
        x["wobble_rel"] = (x["wobble_rel_rx1"] + x["wobble_rel_rx2"]) / 2
    scalar("receiver noise_rel", sim["receiver_noise"]["noise_rel_per_recording"]["median"], "noise_rel", k)
    scalar("gain wobble std", sim["gain_wobble"]["std_rel_per_recording"]["median"], "wobble_rel", k)
    scalar("wobble correlation", sim["gain_wobble"]["corr_between_antennas"], "wobble_corr", 1.0)
    scalar("phase slope std", sim["per_packet_offsets"]["slope_std_rad_per_subcarrier"].get("median"), "slope_std_rx1", k)
    scalar("per-antenna phase", sim["per_packet_offsets"]["independent_rad"].get("median"), "independent_rad", k)
    cr = [x["common_R_rx1"] for x in X]
    real_uniform = sim["per_packet_offsets"]["common_phase"].startswith("new and uniform")
    s_uniform = float(np.median(cr)) < 0.1
    row("per sample", "common phase new and uniform every packet", real_uniform, s_uniform,
        "OK" if real_uniform == s_uniform else "differs", f"common_R median {np.median(cr):.3f}")

    # events
    for kind, ev, secs, key in (("gain jumps", jumps, jump_seconds, "gain_jumps"), ("bursts", bursts, seconds, "bursts")):
        real = sim[key]
        r_rate = real["rate_per_min_per_recording"]["median"]
        e = _events(ev, secs)
        expect = r_rate * secs / 60
        n_events = e["rate"] * secs / 60
        off = (abs(n_events - expect) > 3 * np.sqrt(max(expect, 1)) + 1 and
               not (1 / RATE_FACTOR <= (e["rate"] / r_rate if r_rate else np.inf) <= RATE_FACTOR))
        row("events", f"{kind} per minute", r_rate, e["rate"],
            "OK" if not off else ("too many" if e["rate"] > r_rate else "too few"), f"{e['n']} seen on single antennas")
        if e["shared"] is not None and real["shared_by_both_antennas"] is not None:
            okp = abs(e["shared"] - real["shared_by_both_antennas"]) <= SHARE_TOL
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
    if not jumps and sim["gain_jumps"]["rate_per_min_per_recording"]["median"] > 0:
        sugg.append("no gain jumps in the simulated still windows; add them (docs/noise_profile.md, gain_jumps)")
    if sim["bursts"].get("moves_conj_phase") is False:
        out["note_bursts"] = "real bursts are amplitude only (they do not move the two-antenna phase)"

    # moving/static ratio
    real_ratio = profile.get("moving_static_ratio")
    if ratios and real_ratio:
        q = np.percentile(ratios, [10, 50, 90])
        ra = real_ratio["all"]
        lo_s, hi_s = float(np.min(ratios)), float(np.max(ratios))
        cover = lo_s <= ra["p10"] and hi_s >= ra["p90"]       # the simulated range spans the real middle 80 %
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
    if res.get("note_bursts"):
        lines += ["", f"Note: {res['note_bursts']}."]
    return "\n".join(lines) + "\n"


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--windows", required=True, help="manifest.csv of the simulated set (or a folder)")
    ap.add_argument("--profile", default="results/noise_profile.json")
    ap.add_argument("--condition", choices=["person_still", "empty_room"], default="person_still")
    ap.add_argument("--out", default="results/realism_check")
    args = ap.parse_args(argv)

    profile = json.loads(Path(args.profile).read_text())
    if profile.get("version") != 2 or "simulator" not in profile:
        raise SystemExit(f"{args.profile} is not a version 2 noise profile; rerun experiments.noise_profile")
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
