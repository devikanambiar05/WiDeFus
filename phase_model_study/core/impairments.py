"""
Reference implementation of the noise-profile recipe (the "simulator" part of
results/noise_profile.json; parameters explained in docs/noise_profile.md).

It puts the impairments measured on real OPERAnet still periods onto clean two-antenna CSI.
Our tests use it to check that experiments/noise_profile.py measures back what was put in.
Devika's simulator v2 may copy it or do the same in its own way; nothing in comparison/ uses it.

Order, as in a receiver:
  1. slow wander (still person: breathing, small movements): a few weak reflections whose complex
     gain wanders with the measured spectrum, added to each antenna
  2. receiver noise: complex white Gaussian, the same absolute level on every subcarrier,
     independent per antenna
  3. gain, the same factor on all subcarriers of an antenna: the flicker between two levels (both
     antennas at once), a small per-packet wobble (correlated between the antennas) and sudden
     jumps (shared by both antennas or on one)
  4. bursts: single packets whose amplitude is off on all subcarriers of one antenna
  5. per-packet offsets: a new common phase every packet (uniform, or with a spread) and a phase slope across subcarriers,
     both shared by the two antennas, plus a small independent phase per antenna
Packet times (rate, lost-packet gaps, 1 ms timestamps) come from packet_times().

params_from_profile() and packet_timing_from_profile() turn results/noise_profile.json into the
arguments of apply_impairments() and packet_times().
"""

import numpy as np


def colored_noise(n, fs, grid_hz, psd, rng):
    """Gaussian series of n samples at fs whose one-sided PSD follows psd (units^2/Hz) at the
    grid frequencies: log-log interpolated between the bands above 0, held flat below the first
    of them. Above the last band above 0 it falls linearly to 0 at the next grid frequency (a 0
    in the recipe means nothing measurable there), or stays flat if that band is the last one."""
    grid = np.asarray(grid_hz, dtype=float)
    psd = np.array([np.nan if v is None else v for v in psd], dtype=float)
    ok = np.isfinite(psd) & (psd > 0)
    if not ok.any():
        return np.zeros(n)
    f = np.fft.rfftfreq(n, 1 / fs)
    f[0] = f[1] if n > 1 else 1.0
    lf = np.clip(np.log(f), np.log(grid[ok][0]), np.log(grid[ok][-1]))
    s = np.exp(np.interp(lf, np.log(grid[ok]), np.log(psd[ok])))
    top = int(np.flatnonzero(ok)[-1])
    if top < len(grid) - 1:
        lo, hi = grid[top], grid[top + 1]
        s *= np.clip((hi - f) / (hi - lo), 0.0, 1.0) * (f > lo) + (f <= lo)
    spec = np.fft.rfft(rng.standard_normal(n)) * np.sqrt(s * fs / 2)
    spec[0] = 0.0
    return np.fft.irfft(spec, n)


def draw_icdf(icdf, k, rng):
    """k draws from a distribution given as its 0, 5, ..., 100th percentiles (noise_measures.icdf)."""
    q = np.asarray(icdf, dtype=float)
    return np.interp(rng.uniform(0, 100, k), np.linspace(0, 100, len(q)), q)


def poisson_times(duration_s, rate_per_min, rng):
    k = rng.poisson(rate_per_min * duration_s / 60.0)
    return np.sort(rng.uniform(0, duration_s, k))


def packet_times(duration_s, rate_hz, rng, gaps_per_min=0.0, gap_ms=(11.0,), resolution_ms=1.0):
    """Packet arrival times: a steady rate, minus lost-packet gaps (Poisson events, lengths drawn
    from gap_ms), with timestamps rounded to resolution_ms as OPERAnet stores them.
    Returns (t_true, t_stamp), both in seconds."""
    t = np.arange(int(duration_s * rate_hz)) / rate_hz
    keep = np.ones(len(t), dtype=bool)
    for t0 in poisson_times(duration_s, gaps_per_min, rng):
        keep &= ~((t > t0) & (t < t0 + rng.choice(np.asarray(gap_ms, dtype=float)) / 1e3))
    t = t[keep]
    stamp = np.round(t / (resolution_ms / 1e3)) * (resolution_ms / 1e3) if resolution_ms else t
    return t, stamp


def apply_impairments(clean, fs, rng, p):
    """clean: (n, S, 2) complex CSI at a steady fs (packets/s). p: recipe values (keys below;
    any left out is off). Returns (noisy, truth) where truth lists the injected events."""
    x = np.array(clean, dtype=complex)
    n, S, A = x.shape
    if A != 2:
        raise ValueError("clean must have 2 antennas on the last axis")
    dur = n / fs
    truth = dict(jumps=[], bursts=[], flicker=[])

    # 1. slow wander
    if p.get("moving_psd") is not None:
        half = [None if v is None else v / 4 for v in p["moving_psd"]]     # half per antenna, half of that per real and imaginary part
        m = np.arange(S) * p.get("subcarrier_spacing_hz", 1.25e6)
        for a in range(2):
            size = np.sqrt(np.mean(np.abs(clean[:, :, a].mean(axis=0)) ** 2))
            for share in np.asarray(p["moving_shares"]) / np.sum(p["moving_shares"]):
                path = np.exp(-2j * np.pi * (m * rng.uniform(4, 12) / 3e8 + rng.random()))
                z = colored_noise(n, fs, p["psd_grid_hz"], half, rng) + 1j * colored_noise(n, fs, p["psd_grid_hz"], half, rng)
                x[:, :, a] += np.sqrt(share) * size * z[:, None] * path[None, :]
    if p.get("drift_phase_psd") is not None:           # a plain phase drift between the antennas (tests only)
        x[:, :, 0] *= np.exp(1j * colored_noise(n, fs, p["psd_grid_hz"], p["drift_phase_psd"], rng))[:, None]

    # 2. receiver noise, relative to each antenna's median subcarrier amplitude
    if p.get("noise_rel", 0) > 0:
        for a in range(2):
            s = p["noise_rel"] * np.median(np.abs(clean[:, :, a]).mean(axis=0))
            x[:, :, a] += s * (rng.standard_normal((n, S)) + 1j * rng.standard_normal((n, S)))

    # 3. gain: flicker, wobble and jumps
    gain = np.ones((n, 2))
    if p.get("flicker_windows"):
        block = max(int(p.get("flicker_redraw_s", 2.0) * fs), 1)
        for a in range(0, n, block):
            share, gap_db = p["flicker_windows"][int(rng.integers(len(p["flicker_windows"])))]
            up = rng.random(min(block, n - a)) < share
            gain[a:a + block] *= np.where(up, 10 ** (gap_db / 20), 1.0)[:, None]
            truth["flicker"].append((a, float(share), float(gap_db)))
    if p.get("gain_wobble_rel", 0) > 0:
        rho = float(np.clip(p.get("gain_wobble_corr", 0.0), -1, 1))
        z1, z2 = rng.standard_normal(n), rng.standard_normal(n)
        gain[:, 0] *= 1 + p["gain_wobble_rel"] * z1
        gain[:, 1] *= 1 + p["gain_wobble_rel"] * (rho * z1 + np.sqrt(1 - rho ** 2) * z2)
    if p.get("jump_rate_per_min", 0) > 0:
        for t0 in poisson_times(dur, p["jump_rate_per_min"], rng):
            size = float(rng.choice(np.asarray(p["jump_sizes_db"], dtype=float)))
            ants = (0, 1) if rng.random() < p.get("jump_shared", 1.0) else (int(rng.integers(2)),)
            for a in ants:
                gain[int(t0 * fs):, a] *= 10 ** (size / 20)
            truth["jumps"].append((float(t0), size, ants))
    x *= gain[:, None, :]

    # 4. bursts: one packet, the same relative change on every subcarrier of the antenna
    if p.get("burst_rate_per_min", 0) > 0:
        for t0 in poisson_times(dur, p["burst_rate_per_min"], rng):
            k = min(int(t0 * fs), n - 1)
            dev = float(rng.choice(np.asarray(p["burst_sizes_rel"], dtype=float)))
            ants = (0, 1) if rng.random() < p.get("burst_shared", 1.0) else (int(rng.integers(2)),)
            for a in ants:
                x[k, :, a] *= 1 + dev
                if p.get("burst_phase_rad", 0) > 0:
                    x[k, :, a] *= np.exp(1j * p["burst_phase_rad"] * rng.standard_normal(S))
            truth["bursts"].append((k, dev, ants))

    # 5. per-packet offsets
    if p.get("offsets", False):
        m = np.arange(S) - (S - 1) / 2
        common = (rng.uniform(-np.pi, np.pi, n) if p.get("common_std_rad") is None
                  else p["common_std_rad"] * rng.standard_normal(n))[:, None]
        slope = p.get("slope_std", 0.0) * rng.standard_normal(n)[:, None] * m[None, :]
        for a in range(2):
            own = p.get("independent_rad", 0.0) * rng.standard_normal(n)[:, None]
            x[:, :, a] *= np.exp(1j * (common + slope + own))
    return x, truth


def _value(entry, names):
    """Median over the named recordings of a per-recording entry of the recipe."""
    v = [entry["values"][f] for f in names if f in entry["values"]] if entry else []
    return float(np.median(v)) if v else None


def _sizes(icdf, share_positive, n=200):
    """A fixed sample of signed sizes that follows the measured distribution: n percentile points
    of the size, with share_positive of them positive (apply_impairments picks from it)."""
    if icdf is None:
        return []
    mags = np.interp((np.arange(n) + 0.5) / n * 100, np.linspace(0, 100, len(icdf)), icdf)
    sign = np.where(np.arange(n) < round((share_positive or 0.5) * n), 1.0, -1.0)
    return list(mags * np.random.default_rng(0).permutation(sign))


def _even(pairs, n=40):
    """n pairs evenly spread over a recording's list, so every recording counts the same."""
    return [pairs[int((i + 0.5) * len(pairs) / n)] for i in range(n)] if pairs else []


def recordings(profile, condition="person_still"):
    """Names of the recordings of a condition ('person_still' or 'empty_room'), to draw from."""
    return list(profile["simulator"]["recordings"][condition])


def params_from_profile(profile, condition="person_still", recording=None, fs=None):
    """apply_impairments() parameters from noise_profile.json (version 2).

    recording: one name from recordings(profile, condition). This is the way to use it: draw one
    recording per simulated environment and take all its values. With None you get the medians over
    the recordings of the condition, which is fine for a quick look, but recordings differ a lot
    (the flicker of exp019 against exp001) and a median is a mix that no recording has.
    Packet timing is separate: see packet_timing_from_profile().

    fs: the rate the simulator works at, if it is not the real packet rate (about 1550/s).
    The profile is per packet. A simulator at 500 Hz needs less noise per sample to give the
    same noise per Hz, which is what the methods see after the pipeline (real windows are
    low-passed at 200 Hz and brought to 500 Hz). So everything that is new every packet
    (receiver noise, flicker gap, gain wobble, phase slope and per-antenna phase, burst size) is
    scaled by sqrt(fs / packet rate). Event rates, jump sizes, shares and the wander spectrum (per
    Hz) stay, and so does the common phase offset, which is not small."""
    sim = profile["simulator"]
    j, b, o, w = sim["gain_jumps"], sim["bursts"], sim["per_packet_offsets"], sim["slow_wander"]
    names = [recording] if recording is not None else recordings(profile, condition)
    if not names:
        raise ValueError(f"the profile has no {condition} recording")
    flick = sim["gain_flicker"]["windows_per_recording"]
    val = lambda e: _value(e, names)
    b_phase = b["conj_phase_jump_rad"]
    k = 1.0
    if fs is not None:
        rate = val(sim["packet_timing"]["packets_per_s"]) * (1 - (val(sim["packet_timing"]["repeat_share_per_recording"]) or 0.0))
        k = float(np.sqrt(fs / rate))
    psd = [[np.nan if v is None else v for v in w["psd_per_recording"][f]] for f in names]
    std = [o["common_std_rad_per_recording"][f] for f in names]
    p = dict(
        noise_rel=val(sim["receiver_noise"]["noise_rel_per_recording"]) or 0.0,
        flicker_windows=[(share, gap * k) for f in names for share, gap in (flick[f] if len(names) == 1 else _even(flick[f]))],
        flicker_redraw_s=sim["gain_flicker"]["redraw_every_s"],
        gain_wobble_rel=val(sim["gain_wobble"]["std_rel_per_recording"]) or 0.0,
        gain_wobble_corr=sim["gain_wobble"]["corr_between_antennas"] or 0.0,
        jump_rate_per_min=val(j["rate_per_min_per_recording"]) or 0.0,
        jump_sizes_db=_sizes(j["abs_size_db_icdf"], j["share_positive"]),
        jump_shared=j["shared_by_both_antennas"] if j["shared_by_both_antennas"] is not None else 0.0,
        burst_rate_per_min=val(b["rate_per_min_per_recording"]) or 0.0,
        burst_sizes_rel=_sizes(b["abs_size_rel_icdf"], b["share_positive"]),
        burst_shared=0.0,
        # a burst that moves the two-antenna phase: the extra phase, else none. The measure is a
        # median |angle| over subcarriers, 0.6745 x the std for Gaussian phase, and variances add
        burst_phase_rad=(float(np.sqrt(max(b_phase["burst"] ** 2 - b_phase["ordinary_packet"] ** 2, 0)) / 0.6745)
                         if b["moves_conj_phase"] else 0.0),
        offsets=True,
        common_std_rad=None if None in std else float(np.median(std)),
        slope_std=o["slope_std_rad_per_subcarrier"].get("median", 0.0),
        independent_rad=o["independent_rad"].get("median", 0.0),
        psd_grid_hz=w["grid_hz"],
        moving_psd=[float(v) if np.isfinite(v) else None for v in _nanmedian(psd)],
        moving_shares=w["path_shares"] or [1.0],
    )
    for key in ("noise_rel", "gain_wobble_rel", "slope_std", "independent_rad", "burst_phase_rad"):
        p[key] = p[key] * k
    p["burst_sizes_rel"] = [v * k for v in p["burst_sizes_rel"]]
    return p


def _nanmedian(rows):
    rows = np.asarray(rows, dtype=float)
    return [float(np.median(c[np.isfinite(c)])) if np.isfinite(c).any() else np.nan for c in rows.T]


def packet_timing_from_profile(profile, recording=None):
    """packet_times() arguments (rate_hz, gaps_per_min, gap_ms, resolution_ms) from the recipe."""
    t = profile["simulator"]["packet_timing"]
    names = [recording] if recording is not None else list(t["packets_per_s"]["values"])
    gap_icdf = t.get("gap_ms_icdf")
    gaps = (list(np.interp((np.arange(100) + 0.5), np.linspace(0, 100, len(gap_icdf)), gap_icdf))
            if gap_icdf else [11.0])
    return dict(rate_hz=_value(t["packets_per_s"], names), gaps_per_min=_value(t["gaps_per_min"], names) or 0.0,
                gap_ms=gaps, resolution_ms=_value(t["resolution_ms"], names) or 1.0)
