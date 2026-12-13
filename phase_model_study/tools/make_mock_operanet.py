"""
Build mock OPERAnet files (MATLAB v7.3 table layout) with a known ground truth.

Used to validate the real-data scripts before running them on real recordings:
  * "single": 9 links from core/simulator.py with a known moving/static ratio.
              Validates experiments/exp4_real_ratio.py.
  * "array" : one transmitter, three receive antennas half a wavelength apart, shared random
              per-packet phase offsets, realistic noise, optional blocking of the line-of-sight
              path while walking. Validates experiments/exp5_real_phase.py (test A) and
              experiments/exp5b_diagnostics.py.

The file layout matches what core/operanet_loader.py reads (text columns as MATLAB string
objects in #subsystem#/MCOS, complex CSI columns as compound real/imag datasets).

Run from phase_model_study/:
    python -m tools.make_mock_operanet single --ratio 0.1 --out data/mock_single_0.1.mat
    python -m tools.make_mock_operanet array  --ratio 0.2 --noise 0.04 --out data/mock_array_0.2.mat
"""

import argparse
from dataclasses import replace

import h5py
import numpy as np

from core.simulator import SimulationConfig, generate_csi

CARRIER = 5.745e9
C_LIGHT = 3e8
MATLAB_CLASS_ID = 3707764736  # header word MATLAB writes for opaque objects


def encode_strings(strs):
    """Serialise a list of str the way MATLAB stores a 'string' array (uint64 words)."""
    lens = [len(s) for s in strs]
    codes = np.frombuffer("".join(strs).encode("utf-16-le"), dtype="<u2")
    codes = np.concatenate([codes, np.zeros((-len(codes)) % 4, "<u2")])
    head = np.array([1, 2, len(strs), 1], np.uint64)
    return np.concatenate([head, np.array(lens, np.uint64), codes.view("<u8").astype(np.uint64)])


def clock_times(n, fs, start_s=10 * 3600):
    t = start_s + np.arange(n) / fs
    return [f"{int(x // 3600):02d}:{int((x % 3600) // 60):02d}:{x % 60:06.3f}" for x in t]


def write_table(path, labels, links_csi, fs, exp_no="exp_999", person="One", room="1"):
    """links_csi: dict link name -> (N, 30) complex array."""
    n = len(labels)
    text_names = ["timestamp", "activity", "exp_no", "person_id", "room_no"]
    text_vals = [clock_times(n, fs), list(labels), [exp_no] * n, [person] * n, [room] * n]
    cdt = np.dtype([("real", "<f8"), ("imag", "<f8")])
    with h5py.File(path, "w") as f:
        refs = f.create_group("#refs#")
        sub = f.create_group("#subsystem#")
        sdata = [refs.create_dataset(f"S{k}", data=encode_strings(v)) for k, v in enumerate(text_vals)]
        cells = [refs.create_dataset(f"H{k}", data=np.array([[MATLAB_CLASS_ID, 2, 1, 1, k + 1, 1]], np.uint32))
                 for k in range(len(text_names))]
        names = list(text_names)
        for link, arr in links_csi.items():
            for s in range(arr.shape[1]):
                names.append(f"{link}_sub{s + 1}")
                x = np.zeros((1, n), cdt)
                x["real"], x["imag"] = arr[:, s].real, arr[:, s].imag
                cells.append(refs.create_dataset(f"C{link}{s}", data=x))
        name_ds = [refs.create_dataset(f"N{i}", data=np.array([[ord(c)] for c in nm], np.uint16))
                   for i, nm in enumerate(names)]
        rt = h5py.ref_dtype
        names_ref = refs.create_dataset("NAMES", data=np.array([[d.ref] for d in name_ds], dtype=rt))
        data_ref = refs.create_dataset("DATA", data=np.array([[d.ref] for d in cells], dtype=rt))
        meta = refs.create_dataset("meta", data=np.zeros((1, 10), np.uint8))
        empty = refs.create_dataset("empty", data=np.zeros(2, np.uint64))
        mcos = [meta, empty] + sdata + [data_ref, names_ref]
        sub.create_dataset("MCOS", data=np.array([[d.ref for d in mcos]], dtype=rt))
        f.create_dataset("wifi_csi_1", data=np.array([[MATLAB_CLASS_ID, 2, 1, 1, 1, 1]], np.uint32))


def build_single(path, ratio_amp, fs=1600.0, seg_s=2.0):
    """9 links from the simulator. Returns the true moving/static ratio (mean over links)."""
    links = [f"tx{t}rx{r}" for t in (1, 2, 3) for r in (1, 2, 3)]
    plan = [("noactivity", None), ("walk", "walking"), ("noactivity", None),
            ("sit", "sitting_standing"), ("noactivity", None), ("walk", "arm_swing")]
    csi, labels, truth = {}, [], []
    for li, link in enumerate(links):
        parts, static = [], None
        for seg, (lab, motion) in enumerate(plan):
            cfg = replace(SimulationConfig(), sampling_rate=fs, duration=seg_s, random_seed=100 + li)
            d = generate_csi(cfg, motion or "walking", "physical", phase_offset=False, dip_mode="random",
                             hp_amplitude=0.0 if motion is None else ratio_amp, motion_jitter=0.0)
            parts.append(d["csi"])
            if li == 0:
                labels += [lab] * d["csi"].shape[0]
            if motion is None and seg == 0:
                static = np.mean(np.abs(d["csi"].mean(axis=0)))
        csi[link] = np.concatenate(parts, axis=0)
        truth.append(ratio_amp / static)
    write_table(path, labels, csi, fs, exp_no="exp_999")
    return float(np.mean(truth))


def build_array(path, ratio, fs=1600.0, seed=0, offsets=True, noise=0.04, shadow=0.0,
                walk_speed=1.0, seg_s=5.0):
    """One transmitter, three receive antennas. Returns the true moving/static ratio."""
    rng = np.random.default_rng(seed)
    lam = C_LIGHT / CARRIER
    spacing = lam / 2
    freqs = CARRIER + (np.arange(30) - 14.5) * 1.25e6
    k = 2 * np.pi * freqs[None, :] / C_LIGHT
    seg = int(seg_s * fs)
    t = np.arange(seg) / fs
    plan = ["noactivity", "walk", "noactivity", "sit", "noactivity", "walk"]

    n_static = 6
    st_amp = np.r_[1.0, rng.uniform(0.2, 0.5, n_static - 1)]
    st_len = np.r_[3.0, rng.uniform(4, 9, n_static - 1)]
    st_aoa = rng.uniform(-np.pi / 2, np.pi / 2, n_static)
    hum_aoa = rng.uniform(-np.pi / 2, np.pi / 2)

    dist, labels = [], []
    for lab in plan:
        if lab == "walk":
            d = 4.0 - walk_speed * t
        elif lab == "sit":
            d = 4.0 + 0.4 / (1 + np.exp(-10 * (t - 2.5)))
        else:
            d = np.full(seg, 4.0)
        dist.append(d)
        labels += [lab] * seg
    D = np.concatenate(dist)
    lab_arr = np.array(labels)
    n = len(D)
    moving = np.isin(lab_arr, ["walk", "sit"])[:, None]

    # while walking, the body can partly block the line-of-sight path (smooth dip, small phase shift)
    block = np.ones((n, 1))
    if shadow > 0:
        starts = np.flatnonzero((lab_arr[1:] == "walk") & (lab_arr[:-1] != "walk")) + 1
        ramp = np.sin(np.pi * t / t[-1]) ** 2
        for i0 in starts:
            block[i0:i0 + seg, 0] = 1 - shadow * ramp
    blocked = block - 1
    los_phase_shift = np.exp(1j * 0.8 * blocked / shadow) if shadow > 0 else 1.0

    off = np.exp(1j * rng.uniform(-np.pi, np.pi, n)) if offsets else np.ones(n)
    links, static_mag, a_h = {}, None, None
    for rx in range(3):
        steer = rx * spacing
        S = sum(st_amp[p] * np.exp(-1j * k * (st_len[p] + steer * np.sin(st_aoa[p]))) for p in range(n_static))
        S = np.broadcast_to(S, (n, 30))
        if static_mag is None:
            static_mag = np.mean(np.abs(S[0]))
            a_h = ratio * static_mag
        s_los = st_amp[0] * np.exp(-1j * k * (st_len[0] + steer * np.sin(st_aoa[0])))
        S = S + blocked * s_los * los_phase_shift
        human_moving = a_h * np.exp(-1j * k * (D[:, None] + steer * np.sin(hum_aoa)))
        human_still = a_h * np.exp(-1j * k * (4.0 + steer * np.sin(hum_aoa)))
        H = S + np.where(moving, human_moving, human_still)
        w = (rng.standard_normal((n, 30)) + 1j * rng.standard_normal((n, 30))) * noise * static_mag
        links[f"tx1rx{rx + 1}"] = (H + w) * off[:, None]
    write_table(path, labels, links, fs, exp_no="exp_998")
    return ratio


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("kind", choices=["single", "array"])
    ap.add_argument("--ratio", type=float, required=True,
                    help="single: human amplitude (LoS = 1); array: moving/static ratio")
    ap.add_argument("--out", required=True)
    ap.add_argument("--noise", type=float, default=0.04, help="array only, relative to |static|")
    ap.add_argument("--shadow", type=float, default=0.0, help="array only, 0..1 LoS blocking while walking")
    ap.add_argument("--walk-speed", type=float, default=1.0, help="array only, path-length rate in m/s")
    ap.add_argument("--no-offsets", action="store_true", help="array only")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    if args.kind == "single":
        r = build_single(args.out, args.ratio)
    else:
        r = build_array(args.out, args.ratio, seed=args.seed, offsets=not args.no_offsets,
                        noise=args.noise, shadow=args.shadow, walk_speed=args.walk_speed)
    print(f"wrote {args.out}  (true moving/static ratio = {r:.3f})")


if __name__ == "__main__":
    main()
