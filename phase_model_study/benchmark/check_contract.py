"""
Benchmark contract check (K-D3): does a simulated benchmark set follow Contract v1, and does it
run through our runner, tuner and statistics? For Devika's generator output
(comparison/sim/make_benchmark.py, guide D6). It only reads the windows; it never changes them.

Checks (each PASS, WARN or FAIL; FAIL means the runner or the ranking would go wrong):

  M  manifest     manifest.csv with 'path' and 'split'; every file there, none twice; relative
                  paths (so the set can move between machines); file hashes match if given
  F  fields       every Contract v1 field, readable without pickle, right type and shape:
                  csi complex (T, M, 2), fs > 0, t of length T on the uniform grid 1/fs,
                  label, environment_id, window_id, split, is_real false, still_flag, meta_json;
                  types other than Contract v1's that still work (complex128, 0/1 flags) only warn
  T  targets      theta_clean_<pipeline> for every pipeline and true_hp_path_delta, finite, in
                  the shape our runner's pipeline gives for that window (200 Hz cutoff)
  A  alignment    the target matches the window's own pipeline output in sign and time:
                  correlation of the two in 1 to 80 Hz and the lag where it peaks (a swapped
                  antenna pair makes it negative, a shifted target moves the peak off 0)
  D  meta         meta_json is a JSON object with the keys results.csv needs (mode, snr_db,
                  offset_model, ratio, seed) and the max Doppler
  S  splits       split names train/val/test, val and test present, manifest split = file
                  split, no environment in two splits, window_id unique, enough val windows
                  with motion for tuning (100)
  H  hashes       no CSI stored twice (even under another id), above all not across splits;
                  with --against, a second run of the generator gives the same windows: same
                  hash of every array, not of the file bytes (reproducible from the seeds)
  R  smoke test   identity, Devika's Butterworth and our PCA through the runner on every
                  pipeline, the purity target, 3 tuner trials and the statistics table

Run from phase_model_study/:
    python -m benchmark.check_contract --windows path/to/manifest.csv --out results/contract_check
    (add --against path/to/second_run/manifest.csv to check reproducibility)
Writes contract_report.md, contract_report.json and smoke_results.csv to --out.
Exit code 1 if any check fails.
"""

import argparse
import csv
import hashlib
import json
import tempfile
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from benchmark import runner, stats
from benchmark.metrics import bandlimit
from benchmark.pipelines import VARIANTS, make_theta

FIELDS = ("csi", "fs", "t", "label", "environment_id", "window_id", "split", "is_real", "still_flag",
          "meta_json")
TARGETS = tuple(f"theta_clean_{p}" for p in VARIANTS) + ("true_hp_path_delta",)
META_KEYS = ("mode", "snr_db", "offset_model", "ratio", "seed")
SPLITS = ("train", "val", "test")
CUTOFF = runner.CUTOFF_DEFAULT
BAND = runner.BAND_DEFAULT
ALIGN_BAND = (1.0, 80.0)
TUNING_WINDOWS = 100
EXAMPLES = 5

CHECKS = {
    "M1": "manifest.csv with 'path' and 'split' columns",
    "M2": "every listed file exists, none listed twice",
    "M3": "paths relative to the manifest",
    "M4": "file hashes in the manifest match",
    "F1": "every Contract v1 field present, readable without pickle",
    "F2": "csi complex (T, M, 2), finite",
    "F3": "fs above 0, t of length T on the uniform grid",
    "F4": "is_real false, still_flag true or false, text fields not empty",
    "F5": "csi stored as complex64, flags as true/false (Contract v1 types)",
    "T1": "theta_clean_<pipeline> for all 4 pipelines and true_hp_path_delta",
    "T2": "targets finite and in the runner's shapes",
    "T3": "moving windows have target energy in the scoring band",
    "A1": "target matches the window's pipeline output in sign and time",
    "D1": "meta_json is a JSON object",
    "D2": "meta_json has mode, snr_db, offset_model, ratio, seed",
    "D3": "meta_json has the max Doppler",
    "S1": "split names are train / val / test; val and test present",
    "S2": "manifest split matches the file's split",
    "S3": "no environment in two splits",
    "S4": "window_id unique",
    "S5": f"at least {TUNING_WINDOWS} val windows with motion (tuning subset)",
    "H1": "no CSI stored twice, above all not across splits",
    "H2": "second generator run gives the same windows (--against)",
    "R1": "runner: every pipeline, results columns filled, scores finite",
    "R2": "runner: purity target",
    "R3": "tuner: 3 trials of butterworth_bandpass on val",
    "R4": "statistics table from the smoke results",
}


class Report:
    def __init__(self):
        self.items = {}

    def add(self, cid, status, detail="", examples=()):
        assert status in ("PASS", "WARN", "FAIL", "SKIP")
        self.items[cid] = dict(id=cid, check=CHECKS[cid], status=status, detail=detail,
                               examples=[str(e) for e in list(examples)[:EXAMPLES]])

    def from_problems(self, cid, problems, n, fail=True, ok_detail=""):
        """problems: list of (window, text). PASS if none."""
        if not problems:
            self.add(cid, "PASS", ok_detail or f"all {n} windows")
        else:
            self.add(cid, "FAIL" if fail else "WARN", f"{len(problems)} of {n} windows",
                     [f"{w}: {t}" for w, t in problems])

    @property
    def failed(self):
        return any(v["status"] == "FAIL" for v in self.items.values())

    def markdown(self, header):
        order = list(CHECKS)
        lines = [header, "", "| Check | | Result | Detail |", "|---|---|---|---|"]
        for cid in order:
            if cid in self.items:
                v = self.items[cid]
                lines.append(f"| {cid} | {v['check']} | **{v['status']}** | {v['detail']} |")
        lines.append("")
        for cid in order:
            v = self.items.get(cid)
            if v and v["examples"]:
                lines.append(f"{cid} examples:")
                lines += [f"- {e}" for e in v["examples"]]
                lines.append("")
        return "\n".join(lines)


# ---- reading ---------------------------------------------------------------------------------

def read_manifest(src):
    """(rows, base, problems for M1). rows: dicts with 'path' (Path) and the other columns."""
    src = Path(src)
    if src.is_dir():
        return ([dict(path=p, split=None, _rel=p.name) for p in sorted(src.glob("*.npz"))], src,
                ["no manifest.csv (a folder was given); the generator must write one (guide D6)"])
    with open(src, newline="") as fh:
        reader = csv.DictReader(fh)
        cols = reader.fieldnames or []
        rows = list(reader)
    problems = [f"no '{c}' column" for c in ("path", "split") if c not in cols]
    out = []
    for r in rows:
        if "path" not in r:
            continue
        p = Path(r["path"])
        out.append(dict(r, path=p if p.is_absolute() else src.parent / p, _rel=r["path"]))
    return out, src.parent, problems


def alignment(theta, target, fs, max_lag_s=0.1):
    """(correlation at lag 0, lag in samples of the strongest correlation within max_lag_s) of
    the pipeline output and the target, both limited to ALIGN_BAND, summed over subcarriers.
    None if either has no energy there."""
    a, b = bandlimit(theta, fs, *ALIGN_BAND), bandlimit(target, fs, *ALIGN_BAND)
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    if na == 0 or nb == 0:
        return None
    n = 2 * a.shape[0]
    xc = np.fft.irfft(np.sum(np.conj(np.fft.rfft(a, n, axis=0)) * np.fft.rfft(b, n, axis=0), axis=1), n)
    L = max(int(max_lag_s * fs), 1)
    lags = np.r_[np.arange(0, L + 1), np.arange(-L, 0)]
    vals = np.r_[xc[:L + 1], xc[-L:]]
    return float(xc[0] / (na * nb)), int(lags[np.argmax(np.abs(vals))])


def csi_hash(z):
    a = np.ascontiguousarray(z["csi"])
    return hashlib.sha256(str(a.dtype).encode() + str(a.shape).encode() + a.tobytes()).hexdigest()


def content_hash(z):
    """sha256 over every array of a window (name, dtype, shape, bytes), in name order."""
    h = hashlib.sha256()
    for k in sorted(z.files):
        a = np.ascontiguousarray(z[k])
        h.update(k.encode())
        h.update(str(a.dtype).encode())
        h.update(str(a.shape).encode())
        h.update(a.tobytes())
    return h.hexdigest()


def _text(z, k):
    v = z[k]
    return str(v.item()) if v.shape == () else None


def inspect(path):
    """Everything the checks need from one window, and its problems by check id."""
    info, prob = dict(path=str(path), scorable={}, align=None), defaultdict(list)
    try:
        z = np.load(path, allow_pickle=False)
    except Exception as e:
        prob["F1"].append(f"cannot read: {type(e).__name__}: {e}")
        return info, prob
    with z:
        files = set(z.files)
        missing = [k for k in FIELDS if k not in files]
        if missing:
            prob["F1"].append(f"missing {missing}")
        try:
            arrays = {k: z[k] for k in z.files}
        except ValueError as e:            # object arrays need pickle, which the runner refuses
            prob["F1"].append(f"a field needs pickle: {e}")
            return info, prob
        info["hash"] = content_hash(z)
        if "csi" in files:
            info["csi_hash"] = csi_hash(z)
    for k in ("label", "environment_id", "window_id", "split", "meta_json"):
        if k in arrays:
            v = arrays[k]
            info[k] = str(v.item()) if v.shape == () else None
            if info[k] is None:
                prob["F4"].append(f"{k} is an array of shape {v.shape}, not one value")
            elif not info[k].strip():
                prob["F4"].append(f"{k} is empty")

    csi = arrays.get("csi")
    if csi is not None:
        if not np.iscomplexobj(csi):
            prob["F2"].append(f"csi is {csi.dtype}, not complex")
        elif csi.dtype != np.complex64:
            prob["F5"].append(f"csi is {csi.dtype}; Contract v1 says complex64 (works, files are larger)")
        if csi.ndim != 3 or csi.shape[2] != 2:
            prob["F2"].append(f"csi shape {csi.shape}, expected (T, M, 2)")
        elif not np.all(np.isfinite(csi)):
            prob["F2"].append("csi has NaN or inf")
        info["shape"] = list(csi.shape)
    fs = arrays.get("fs")
    if fs is not None:
        if fs.shape != () or not np.issubdtype(fs.dtype, np.number) or not np.isfinite(fs) or float(fs) <= 0:
            prob["F3"].append(f"fs = {fs!r}")
            fs = None
        else:
            fs = float(fs)
            info["fs"] = fs
    t = arrays.get("t")
    if t is not None and csi is not None and fs is not None:
        if t.ndim != 1 or len(t) != csi.shape[0]:
            prob["F3"].append(f"t has shape {t.shape}, csi has {csi.shape[0]} packets")
        elif np.max(np.abs(np.diff(t) - 1.0 / fs)) > 1e-6 / fs + 1e-9:
            prob["F3"].append(f"t is not on the uniform grid 1/fs (largest step error "
                              f"{np.max(np.abs(np.diff(t) - 1.0 / fs)):.3g} s)")
    for k in ("is_real", "still_flag"):
        if k not in arrays:
            continue
        v = arrays[k]
        if v.shape != () or not (v.dtype == np.bool_ or (np.issubdtype(v.dtype, np.integer) and int(v) in (0, 1))):
            prob["F4"].append(f"{k} is {v.dtype} {v.shape}, not a single true/false")
        elif v.dtype != np.bool_:
            prob["F5"].append(f"{k} is {v.dtype} 0/1; Contract v1 says true/false (works)")
    if "is_real" in arrays and arrays["is_real"].shape == () and bool(arrays["is_real"]):
        prob["F4"].append("is_real is true in a simulated set")
    sf = arrays.get("still_flag")
    info["still"] = bool(sf) if sf is not None and sf.shape == () and "still_flag" not in str(prob.get("F4", [])) else None

    meta = None
    if info.get("meta_json") is not None:
        try:
            meta = json.loads(info["meta_json"])
        except json.JSONDecodeError as e:
            prob["D1"].append(f"meta_json is not JSON: {e}")
        if meta is not None and not isinstance(meta, dict):
            prob["D1"].append("meta_json is not an object")
            meta = None
    if meta is not None:
        miss = [k for k in META_KEYS if k not in meta]
        if miss:
            prob["D2"].append(f"meta_json has no {miss}")
        if not any("doppler" in k.lower() for k in meta):
            prob["D3"].append("meta_json has no max Doppler")
        if "seed" in meta and not (isinstance(meta["seed"], int) and not isinstance(meta["seed"], bool)):
            prob["D2"].append(f"seed is {meta['seed']!r}, not a whole number")
        info["meta"] = {k: meta.get(k) for k in META_KEYS}

    # targets against our runner's pipelines on this window
    miss_t = [k for k in TARGETS if k not in arrays]
    if miss_t:
        prob["T1"].append(f"missing {miss_t}")
    good_csi = (csi is not None and np.iscomplexobj(csi) and csi.ndim == 3 and csi.shape[2] == 2
                and np.all(np.isfinite(csi)) and fs)
    if good_csi:
        for p in VARIANTS:
            k = f"theta_clean_{p}"
            if k not in arrays:
                continue
            theta = make_theta(csi, fs, p, cutoff_hz=CUTOFF)
            tgt = np.asarray(arrays[k])
            if tgt.shape != theta.shape:
                prob["T2"].append(f"{k} shape {tgt.shape}, the pipeline gives {theta.shape}")
                continue
            if not np.all(np.isfinite(tgt)):
                prob["T2"].append(f"{k} has NaN or inf")
                continue
            info["scorable"][p] = bool(np.linalg.norm(bandlimit(tgt.astype(float), fs, *BAND)) > 1e-12)
            if p == "conj":
                info["align"] = alignment(theta, tgt.astype(float), fs)
        if "true_hp_path_delta" in arrays:
            hp = np.asarray(arrays["true_hp_path_delta"])
            T1 = csi.shape[0] - 1
            if not np.all(np.isfinite(hp)):
                prob["T2"].append("true_hp_path_delta has NaN or inf")
            elif not (hp.shape == (T1,) or hp.shape == (T1, csi.shape[1])):
                prob["T2"].append(f"true_hp_path_delta shape {hp.shape}, expected ({T1},) or ({T1}, {csi.shape[1]})")
    return info, prob


# ---- checks over the whole set ---------------------------------------------------------------

def check_set(src, against=None, smoke=True, smoke_windows=6, registry="methods.registry"):
    rep = Report()
    rows, base, m1 = read_manifest(src)
    rep.add("M1", "FAIL" if m1 else "PASS", "; ".join(m1) or f"{len(rows)} rows")
    if not rows:
        rep.add("M2", "FAIL", "no windows")
        return rep, [], {}

    missing = [r["_rel"] for r in rows if not Path(r["path"]).exists()]
    dup = [k for k, c in Counter(str(r["path"]) for r in rows).items() if c > 1]
    rep.add("M2", "FAIL" if missing or dup else "PASS",
            f"{len(missing)} missing, {len(dup)} listed twice" if missing or dup else f"{len(rows)} files",
            [f"missing: {m}" for m in missing] + [f"twice: {d}" for d in dup])
    if not m1:
        absolute = [r["_rel"] for r in rows if Path(r["_rel"]).is_absolute()]
        rep.add("M3", "WARN" if absolute else "PASS",
                f"{len(absolute)} absolute paths" if absolute else "all relative", absolute)
        hcol = next((c for c in ("sha256", "hash", "md5") if c in rows[0]), None)
        if hcol is None:
            rep.add("M4", "WARN", "no hash column; a sha256 per file would let both of us check the copy")
        else:
            bad = []
            for r in rows:
                if not Path(r["path"]).exists():
                    continue
                want = r[hcol].split(":")[-1].strip().lower()
                algo = hashlib.md5 if len(want) == 32 else hashlib.sha256
                if algo(Path(r["path"]).read_bytes()).hexdigest() != want:
                    bad.append(r["_rel"])
            rep.add("M4", "FAIL" if bad else "PASS", f"{len(bad)} do not match" if bad else f"'{hcol}' matches", bad)

    present = [r for r in rows if Path(r["path"]).exists()]
    infos, probs = [], defaultdict(list)
    for r in present:
        info, prob = inspect(r["path"])
        info["manifest_split"] = r.get("split")
        info["rel"] = r["_rel"]
        info["ok"] = not any(c in prob for c in ("F1", "F2", "F3", "F4", "T2", "D1"))
        infos.append(info)
        for cid, texts in prob.items():
            probs[cid] += [(r["_rel"], t) for t in texts]
    n = len(infos)
    for cid in ("F1", "F2", "F3", "F4", "T1", "T2", "D1", "D2"):
        rep.from_problems(cid, probs[cid], n)
    rep.from_problems("D3", probs["D3"], n, fail=False)
    rep.from_problems("F5", probs["F5"], n, fail=False)

    # T3: moving windows (still_flag false) need target energy in the band, still ones need not
    no_energy = [(i["rel"], f"no energy in {BAND} Hz for {p}") for i in infos if i.get("still") is False
                 for p, ok in i["scorable"].items() if not ok]
    rep.from_problems("T3", no_energy, n, fail=False)

    # A1: the target lines up with the window's own pipeline output (sign and time)
    al = [(i["rel"], *i["align"]) for i in infos if i["align"] is not None and i.get("still") is False]
    if not al:
        rep.add("A1", "SKIP", "no moving window with a conj target")
    else:
        c = np.array([x[1] for x in al])
        off = [(w, f"correlation {r:.2f}, best lag {lag} samples") for w, r, lag in al if r < 0 or abs(lag) > 2]
        med = float(np.median(c))
        status = ("FAIL" if med < 0 or len(off) > len(al) / 2 else
                  "WARN" if med < 0.2 or off else "PASS")
        rep.add("A1", status, f"correlation in {ALIGN_BAND[0]:g} to {ALIGN_BAND[1]:g} Hz: median {med:.2f}, "
                f"lowest {c.min():.2f}; best lag not 0 in {sum(abs(x[2]) > 2 for x in al)} of {len(al)} windows "
                f"(noise lowers the correlation; a swapped antenna pair makes it negative, a shifted target moves the lag)", off)

    # splits
    splits = Counter(i.get("split") for i in infos)
    bad_names = [s for s in splits if s not in SPLITS]
    lacking = [s for s in ("val", "test") if s not in splits]
    rep.add("S1", "FAIL" if bad_names or lacking else "PASS",
            f"splits {dict(splits)}" + (f"; unknown {bad_names}" if bad_names else "")
            + (f"; missing {lacking}" if lacking else ""))
    if m1:
        rep.add("S2", "SKIP", "no manifest split column")
    else:
        rep.from_problems("S2", [(i["rel"], f"manifest '{i['manifest_split']}', file '{i.get('split')}'")
                                 for i in infos if i["manifest_split"] != i.get("split")], n)
    env_splits = defaultdict(set)
    for i in infos:
        env_splits[i.get("environment_id")].add(i.get("split"))
    leak = {e: sorted(map(str, s)) for e, s in env_splits.items() if len(s) > 1}
    rep.add("S3", "FAIL" if leak else "PASS",
            f"{len(leak)} environments in more than one split" if leak else f"{len(env_splits)} environments",
            [f"{e}: {s}" for e, s in leak.items()])
    ids = Counter(i.get("window_id") for i in infos)
    twice = [w for w, c in ids.items() if c > 1]
    rep.add("S4", "FAIL" if twice else "PASS", f"{len(twice)} ids used twice" if twice else f"{len(ids)} ids", twice)
    val_moving = sum(1 for i in infos if i.get("split") == "val" and i["scorable"].get("conj"))
    rep.add("S5", "PASS" if val_moving >= TUNING_WINDOWS else "WARN",
            f"{val_moving} val windows with motion on conj")

    # hashes: the same CSI twice (even under another id) is a copy; across splits it leaks
    by_hash = defaultdict(list)
    for i in infos:
        if "csi_hash" in i:
            by_hash[i["csi_hash"]].append(i)
    dups = [g for g in by_hash.values() if len(g) > 1]
    cross = [g for g in dups if len({i.get("split") for i in g}) > 1]
    rep.add("H1", "FAIL" if cross else ("WARN" if dups else "PASS"),
            f"{len(dups)} windows stored more than once, {len(cross)} across splits" if dups else "every window different",
            [", ".join(i["rel"] for i in g) for g in (cross or dups)])
    if against:
        rows2, _, _ = read_manifest(against)
        h2 = {}
        for r in rows2:
            if Path(r["path"]).exists():
                with np.load(r["path"], allow_pickle=False) as z:
                    wid = _text(z, "window_id") if "window_id" in z.files else r["_rel"]
                    h2[wid] = content_hash(z)
        h1 = {i.get("window_id"): i.get("hash") for i in infos}
        diff = [w for w in h1 if h2.get(w) != h1[w]]
        extra = sorted(set(h2) - set(h1))
        rep.add("H2", "FAIL" if diff or extra else "PASS",
                f"{len(diff)} windows differ or are missing, {len(extra)} only in the second run" if diff or extra
                else f"all {len(h1)} windows identical", diff + extra)
    else:
        rep.add("H2", "SKIP", "no --against (run the generator twice with the same seeds to check)")

    smoke_rows = []
    if smoke:
        smoke_rows = smoke_test(rep, infos, smoke_windows, registry)
    summary = dict(windows=n, splits=dict(splits), environments=len(env_splits),
                   labels=dict(Counter(i.get("label") for i in infos)),
                   still=sum(1 for i in infos if i.get("still")),
                   fs=sorted({i.get("fs") for i in infos if i.get("fs")}),
                   shapes=sorted({tuple(i["shape"]) for i in infos if "shape" in i}),
                   snr_db=sorted({str((i.get("meta") or {}).get("snr_db")) for i in infos}),
                   ratio=_spread([(i.get("meta") or {}).get("ratio") for i in infos]))
    return rep, smoke_rows, summary


def _spread(x):
    x = np.array([v for v in x if isinstance(v, (int, float)) and np.isfinite(v)], dtype=float)
    if not len(x):
        return None
    return dict(min=float(x.min()), median=float(np.median(x)), max=float(x.max()), n=int(len(x)))


def _has(path, key):
    with np.load(path, allow_pickle=False) as z:
        return key in z.files


def smoke_test(rep, infos, k, registry):
    """A few windows of each split through the runner, tuner and stats."""
    usable = [i for i in infos if i["ok"] and i["scorable"].get("conj")]
    if not usable:
        for cid in ("R1", "R2", "R3", "R4"):
            rep.add(cid, "SKIP", "no window passes the field and target checks")
        return []
    pick = []
    for s in SPLITS:
        pick += [Path(i["path"]) for i in usable if i.get("split") == s][:k]
    rows, problems = [], []
    methods = (("identity", "benchmark.reference", {}),
               ("butterworth_bandpass", registry, None), ("pca_denoise", registry, None))
    for name, reg, params in methods:
        p = runner.load_defaults(reg).get(name, {}) if params is None else params
        for pipe in VARIANTS:
            have = [w for w in pick if _has(w, f"theta_clean_{pipe}")]
            if not have:
                continue
            try:
                got = runner.run(have, name, p, pipe, reg)
            except Exception as e:
                problems.append((f"{name} / {pipe}", f"{type(e).__name__}: {e}"))
                continue
            for r in got:
                empty = [c for c in ("mode", "snr_db", "offset_model", "ratio", "seed", "env_id", "window_id", "split")
                         if r.get(c, "") == ""]
                if empty:
                    problems.append((f"{name} / {pipe} / {r['window_id']}", f"empty columns {empty}"))
                if not np.isfinite(float(r["nmse_inband"])):
                    problems.append((f"{name} / {pipe} / {r['window_id']}", "in-band NMSE not finite"))
            rows += got
    rep.from_problems("R1", problems, len(rows), ok_detail=f"{len(rows)} rows, 3 methods x pipelines x {len(pick)} windows")

    pur = [w for w in pick if _has(w, "true_hp_path_delta")]
    if not pur:
        rep.add("R2", "SKIP", "no true_hp_path_delta")
    else:
        try:
            got = runner.run(pur, "identity", {}, "conj", "benchmark.reference", target="purity")
            bad = [r["window_id"] for r in got if not np.isfinite(float(r["nmse_inband"]))]
            rep.add("R2", "FAIL" if bad else "PASS", f"{len(got)} windows", bad)
        except Exception as e:
            rep.add("R2", "FAIL", f"{type(e).__name__}: {e}")

    val = [Path(i["path"]) for i in usable if i.get("split") == "val"][:k]
    if not val:
        rep.add("R3", "SKIP", "no val windows")
    else:
        from benchmark.tuner import load_space, tune
        try:
            space, cons = load_space(Path(__file__).resolve().parents[1] / "configs/search_spaces/butterworth_bandpass.yaml")
            best, _ = tune(val, "butterworth_bandpass", space, cons, "conj", registry, trials=3, seed=0,
                           start=runner.load_defaults(registry).get("butterworth_bandpass"))
            ok = np.isfinite(best["mean_nmse_inband"])
            rep.add("R3", "PASS" if ok else "FAIL", f"best of 3 trials: {best['mean_nmse_inband']:.4f}")
        except Exception as e:
            rep.add("R3", "FAIL", f"{type(e).__name__}: {e}")

    try:
        with tempfile.TemporaryDirectory() as d:
            runner.write_rows(rows, Path(d) / "r.csv")
            with open(Path(d) / "r.csv", newline="") as fh:
                back = list(csv.DictReader(fh))
        table, n = stats.simulation_table(back, pipeline="conj")
        rep.add("R4", "PASS" if table else "FAIL", f"{len(table)} methods ranked on {n} windows")
    except Exception as e:
        rep.add("R4", "FAIL", f"{type(e).__name__}: {e}")
    return rows


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--windows", required=True, help="manifest.csv of the set (or a folder of .npz)")
    ap.add_argument("--against", default=None, help="manifest.csv of a second run with the same seeds")
    ap.add_argument("--out", default="results/contract_check")
    ap.add_argument("--no-smoke", action="store_true")
    ap.add_argument("--smoke-windows", type=int, default=6, help="windows per split in the smoke test")
    ap.add_argument("--registry", default="methods.registry")
    args = ap.parse_args(argv)

    rep, smoke_rows, summary = check_set(args.windows, args.against, not args.no_smoke,
                                         args.smoke_windows, args.registry)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    head = (f"# Contract v1 check of {args.windows}\n\n"
            f"{summary.get('windows', 0)} windows, splits {summary.get('splits')}, "
            f"{summary.get('environments')} environments, labels {summary.get('labels')}, "
            f"still {summary.get('still')}, fs {summary.get('fs')}, shapes {summary.get('shapes')}, "
            f"SNR {summary.get('snr_db')}, ratio {summary.get('ratio')}\n\n"
            f"Overall: **{'FAIL' if rep.failed else 'PASS'}**")
    text = rep.markdown(head)
    (out / "contract_report.md").write_text(text + "\n")
    (out / "contract_report.json").write_text(json.dumps(dict(summary=_jsonable(summary),
                                                              checks=list(rep.items.values()),
                                                              failed=rep.failed), indent=2))
    if smoke_rows:
        (out / "smoke_results.csv").unlink(missing_ok=True)
        runner.write_rows(smoke_rows, out / "smoke_results.csv")
    print(text)
    print(f"\nwritten: {out}/contract_report.md, contract_report.json" + (", smoke_results.csv" if smoke_rows else ""))
    raise SystemExit(1 if rep.failed else 0)


def _jsonable(x):
    if isinstance(x, dict):
        return {str(k): _jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_jsonable(v) for v in x]
    return x


if __name__ == "__main__":
    main()
