"""
Real-data scores for a method (task K5, guide T16): activity classifier and motion-band proxy.

Real windows have no target, so NMSE cannot be used. Two scores instead:

1. Classifier. Every window goes through pipeline -> method; a fixed set of simple features is
   taken from the method's output; a random forest (same settings for every method) predicts
   the activity. Splits never mix one person (or one room) between training and testing:
     - leave-one-person-out over the development persons (One, Two, Three, Six)
     - room 1 -> room 2 and room 2 -> room 1
   Reported: accuracy and macro-F1 per fold.
   Held-out mode (--heldout, final numbers only): train on all four development persons, test
   on each held-out person (Five: heldout_final, Seven: heldout_extra). A development run refuses
   to start if held-out windows are in its rows.
2. Motion-band proxy. For each recording: median energy of the method's output inside the band
   during moving windows / the same during still windows ('noactivity'). Higher = the method keeps
   more motion relative to what it lets through when nobody moves. Empty-room windows
   ('background') are not used here: with nobody in the room they are quieter than a person
   standing still and would flatter every method.
   If a method flattens the still windows completely (no energy left), the proxy reads inf and
   still_flat gives the share of still windows that came out flat (added 19 Dec 2026; ordinary
   values are unchanged).
   The proxy uses the central part of each window (0.2 s cut from each end). Zero-phase filters
   ring at the ends of a 2 s window and that ringing adds energy to still windows, which lowers the
   proxy for reasons that have nothing to do with motion (experiments/check_bandpass_edges.py:
   with the edges cut, a 1-200 Hz Butterworth reads 20.0x against identity 21.1x; on whole
   windows 13.4x against 17.0x). Set once on 18 Dec 2026, before any method was compared. The
   classifier features still use the whole window, unchanged since they were frozen.

Features (per window, from the method output est, shape (T, M), at 500 Hz):
  log energy in 6 bands (1-5, 5-10, 10-20, 20-40, 40-80, 80-200 Hz, summed over subcarriers),
  log total variance, spectral centroid, dominant frequency, variation of energy over 0.25 s
  frames, share of variance in the first principal component across subcarriers.
Feature set v2 (default): the log energies are taken relative to their recording's median (all
windows, no labels), and the forest weights classes evenly. v1 is the raw version of the first run.

Run from phase_model_study/:
    python -m benchmark.classifier --windows ~/research/data/operanet_windows/manifest.csv \\
        --method identity --pipeline conj
Appends to results/classifier.csv and results/proxy.csv.
"""

import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score

from benchmark.pipelines import make_theta
from benchmark.runner import load_defaults, load_registry

FS_OUT = 500.0
BANDS = [(1, 5), (5, 10), (10, 20), (20, 40), (40, 80), (80, 200)]
ACTIVITIES = ["noactivity", "walk", "sit", "stand", "liedown", "standfromlie", "bodyrotate"]
DEV_PERSONS = ["One", "Two", "Three", "Six"]
HELDOUT_SPLITS = ("heldout_final", "heldout_extra")    # split names written by the export tool


def features(est, fs=FS_OUT):
    x = est - est.mean(axis=0)
    p = np.abs(np.fft.rfft(x, axis=0)) ** 2
    ps = p.sum(axis=1)
    f = np.fft.rfftfreq(x.shape[0], 1 / fs)
    band = [np.log10(ps[(f >= lo) & (f < hi)].sum() + 1e-12) for lo, hi in BANDS]
    tot = ps[f >= 1].sum() + 1e-12
    centroid = float((f * ps)[f >= 1].sum() / tot)
    dom = float(f[f >= 1][np.argmax(ps[f >= 1])]) if np.any(f >= 1) else 0.0
    n = int(0.25 * fs)
    frames = [np.sum(x[s:s + n] ** 2) for s in range(0, x.shape[0] - n + 1, n)]
    frame_var = float(np.std(np.log10(np.asarray(frames) + 1e-12))) if frames else 0.0
    sv = np.linalg.svd(x, compute_uv=False) ** 2
    pc1 = float(sv[0] / max(sv.sum(), 1e-12))
    return np.array(band + [np.log10(np.var(x) + 1e-12), centroid, dom, frame_var, pc1])


PROXY_TRIM_S = 0.2   # cut from each end of a window before the proxy (see docstring)


def band_energy(est, fs, f_lo, f_hi, trim_s=PROXY_TRIM_S):
    n = int(round(trim_s * fs))
    x = est[n:len(est) - n] if n and len(est) > 2 * n + 8 else est
    x = x - x.mean(axis=0)
    p = (np.abs(np.fft.rfft(x, axis=0)) ** 2).sum(axis=1)
    f = np.fft.rfftfreq(x.shape[0], 1 / fs)
    return float(p[(f >= f_lo) & (f <= f_hi)].sum())


def read_manifest(path, splits=("dev",)):
    path = Path(path).expanduser()
    rows = [r for r in csv.DictReader(open(path)) if r["split"] in splits]
    for r in rows:
        r["abs_path"] = str(path.parent / r["path"])
    return rows


def process(rows, method, pipeline, cutoff_hz, band):
    """Run pipeline + method on every window. Returns feature matrix, per-window band energy, runtime."""
    X, E, t_ms = [], [], []
    for i, r in enumerate(rows):
        z = np.load(r["abs_path"])
        theta = make_theta(z["csi"], float(z["fs"]), pipeline, cutoff_hz=cutoff_hz, t=z["t"], fs_out=FS_OUT)
        t0 = time.perf_counter()
        est = np.asarray(method.extract_human(theta, FS_OUT), dtype=float)
        t_ms.append((time.perf_counter() - t0) * 1e3)
        if est.shape != theta.shape:
            raise ValueError(f"method returned {est.shape} for input {theta.shape}")
        X.append(features(est))
        E.append(band_energy(est, FS_OUT, *band))
        if (i + 1) % 500 == 0:
            print(f"  {i + 1}/{len(rows)} windows", flush=True)
    return np.array(X), np.array(E), float(np.median(t_ms))


def folds(rows, heldout=False):
    persons = np.array([r["person"] for r in rows])
    rooms = np.array([r["room"] for r in rows])
    splits = np.array([r.get("split", "dev") for r in rows])
    dev = splits == "dev"
    if heldout:
        # train on every development window, test on one held-out person at a time
        for sp in HELDOUT_SPLITS:
            for p in sorted(set(persons[splits == sp])):
                yield "heldout", f"{sp}_{p}", dev, (splits == sp) & (persons == p)
        return
    if not dev.all():
        raise ValueError("held-out windows in a development run; they are scored only with --heldout")
    for p in DEV_PERSONS:
        if (persons == p).any() and (persons != p).any():
            yield "leave_one_person_out", f"test_{p}", persons != p, persons == p
    for a, b in (("1", "2"), ("2", "1")):
        if (rooms == a).any() and (rooms == b).any():
            yield "cross_room", f"room{a}_to_room{b}", rooms == a, rooms == b


LEVEL_COLS = list(range(len(BANDS) + 1))      # the log-energy features (6 bands + total variance)


def normalise_per_recording(X, rows):
    """Feature set v2: subtract each recording's median from the log-energy features.

    Every room and every link has its own overall signal level, so absolute energies tell the
    classifier which room a window came from rather than what the person did. Using the median of
    all windows of the recording (no labels used) removes that level. Same for every method."""
    X = X.copy()
    recs = np.array([r["recording"] for r in rows])
    for rec in np.unique(recs):
        m = recs == rec
        X[np.ix_(m, LEVEL_COLS)] -= np.median(X[np.ix_(m, LEVEL_COLS)], axis=0)
    return X


def classify(X, y, rows, seed=0, feature_set="v2", heldout=False):
    if feature_set == "v2":
        X = normalise_per_recording(X, rows)
    out = []
    for kind, name, tr, te in folds(rows, heldout):
        clf = RandomForestClassifier(n_estimators=300, random_state=seed, n_jobs=-1,
                                     class_weight="balanced" if feature_set == "v2" else None)
        clf.fit(X[tr], y[tr])
        pred = clf.predict(X[te])
        out.append(dict(feature_set=feature_set, split_type=kind, fold=name, n_train=int(tr.sum()), n_test=int(te.sum()),
                        accuracy=accuracy_score(y[te], pred),
                        macro_f1=f1_score(y[te], pred, average="macro", labels=np.unique(y[te]), zero_division=0)))
    return out


def proxy(rows, E):
    out = []
    for rec in sorted({r["recording"] for r in rows}):
        idx = [i for i, r in enumerate(rows) if r["recording"] == rec]
        still = [E[i] for i in idx if rows[i]["label"] == "noactivity"]
        moving = [E[i] for i in idx if rows[i]["label"] not in ("noactivity", "background")]
        if still and moving:
            mov, sti = float(np.median(moving)), float(np.median(still))
            # A method can flatten still windows completely (PCA keeping no component). Then the
            # ratio is not a number to compare: it reads inf, and still_flat says how many still
            # windows came out flat. Ordinary ratios are unchanged.
            if sti > 1e-12 * mov:
                ratio = mov / sti
            else:
                ratio = float("inf") if mov > 0 else float("nan")
            flat = float(np.mean(np.asarray(still) <= 1e-12 * mov)) if mov > 0 else float("nan")
            out.append(dict(recording=rec, person=rows[idx[0]]["person"], room=rows[idx[0]]["room"],
                            motion_vs_still=ratio, still_flat=flat))
    return out


def score(rows, method, pipeline, cutoff_hz, band, seeds, feature_set="v2", heldout=False):
    """Pipeline + method on every window, then the classifier for each seed and the proxy.

    Returns (list of fold results per seed, proxy rows, median runtime in ms). In held-out mode
    the proxy covers only the held-out recordings (the development ones are in the normal run)."""
    X, E, t_med = process(rows, method, pipeline, cutoff_hz, band)
    y = np.array([r["label"] for r in rows])
    per_seed = [classify(X, y, rows, sd, feature_set, heldout) for sd in seeds]
    keep = [i for i, r in enumerate(rows) if (r.get("split", "dev") != "dev") == heldout]
    prox = proxy([rows[i] for i in keep], E[keep])
    for p in prox:
        p["windows"] = "heldout" if heldout else "dev"
    return per_seed, prox, t_med


def append_csv(path, rows):
    """Append rows; if the columns changed since the file was made, rewrite it with all columns."""
    if not rows:
        return
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    old = list(csv.DictReader(open(path))) if path.exists() else []
    fields = list(old[0].keys()) if old else []
    for k in rows[0]:
        if k not in fields:
            fields.append(k)
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields, restval="")
        w.writeheader()
        w.writerows(old + rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--windows", required=True, help="manifest.csv of the exported real windows")
    ap.add_argument("--method", required=True)
    ap.add_argument("--params", default=None,
                    help="method parameters as JSON (default: the registry's starting settings, else {})")
    ap.add_argument("--pipeline", default="conj")
    ap.add_argument("--registry", default="benchmark.reference")
    ap.add_argument("--cutoff", type=float, default=200.0, help="pipeline low-pass, Hz (band top)")
    ap.add_argument("--band", nargs=2, type=float, default=[2.0, 80.0], help="proxy band, Hz")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--seeds", type=int, nargs="*", default=None,
                    help="several forest seeds on the same features (features are computed once)")
    ap.add_argument("--features", choices=["v1", "v2"], default="v2",
                    help="v1: raw features (first baseline run); v2: per-recording level removed, balanced classes")
    ap.add_argument("--limit", type=int, default=0, help="use only this many windows (quick test)")
    ap.add_argument("--heldout", action="store_true",
                    help="final numbers only: train on the development persons, test on Five and Seven")
    ap.add_argument("--out-dir", default="results")
    args = ap.parse_args()

    splits = ("dev",) + HELDOUT_SPLITS if args.heldout else ("dev",)
    rows = [r for r in read_manifest(args.windows, splits) if r["label"] in ACTIVITIES]
    if args.heldout and not any(r["split"] != "dev" for r in rows):
        raise SystemExit("no held-out windows in the manifest: export them with --include-heldout")
    if args.limit:
        rng = np.random.default_rng(args.seed)
        rows = list(rng.choice(rows, size=min(args.limit, len(rows)), replace=False))
    methods, _ = load_registry(args.registry)
    params = json.loads(args.params) if args.params is not None else load_defaults(args.registry).get(args.method, {})
    method = methods[args.method](**params)

    print(f"{args.method} on {args.pipeline}: {len(rows)} windows", flush=True)
    seeds = args.seeds if args.seeds else [args.seed]
    all_cls, prox, t_med = score(rows, method, args.pipeline, args.cutoff, tuple(args.band), seeds,
                                 args.features, args.heldout)
    base = dict(method=args.method, params_json=json.dumps(params, sort_keys=True), pipeline=args.pipeline,
                runtime_ms_median=round(t_med, 3))
    for sd, cls in zip(seeds, all_cls):
        append_csv(Path(args.out_dir) / "classifier.csv", [{**base, "seed": sd, **c} for c in cls])
    append_csv(Path(args.out_dir) / "proxy.csv", [{**base, "seed": seeds[0], **p} for p in prox])
    if len(seeds) > 1:
        means = [np.mean([c["macro_f1"] for c in cls if c["split_type"] == "leave_one_person_out"]) for cls in all_cls]
        print(f"  seeds {seeds}: leave-one-person-out mean macro-F1 per seed {np.round(means, 3).tolist()}, "
              f"spread (max - min) {max(means) - min(means):.3f}")
    cls = all_cls[0]

    for c in cls:
        print(f"  {c['split_type']:22s} {c['fold']:16s} acc {c['accuracy']:.3f}  macro-F1 {c['macro_f1']:.3f}  "
              f"(train {c['n_train']}, test {c['n_test']})")
    lopo = [c["macro_f1"] for c in cls if c["split_type"] == "leave_one_person_out"]
    if lopo:
        print(f"  mean macro-F1, leave one person out: {np.mean(lopo):.3f}")
    if prox:
        print(f"  motion vs still (median over recordings): {np.median([p['motion_vs_still'] for p in prox]):.2f}x")


if __name__ == "__main__":
    main()
