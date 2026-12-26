"""
Tuner (task T14): random search over a method's settings on validation windows, same budget
for every method, then the chosen settings on all validation windows for the Round 1 table.

Ranking rule: 50 trials per method, the same validation windows and the same seeds for every
method. The score is the main score, mean in-band NMSE (1 to 200 Hz). Lower is better.

How it stays fair:
  - the tuning windows are a fixed subset of the split, picked from the manifest with
    --subset-seed only, so every method is tuned on exactly the same windows
  - windows whose target has no energy in the band (nobody moving) are left out up front, so
    every trial is scored on the same set
  - a trial that crashes or returns non-finite output scores +inf and is kept in the log
  - trials are drawn with --seed, so a rerun gives the same trials

Search space file (YAML or JSON), one entry per setting:
    f_lo:  {type: float, low: 0.5, high: 5, log: true}
    f_hi:  {type: float, low: 20, high: 200}
    order: {type: choice, values: [2, 4, 6]}
    constraints: ["f_lo < f_hi"]            # optional, only "a < b" and "a <= b"
Settings not listed keep the registry's starting setting (Devika's YAML), so a fixed setting such
as overlap can simply be left out. The first trial is the registry's starting settings when it
has them, or --start if given (it counts toward the 50).

Run from phase_model_study/:
    python -m benchmark.tuner --windows path/to/manifest.csv --split val --method bandpass \\
        --space configs/search_spaces/bandpass.yaml --pipeline conj --trials 50 --final
Writes results/tuning/<method>__<pipeline>__trials.csv and __best.json; with --final also
appends the best setting's rows for all windows of the split to results/results.csv (round 1).

Stopping and going on (a power cut, a cloud time limit, Ctrl-C): every finished trial is saved at
once to results/tuning/<method>__<pipeline>__trials.jsonl, and every finished window of the final
run to __final.jsonl. Run the same command again and it goes on from there, with the same trials
and the same result as one run without a stop. Changing anything that would change the result
(method, pipeline, seed, search space, starting settings, tuning windows, band, cutoff, or the
code of the methods, pipelines, metrics or runner) is refused; --fresh starts over. A larger
--trials goes on with the next trials of the same series.
--max-minutes stops cleanly after the trial that passes the limit (exit code 75: run again).
The final rows go into results.csv once, all together, even across stops. One tuner at a time
per --out-dir: parallel runs need their own --out-dir.
"""

import argparse
import csv
import hashlib
import io
import json
import os
import time
from pathlib import Path

import numpy as np

from benchmark.metrics import bandlimit
from benchmark.runner import (BAND_DEFAULT, COLUMNS, CUTOFF_DEFAULT, build_method, list_windows,
                              load_defaults, run, score_window)

EXIT_PAUSED = 75          # stopped by --max-minutes; run the same command again


def load_space(path):
    path = Path(path)
    text = path.read_text()
    if path.suffix in (".yaml", ".yml"):
        import yaml
        space = yaml.safe_load(text)
    else:
        space = json.loads(text)
    constraints = space.pop("constraints", []) or []
    for name, spec in space.items():
        kind = spec.get("type")
        if kind in ("float", "int"):
            if not spec["low"] < spec["high"]:
                raise ValueError(f"{name}: low must be below high")
            if spec.get("log") and spec["low"] <= 0:
                raise ValueError(f"{name}: log scale needs low > 0")
        elif kind == "choice":
            if not spec.get("values"):
                raise ValueError(f"{name}: choice needs values")
        else:
            raise ValueError(f"{name}: unknown type {kind!r}")
    return space, [parse_constraint(c) for c in constraints]


def parse_constraint(text):
    for op in ("<=", "<"):
        if op in text:
            a, b = (x.strip() for x in text.split(op))
            return a, op, b
    raise ValueError(f"constraint {text!r}: only 'a < b' or 'a <= b'")


def satisfies(params, constraints):
    for a, op, b in constraints:
        if a in params and b in params:
            if op == "<" and not params[a] < params[b]:
                return False
            if op == "<=" and not params[a] <= params[b]:
                return False
    return True


def sample(space, constraints, rng, max_tries=1000):
    for _ in range(max_tries):
        p = {}
        for name, spec in space.items():
            if spec["type"] == "choice":
                p[name] = spec["values"][int(rng.integers(len(spec["values"])))]
            else:
                lo, hi = float(spec["low"]), float(spec["high"])
                v = float(np.exp(rng.uniform(np.log(lo), np.log(hi)))) if spec.get("log") else float(rng.uniform(lo, hi))
                p[name] = int(round(v)) if spec["type"] == "int" else round(v, 6)
        if satisfies(p, constraints):
            return p
    raise RuntimeError("could not draw settings that satisfy the constraints")


def tuning_subset(windows, max_windows, subset_seed=0):
    windows = sorted(windows, key=str)
    if not max_windows or len(windows) <= max_windows:
        return windows
    rng = np.random.default_rng(subset_seed)
    pick = sorted(rng.choice(len(windows), size=max_windows, replace=False))
    return [windows[i] for i in pick]


def scorable(windows, pipeline, band, target="pipeline"):
    """Windows whose target has energy inside the band (the rest have no defined NMSE)."""
    key = f"theta_clean_{pipeline}" if target == "pipeline" else "true_hp_path_delta"
    keep = []
    for p in windows:
        with np.load(p, allow_pickle=False) as z:
            if key not in z.files:
                continue
            fs = float(z["fs"])
            if np.linalg.norm(bandlimit(np.asarray(z[key], dtype=float), fs, *band)) > 1e-12:
                keep.append(p)
    return keep


def score_trial(windows, method, params, pipeline, registry, band, cutoff, fit_windows):
    t0 = time.perf_counter()
    try:
        rows = run(windows, method, params, pipeline, registry, band, "pipeline", 1, fit_windows, cutoff)
        vals = np.array([float(r["nmse_inband"]) for r in rows], dtype=float)
        score = float(vals.mean()) if len(vals) and np.all(np.isfinite(vals)) else float("inf")
        err = "" if np.isfinite(score) else "non-finite score"
    except Exception as e:                       # a crash is a failed trial, not a stop
        score, err = float("inf"), f"{type(e).__name__}: {e}"
    return score, err, (time.perf_counter() - t0)


def plan_trials(space, constraints, trials, seed=0, start=None, base_params=None):
    """The settings of every trial, drawn up front: trial 0 is the starting settings when given,
    the rest are random draws with this seed. The same series as drawing one by one, so trial i
    is the same however many trials are asked for."""
    rng = np.random.default_rng(seed)
    base = dict(base_params or {})
    return [{**base, **start} if (i == 0 and start) else {**base, **sample(space, constraints, rng)}
            for i in range(trials)]


class Paused(Exception):
    """Raised by tune() when max_seconds is reached; the finished trials are in the checkpoint."""

    def __init__(self, done, total):
        super().__init__(f"stopped after {done} of {total} trials")
        self.done, self.total = done, total


# ---- checkpoint files: one JSON object per line, the first one describes the run -------------

def _append_line(path, obj):
    """Append one line and make sure it is on disk before going on."""
    with open(path, "a", encoding="utf-8") as fh:
        fh.write(json.dumps(obj, sort_keys=True) + "\n")
        fh.flush()
        os.fsync(fh.fileno())


def read_checkpoint(path):
    """(meta, entries) from a checkpoint file, or (None, []) if there is none. A line cut off by a
    power cut is dropped and the file is cut back to the last whole line."""
    path = Path(path)
    if not path.exists():
        return None, []
    data = path.read_bytes()
    good, keep = [], 0
    for raw in data.split(b"\n")[:-1]:          # the piece after the last newline is cut off
        try:
            good.append(json.loads(raw))
        except (json.JSONDecodeError, UnicodeDecodeError):
            break
        keep += len(raw) + 1
    if keep < len(data):
        with open(path, "r+b") as fh:
            fh.truncate(keep)
    if not good:
        return None, []
    return good[0], good[1:]


def _ids(paths):
    """How a checkpoint names windows: file name and size, so the same windows can be found
    again on another machine (paths differ) but a regenerated set is not taken for the old one."""
    return [[Path(p).name, Path(p).stat().st_size] for p in paths]


ROOT = Path(__file__).resolve().parents[1]
CODE_FILES = ("methods/**/*.py", "vendor/**/*.py", "benchmark/pipelines.py", "benchmark/metrics.py",
              "benchmark/runner.py", "benchmark/reference.py")


def code_fingerprint():
    """sha256 of the code a score depends on (methods, Devika's copied methods, pipelines,
    metrics, runner). Saved progress made with other code is not mixed with new trials."""
    h = hashlib.sha256()
    files = sorted({f for pat in CODE_FILES for f in ROOT.glob(pat) if "__pycache__" not in f.parts})
    for f in files:
        h.update(str(f.relative_to(ROOT)).encode())
        h.update(f.read_bytes())
    return h.hexdigest()


def _canon(obj):
    return json.loads(json.dumps(obj, sort_keys=True))


def check_meta(path, have, want):
    if _canon(have) != _canon(want):
        diff = sorted(k for k in set(have) | set(want) if _canon(have.get(k)) != _canon(want.get(k)))
        raise SystemExit(f"{path} is from a different run (differs in: {', '.join(diff)}). "
                         f"Use the same settings to go on, or --fresh to start over.")


def tune(windows, method, space, constraints, pipeline="conj", registry="benchmark.reference",
         trials=50, seed=0, start=None, band=BAND_DEFAULT, cutoff=CUTOFF_DEFAULT, fit_windows=(),
         base_params=None, checkpoint=None, meta=None, max_seconds=None):
    """base_params: settings used for anything the space does not list. start: first trial.
    checkpoint: file that keeps finished trials (resumed if it exists and meta matches).
    max_seconds: stop (raise Paused) once this much time has passed, after the current trial."""
    plan = plan_trials(space, constraints, trials, seed, start, base_params)
    log = []
    if checkpoint is not None:
        checkpoint = Path(checkpoint)
        meta = dict(meta or {}, kind="tuning")
        have, done = read_checkpoint(checkpoint)
        if have is None:
            checkpoint.parent.mkdir(parents=True, exist_ok=True)
            checkpoint.write_text("")
            _append_line(checkpoint, meta)
        else:
            check_meta(checkpoint, have, meta)
            for r in done[:trials]:
                i = r["trial"]
                if i != len(log) or r["params_json"] != json.dumps(plan[i], sort_keys=True):
                    raise SystemExit(f"{checkpoint}: trial {i} does not match this run; use --fresh")
                log.append(r)
            if log:
                print(f"  going on from {checkpoint.name}: {len(log)} of {trials} trials done", flush=True)
    t_start = time.monotonic()
    for i in range(len(log), trials):
        if max_seconds is not None and time.monotonic() - t_start >= max_seconds:
            raise Paused(len(log), trials)
        params = plan[i]
        score, err, secs = score_trial(windows, method, params, pipeline, registry, band, cutoff, fit_windows)
        r = dict(trial=i, params_json=json.dumps(params, sort_keys=True), mean_nmse_inband=score,
                 n_windows=len(windows), seconds=round(secs, 2), error=err)
        if checkpoint is not None:
            _append_line(checkpoint, r)
        log.append(r)
        print(f"  trial {i:2d}  {score:.4f}  {params}" + (f"  ({err})" if err else ""), flush=True)
    best = min(log, key=lambda r: r["mean_nmse_inband"])
    return best, log


def _write_atomic(path, text):
    tmp = Path(str(path) + ".tmp")
    with open(tmp, "w", encoding="utf-8", newline="") as fh:
        fh.write(text)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)


def _csv_text(rows, header):
    buf = io.StringIO(newline="")
    w = csv.DictWriter(buf, fieldnames=COLUMNS)
    if header:
        w.writeheader()
    w.writerows(rows)
    return buf.getvalue()


def final_run(windows, method, params, pipeline, registry, band, round_no, fit, cutoff, out_dir, stem,
              max_seconds=None):
    """The best setting on all windows of the split, then its rows into results.csv once.
    Each finished window is kept in <stem>__final.jsonl, so a stop loses at most one window.
    Returns the rows. The rows reach results.csv as the same bytes runner.write_rows writes."""
    out_dir = Path(out_dir)
    part = out_dir / "tuning" / f"{stem}__final.jsonl"
    mark = out_dir / "tuning" / f"{stem}__final.json"
    results = out_dir / "results.csv"
    meta = dict(kind="final", method=method, params=params, pipeline=pipeline, registry=registry,
                band=list(band), round=round_no, cutoff=cutoff, windows=_ids(windows), fit_windows=_ids(fit),
                code=code_fingerprint())

    if mark.exists():
        m = json.loads(mark.read_text())
        if m["status"] == "done":
            if _canon(m["meta"]) == _canon(meta):
                print(f"final: already in {results} ({m['rows']} rows), nothing to do")
                return None
            raise SystemExit(f"{results} already has final rows of {method} from a different setting or "
                             f"window set ({mark}). Take those rows out and delete {mark}, then rerun.")
        check_meta(mark, m["meta"], meta)            # half written: finish exactly those rows
    have, done = read_checkpoint(part)
    if have is not None and _canon(have) != _canon(meta):
        print("  final: the best setting or the windows changed since the last stop; final run starts again")
        part.unlink()
        have, done = None, []
    if have is None:
        part.parent.mkdir(parents=True, exist_ok=True)
        part.write_text("")
        _append_line(part, meta)
    for k, r in enumerate(done):
        if r["window"] != Path(windows[k]).name:
            raise SystemExit(f"{part}: window {k} does not match this run; use --fresh")
    if done:
        print(f"  final: going on, {len(done)} of {len(windows)} windows done", flush=True)

    t_start, method_obj = time.monotonic(), None
    for k in range(len(done), len(windows)):
        if max_seconds is not None and time.monotonic() - t_start >= max_seconds:
            raise Paused(len(done), len(windows))
        if method_obj is None:
            method_obj = build_method(method, params, pipeline, registry, fit, cutoff)
        row = score_window(windows[k], method_obj, method, params, pipeline, band, "pipeline", round_no, cutoff)
        e = dict(window=Path(windows[k]).name, line=_csv_text([row], header=False),
                 nmse_inband=None if row["nmse_inband"] == "" else float(row["nmse_inband"]))
        _append_line(part, e)
        done.append(e)

    # into results.csv: note where our rows start, then write them; a stop in between is undone
    # on the next run by cutting results.csv back to that point (only if what follows is ours)
    if mark.exists() and json.loads(mark.read_text())["status"] == "appending":
        start = json.loads(mark.read_text())["start_byte"]
    else:
        start = results.stat().st_size if results.exists() else 0
        _write_atomic(mark, json.dumps(dict(status="appending", start_byte=start, meta=meta), indent=2))
    text = (_csv_text([], header=True) if start == 0 else "") + "".join(e["line"] for e in done)
    blob = text.encode("utf-8")
    results.parent.mkdir(parents=True, exist_ok=True)
    with open(results, "a+b") as fh:
        fh.seek(start)
        tail = fh.read()
        if not blob.startswith(tail):
            raise SystemExit(f"{results} changed after byte {start} since the final run began; "
                             f"not writing. Check the file, then use --fresh.")
        fh.truncate(start)
        fh.seek(start)
        fh.write(blob)
        fh.flush()
        os.fsync(fh.fileno())
    _write_atomic(mark, json.dumps(dict(status="done", start_byte=start, rows=len(done), meta=meta), indent=2))
    return done


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--windows", required=True)
    ap.add_argument("--split", default="val")
    ap.add_argument("--method", required=True)
    ap.add_argument("--space", required=True, help="search space file (.yaml or .json)")
    ap.add_argument("--pipeline", default="conj")
    ap.add_argument("--registry", default="benchmark.reference")
    ap.add_argument("--trials", type=int, default=50)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--start", default=None,
                    help="JSON settings for the first trial (default: the registry's starting settings)")
    ap.add_argument("--max-windows", type=int, default=100, help="tuning subset size (0 = all)")
    ap.add_argument("--subset-seed", type=int, default=0)
    ap.add_argument("--band", nargs=2, type=float, default=list(BAND_DEFAULT))
    ap.add_argument("--cutoff", type=float, default=CUTOFF_DEFAULT)
    ap.add_argument("--fit-split", default=None)
    ap.add_argument("--final", action="store_true", help="run the best setting on all windows of the split")
    ap.add_argument("--round", type=int, default=1)
    ap.add_argument("--out-dir", default="results")
    ap.add_argument("--max-minutes", type=float, default=None,
                    help="stop cleanly after this long (exit code 75); the same command goes on")
    ap.add_argument("--fresh", action="store_true", help="throw away saved progress and start over")
    args = ap.parse_args(argv)

    space, constraints = load_space(args.space)
    all_windows = list_windows(args.windows, args.split)
    if not all_windows:
        raise SystemExit("no windows found (check --windows and --split)")
    band = tuple(args.band)
    usable = scorable(all_windows, args.pipeline, band)
    sub = tuning_subset(usable, args.max_windows, args.subset_seed)
    fit = list_windows(args.windows, args.fit_split) if args.fit_split else ()
    print(f"{args.method} on {args.pipeline}: {len(all_windows)} windows in '{args.split}', "
          f"{len(usable)} with motion in the band, tuning on {len(sub)}, {args.trials} trials")

    out = Path(args.out_dir) / "tuning"
    out.mkdir(parents=True, exist_ok=True)
    stem = f"{args.method}__{args.pipeline}"
    ckpt = out / f"{stem}__trials.jsonl"
    if args.fresh:
        mark = out / f"{stem}__final.json"
        if mark.exists() and json.loads(mark.read_text()).get("status") == "done":
            raise SystemExit(f"{args.method} rows are already in {args.out_dir}/results.csv from an earlier "
                             f"final run. Take them out (or use a new --out-dir), delete {mark}, then rerun.")
        for f in (ckpt, out / f"{stem}__final.jsonl", mark, out / f"{stem}__best.json"):
            f.unlink(missing_ok=True)

    base = load_defaults(args.registry).get(args.method, {})
    start = json.loads(args.start) if args.start else (base or None)
    meta = dict(method=args.method, pipeline=args.pipeline, registry=args.registry, seed=args.seed,
                start=start, base=base, space=dict(space, constraints=[list(c) for c in constraints]),
                tuning_windows=_ids(sub), split=args.split, band=list(band), cutoff=args.cutoff,
                fit_windows=_ids(fit), code=code_fingerprint())
    deadline = None if args.max_minutes is None else time.monotonic() + 60 * args.max_minutes
    left = lambda: None if deadline is None else max(deadline - time.monotonic(), 0.0)
    try:
        best, log = tune(sub, args.method, space, constraints, args.pipeline, args.registry, args.trials,
                         args.seed, start, band, args.cutoff, fit, base, checkpoint=ckpt, meta=meta,
                         max_seconds=left())
    except Paused as p:
        print(f"paused: {p}. Run the same command again to go on.")
        raise SystemExit(EXIT_PAUSED)
    _write_atomic(out / f"{stem}__trials.csv", _rows_csv(log))
    if not np.isfinite(best["mean_nmse_inband"]):
        raise SystemExit("every trial failed; see the trials file")
    summary = dict(method=args.method, pipeline=args.pipeline, params=json.loads(best["params_json"]),
                   starting_settings=base, first_trial=start,
                   mean_nmse_inband_tuning=best["mean_nmse_inband"], trials=args.trials, seed=args.seed,
                   tuning_windows=[str(p) for p in sub], split=args.split, band=list(band), cutoff=args.cutoff)
    _write_atomic(out / f"{stem}__best.json", json.dumps(summary, indent=2))
    print(f"best: {best['params_json']}  mean in-band NMSE {best['mean_nmse_inband']:.4f} (trial {best['trial']})")

    if args.final:
        try:
            rows = final_run(usable, args.method, summary["params"], args.pipeline, args.registry, band,
                             args.round, fit, args.cutoff, args.out_dir, stem, max_seconds=left())
        except Paused as p:
            print(f"paused in the final run: {p} windows. Run the same command again to go on.")
            raise SystemExit(EXIT_PAUSED)
        if rows is not None:
            vals = [e["nmse_inband"] for e in rows if e["nmse_inband"] is not None]
            print(f"final: {len(rows)} windows, mean in-band NMSE {np.mean(vals):.4f} -> {args.out_dir}/results.csv")


def _rows_csv(log):
    buf = io.StringIO(newline="")
    w = csv.DictWriter(buf, fieldnames=list(log[0].keys()))
    w.writeheader()
    w.writerows(log)
    return buf.getvalue()


if __name__ == "__main__":
    main()
