"""
Round 2 on simulated windows (docs/ranking_rule.md): the finalists from Round 1, with the settings
Round 1 tuned (no retuning), plus identity, on all 4 pipelines, on the test windows.

    python -m benchmark.round2_sim --windows path/to/manifest.csv --round1 merged/results.csv \\
        --methods stft_mask swt_pca hg_sparse --out-dir results/round2_sim

--round1 is either the Round 1 output folder (holds tuning/<method>__conj__best.json) or the merged
results.csv of the cloud run. A finalist without Round 1 settings stops the run.

The report, round2_sim.md:
  1. ranking per pipeline, main condition (physical model, moving person), with the tie rule
  2. the same scores split by noise level, person-to-room ratio, offset type and motion. With --by
     any other key of the windows' meta_json can be added. A value is only as fair as the windows
     behind it: every row shows how many there are
  3. pipelines compared by Doppler match: the strongest frequency of the output against the true
     Doppler of the person's path, median error in Hz. NMSE has a different target on every
     pipeline, so it never compares pipelines
  4. purity: conj output against the person's own path phase, one extra table
  5. paper-model windows, if there are any, on their own. They never count for the ranking
Windows without motion have no target and are left out everywhere.

Every (method, pipeline) is saved when it is done, in <out-dir>/cells/. Started again with the same
windows, code and settings, the run goes on from there; if one of them changed it stops (--fresh
starts over). results.csv has the runner's columns, round 2.
"""

import argparse
import csv
import json
import os
import shutil
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

from benchmark import runner, stats
from benchmark.cloud_round1 import data_key
from benchmark.metrics import doppler_error_hz
from benchmark.pipelines import VARIANTS
from benchmark.round2_real import round1_settings

EXTRA = ["method", "params_json", "pipeline", "window_id", "doppler_err_hz", "purity_nmse_inband"]
RATIO_EDGES = (0.1, 0.2, 0.35)
SNR_STEP = 5.0                   # more than 6 different noise levels are grouped in steps of this
SLICES = (("snr_db", "noise level (SNR, dB)"), ("ratio", "person-to-room ratio"),
          ("offset_model", "phase offsets"), ("motion", "motion"))


class _Keep:
    """A method that remembers its last output, so it runs once per window for all scores."""

    def __init__(self, method):
        self.method, self.last = method, None

    def extract_human(self, theta, fs):
        self.last = np.asarray(self.method.extract_human(theta, fs), dtype=float)
        return self.last


class _Replay:
    def __init__(self, out):
        self.out = out

    def extract_human(self, theta, fs):
        return self.out


def person_doppler_hz(path):
    """Doppler of the person's own path, (T-1,) in Hz, from true_hp_path_delta (its phase change
    per sample; one column per subcarrier is averaged). None if the window has none."""
    with np.load(path, allow_pickle=False) as z:
        if "true_hp_path_delta" not in z.files:
            return None, None
        d = np.asarray(z["true_hp_path_delta"], dtype=float)
        fs = float(z["fs"])
    return (d if d.ndim == 1 else d.mean(axis=1)) * fs / (2 * np.pi), fs


def score_cell(windows, name, params, pipeline, registry):
    """Rows for results.csv and the extra scores of one method on one pipeline."""
    keep = _Keep(runner.build_method(name, params, pipeline, registry))
    rows, extra = [], []
    for p in windows:
        row = runner.score_window(p, keep, name, params, pipeline, runner.BAND_DEFAULT, "pipeline", 2,
                                  runner.CUTOFF_DEFAULT)
        x = dict(method=name, params_json=row["params_json"], pipeline=pipeline, window_id=row["window_id"],
                 doppler_err_hz="", purity_nmse_inband="")
        fd, fs = person_doppler_hz(p)
        if fd is not None:
            x["doppler_err_hz"] = doppler_error_hz(keep.last, fd, fs, f_hi=runner.CUTOFF_DEFAULT)
            if pipeline == "conj":
                x["purity_nmse_inband"] = runner.score_window(
                    p, _Replay(keep.last), name, params, pipeline, runner.BAND_DEFAULT, "purity", 2,
                    runner.CUTOFF_DEFAULT)["nmse_inband"]
        rows.append(row)
        extra.append(x)
    return rows, extra


def _write_csv(path, rows, columns):
    """Whole file or nothing, so a power cut never leaves half a cell."""
    tmp = Path(str(path) + ".tmp")
    with open(tmp, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=columns)
        w.writeheader()
        w.writerows(rows)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)


def _read_csv(path):
    with open(path, newline="") as fh:
        return list(csv.DictReader(fh))


def _open_run(out, key, split, settings, fresh):
    """Checks that a started run is the same run, and notes the settings."""
    f = out / "run.json"
    if fresh and (out / "cells").exists():
        shutil.rmtree(out / "cells")
        f.unlink(missing_ok=True)
    old = json.loads(f.read_text()) if f.exists() else dict(key=key, split=split, settings={})
    changed = [n for n, v in (("the windows or the scoring code", old["key"] != key), ("the split", old["split"] != split)) if v]
    changed += [f"the settings of {m}" for m, p in settings.items() if old["settings"].get(m, p) != p]
    if changed:
        raise SystemExit(f"{out} holds a run with other inputs ({', '.join(changed)} changed). "
                         f"Use another --out-dir, or --fresh to start over.")
    old["settings"].update(settings)
    (out / "cells").mkdir(parents=True, exist_ok=True)
    f.write_text(json.dumps(old, indent=2, sort_keys=True))


def _num(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return float("nan")


def _label(key, value, many):
    """The group a window belongs to, as (sort key, text)."""
    v = _num(value)
    if key == "ratio" and np.isfinite(v):
        i = int(np.searchsorted(RATIO_EDGES, v, side="right"))
        e = RATIO_EDGES
        return i, (f"below {e[0]:g}" if i == 0 else f"{e[-1]:g} and up" if i == len(e) else f"{e[i - 1]:g} to {e[i]:g}")
    if np.isfinite(v):
        if many:
            lo = SNR_STEP * np.floor(v / SNR_STEP)
            return lo, f"{lo:g} to {lo + SNR_STEP:g}"
        return v, f"{v:g}"
    return (float("inf"), str(value)) if str(value) not in ("", "None") else (float("inf"), "not given")


def slice_table(rows, value_of, key):
    """{(sort key, group text): ({method: mean score}, windows)}, on the windows scored for every method."""
    by = defaultdict(dict)
    for r in rows:
        by[r["method"]][r["window_id"]] = _num(r["nmse_inband"])
    common = set.intersection(*[{w for w, v in d.items() if np.isfinite(v)} for d in by.values()]) if by else set()
    many = len({value_of[w] for w in common}) > 6
    groups = defaultdict(list)
    for w in common:
        groups[_label(key, value_of[w], many)].append(w)
    return {g: ({m: float(np.mean([d[w] for w in ws])) for m, d in by.items()}, len(ws))
            for g, ws in sorted(groups.items(), key=lambda kv: kv[0])}


def md_slices(table, title, methods):
    lines = [f"| {title} | Windows | " + " | ".join(methods) + " |", "|---|---|" + "---|" * len(methods)]
    for (_, text), (means, n) in table.items():
        best = min(means.values())
        lines.append(f"| {text} | {n} | " + " | ".join(
            f"**{means[m]:.3f}**" if means[m] == best else f"{means[m]:.3f}" for m in methods) + " |")
    return "\n".join(lines) + "\n"


def median_table(extra, column, pipelines, methods, windows):
    """{method: {pipeline: (median, windows)}} over `windows`."""
    out = defaultdict(dict)
    for m in methods:
        for pl in pipelines:
            v = [_num(r[column]) for r in extra if r["method"] == m and r["pipeline"] == pl and r["window_id"] in windows]
            v = [x for x in v if np.isfinite(x)]
            if v:
                out[m][pl] = (float(np.median(v)), len(v))
    return out


def read_meta(windows):
    """meta_json of every window, by window_id."""
    out = {}
    for p in windows:
        with np.load(p, allow_pickle=False) as z:
            out[str(z["window_id"])] = json.loads(str(z["meta_json"])) if "meta_json" in z.files else {}
    return out


def report(out, rows, extra, meta, pipelines, methods, by=()):
    is_main = lambda r: r["mode"] != "paper"
    main_rows = [r for r in rows if is_main(r)]
    paper_rows = [r for r in rows if not is_main(r)]
    main_ids = {r["window_id"] for r in main_rows}
    parts = ["# Round 2 on simulated test windows", "",
             "Settings as tuned in Round 1 (no retuning). In-band NMSE 1 to 200 Hz, lower is better. "
             "Rules: docs/ranking_rule.md.", ""]
    for pl in pipelines:
        sel = [r for r in main_rows if r["pipeline"] == pl]
        table, n = stats.simulation_table(sel, 2, pl)
        if not table:
            parts += [f"## {pl}", "", "No scored windows.", ""]
            continue
        parts += [f"## {pl}", "", stats.md_sim(table, n)]
        for key, title in list(SLICES) + [(k, k) for k in by]:
            value_of = {r["window_id"]: (r[key] if key in r else meta.get(r["window_id"], {}).get(key, "")) for r in sel}
            st = slice_table(sel, value_of, key)
            if len(st) > 1:
                parts += [f"By {title} (mean, best in bold):", "", md_slices(st, title, methods)]
            elif st:
                parts += [f"By {title}: all windows are \"{next(iter(st))[1]}\", nothing to compare.", ""]
    dop = median_table(extra, "doppler_err_hz", pipelines, methods, main_ids)
    if dop:
        parts += ["## Pipelines compared: Doppler match", "",
                  "Median gap in Hz between the strongest frequency of the output and the person's true Doppler. "
                  "Lower is better. One frequency step is 4 Hz.", "",
                  "| Method | " + " | ".join(pipelines) + " |", "|---|" + "---|" * len(pipelines)]
        parts += [f"| {m} | " + " | ".join(f"{dop[m][p][0]:.1f}" if p in dop[m] else "" for p in pipelines) + " |" for m in methods]
        parts += [""]
    pur = median_table(extra, "purity_nmse_inband", ["conj"], methods, main_ids)
    if pur:
        parts += ["## Purity (conj, extra row, not part of the ranking)", "",
                  "Output against the phase of the person's own path. Median in-band NMSE.", "",
                  "| Method | Purity NMSE | Windows |", "|---|---|---|"]
        parts += [f"| {m} | {pur[m]['conj'][0]:.3f} | {pur[m]['conj'][1]} |" for m in methods if "conj" in pur[m]] + [""]
    if paper_rows:
        parts += ["## Paper-model windows (shown only, never ranked)", ""]
        for pl in pipelines:
            table, n = stats.simulation_table([r for r in paper_rows if r["pipeline"] == pl], 2, pl)
            if table:
                parts += [f"### {pl}", "", stats.md_sim(table, n)]
    text = "\n".join(parts)
    (out / "round2_sim.md").write_text(text)
    return text


def run(windows_src, round1, methods, registry="methods.registry", pipelines=VARIANTS, split="test",
        out_dir="results/round2_sim", by=(), fresh=False):
    settings = round1_settings(round1, methods)
    classes, _ = runner.load_registry(registry)
    unknown = [m for m in settings if m not in classes]
    if unknown:
        raise SystemExit(f"not in registry {registry}: {unknown}")
    for m, p in settings.items():               # every setting is checked before hours of work
        try:
            classes[m](**p)
        except (TypeError, ValueError) as exc:
            raise SystemExit(f"Round 1 settings for {m} do not fit the method now: {exc}. "
                             f"Retune it in Round 1 (was the method changed after tuning?)")
    windows = runner.list_windows(windows_src, split)
    if not windows:
        raise SystemExit(f"no '{split}' windows in {windows_src}")
    for p in windows[:1]:
        with np.load(p, allow_pickle=False) as z:
            missing = [f"theta_clean_{pl}" for pl in pipelines if f"theta_clean_{pl}" not in z.files]
        if missing:
            raise SystemExit(f"{p} has no {', '.join(missing)}: run benchmark.check_contract on the set, "
                             f"or choose --pipelines")
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    _open_run(out, data_key(windows_src), split, settings, fresh)
    print(f"{len(windows)} {split} windows, {len(settings)} methods, {len(pipelines)} pipelines")

    rows, extra = [], []
    for pl in pipelines:
        for m, params in settings.items():
            cell, more = out / "cells" / f"{m}__{pl}.csv", out / "cells" / f"{m}__{pl}__extra.csv"
            if not cell.exists():                       # written last, so it marks a finished cell
                t0 = time.time()
                r, x = score_cell(windows, m, params, pl, registry)
                _write_csv(more, x, EXTRA)
                _write_csv(cell, r, runner.COLUMNS)
                print(f"{pl:20s} {m:22s} done in {(time.time() - t0) / 60:.1f} min", flush=True)
            else:
                print(f"{pl:20s} {m:22s} already done")
            rows += _read_csv(cell)
            extra += _read_csv(more)
    _write_csv(out / "results.csv", rows, runner.COLUMNS)
    _write_csv(out / "round2_extra.csv", extra, EXTRA)
    text = report(out, rows, extra, read_meta(windows), list(pipelines), list(settings), by)
    print("\n" + text)
    print(f"written to {out}/: round2_sim.md, results.csv, round2_extra.csv")
    return rows, extra


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--windows", required=True, help="manifest.csv of the simulated benchmark set")
    ap.add_argument("--round1", required=True, help="Round 1 output folder, or the merged results.csv of the cloud run")
    ap.add_argument("--methods", nargs="+", required=True, help="the finalists, including HG")
    ap.add_argument("--registry", default="methods.registry")
    ap.add_argument("--pipelines", nargs="+", default=list(VARIANTS), choices=VARIANTS)
    ap.add_argument("--split", default="test")
    ap.add_argument("--by", nargs="*", default=[], help="more meta_json keys to split the scores by")
    ap.add_argument("--out-dir", default="results/round2_sim")
    ap.add_argument("--fresh", action="store_true", help="throw away a started run in --out-dir")
    args = ap.parse_args(argv)
    run(args.windows, args.round1, args.methods, args.registry, args.pipelines, args.split, args.out_dir,
        args.by, args.fresh)


if __name__ == "__main__":
    main()
