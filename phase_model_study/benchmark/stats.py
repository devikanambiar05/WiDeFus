"""
Statistics and tables for the benchmark (task T15), following docs/ranking_rule.md.

Simulation (results.csv from benchmark/runner.py):
  - one row per method (and its params): mean in-band NMSE with a 95% bootstrap interval,
    resampling whole environments (rooms) when there are at least 5, otherwise windows
  - the winner is the lowest mean. A method is tied with the winner if its mean is within
    0.02 of it, or if a paired Wilcoxon test against the winner (same windows), Holm-corrected,
    is not significant at 0.05
  - windows where the target is all zeros (nobody moving) give no NMSE and are left out;
    only windows scored for every method are used, so all methods are compared on the same set

Real data (classifier.csv from benchmark/classifier.py):
  - per method: leave-one-person-out macro-F1 for each person (mean over seeds) and their mean
  - a method beats the identity baseline only if its mean is higher by more than 0.02 AND it is
    higher for at least 3 of the 4 persons
  - Round 2: the same table for each pipeline (each against identity on that pipeline), side by
    side, with the motion proxy (median over development recordings); held-out persons in a
    table of their own, reported only (one person cannot meet a 3-of-4 rule)

Run from phase_model_study/:
    python -m benchmark.stats --results results/results.csv --round 1 --pipeline conj
    python -m benchmark.stats --classifier results/classifier.csv --pipeline conj
Writes Markdown tables to results/ (and LaTeX with --latex).
"""

import argparse
import csv
from pathlib import Path

import numpy as np
from scipy.stats import wilcoxon

TIE_NMSE = 0.02
TIE_F1 = 0.02
ALPHA = 0.05
DEV_PERSONS = ["One", "Two", "Three", "Six"]


def _f(x):
    try:
        v = float(x)
    except (TypeError, ValueError):
        return np.nan
    return v


def holm(pvals):
    """Holm step-down correction. Returns adjusted p-values in the input order."""
    p = np.asarray(pvals, dtype=float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (len(p) - rank) * p[i])
        adj[i] = min(running, 1.0)
    return adj


def bootstrap_ci(values, groups=None, n_boot=2000, seed=0):
    """95% interval of the mean. Resamples whole groups if given, else single values."""
    rng = np.random.default_rng(seed)
    values = np.asarray(values, dtype=float)
    if groups is None:
        means = [rng.choice(values, size=len(values)).mean() for _ in range(n_boot)]
    else:
        groups = np.asarray(groups)
        ids = np.unique(groups)
        by = {g: values[groups == g] for g in ids}
        means = []
        for _ in range(n_boot):
            pick = rng.choice(ids, size=len(ids))
            means.append(np.concatenate([by[g] for g in pick]).mean())
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def simulation_table(rows, round_no=None, pipeline=None, split=None, score="nmse_inband"):
    """rows: dicts from results.csv. Returns a list of result dicts, best first."""
    sel = [r for r in rows
           if (round_no is None or str(r["round"]) == str(round_no))
           and (pipeline is None or r["pipeline"] == pipeline)
           and (split is None or r["split"] == split)]
    keyed = {}
    for r in sel:
        k = (r["method"], r["params_json"])
        keyed.setdefault(k, {})[r["window_id"]] = (_f(r[score]), r["env_id"])
    if not keyed:
        return [], 0
    common = set.intersection(*[{w for w, (v, _) in d.items() if np.isfinite(v)} for d in keyed.values()])
    common = sorted(common)
    if not common:
        return [], 0
    envs = [next(iter(keyed.values()))[w][1] for w in common]
    by_group = len(set(envs)) >= 5
    out = []
    for (m, p), d in keyed.items():
        v = np.array([d[w][0] for w in common])
        lo, hi = bootstrap_ci(v, envs if by_group else None)
        out.append(dict(method=m, params_json=p, mean=float(v.mean()), ci_low=lo, ci_high=hi,
                        n_windows=len(common), values=v))
    out.sort(key=lambda r: r["mean"])
    best = out[0]
    others = out[1:]
    raw_p = []
    for r in others:
        diff = r["values"] - best["values"]
        raw_p.append(1.0 if np.allclose(diff, 0) else float(wilcoxon(r["values"], best["values"]).pvalue))
    adj = holm(raw_p) if raw_p else []
    best.update(p_holm="", tied_with_best=True, rank=1)
    for i, (r, pa) in enumerate(zip(others, adj), start=2):
        within = r["mean"] - best["mean"] <= TIE_NMSE
        r.update(p_holm=float(pa), tied_with_best=bool(within or pa >= ALPHA), rank=i)
    for r in out:
        r["ci_by"] = "environment" if by_group else "window"
        del r["values"]
    return out, len(common)


def real_table(rows, pipeline=None, baseline="identity"):
    sel = [r for r in rows if r.get("split_type") == "leave_one_person_out"
           and (pipeline is None or r["pipeline"] == pipeline)
           and r.get("feature_set") == "v2"]   # blank = the first (v1) run, made before the column existed
    per = {}
    for r in sel:
        k = (r["method"], r["params_json"])
        person = r["fold"].replace("test_", "")
        per.setdefault(k, {}).setdefault(person, []).append(_f(r["macro_f1"]))
    table = []
    for (m, p), d in per.items():
        scores = {q: float(np.mean(d[q])) for q in DEV_PERSONS if q in d}
        table.append(dict(method=m, params_json=p, mean=float(np.mean(list(scores.values()))), **scores))
    base = [t for t in table if t["method"] == baseline]
    for t in table:
        if not base or t["method"] == baseline:
            t["beats_baseline"] = ""
            continue
        b = base[0]
        higher = sum(t.get(q, np.nan) > b.get(q, np.nan) for q in DEV_PERSONS)
        t["vs_baseline"] = t["mean"] - b["mean"]
        t["persons_higher"] = int(higher)
        t["beats_baseline"] = bool(t["vs_baseline"] > TIE_F1 and higher >= 3)
    table.sort(key=lambda t: -t["mean"])
    return table


def pipeline_table(cls_rows, proxy_rows, pipelines, baseline="identity"):
    """Round 2: every (method, params) on every pipeline. Per cell: mean leave-one-person-out
    macro-F1, whether it beats identity on the same pipeline, and the median motion proxy over
    the development recordings. Returns {(method, params_json): {pipeline: cell}}."""
    out = {}
    for pl in pipelines:
        for t in real_table(cls_rows, pl, baseline):
            out.setdefault((t["method"], t["params_json"]), {})[pl] = dict(
                mean=t["mean"], beats_baseline=t["beats_baseline"],
                vs_baseline=t.get("vs_baseline"), persons_higher=t.get("persons_higher"))
    for (m, p), cells in out.items():
        for pl, c in cells.items():
            vals = [_f(r["motion_vs_still"]) for r in proxy_rows
                    if r["method"] == m and r["params_json"] == p and r["pipeline"] == pl
                    and r.get("windows", "") in ("", "dev")]
            c["proxy"] = float(np.median(vals)) if vals else None
    return out


def heldout_table(cls_rows):
    """Final numbers: macro-F1 and accuracy per held-out person (mean over seeds), per method,
    params and pipeline. Reported only."""
    per = {}
    for r in cls_rows:
        if r.get("split_type") != "heldout" or r.get("feature_set") != "v2":
            continue
        k = (r["method"], r["params_json"], r["pipeline"], r["fold"])
        per.setdefault(k, []).append((_f(r["macro_f1"]), _f(r["accuracy"])))
    return [dict(method=m, params_json=p, pipeline=pl, fold=f,
                 macro_f1=float(np.mean([v[0] for v in vals])), accuracy=float(np.mean([v[1] for v in vals])),
                 seeds=len(vals))
            for (m, p, pl, f), vals in sorted(per.items())]


def md_pipelines(table, pipelines):
    lines = ["Cell: mean leave-one-person-out macro-F1 / beats identity on the same pipeline "
             "(margin > 0.02 and 3 of 4 persons) / motion proxy (median over recordings).", "",
             "| Method | Params | " + " | ".join(pipelines) + " |",
             "|---|---|" + "---|" * len(pipelines)]
    for (m, p), cells in sorted(table.items(), key=lambda kv: (kv[0][0] != "identity", kv[0][0])):
        out = []
        for pl in pipelines:
            c = cells.get(pl)
            if c is None:
                out.append("")
                continue
            beats = {True: "yes", False: "no"}.get(c["beats_baseline"], "baseline" if m == "identity" else "no identity row")
            if c["proxy"] is None or np.isnan(c["proxy"]):
                prox = ""
            elif np.isinf(c["proxy"]):
                prox = "inf (still windows flattened)"
            else:
                prox = f"{c['proxy']:.1f}x"
            out.append(f"{c['mean']:.3f} / {beats} / {prox}")
        lines.append(f"| {m} | `{p}` | " + " | ".join(out) + " |")
    return "\n".join(lines) + "\n"


def md_heldout(table):
    lines = ["Held-out persons, reported only. Trained on One, Two, Three and Six.", "",
             "| Method | Params | Pipeline | Test | Macro-F1 | Accuracy | Seeds |",
             "|---|---|---|---|---|---|---|"]
    for t in table:
        lines.append(f"| {t['method']} | `{t['params_json']}` | {t['pipeline']} | {t['fold']} | "
                     f"{t['macro_f1']:.3f} | {t['accuracy']:.3f} | {t['seeds']} |")
    return "\n".join(lines) + "\n"


def md_sim(table, n):
    lines = [f"Windows used (scored for every method): {n}", "",
             "| Rank | Method | Params | In-band NMSE | 95% interval | Holm p vs best | Tied with best |",
             "|---|---|---|---|---|---|---|"]
    for r in table:
        p = "" if r["p_holm"] == "" else f"{r['p_holm']:.3g}"
        lines.append(f"| {r['rank']} | {r['method']} | `{r['params_json']}` | {r['mean']:.4f} | "
                     f"{r['ci_low']:.4f} to {r['ci_high']:.4f} | {p} | {'yes' if r['tied_with_best'] else 'no'} |")
    return "\n".join(lines) + "\n"


def md_real(table):
    lines = ["| Method | Params | " + " | ".join(DEV_PERSONS) + " | Mean | vs identity | Beats identity |",
             "|---|---|" + "---|" * len(DEV_PERSONS) + "---|---|---|"]
    for t in table:
        cells = " | ".join(f"{t[q]:.3f}" if q in t else "" for q in DEV_PERSONS)
        vs = f"{t['vs_baseline']:+.3f} ({t['persons_higher']}/4)" if "vs_baseline" in t else ""
        beats = {True: "yes", False: "no", "": ""}[t["beats_baseline"]]
        lines.append(f"| {t['method']} | `{t['params_json']}` | {cells} | {t['mean']:.3f} | {vs} | {beats} |")
    return "\n".join(lines) + "\n"


def latex_sim(table):
    lines = [r"\begin{tabular}{llcc}", r"\hline", r"Method & In-band NMSE & 95\% CI & Tied \\", r"\hline"]
    for r in table:
        lines.append(f"{r['method']} & {r['mean']:.3f} & [{r['ci_low']:.3f}, {r['ci_high']:.3f}] & "
                     f"{'yes' if r['tied_with_best'] else 'no'} \\\\")
    lines += [r"\hline", r"\end{tabular}"]
    return "\n".join(lines) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", help="results.csv from the runner")
    ap.add_argument("--classifier", help="classifier.csv from benchmark/classifier.py")
    ap.add_argument("--round", default=None)
    ap.add_argument("--pipeline", default=None)
    ap.add_argument("--split", default=None, help="e.g. val (Round 1) or test (Round 2)")
    ap.add_argument("--latex", action="store_true")
    ap.add_argument("--out-dir", default="results")
    args = ap.parse_args()
    out = Path(args.out_dir)
    out.mkdir(exist_ok=True)

    if args.results:
        rows = list(csv.DictReader(open(args.results)))
        table, n = simulation_table(rows, args.round, args.pipeline, args.split)
        if not table:
            raise SystemExit("no scored windows match the filters")
        tag = f"round{args.round or 'all'}_{args.pipeline or 'all'}"
        text = md_sim(table, n)
        (out / f"stats_sim_{tag}.md").write_text(text)
        if args.latex:
            (out / f"stats_sim_{tag}.tex").write_text(latex_sim(table))
        print(text)
    if args.classifier:
        rows = list(csv.DictReader(open(args.classifier)))
        table = real_table(rows, args.pipeline)
        text = md_real(table)
        (out / f"stats_real_{args.pipeline or 'all'}.md").write_text(text)
        print(text)


if __name__ == "__main__":
    main()
