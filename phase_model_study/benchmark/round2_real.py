"""
Round 2 on real data (docs/ranking_rule.md): the finalists from Round 1, with the settings Round 1
tuned (no retuning), plus identity, on all 4 pipelines, scored by the frozen classifier.

    python -m benchmark.round2_real --windows ~/research/data/operanet_windows/manifest.csv \\
        --round1 results/round1 --methods stft_mask pca_denoise hg_sparse --registry methods.registry

Settings come from <round1>/tuning/<method>__conj__best.json, which the tuner writes, or from the
merged results.csv of the cloud run if --round1 is a file. A finalist without settings stops the run: no method is ever scored with starting settings by mistake.
identity is always added, with no settings.

Development run (default): leave-one-person-out over One, Two, Three and Six, plus room to room
and the motion proxy, for every method on every pipeline. Held-out windows in the manifest are
not read.

Final run (--final): train on the four development persons, test on Five (heldout_final) and
Seven (heldout_extra). Needs those windows exported with --include-heldout. The rule says nobody
looks at them until Round 2 is decided, so do the development run first, agree on the finalists'
standing, and run this once.

Each (method, pipeline, seed) that is already in <out-dir>/classifier.csv is skipped, so a run
that stopped part way (one full pass is several hours, mostly Robust PCA) carries on where it
stopped. Writes classifier.csv, proxy.csv and round2_real.md (tables) to --out-dir.
"""

import argparse
import csv
import json
import time
from pathlib import Path

from benchmark.classifier import ACTIVITIES, HELDOUT_SPLITS, append_csv, read_manifest, score
from benchmark.pipelines import VARIANTS
from benchmark.runner import CUTOFF_DEFAULT, load_registry
from benchmark.stats import heldout_table, md_heldout, md_pipelines, md_real, pipeline_table, real_table

PROXY_BAND = (2.0, 80.0)          # as benchmark/classifier.py, fixed by the ranking rule


def round1_settings(round1_dir, methods):
    """{method: params} from Round 1, identity first, with {}. round1_dir: the output folder with
    tuning/<method>__conj__best.json, or a results.csv (the merged one of the cloud run), whose
    Round 1 rows on conj must hold exactly one setting per method."""
    out = {"identity": {}}
    missing = []
    if Path(round1_dir).is_file():
        found = {}
        with open(round1_dir, newline="") as fh:
            for r in csv.DictReader(fh):
                if str(r["round"]) == "1" and r["pipeline"] == "conj":
                    found.setdefault(r["method"], set()).add(r["params_json"])
        for m in methods:
            if m == "identity":
                continue
            if m not in found:
                missing.append(f"{m} in {round1_dir}")
            elif len(found[m]) > 1:
                raise SystemExit(f"{round1_dir} holds {len(found[m])} settings for {m}, expected 1")
            else:
                out[m] = json.loads(next(iter(found[m])))
        if missing:
            raise SystemExit("no Round 1 settings for:\n  " + "\n  ".join(missing))
        return out
    for m in methods:
        if m == "identity":
            continue
        f = Path(round1_dir) / "tuning" / f"{m}__conj__best.json"
        if not f.exists():
            missing.append(str(f))
            continue
        out[m] = json.loads(f.read_text())["params"]
    if missing:
        raise SystemExit("no Round 1 settings for:\n  " + "\n  ".join(missing))
    return out


def done_keys(path, split_type):
    """(method, params_json, pipeline, seed) already scored in classifier.csv."""
    if not Path(path).exists():
        return set()
    with open(path) as fh:
        return {(r["method"], r["params_json"], r["pipeline"], str(r["seed"]))
                for r in csv.DictReader(fh)
                if r.get("split_type") == split_type and r.get("feature_set") == "v2"}


def proxy_done(path, windows_tag):
    """(method, params_json, pipeline) whose proxy is already in proxy.csv."""
    if not Path(path).exists():
        return set()
    with open(path) as fh:
        return {(r["method"], r["params_json"], r["pipeline"])
                for r in csv.DictReader(fh) if r.get("windows", "") == windows_tag}


def run(windows, round1_dir, methods, registry, pipelines, seeds, out_dir, final=False):
    settings = round1_settings(round1_dir, methods)
    classes, _ = load_registry(registry)
    unknown = [m for m in settings if m not in classes]
    if unknown:
        raise SystemExit(f"not in registry {registry}: {unknown}")
    bad = [p for p in pipelines if p not in VARIANTS]
    if bad:
        raise SystemExit(f"unknown pipelines {bad}; choose from {VARIANTS}")
    for m, p in settings.items():               # every setting is checked before hours of work
        try:
            classes[m](**p)
        except (TypeError, ValueError) as exc:
            raise SystemExit(f"Round 1 settings for {m} do not fit the method now: {exc}. "
                             f"Retune it in Round 1 (was the method changed after tuning?)")

    splits = ("dev",) + HELDOUT_SPLITS if final else ("dev",)
    rows = [r for r in read_manifest(windows, splits) if r["label"] in ACTIVITIES]
    if final and not any(r["split"] != "dev" for r in rows):
        raise SystemExit("no held-out windows in the manifest: export them with --include-heldout")
    people = sorted({r["person"] for r in rows})
    print(f"{len(rows)} windows ({', '.join(people)}); {'FINAL: held-out persons' if final else 'development'} run")
    for m, p in settings.items():
        print(f"  {m:22s} {json.dumps(p, sort_keys=True)}")

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    cls_path, prox_path = out / "classifier.csv", out / "proxy.csv"
    split_type = "heldout" if final else "leave_one_person_out"
    for pl in pipelines:
        for m, params in settings.items():
            pj = json.dumps(params, sort_keys=True)
            done = done_keys(cls_path, split_type)
            todo = [sd for sd in seeds if (m, pj, pl, str(sd)) not in done]
            need_proxy = (m, pj, pl) not in proxy_done(prox_path, "heldout" if final else "dev")
            if not todo and not need_proxy:
                print(f"{pl:20s} {m:22s} already done")
                continue
            t0 = time.time()
            per_seed, prox, t_med = score(rows, classes[m](**params), pl, CUTOFF_DEFAULT, PROXY_BAND,
                                          todo, "v2", heldout=final)
            base = dict(method=m, params_json=pj, pipeline=pl, runtime_ms_median=round(t_med, 3))
            for sd, cls in zip(todo, per_seed):
                append_csv(cls_path, [{**base, "seed": sd, **c} for c in cls])
            if need_proxy:                       # the proxy does not depend on the seed
                append_csv(prox_path, [{**base, "seed": seeds[0], **p} for p in prox])
            print(f"{pl:20s} {m:22s} done in {(time.time() - t0) / 60:.1f} min ({t_med:.0f} ms per window)",
                  flush=True)
    return report(out, pipelines, final)


def report(out, pipelines, final):
    with open(out / "classifier.csv") as fh:
        cls_rows = list(csv.DictReader(fh))
    prox_rows = []
    if (out / "proxy.csv").exists():
        with open(out / "proxy.csv") as fh:
            prox_rows = list(csv.DictReader(fh))
    parts = ["# Round 2 on real data", "",
             "Settings as tuned in Round 1 (no retuning). Scores: docs/ranking_rule.md.", "",
             "## All pipelines", "", md_pipelines(pipeline_table(cls_rows, prox_rows, pipelines), pipelines)]
    for pl in pipelines:
        parts += [f"## {pl}: per person", "", md_real(real_table(cls_rows, pl))]
    held = heldout_table(cls_rows)
    if held:
        parts += ["## Held-out persons", "", md_heldout(held)]
    text = "\n".join(parts)
    (out / "round2_real.md").write_text(text)
    print("\n" + text)
    return text


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--windows", required=True, help="manifest.csv of the exported real windows")
    ap.add_argument("--round1", required=True, help="Round 1 output folder (holds tuning/<method>__conj__best.json), or the merged results.csv")
    ap.add_argument("--methods", nargs="+", required=True, help="the finalists, including HG")
    ap.add_argument("--registry", default="methods.registry")
    ap.add_argument("--pipelines", nargs="+", default=list(VARIANTS))
    ap.add_argument("--seeds", type=int, nargs="+", default=[0])
    ap.add_argument("--out-dir", default="results/round2")
    ap.add_argument("--final", action="store_true",
                    help="score the held-out persons (once, after the development run is decided)")
    args = ap.parse_args()
    run(args.windows, args.round1, args.methods, args.registry, args.pipelines, args.seeds,
        args.out_dir, args.final)


if __name__ == "__main__":
    main()
