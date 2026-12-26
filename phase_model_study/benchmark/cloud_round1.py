"""
Round 1 tuning of one or more methods, made for a cloud machine that may stop (GitHub Actions
6 h jobs, Kaggle 12 h sessions) or a laptop on a weak battery. Runs the tuner for each method
with the ranking rule's settings (50 trials, conj pipeline, val windows, then the final rows),
and goes on where it stopped when started again with the same --out-dir.

Each method gets its own folder under --out-dir (tuner checkpoints, best setting, results.csv),
so methods can run on different machines and be merged afterwards (tools/merge_results.py).
identity has nothing to tune: its rows are made with the runner, once.

    python -m benchmark.cloud_round1 --windows path/to/manifest.csv --methods pca_denoise swt_pca \\
        --out-dir results/cloud --max-minutes 320

Exit codes: 0 all done, 75 stopped by --max-minutes (run again to go on), 1 a method failed.
status.json in --out-dir says which.
"""

import argparse
import hashlib
import json
import platform
import time
from pathlib import Path

import numpy as np
import scipy

from benchmark import runner, tuner
from benchmark.check_contract import content_hash

ROOT = Path(__file__).resolve().parents[1]
SPACES = ROOT / "configs" / "search_spaces"


def data_key(windows):
    """Short key that changes when the windows or the scoring code change (for cloud caches)."""
    h = hashlib.sha256(tuner.code_fingerprint().encode())
    for p in sorted(runner.list_windows(windows), key=lambda p: Path(p).name):
        with np.load(p, allow_pickle=False) as z:
            h.update(Path(p).name.encode())
            h.update(content_hash(z).encode())
    return h.hexdigest()[:16]


def worse(a, b):
    """The exit code that matters more: a failure (1) over a pause (75) over done (0)."""
    rank = {0: 0, tuner.EXIT_PAUSED: 1, 1: 2}
    return a if rank[a] >= rank[b] else b


def run_identity(windows, split, pipeline, registry, out):
    """identity rows, once (a marker file says they are written)."""
    mark = out / "identity_done.json"
    if mark.exists() and json.loads(mark.read_text()).get("code") == tuner.code_fingerprint():
        print("identity: already done")
        return
    rows = runner.run(tuner.scorable(runner.list_windows(windows, split), pipeline, runner.BAND_DEFAULT),
                      "identity", {}, pipeline, registry)
    (out / "results.csv").unlink(missing_ok=True)
    runner.write_rows(rows, out / "results.csv")
    mark.write_text(json.dumps(dict(rows=len(rows), code=tuner.code_fingerprint())))
    print(f"identity: {len(rows)} rows")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--windows", required=True, help="manifest.csv (or a folder of windows)")
    ap.add_argument("--methods", nargs="+", required=True)
    ap.add_argument("--registry", default="methods.registry")
    ap.add_argument("--pipeline", default="conj")
    ap.add_argument("--split", default="val")
    ap.add_argument("--trials", type=int, default=50)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out-dir", default="results/cloud")
    ap.add_argument("--max-minutes", type=float, default=None, help="time for all methods together")
    args = ap.parse_args(argv)

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    status_file = out / "status.json"
    status = json.loads(status_file.read_text()) if status_file.exists() else {}
    status["_machine"] = dict(python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__,
                              system=platform.platform())
    t_end = None if args.max_minutes is None else time.monotonic() + 60 * args.max_minutes
    code = 0
    for m in args.methods:
        left = None if t_end is None else (t_end - time.monotonic()) / 60
        if left is not None and left <= 0:
            status[m] = "paused"
            code = worse(code, tuner.EXIT_PAUSED)
            continue
        mdir = out / m
        mdir.mkdir(exist_ok=True)
        if m == "identity":
            run_identity(args.windows, args.split, args.pipeline, args.registry, mdir)
            status[m] = "done"
            continue
        space = SPACES / f"{m}.yaml"
        if not space.exists():
            print(f"{m}: no search space {space}")
            status[m] = "failed: no search space"
            code = worse(code, 1)
            continue
        argv_t = ["--windows", str(args.windows), "--split", args.split, "--method", m, "--space", str(space),
                  "--pipeline", args.pipeline, "--registry", args.registry, "--trials", str(args.trials),
                  "--seed", str(args.seed), "--final", "--out-dir", str(mdir)]
        if left is not None:
            argv_t += ["--max-minutes", f"{left:.3f}"]
        try:
            tuner.main(argv_t)
            status[m] = "done"
        except SystemExit as e:
            if e.code == tuner.EXIT_PAUSED:
                status[m] = "paused"
                code = worse(code, tuner.EXIT_PAUSED)
            else:
                status[m] = f"failed: {e.code}"
                code = worse(code, 1)
        except Exception as e:                    # keep going with the other methods
            status[m] = f"failed: {type(e).__name__}: {e}"
            code = worse(code, 1)
        status_file.write_text(json.dumps(status, indent=2))
    status_file.write_text(json.dumps(status, indent=2))
    print(json.dumps({k: v for k, v in status.items() if not k.startswith("_")}, indent=2))
    raise SystemExit(code)


if __name__ == "__main__":
    main()
