# Long runs: cloud and laptop

Round 1 tuning (50 trials per method, then the final rows) can take hours. Every part of it
saves its progress as it goes, so a power cut, a closed laptop or a cloud time limit loses at
most one trial or one window. Starting the same command again goes on from there and gives the
same result as one run without a stop (`tests/test_tuner_resume.py`). Progress made with other
windows, other settings or changed method code is never mixed in: the tuner refuses it.

## On the laptop

```bash
python -m benchmark.cloud_round1 --windows path/to/manifest.csv \
    --methods identity butterworth_bandpass stft_mask swt_denoise pca_denoise robust_pca ssa_denoise swt_pca hg_projection hg_sparse \
    --out-dir results/cloud
```

If it stops, run the same line again. `results/cloud/status.json` says which methods are done,
paused or failed. Merge and rank:

```bash
python -m tools.merge_results results/cloud/*/results.csv --out results/results_round1.csv
python -m benchmark.stats --results results/results_round1.csv --round 1 --pipeline conj --split val
```

## On GitHub (free for this public repo)

The workflow `.github/workflows/round1.yml` runs one job per method on GitHub's machines
(4 cores, 16 GB, up to 6 hours a job, 20 jobs at a time). Nothing runs on the laptop, so it
does not need to stay on.

1. On GitHub: Actions, "Round 1 tuning", "Run workflow".
2. `data`: `testbed` runs on our test windows, to try it out. `generator` makes Devika's
   benchmark set first (`python -m comparison.sim.make_benchmark` with the arguments given),
   checks it against Contract v1 (`benchmark/check_contract.py`) and stops if the check fails.
3. When it finishes, download the `merged-round1` artifact: merged `results.csv` and the ranking
   table. Each method's own folder (tuning trials, best setting) is in `round1-<method>`.
4. A job that reached `max_minutes` ends with a warning and saves its progress. Run the workflow
   again with the same inputs (a new run, not "re-run") and it goes on.

Saved progress is kept per method and per set of windows and code (the cache key), so a changed
method or a regenerated set starts fresh by itself.

## On Kaggle

A Kaggle notebook (CPU, 12 hours, keeps running with the browser closed) works the same way:
turn internet on in the notebook settings, clone the repo, `pip install -r phase_model_study/requirements.txt`, make or upload the windows,
then run the laptop command with `--out-dir /kaggle/working/cloud --max-minutes 680`. Save the
notebook version to keep `/kaggle/working`; to go on after a stop, add that output to the next
session and copy the folder back before running the same command.

## What is saved where

| File (per method, under `--out-dir/<method>/`) | What it is |
|---|---|
| `tuning/<method>__conj__trials.jsonl` | one line per finished trial (the progress) |
| `tuning/<method>__conj__trials.csv`, `__best.json` | written when tuning is done |
| `tuning/<method>__conj__final.jsonl`, `__final.json` | the final run's progress, and whether its rows are in results.csv |
| `results.csv` | the final rows, written once |
