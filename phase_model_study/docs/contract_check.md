# Contract v1 check of the simulated benchmark set (K-D3)

`benchmark/check_contract.py` reads a benchmark set (the manifest and its window files) and
says whether it follows Contract v1 and runs through our runner, tuner and statistics. It only
reads; it never changes a window.

```bash
python -m benchmark.check_contract --windows path/to/manifest.csv --out results/contract_check
python -m benchmark.check_contract --windows run1/manifest.csv --against run2/manifest.csv   # reproducibility
```

It writes `contract_report.md` (the checklist with PASS, WARN or FAIL per check and up to 5
examples each), `contract_report.json` and `smoke_results.csv`. Exit code 1 if anything fails.

## The checklist

| Id | Check | If it fails |
|---|---|---|
| M1 | manifest.csv with `path` and `split` | write one (guide D6) |
| M2 | every file there, none listed twice | |
| M3 | paths relative to the manifest | absolute paths break when the set moves (laptop to cloud) |
| M4 | file hashes match (column `sha256`, `hash` or `md5`; WARN if none) | the copy is damaged |
| F1 | every field of Contract v1, readable without pickle | the runner opens files with `allow_pickle=False`: store text as plain strings, not object arrays |
| F2 | `csi` complex, shape (T, M, 2), finite | the conj pipelines need 2 antennas |
| F3 | `fs` above 0; `t` of length T on the grid 1/fs | resample to the uniform grid before saving |
| F4 | `is_real` false, `still_flag` true or false (0/1 accepted), text fields one non-empty value | |
| F5 | `csi` stored as complex64 and the flags as true/false (WARN) | other types work but are not Contract v1 |
| T1 | `theta_clean_<pipeline>` for paper, conj, conj_static_removed, amplitude, and `true_hp_path_delta` | Round 2 scores every pipeline |
| T2 | targets finite, in the shape our pipeline gives for that window at 200 Hz | `true_hp_path_delta` is (T-1,) or (T-1, M) |
| T3 | moving windows have target energy in 1 to 200 Hz (WARN) | such windows are left out of scoring |
| A1 | the target lines up with the window's own conj output: positive correlation in 1 to 80 Hz, peak at lag 0 | negative: antennas swapped; lag off 0: target shifted |
| D1 | `meta_json` is a JSON object | |
| D2 | it has `mode`, `snr_db`, `offset_model`, `ratio`, `seed` (seed a whole number) | these fill results.csv columns |
| D3 | it has the max Doppler (any key with "doppler", WARN) | |
| S1 | splits are train / val / test; val and test present | tuning uses val, Round 2 uses test |
| S2 | the manifest split equals the file's split | |
| S3 | no environment in two splits | split by environment (guide D6), otherwise tuning sees the test rooms |
| S4 | `window_id` unique | results are matched by window_id |
| S5 | at least 100 val windows with motion (WARN) | the tuning subset is 100 windows |
| H1 | the same CSI never stored twice, above all not across splits | a copy across splits leaks test data |
| H2 | with `--against`: a second run with the same seeds gives the same windows | hashes are of the arrays, not the file bytes |
| R1 | identity, her Butterworth and our PCA run on every pipeline; results columns filled; scores finite | |
| R2 | the purity target scores | |
| R3 | 3 tuner trials of her Butterworth on val | |
| R4 | the statistics table builds from the smoke results | |

What it cannot check: that the targets were made from the noise-free, offset-free CSI (the
clean CSI is not in the window). A1 only shows that a target has the right sign and timing.
The noise realism is K-D2 (`experiments/check_simulator_realism.py`).

On our own test windows (`experiments/method_testbed.py`, which only has the conj target and no
manifest) it fails M1, T1 and S1 and warns on D3 and S5, as it should; everything else passes.
`tests/test_check_contract.py` builds a set that follows the contract (it passes) and breaks it
one way at a time (each check catches its mistake).
