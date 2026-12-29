# phase_model_study

Tests of the physical assumptions behind WiDeFus (Chen, Li, Meng, Xiao, IEEE TCCN vol. 12, 2026), on simulated and real WiFi CSI.

Kartikey's workspace. It holds the WiDeFus critique experiments, and will hold the metrics, the benchmark runner, the statistics and the real-data (OPERAnet) work. Devika's methods, pipelines and simulator v2 live in `comparison/`. The plan both follow is Devika's WiDeFus_Implementation_Guide_v2. Devika's code at the repo root (`sim/`, `decomp/`, `preprocessing/`, `experiments/`, `notes.md`) is untouched. The few of her files we needed were copied into `core/`, and the header of each copy says where it came from.

## What we found, in short

1. **The phase model in WiDeFus is wrong for a real receiver.** The paper treats the measured phase as a sum of path phases (Eq. 7). A receiver measures the phase of a sum of complex path vectors, and those are different things. When the static channel is stronger than the person, the measured phase difference is roughly the moving part projected onto the static vector, Im(dH conj(Hs)) / |Hs|^2, not the human path's own phase.
2. **In simulation, the WiDeFus pipeline recovers the human-path phase only in the paper's own world.** Cosine with the truth is 0.986 there and 0.048 for a physical receiver. A simple static-removal baseline gets 0.827 on the same data.
3. **The method needs the person's reflection to be stronger than the whole static channel** (ratio above about 1). On real OPERAnet data the median ratio is 0.19, and 0.26 for walking (8 recordings, 4 persons, 2 rooms, no window reaches 1). The phase between two antennas confirms that the room is the stronger part. A ninth recording missed one of our limits by a little and is not counted (FINDINGS.md section 18).
4. **Per-packet phase offsets do not cancel when you difference over time**, which the paper assumes. On real still periods of 4 persons, the raw single-antenna phase difference spreads by 1.53 to 2.49 rad. After antenna-pair cleaning it spreads by 0.04 to 0.07 rad.
5. **The human/interference split in Eq. 11 is set by the penalty ratio, not by physics.** At convergence, all of the signal goes to one side or the other.

Details, numbers, fairness rules and the mistakes we caught in our own tests are in [FINDINGS.md](FINDINGS.md).

## Folder layout

```
phase_model_study/
  README.md              this file
  FINDINGS.md            full results log, corrections and limitations
  requirements.txt
  pytest.ini             test settings: temporary files are deleted when a test passes
  run_sim.sh             simulation experiments (Exp 1-3 and the theory check)
  run_real.sh            every real-data step on the development recordings (ratio, offsets, noise, export, classifier)
  sync_and_push.sh       pull first, check nothing outside this folder changed, then push
  core/                  shared code
    simulator.py         Devika's simulator, extended (defaults give her exact output)
    hermite_basis.py     copy of decomp/hermite_basis.py (unchanged)
    preprocessing.py     copy of preprocessing/preprocessing.py (unchanged)
    sparse_decomp.py     WiDeFus Eq. 11-16 (proximal gradient, mode selection, Wiener)
    dynamic_ratio.py     moving/static ratio estimator, gain flicker removal, antenna phase check
    operanet_loader.py   reads OPERAnet MATLAB v7.3 files without MATLAB
    noise_measures.py    the still-period noise measures (noise profile and realism check)
    impairments.py       reference implementation of the noise recipe (docs/noise_profile.md)
  experiments/           one script per experiment, each writes to results/ and figures/
    noise_profile.py     real noise numbers and the recipe for Devika's simulator v2 (K3, K-D1)
    check_ratio_estimator.py    does Experiment 4 read known ratios right, below and above 1?
    check_simulator_realism.py  do her simulated still windows look like real ones? (K-D2)
    method_testbed.py    two-antenna test windows for checking our methods' ranges (not the benchmark)
    check_our_methods.py tunes and checks every method on those windows (docs/our_methods.md)
    check_real_smoke.py  do all methods run on real windows, and how fast? (no scores)
  methods/               our benchmark methods, in Devika's method format
    pca_family.py        pca_denoise, robust_pca, ssa_denoise
    hybrid.py            swt_pca: Devika's SWT + our PCA (wavelet + PCA hybrid)
    registry.py          her methods and ours together: use --registry methods.registry
  benchmark/             method benchmark tools (Contract v1)
    metrics.py           nmse, inband_nmse, corr, snr_gain_db, bandlimit (K1)
    runner.py            pipeline -> method -> scores -> results.csv (K2)
    tuner.py             random search, same budget and windows for every method (T14); goes on after a stop
    reference.py         test stand-ins only (identity, bandpass)
    pipelines.py         Devika's 4 pipelines mirrored, plus packet timestamps for real data
    classifier.py        real-data scores: activity classifier and motion-band proxy (K5)
    stats.py             tables, intervals, Holm-corrected tests, tie rules (T15)
    round2_sim.py        Round 2 on simulated test windows: finalists x 4 pipelines, split by noise, ratio, offsets, motion
    round2_real.py       Round 2 on real data: finalists x 4 pipelines, then held-out persons
    check_contract.py    is a simulated benchmark set Contract v1, and does it run here? (K-D3)
    cloud_round1.py      Round 1 tuning of many methods, goes on after a stop (cloud or laptop)
  tests/                 python -m pytest -q tests
  configs/our_methods.yaml   starting settings of our methods (her format)
  configs/search_spaces/ one search-space file per method for the tuner
  vendor/                copies of Devika's methods, helper files and starting settings
                         (comparison/methods, comparison/vendor, comparison/configs); tests/test_vendor.py
                         says when one of hers has changed and needs copying again
  tools/
    make_mock_operanet.py  mock OPERAnet files with known truth, used to validate Exp 4-5b
    fetch_operanet.py      downloads single OPERAnet recordings from figshare
    export_operanet_windows.py  cuts recordings into 2 s window files for the benchmark (K4)
    merge_results.py       merges results.csv files of separate runs
    cloud_make_windows.sh  makes and checks the windows for the cloud workflow
  docs/
    GIT_WORKFLOW.md      how we push without clashing
    ranking_rule.md      how winners are picked, fixed before any comparison run
    our_methods.md       our methods, why each setting and range was chosen, check results
    noise_profile.md     the noise recipe for simulator v2: every parameter, limits, how to use it
    contract_check.md    the Contract v1 checklist for her benchmark set
    cloud_runs.md        long runs on GitHub, Kaggle or the laptop, and how they go on after a stop
  data/                  OPERAnet .mat files go here (not committed, too large)
  results/               CSV and text outputs
  figures/               PNG outputs
```

Outside this folder there is one file of ours: `.github/workflows/round1.yml`, the cloud workflow (agreed with Devika, see [docs/cloud_runs.md](docs/cloud_runs.md)).

## Setup (WSL / Linux)

Run every command from inside this folder.

```bash
cd phase_model_study
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Running

Simulation (about 1 to 2 minutes, no data needed):

```bash
bash run_sim.sh
```

Real data. First get the recordings (see `data/README.md`), then:

```bash
bash run_real.sh               # all steps, about an hour
bash run_real.sh classifier    # or one step: ratio | offsets | noise | export | classifier
```

Round 2 on simulated windows, once Round 1 has picked the finalists. `--round1` takes Round 1's
output folder or the merged `results.csv` of the cloud run; settings are never retuned:

```bash
python -m benchmark.round2_sim --windows path/to/manifest.csv \
    --round1 path/to/merged/results.csv --methods <finalists> hg_projection hg_sparse
```

The report is `results/round2_sim/round2_sim.md`. A stopped run goes on when started again.

Round 2 on real data, once Round 1 has picked the finalists (settings are read from Round 1's
tuning files, never retuned):

```bash
python -m benchmark.round2_real --windows ~/research/data/operanet_windows/manifest.csv \
    --round1 results/round1 --methods <finalists> hg_projection hg_sparse
# final numbers, once, after the development run is decided (needs the held-out windows):
python -m benchmark.round2_real --windows ~/research/data/operanet_windows/manifest.csv \
    --round1 results/round1 --methods <finalists> hg_projection hg_sparse --final
```

It skips whatever is already done, so a stopped run carries on. Tables go to `results/round2/round2_real.md`.

Single experiments can be run on their own, for example `python -m experiments.exp4_real_ratio data/wificsi1_exp002.mat`. Each script's docstring lists its options and outputs.

| Script | Question | Data |
|---|---|---|
| `experiments/check_theory.py` | Does the first-order phase formula match the simulator? Is the ratio estimator monotonic? | sim |
| `experiments/exp1_paper_vs_physical.py` | Does the WiDeFus pipeline recover the human-path phase in the paper's world and in a physical receiver? | sim |
| `experiments/exp2_amplitude_ratio.py` | At what moving/static ratio does the pipeline start to work? | sim |
| `experiments/exp3_penalty_split.py` | Is the human/interference split physical or set by the penalties? | sim |
| `experiments/exp4_real_ratio.py` | What is the moving/static ratio in real rooms? | OPERAnet |
| `experiments/check_window_ends.py` | Does any method lose points only at the ends of a window? | our test windows |
| `experiments/check_ratio_estimator.py` | Does Experiment 4 read the ratio right, below and above 1? | simulation with known truth |
| `experiments/exp5_real_phase.py` | Do per-packet phase offsets cancel over time? (test A only) | OPERAnet |
| `experiments/exp5b_diagnostics.py` | Doppler speed check, Hermite-band share, slow-band rise | OPERAnet |

## Data

OPERAnet (Bocus et al., Scientific Data 2022), public under CC0 on figshare (collection 5551209). Intel 5300, 3 x 3 antennas, 30 subcarriers, about 1550 packets per second, 5.745 GHz. The first checks used one person in two rooms (exp002 and exp003 in room 1, exp056 in room 2). Since then:

| Use | Recordings |
|---|---|
| Development (One, Two, Three, Six) | room 1: exp018, exp029 (Three), exp030 (One), exp031 (Six), exp032 (Two); room 2: exp056 (One), exp058 (Two), exp059 (Six), exp060 (Three) |
| Empty rooms | exp001, exp019 (room 1), exp055 (room 2) |
| Held out, Round 2 final only | Five: exp033 (room 1), exp061 (room 2). Seven: exp057 (room 2) |

The held-out recordings are exported only with `--include-heldout` (see `data/README.md`).
