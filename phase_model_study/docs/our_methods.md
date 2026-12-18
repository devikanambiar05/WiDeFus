# Our methods: the PCA family

Code: `methods/pca_family.py`. Starting settings: `configs/our_methods.yaml`. Search ranges: `configs/search_spaces/<name>.yaml`. Tests: `tests/test_pca_family.py`.

| Name | Method | Methods guide |
|---|---|---|
| `pca_denoise` | PCA/SVD across subcarriers | 5.2 (Tier 1) |
| `robust_pca` | Robust PCA, principal component pursuit solved by inexact ALM | 6.1 (Tier 2) |
| `ssa_denoise` | Singular spectrum analysis, per subcarrier or shared across subcarriers | 7 (Tier 3) |

The wavelet + PCA hybrid (5.4) needs Devika's SWT and comes after it. VMD and dictionary coding are on her list.

All three use Devika's method format (`vendor/comparison_methods/base.py`), so they run through the same runner, tuner and classifier as her methods. `methods/registry.py` serves hers and ours together:

```bash
python -m benchmark.tuner --windows <manifest.csv> --split val --registry methods.registry \
    --method pca_denoise --space configs/search_spaces/pca_denoise.yaml --trials 50 --final
```

Each method takes out the column means first and adds them back at the end. With every component kept, a method returns its input exactly (tested). The means sit at 0 Hz, outside the scoring band.

## How the settings were chosen

Devika's benchmark windows do not exist yet, so the ranges were checked on our own two-antenna test windows (`experiments/method_testbed.py`). These follow the ranking rule's main condition in a simple form: physical model, per-packet offsets, noise at 20 or 30 dB SNR (real conj phase noise of about 0.035 rad matches about 29 dB), drift between the antennas, bursts, and person/room ratio 0.05 to 0.5. A second, clean set (40 dB, ratio 0.3 to 0.5) showed how the best settings move when the person is easy to see. Nothing from these windows enters the ranking.

The input theta is the conj pipeline output: the phase difference per sample. Two facts drive most choices:

1. **The person's part has low rank across subcarriers.** One moving path gives about 2 components (the sine and cosine of its phase). Several moving paths and the nonlinear phase give more. Noise is independent per subcarrier and spreads over all components.
2. **In theta, noise is strong at high frequencies** (differencing boosts them). At realistic ratios, doing nothing scores an in-band NMSE of about 3, and outputting zeros scores 1.

### pca_denoise

| Setting | Start | Search | Why |
|---|---|---|---|
| `rule` | `noise_floor` | `count`, `noise_floor` | See below. `energy` is in the code but not searched. |
| `n_components` | 2 | 1 to 16, log | Used by `count`. Noisy windows did best with 1, clean ones with 8 to 10. Start: 2, one moving path. |
| `floor_scale` | 1.0 | 0.6 to 2.5, log | Used by `noise_floor`. 1 is the published value. Best seen: 1.0 on clean windows, 1.5 on noisy ones. |
| `scale` | `std` | `none`, `std` | Faded subcarriers have much noisier phase. Dividing each subcarrier by its spread stops them from taking over the leading components: 0.98 against 1.17 on noisy windows, the same on clean ones. |
| `energy` | 0.9 | not searched | |
| `drop_first` | false | not searched | |

**Rules.** The guide asks for a fixed count and an energy rule. The energy rule lost to a fixed count on noisy and clean windows. The reason is structural: more noise means more energy to reach, so it keeps more components when it should keep fewer. We added a noise-floor rule (Gavish and Donoho, 2014): keep the singular values above `floor_scale` x w(β) x the median singular value. It adapts per window the right way (1 to 2 components on noisy windows, 6 to 8 on clean ones) and beat the best fixed count on both sets: 0.75 against 0.98 on noisy windows, and 0.24 against 0.26 on clean ones.

**drop_first.** The conj pipeline already cancels the common per-packet offsets, so the first component is the person's strongest part. Dropping it was worse at every component count we tried, with both scale settings, and a first tuning run spent 34 of its 50 trials on it. Settings stay as tuned on conj in Round 2, so searching it would only spend trials.

### robust_pca

| Setting | Start | Search | Why |
|---|---|---|---|
| `lam_scale` | 1.0 | 0.2 to 10, log | Multiplies λ = 1/√max(T, M), the standard weight (start = 1). Best seen about 0.7 to 0.8 on noisy windows. On clean windows the low-rank part only reaches "no change" near 10. The guide's 0.5 to 3 would not let the tuner switch the method off where it cannot help. |
| `rho` | 1.5 | 1.1 to 1.6 | As in the guide. It moved the score by at most 0.05 and mostly changes the speed (1.1 needs about 4 times more iterations). Start 1.5 as in Lin, Chen and Ma (2010). |

Fixed: stop at relative residual 1e-7, at most 1000 iterations.

**Output is the low-rank part L, not S.** The guide suggests S (or X - L) as the person's part, which holds when the static channel is the low-rank part. In theta the static channel is already gone (differencing removes it, and so does taking out the column means). What remains that is low rank is the person, and PCP puts it in L. Bursts that hit a few packets are sparse and go to S. Measured: S never beat the better of doing nothing and outputting zeros, while L reached 0.85 on noisy windows (zeros score 1).

**Input is theta itself.** The guide suggests the phase before differencing. Rebuilding it (cumulative sum) did slightly better on noisy windows (0.82 against 0.85) but much worse on clean ones (0.88 against 0.30). Working on theta also keeps the method the same for the amplitude pipeline in Round 2, where there is no phase to rebuild.

### ssa_denoise

| Setting | Start | Search | Why |
|---|---|---|---|
| `win_s` | 0.5 | 0.02 to 1.0 s, log | Guide: T/4 to T/2 (0.5 to 1 s), the start is T/4. Clean windows did best with short windows (0.01 to 0.05 s) and many components, noisy ones with 0.5 to 1 s and 1 or 2. From 0.5 to 1 s the score improved by only 0.003, so the guide's top is kept. |
| `n_components` | 2 | 1 to 64, log | One oscillation takes a pair of components (start = 2). Capped at the window length. |
| `channels` | `joint` | `each`, `joint` | `each` is the classic method, one decomposition per subcarrier. `joint` (multichannel SSA) shares the time patterns across subcarriers, so it also uses their correlation. Its best was as good or better on both sets, and it is 5 to 7 times faster at long windows. |

Cost: `each` at 1 s takes about 1.1 s per window, `joint` about 0.2 s.

## Check on our test windows

`python -m experiments.check_our_methods`: 50 trials per method on 48 tuning windows, then the winner on 48 separate windows from other rooms. In-band NMSE, lower is better. Doing nothing scores 2.85 on the check windows.

| Method | Tuning | Check | ms per window | Winning settings |
|---|---|---|---|---|
| identity (no method) | | 2.850 | 0 | |
| butterworth_bandpass (Devika) | 0.959 | 0.963 | 2.5 | 3.8 to 31.7 Hz, order 4 |
| stft_mask (Devika) | 0.730 | 0.728 | 3.9 | window 0.49 s, 3.7 to 33.7 Hz, thr_scale 0.51 |
| pca_denoise | 0.750 | 0.814 | 1.4 | noise_floor, floor_scale 1.52, scale std |
| robust_pca | 0.836 | 0.840 | 98.5 | lam_scale 0.83, rho 1.15 |
| ssa_denoise | 0.950 | 0.971 | 173.3 | joint, window 0.85 s, 2 components |

Every winner except SSA's window length sits inside its range, and every check score is within 0.07 of its tuning score. SSA's window (0.85 s) is near the guide's top of 1 s, where longer windows barely helped. On these windows the STFT mask leads, PCA is close and is best on falls, and SSA does little more than a band-pass. These are our test windows, not the benchmark. The ranking comes from Devika's benchmark set and the ranking rule.
