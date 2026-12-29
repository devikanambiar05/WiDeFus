# Our methods: the PCA family and the wavelet + PCA hybrid

Code: `methods/pca_family.py`, `methods/hybrid.py`. Starting settings: `configs/our_methods.yaml`. Search ranges: `configs/search_spaces/<name>.yaml`. Tests: `tests/test_pca_family.py`, `tests/test_hybrid.py`.

| Name | Method | Methods guide |
|---|---|---|
| `pca_denoise` | PCA/SVD across subcarriers | 5.2 (Tier 1) |
| `robust_pca` | Robust PCA, principal component pursuit solved by alternating directions | 6.1 (Tier 2) |
| `ssa_denoise` | Singular spectrum analysis, per subcarrier or shared across subcarriers | 7 (Tier 3) |
| `swt_pca` | Wavelet + PCA hybrid: Devika's SWT and our PCA, in either order | 5.4 (Tier 1) |

VMD and dictionary coding are on Devika's list. The search ranges for her SWT are ours too (the tuner is our side); they are below, after our methods.

All four use Devika's method format (`vendor/comparison_methods/base.py`), so they run through the same runner, tuner and classifier as her methods. `methods/registry.py` serves hers and ours together:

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
| `floor_scale` | 1.0 | 0.8 to 2.5, log | Used by `noise_floor`. 1 is the published value. Best seen: 1.0 on clean windows, 1.5 on noisy ones. Below 0.8 noise gets through: every trial under 0.75 scored 2.0 to 2.8 on noisy windows, and clean windows were no better (0.241 at 0.8, 0.239 at 1.0). |
| `scale` | `std` | `none`, `std` | Faded subcarriers have much noisier phase. Dividing each subcarrier by its spread stops them from taking over the leading components: 0.98 against 1.17 on noisy windows, the same on clean ones. |
| `energy` | 0.9 | not searched | |
| `drop_first` | false | not searched | |

**Rules.** The guide asks for a fixed count and an energy rule. The energy rule lost to a fixed count on noisy and clean windows. The reason is structural: more noise means more energy to reach, so it keeps more components when it should keep fewer. We added a noise-floor rule (Gavish and Donoho, 2014): keep the singular values above `floor_scale` x w(β) x the median singular value. It adapts per window the right way (1 to 2 components on noisy windows, 6 to 8 on clean ones) and beat the best fixed count on both sets: 0.75 against 0.98 on noisy windows, and 0.24 against 0.26 on clean ones.

**Where the noise-floor rule cannot help.** It keeps the components that stand out from the median one, so it assumes the person's part has fewer components than noise does. If every component is equally strong (for example 30 independent signals, one per subcarrier), nothing stands out and the output is flat. No rule based on component strengths alone can do better there: by their strengths, equal independent signals look exactly like noise. One moving person gives a low-rank part by physics, and on our test windows and 20 real windows the rule behaved as expected.

**drop_first.** The conj pipeline already cancels the common per-packet offsets, so the first component is the person's strongest part. Dropping it was worse at every component count we tried, with both scale settings, and a first tuning run spent 34 of its 50 trials on it. Settings stay as tuned on conj in Round 2, so searching it would only spend trials.

### robust_pca

| Setting | Start | Search | Why |
|---|---|---|---|
| `lam_scale` | 1.0 | 0.4 to 10, log | Multiplies λ = 1/√max(T, M), the standard weight (start = 1). Noisy windows: best near 0.85 (0.825), and below 0.5 the output is almost all zeros (0.998 at 0.3). Clean windows: the score keeps improving up to 10, where the low-rank part is the input itself (0.302 against 0.299 for no method). The top end lets the tuner switch the method off where it cannot help. |

Solver: alternating directions with a fixed penalty (Candès, Li, Ma and Wright, 2011, Algorithm 1). It stops only when both optimality conditions hold: L + S adds up to X (relative residual below 1e-6), and the split has stopped moving (dual residual below 1e-5). At most 20000 iterations, with a warning if a solve ever hits the limit. On our test windows every solve converged, in at most about 1300 iterations (0.1 to 0.35 s per window); on 20 real development windows, all converged in at most about 2700 (0.16 to 1.4 s on Kartikey's laptop, median about 0.3 s). Against solves run far past convergence, the in-band NMSE differed by at most 0.0002, a hundredth of the 0.02 tie margin.

**Why not the guide's solver (corrected 18 Dec).** The first version used the inexact augmented Lagrangian method (Lin, Chen and Ma, 2010) that the guide describes, with its growth factor rho searched over 1.1 to 1.6. Kartikey's rerun of the check showed the score moving a lot with rho near λ = 1 (0.86 at rho 1.2, 1.21 at rho 1.5), which a solver setting should not do. Compared with a fully converged solve, that method stops early: it only checks that L + S adds up to X, and with rho 1.5 its penalty grows so fast that this holds after about 20 to 40 iterations while the split is still far from the optimum (on one window: objective 89.8 against the optimum 87.4, in-band NMSE 5.4 against 1.8). At rho 1.05 to 1.1 it got close to the optimum, but only because it ran longer. So tuning rho tuned how early the solver stopped. With a solver that stops only at the optimum, rho changes the speed and never the answer, so it is gone. The first check's Robust PCA numbers are replaced below.

**Output is the low-rank part L, not S.** The guide suggests S (or X - L) as the person's part, which holds when the static channel is the low-rank part. In theta the static channel is already gone (differencing removes it, and so does taking out the column means). What remains that is low rank is the person, and PCP puts it in L. Bursts that hit a few packets are sparse and go to S. Measured with the corrected solver (every second test window, λ from 0.5 to 10): on noisy windows L reached 0.83 while S never got below 1.0, the score of outputting zeros; on clean windows S never beat doing nothing.

**Input is theta itself.** The guide suggests the phase before differencing. Rebuilt by a cumulative sum and solved the same way, it lost on both sets, taking the better of L and S at each λ: 1.01 against 0.83 on noisy windows, 0.81 against 0.33 on clean ones. (With the early-stopping solver it had looked slightly better on noisy windows.) Working on theta also keeps the method the same for the amplitude pipeline in Round 2, where there is no phase to rebuild.

### ssa_denoise

| Setting | Start | Search | Why |
|---|---|---|---|
| `win_s` | 0.5 | 0.05 to 1.0 s, log | Guide: T/4 to T/2 (0.5 to 1 s), the start is T/4. Clean windows did best with short windows and many components (0.309 at 0.05 s and 16 components, no better at 0.01 to 0.02 s), noisy ones with 0.5 to 1 s and 1 or 2. From 0.5 to 1 s the score improved by only 0.003, so the guide's top is kept. |
| `n_components` | 2 | 1 to 32, log | One oscillation takes a pair of components (start = 2). A count at or above the window length (in samples) returns the input unchanged. A first run with windows from 0.02 s and counts up to 64 spent 8 of its 50 trials there; with these ranges that corner is tiny. |
| `channels` | `joint` | `each`, `joint` | `each` is the classic method, one decomposition per subcarrier. `joint` (multichannel SSA) shares the time patterns across subcarriers, so it also uses their correlation. Its best was as good or better on both sets, and it is 5 to 7 times faster at long windows. |

Cost: `each` at 1 s takes about 1.1 s per window, `joint` about 0.2 s.

### swt_pca (wavelet + PCA hybrid)

Ordering A (`swt_first`): Devika's SWT on every subcarrier, then our PCA. Ordering B (`pca_first`): our PCA first, then her SWT only on the kept components, then back to subcarriers. Both parts are the real methods (her `SWTDenoise` at tag swt-v1, our `PCADenoise`) with their own settings under their own names. With the SWT threshold at 0 the hybrid is exactly PCA, and with ordering A and every component kept it is exactly SWT (both tested).

| Setting | Start | Search | Why |
|---|---|---|---|
| `order` | `swt_first` | both | The guide asks for both. A was best on noisy windows (0.51 against about 0.6 for B); on clean ones they tied (0.192 and 0.190). |
| `wavelet`, `level`, `thr_scale` | db4, 5, 1.0 | as for `swt_denoise` | Her SWT's start. Both sets did best at level 2, the threshold near 3 on noisy windows and 0.5 on clean ones; levels 1 and 3 were worse on both. |
| `floor_scale` | 1.0 | 0.8 to 2.5, log | As for `pca_denoise`. Below 0.8 noisy windows got much worse (0.70 to 0.88 against 0.51) and clean ones gained at most 0.003. |
| `rule` | `noise_floor` | not searched | A fixed count never won, alone or in the hybrid (best count 0.56 against 0.51 on noisy windows, a tie on clean ones). |
| `scale` | `std` | not searched | Better or equal everywhere (0.51 against 0.64 without it on noisy windows). |
| `drop_first`, `drop_approx` | false | not searched | Both lost on their own, for the reasons given for PCA and SWT. |
| `n_components`, `energy` | 2, 0.9 | not searched | Used only by the rules that are not searched. |

The guide warns that the hybrid has more settings and must still get the same 50 trials as every other method. Fixing the settings that never won keeps those trials for the ones that matter.

Guide sanity test (tested): on a common sine and on a step plus a sine, with noise, both orderings are never worse than 1.1 times the better part. In fact they beat both parts (0.57 to 0.72 of the better part's error). On 30 independent signals the hybrid's PCA part flattens the output, as PCA alone does (see "Where the noise-floor rule cannot help"); SWT alone stays in the benchmark, so the comparison stays honest there.

### Search ranges for Devika's swt_denoise

Her method, our search space (`configs/search_spaces/swt_denoise.yaml`). Guide 5.1: wavelet db4, sym4, sym8 or coif3; level 3 to 6; threshold scale 0.5 to 1.5; drop the deepest band yes or no.

| Setting | Search | Why |
|---|---|---|
| `wavelet` | as the guide | The choice moved the best score by under 0.01. |
| `level` | 2 to 6 | Noisy windows did best at 3, clean ones at 2 (0.195 against 0.205 at level 3). Level 1 was much worse on noisy windows (1.64 at best). |
| `thr_scale` | 0.4 to 4, log | Best near 2 to 3 on noisy windows and 0.75 on clean ones; 0.25 lost on both. |
| `drop_approx` | not searched (false, her default) | In theta, a phase difference, the slow drift it is meant to remove is already gone, and the deepest band holds the person's slow movement. Dropping it was worse at every level from 2 to 6 and every threshold: 0.28 to 0.94 against 0.19 on clean windows. |

### Search ranges for Devika's hg_projection and hg_sparse

Her methods and her ranges (`comparison/configs/hg_search_space.yaml`, commit e797fa3), one file per method for our tuner. Since that commit the number of modes and the width of the basis follow from `f_max_hz`, so the basis covers the whole 2 s window (before, K = 60 at 200 Hz covered 9% of it).

What we checked before adding them:

| Question | Answer |
|---|---|
| Does the basis reach `f_max_hz` and stop there? | Yes in the middle of the window. A tone at 0.4 of `f_max_hz` comes back with under 3% error, one at 1.3 times is removed. |
| And near the window ends? | It keeps only lower frequencies there: HG modes cover an ellipse in time and frequency, not a rectangle. In the outer 0.2 s the same tone loses 25 to 42% of its energy. This belongs to the method. |
| Is HG held back by stopping at the window length? | No. Wider bases with more modes gave 0.748 at best against 0.759, inside the tie margin of 0.02. |
| Does the sparse solver stop too early? | No. Running it to 3000 iterations moved the in-band NMSE by at most 0.0015. |
| What does `ridge` do? | The basis is orthogonal, so it only makes the output smaller (0.1 divides it by about 1.1). It is not in her ranges, which is right. |

`hg_sparse` has no `f_max_hz` in her `baseline_config.yaml` yet, so our registry starts it at 20 Hz, where her file starts `hg_projection`.

## Check on our test windows

`python -m experiments.check_our_methods`: 50 trials per method on 48 tuning windows, then the winner on 48 separate windows from other rooms. In-band NMSE, lower is better. Doing nothing scores 2.85 on the check windows.

| Method | Tuning | Check | ms per window | Winning settings |
|---|---|---|---|---|
| identity (no method) | | 2.850 | 0 | |
| butterworth_bandpass (Devika) | 0.959 | 0.963 | 1.2 | 3.8 to 31.7 Hz, order 4 |
| stft_mask (Devika) | 0.730 | 0.728 | 3.8 | window 0.49 s, 3.7 to 33.7 Hz, thr_scale 0.51 |
| swt_denoise (Devika) | 0.690 | 0.712 | 5.8 | sym4, level 3, thr_scale 3.01 |
| pca_denoise | 0.748 | 0.808 | 1.1 | noise_floor, floor_scale 1.49, scale std |
| robust_pca | 0.806 | 0.807 | 149.4 | lam_scale 0.95 |
| ssa_denoise | 0.947 | 0.961 | 136.2 | joint, window 0.82 s, 3 components |
| swt_pca | 0.530 | 0.577 | 6.3 | SWT first, db4, level 2, thr_scale 1.87, floor_scale 1.67 |

Added 29 Dec 2026, same windows, trials and seed:

| Method | Tuning | Check | ms per window | Winning settings |
|---|---|---|---|---|
| hg_projection (Devika) | 0.751 | 0.754 | 12 | f_max 34.7 Hz |
| hg_sparse (Devika) | 0.734 | 0.742 | 35 | f_max 42.5 Hz, alpha_h 0.048, alpha_d 0.087, eps_rel 0.0002 |
| Butterworth with the window ends mirrored | 0.708 | 0.710 | 3 | 0.85 to 30.4 Hz, order 4 |

The Butterworth row in the first table is not a fair score: its filter leaves a slow swing at the window ends that comes from a default setting (FINDINGS.md section 19). With that fixed it is level with SWT and better than both HG methods on these windows.

Every check score is within 0.06 of its tuning score, and every winner sits inside its range or at an end that was tested beyond: the hybrid's level 2 is the bottom of its range, and level 1 did worse (0.60 against 0.51 on noisy windows). SSA's best window (0.82 s) is near the guide's top of 1 s, where longer windows barely helped.

On these windows the hybrid leads clearly, ahead of SWT and the STFT mask, and it is the best on arm swings, sitting and standing, and walking. PCA alone stays the best on falls (0.63 against 0.77 for the hybrid and 0.74 to 1.10 for the others). SSA does little more than a band-pass. These are our test windows, not the benchmark: the ranking comes from Devika's benchmark set and the ranking rule.

Robust PCA at about 0.2 s per window is the slowest method: 50 tuning trials on 100 windows take about 17 minutes, and one classifier run over all real development windows (about 6900) about 40 to 55 minutes, since real windows need more iterations.

The first version of this check (with the early-stopping Robust PCA solver and wider PCA and SSA ranges) gave Robust PCA 0.836 / 0.840, PCA 0.750 / 0.814 and SSA 0.950 / 0.971; the other rows were the same. The second version (before the SWT and the hybrid were added, 18 Dec) had the same numbers as this one for every method it shared.
