# Findings

Results log for `phase_model_study/`. The numbers below come from runs in WSL on Kartikey's machine. The raw outputs are in `results/` and `figures/`.

## 1. Fairness rules

We fixed these before looking at any result and kept them throughout.

1. The penalty weights (alpha_h, alpha_d) are tuned to give WiDeFus its best case **in its own world** (paper mode, no offsets, separate tuning seed 100), then frozen for every other condition. Chosen values: alpha_h = 0.005, alpha_d = 0.5.
2. An extra "oracle" run lets the method pick its penalties in the physical world **using the truth**.
3. K = 20 Hermite modes and sigma = 100 samples, as chosen by Devika's sweeps. A rescue sweep also tries 6 K values x 4 sigma values x 3 filter cutoffs.
4. Three seeds per condition, each with a different randomised motion. The tuning seed is never used for evaluation.
5. "Ceiling" means a plain least-squares Hermite projection with no thresholding. No penalty choice can beat it.
6. No setting is changed after seeing a physical-world or real-data result.
7. Every real-data test has a decision rule written down before the real files are opened.

## 2. Code we added or changed

| File | What it does |
|---|---|
| `core/simulator.py` | Devika's simulator plus three options whose defaults give her exact output: `dip_mode="coupled"` (interference paths that move with the person, as the paper defines DIP), `hp_amplitude` (human reflection strength, line of sight = 1.0) and `motion_jitter` (randomises each motion per seed). New outputs: `true_hp_path_delta` and `true_dip_path_delta`, the phase increment of the human or DIP path itself. That is the quantity WiDeFus claims to extract. |
| `core/sparse_decomp.py` | WiDeFus Eq. 11 to 16: group soft-threshold on C_h, element-wise soft-threshold on C_d, proximal gradient (FISTA by default; `accelerated=False` runs the literal paper iteration and reaches the same objective), Eq. 15 mode selection, Eq. 16 Wiener filter. |
| `core/dynamic_ratio.py` | Estimates moving/static strength from amplitude only, so per-packet phase offsets have no effect. Needs a still segment of the same link to tell r from 1/r. |
| `core/operanet_loader.py` | Reads OPERAnet MATLAB v7.3 table files, including the text columns stored as MATLAB string objects. |

## 3. Checks on our own tools (all passed)

* FISTA and the literal paper iteration reach the same objective (equal to 8 digits).
* The physical-world failure does not come from noise. Cosine stays around 0.05 at 20, 40 and 100 dB SNR, while the baseline goes from 0.84 to 1.00.
* The first-order formula dtheta ~ Im(dH conj(Hs)) / |Hs|^2 matches the simulator: cosine 0.998, 0.978 and 0.848 at human/LoS 0.05, 0.2 and 0.5.
* The ratio estimator is monotonic over 0.05 to 5.
* Devika's original tests reproduce her numbers exactly with our simulator.

## 4. Experiment 1: same pipeline, paper world vs physical world

Cosine with the true human-path phase increment (1 = perfect, 0 = unrelated). No packet offsets, random DIP, 10 Hz low-pass, 3 seeds x 4 motions.

| Condition | Cosine | Output size / true size |
|---|---|---|
| Paper world (phases add) | 0.986 | 0.99 |
| Physical world (complex vectors add) | 0.048 | 0.01 |
| Physical world, oracle penalties | about 0 (best -0.011) | |
| Physical world, best of the rescue sweep | arm -0.005, walk 0.015, sit 0.121, fall 0.461 | |
| Physical world, static-removed baseline | 0.827 | |

With random per-packet phase offsets, everything is near 0 in both worlds. Differencing over time does not cancel the offsets.

With coupled DIP in the paper world, the "human" output is 3.5 times the true size, because the interference ends up in the human part.

## 5. Experiment 2: when does the assumption hold?

| Human / static | 0.07 | 0.15 | 0.37 | 0.56 | 0.75 | 1.1 | 1.5 |
|---|---|---|---|---|---|---|---|
| WiDeFus cosine | 0.04 | 0.05 | 0.05 | 0.18 | 0.39 | 0.75 | 0.98 |
| Static-removed baseline cosine | 0.33 | 0.83 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| Estimate from amplitude only | 0.11 | 0.19 | 0.42 | | 0.74 | 1.14 | 1.35 |

WiDeFus works only once the person's reflection is stronger than the whole static channel. The baseline works from about 0.2. The estimator tracks the truth, so we can place real data on this curve (Experiment 4).

## 6. Experiment 3: is the human/interference split physical?

Paper world, interference that moves with the person.

| alpha_h / alpha_d | 0.2 to 1.0 | 1.1 to 4.0 |
|---|---|---|
| Share sent to interference (C_d) | 0.00 | 1.00 |
| Human output size / true human size | 3.3 to 3.5 | 0.00 |

The split works like a switch: all of the signal goes to one side, and the penalty ratio decides which. Both C_h and C_d use the same Hermite dictionary. Any physical path, human or interference, moves all 30 subcarriers almost identically, so the group penalty sees the two the same way. C_d can only catch content that differs between subcarriers.

## 7. Experiment 4 (real data): moving/static ratio

OPERAnet, Intel 5300, all 9 tx-rx links. Every 2 s activity window is compared with the nearest still period ('noactivity') in the same recording.

**Validation on mock files with known truth:**

| True ratio | Raw estimate | Per-packet normalised estimate |
|---|---|---|
| 0.076 | 0.098 | 0.050 |
| 0.227 | 0.263 | 0.140 |
| 1.136 | 1.12 | 0.73 |

The raw estimate is the main number. It reads slightly high, which is in the paper's favour. The normalised estimate is a lower bound.

**Rule fixed before running:**
* Raw median well below 0.5 in both rooms: the paper's assumption is violated on real data.
* Raw median of 1 or more: the assumption holds, and we stop and rethink.
* Anything in between: partial. Report per activity and per link.

**Result:**

| Room | Recording | Activity medians |
|---|---|---|
| 1 | exp002 | walk 0.35 |
| 1 | exp003 | sit 0.085, stand 0.11 |
| 2 | exp056 | walk 0.148, others 0.09 to 0.12, bodyrotate about 0 (an artefact, see Section 18) |

The overall median is 0.109, and **0 of 1140 windows reach 1**. The noise floor (still vs still) reaches at most 0.184. All 9 links agree. The assumption is violated in both rooms.

Update (14 Dec 2026): repeated on 9 recordings of 4 persons; see Section 13.1. 12 of 6943 windows reach 1, all from one walking stretch on one antenna, and none once level changes are removed.

Correction (27 Dec 2026): with a person in the room during the still periods, the count of windows that reach 1 is not evidence, because a true ratio above 1 can read below 1. The median rule above still holds. See Section 18.

## 8. Experiment 5 test A (real data): do phase offsets cancel?

WiDeFus (Eq. 7 and 8) assumes that per-packet offsets cancel when you take phase differences over time. On still periods we measure the spread of the packet-to-packet phase difference:
* raw: one antenna, which is the signal WiDeFus feeds into its Hermite step
* cleaned: the antenna-pair product H_rx1 conj(H_rx2), which removes any offset common to both antennas

Rule fixed before running: the claim fails if the raw spread is above 1 rad while the cleaned spread is below 0.3 rad.

| Room | Raw spread | Cleaned spread |
|---|---|---|
| 1 | 1.45 rad | 0.051 rad |
| 2 | 2.54 rad | 0.029 rad |

The claim fails on real Intel 5300 data.

Update (16 Dec 2026): repeated on all 9 development recordings, persons One, Two, Three and Six (`results/exp5_all_people_log.txt`). Room 1: 247 still periods, raw 1.53 rad, cleaned 0.068 rad. Room 2: 338 still periods, raw 2.49 rad, cleaned 0.043 rad. The rule fixed before running is met in both rooms (raw above 1 rad, cleaned below 0.3 rad), pooled over the four persons. Tests B and C in the same log are the retired versions (Section 9) and are not used.

## 9. Corrections: errors we found in our own tests

1. **The first amplitude estimator saturated.** sqrt(2) std/mean flattens out above a ratio of about 0.5, so a strong person would have read as weak. We replaced it with the percentile and still-segment estimator in `core/dynamic_ratio.py`, which we verified to be monotonic.
2. **The "50/50 split" in an early Experiment 3 run came from a solver that had not converged.** The converged answer is all-or-nothing.
3. **Motions were identical across seeds.** They are now randomised per seed (`motion_jitter=0.3`).
4. **Experiment 5 test B was wrong in principle.** After antenna-pair cleaning and static removal, the person shows up as two equal terms rotating in opposite directions (+f and -f). That is a standing wave, not a rotation, so counting turns does not measure speed. Noise-free, it gave 6 turns where the truth was 38. With realistic noise, a still period scored higher than walking. It was replaced by B' (Section 10).
5. **Experiment 5 test C measured the wrong quantity and cannot discriminate.** It used the phase instead of the phase difference that the Hermite step receives. Even with that fixed, it reads 21.7 % in the paper's own idealised world, under its 30 % threshold, so it cannot separate the two models. It is retired as a test. C' is reported as description only.
6. **Our early mock data were too clean.** They had 1 % noise, one pure tone, co-located antennas and no slow changes, so they could not expose errors 4 and 5. Mocks for real-data tests now use 4 % noise, antenna spacing and an angle of arrival.
7. **Experiment 4 subtracted real motion and counted windows that could not be counted.** It subtracted the spread of the nearest still period, and a restless person there gave false zeros. It also used the number of windows at or above 1 as evidence, which only works against an empty room. Both are fixed in Section 18.

`experiments/exp5_real_phase.py` still contains the code for B and C so the old numbers can be reproduced. They are not reported.

## 10. Experiment 5b (real data): corrected follow-up

| Check | Type | Rule fixed before running | Mock (4 % noise) |
|---|---|---|---|
| B': speed from the Doppler spectrum | sanity check | median walking speed 0.3 to 3 m/s over clear-motion windows | 1.0 m/s read as 0.99, 0.5 m/s as 0.50 |
| C': share of motion power in the Hermite band, on the phase difference | description | none | walking 0 %, sitting 2 % |
| D: slow-band rise, amplitude vs phase | description | both above 3x read as consistent with the body moving or blocking static paths | no blocking 1.7x / 1.2x, blocking 88x / 27x |

A window counts as clear motion if its excess power is at least 3 times the still power, or above the 95th percentile of still-vs-still comparisons if that is higher. B' measures how fast the reflection path length changes. That is up to twice the walking speed, and lower when the person walks across the link.

**Results** (pair tx1rx1-tx1rx2):
* Still vs still: median 0.39, 95th percentile 3.27, so the clear-motion threshold is 3.27. Walking clears it in 144 of 166 windows (room 1) and 210 of 260 (room 2).
* **B' passes, but only just.** Walking reads 0.37 m/s overall. Room 1 alone reads 0.23 m/s and would fail, room 2 reads 0.44 m/s. All activities give similar values (0.21 to 0.34 m/s), so slow content near the 2 Hz band floor probably dominates. In the paper we only claim "motion is clearly detectable after cleaning".
* **C':** only 1 to 8 % of the motion power in the cleaned phase difference lies inside the Hermite band (0 to 4.5 Hz for a 2 s window), for every activity in both rooms.
* **D:** walking raises the slow band of both amplitude (7.1x) and phase (11.1x). Room 1 gives 21x / 91x and room 2 gives 3.3x / 8.2x. Body rotation shows no rise (0.9x / 0.7x). This fits the body moving or blocking static paths, and it also fits genuinely slow path-length changes. This data cannot tell the two apart. Either way, slow changes push Experiment 4's ratio up, which is in the paper's favour, so the Experiment 4 conclusion holds.

## 11. What the evidence supports

Main claims:
* **Experiment 4:** real moving/static ratios are around 0.1 to 0.4 (median 0.19 over 4 persons, 2 rooms; walking 0.26). A second test, the phase between two antennas, agrees that the room is the stronger part in every recording (Section 18, which corrects Section 13.1).
* **Experiment 5 test A:** offsets do not cancel. Over 4 persons and 585 still periods, the raw spread is 1.53 rad (room 1) and 2.49 rad (room 2), against 0.068 and 0.043 rad after cleaning.

Supporting results:
* Experiments 1 to 3 (simulation) and C' (description).

## 12. Limitations

* Four development persons (One, Two, Three, Six) and two rooms since 14 Dec, one dataset, one hardware type (Intel 5300).
* The simulator has a single antenna, a path model and four motion families.
* Slow changes during motion (D) are outside our static plus moving-path model.
* B' is only marginal.
* The ratio estimator reads 20 to 50 % high at very small ratios (in the paper's favour) and about 25 % low above 2.
* WiDeFus does not report sigma, N_K or lambda. We used Devika's K and sigma, and penalties tuned in the paper's favour. We plan to ask the authors for their values.

## 13. Real-data expansion (14 to 16 Dec 2026)

### 13.1 More recordings, people and the moving/static ratio again

We downloaded 13 more OPERAnet recordings (`tools/fetch_operanet.py`; list in `results/operanet_list.txt`, people in `results/operanet_people.txt`). Five persons appear in both rooms (One, Two, Three, Five, Six), Seven only in Room 2, and there are three empty-room recordings (exp001, exp019 in Room 1, exp055 in Room 2).

Held out, chosen before any results were seen: person Five (exp033, exp061) for the final numbers only, person Seven (exp057) as an extra unseen-person check.

The ratio (Exp 4 estimator, tx1rx1 and tx1rx2, 2 s windows, 1 s hop) over the 9 development recordings with a person: median 0.158, 10th percentile 0.000, 90th percentile 0.456, n = 6943 windows. 12 windows reach 1 (max 1.61). All 12 are one 45 s walking stretch of person Six in Room 1 (exp031, 468 to 512 s):
* only antenna tx1rx2 is above 1 (1.16 to 1.90); tx1rx1 stays at 0.54 to 0.81;
* with per-packet level normalisation, all 12 fall to 0.33 to 0.59;
* exp031 has by far the most gain jumps (229; next highest 73), and its reference still period is 56 s away.
A level change between the reference and the walk is the likely cause. 

These are the first-version numbers. Section 18 corrects them and has the claim for the paper.

### 13.2 Noise profile (hand-off to Devika's simulator v2)

`experiments/noise_profile.py`, 62.7 min of still data, 1684 windows of 2 s, antenna pair tx1rx1 / tx1rx2. Full numbers in `results/noise_profile.json`.

| Quantity | Empty room | Person standing still |
|---|---|---|
| Amplitude white noise (relative) | 0.025 (about 32 dB) | 0.047 (about 26 dB) |
| Two-antenna phase white noise | 0.033 rad | 0.040 rad |
| Amplitude slow wander in 2 s | 0.002 | 0.034 |
| Two-antenna phase slow wander in 2 s | 0.003 rad | 0.041 rad |

* The two-antenna phase noise agrees with Experiment 5 test A (0.03 to 0.05 rad), measured differently.
* A person standing still adds about 15 times more slow wander than the empty room (breathing and small movements).
* Gain jumps: 10.2 per minute, sizes 1.0 to 1.4 dB (median 1.19), consistent with 1 dB level quantisation. Steps under 1 dB are not counted, so the rate is a lower bound.
* Bursts: 13.5 per minute, always one packet long (0.65 ms).
* Packet rate: 1157 to 1599 packets/s depending on the recording (exp032 loses many packets).

### 13.3 Pipelines and real-data windows

`benchmark/pipelines.py` mirrors Devika's four pipelines (`comparison/preprocessing/pipeline.py`, commit 043a1a8) and adds packet timestamps: after the per-packet step the packets are put on an even grid, low-passed and brought to 500 Hz. Checked against a frozen copy of her file: identical output on evenly spaced data for all four pipelines, with and without the filter. With uneven packets, the per-packet offsets still cancel exactly. Resampling the raw CSI first instead gives an error of about 0.8 NMSE (`tests/test_pipelines.py`).

`tools/export_operanet_windows.py` cut the 12 development recordings into 4562 windows of 2 s (6.9 GB, kept out of git): raw packets of the antenna pair plus a time for every packet. OPERAnet stamps have 1 ms resolution with about 1.5 packets per stamp; steps over 5 ms are 0.2% (real packet loss, up to 23 ms). Packet times come from a straight-line fit per stretch between gaps; on a test with known times the error drops from about 1 ms (raw stamps) to 0.001 ms.

Check after export (conj pipeline, 40 windows per activity, energy in 2 to 80 Hz relative to still): walk 12.2x, standfromlie 8.3x, bodyrotate 6.6x, sit 5.4x, liedown 2.4x, stand 1.15x, empty room 0.24x.

### 13.4 Real-data classifier (K5) and the identity baseline

`benchmark/classifier.py`: pipeline, then method, then 11 fixed features per window, then a random forest (300 trees). Splits never share a person (leave one person out over One, Two, Three, Six) or a room (Room 1 to Room 2 and back). 7 classes, so chance macro-F1 is about 0.14.

| Run | Leave one person out, macro-F1 (One / Two / Three / Six, mean) | Room 1 to 2 | Room 2 to 1 |
|---|---|---|---|
| v1: raw features | 0.264 / 0.317 / 0.237 / 0.312, mean 0.283 | 0.238 | 0.118 |
| v2: log energies relative to the recording's median, classes weighted evenly | 0.300 / 0.361 / 0.273 / 0.310, mean 0.311 | 0.231 | 0.130 |

v2 was set once, before any method was compared, and is now frozen. Unseen-room scores are near chance even with no method applied, so cross-room results are reported but cannot separate methods. The leave-one-person-out score is the main real-data score, read against the identity baseline (0.311). Motion vs still (proxy, 2 to 80 Hz): 9.7x for identity.

### 13.5 Filter ringing at window ends and the motion proxy (18 Dec 2026)

Band-pass filters lowered the motion proxy on real data (identity 9.7x, 2 to 80 Hz band-pass 5.6x, 60 to 200 Hz 3.6x, full runs) although a 2 to 80 Hz band-pass should leave the 2 to 80 Hz energy almost unchanged. `experiments/check_bandpass_edges.py`, 80 still and 80 walking windows, conj pipeline, energy in 2 to 80 Hz:

| Method | Proxy, whole window | Proxy, 0.2 s cut from each end | Still energy kept after the cut |
|---|---|---|---|
| identity | 16.96x | 21.12x | 0.63 |
| Butterworth 1 to 200 Hz | 13.36x | 19.95x | 0.41 |
| Butterworth 2 to 80 Hz | 14.35x | 25.69x | 0.35 |

With no edge effect, cutting 20% of a window would keep about 0.8 of a still window's energy. Every output keeps less, the band-passes much less: zero-phase filtering rings at the window ends, and the ringing carries a large share of a still window's energy. With the ends cut, the 1 to 200 Hz Butterworth reads like identity (20.0x against 21.1x), as it should. Identity also keeps only 0.63, so part of the effect is already in the pipeline output (its own low-pass and resampling run on the same 2 s window). The numbers differ from the full runs because this check pools 80 windows of each class instead of taking medians per recording.

Decision (made before any method was compared): the proxy now uses the central 1.6 s of each window (`benchmark/classifier.py`, PROXY_TRIM_S = 0.2). Nothing else changes. The simulation score stays on whole windows, because how a method behaves near the window ends is one of the things the benchmark tests. The classifier features stay as frozen.

Timing per window on the laptop: pipeline 10.1 ms, Butterworth 1.7 ms, so 50 tuning trials on 100 windows take about a minute for a filter.

## 14. Our methods: the PCA family (18 Dec 2026)

`pca_denoise`, `robust_pca` and `ssa_denoise` (`methods/pca_family.py`), in Devika's method format, served with hers by `methods/registry.py`. Settings, ranges and the reasons for each are in [docs/our_methods.md](docs/our_methods.md). Choices that differ from the methods guide, each checked on our two-antenna test windows before any benchmark run:

1. PCA gets a noise-floor rule (Gavish and Donoho, 2014) in place of the searched energy rule. The energy rule keeps more components when there is more noise, and lost on noisy and clean windows. The noise-floor rule beat the best fixed count on both.
2. Robust PCA outputs the low-rank part, computed from theta itself. In theta the static channel is already gone, so the person is the low-rank part, and bursts go to the sparse part. The sparse part, and rebuilding the phase first, both lost on noisy and clean windows.
3. Robust PCA is solved by alternating directions that stop only at the optimum, and the guide's rho is gone (see 14.1).
4. Ranges moved where the best settings fell outside the guide's: PCA up to 16 components, the Robust PCA weight 0.4 to 10, the SSA window down to 0.05 s. Range ends that only gave zeros or the input unchanged were cut after the first check.

On those test windows (not the benchmark), tuned with 50 trials and checked on separate windows, the in-band NMSE was: STFT mask 0.73, Robust PCA 0.81, PCA 0.81, Butterworth 0.96, SSA 0.96, doing nothing 2.85 (see 14.2 for the hybrid and SWT).

### 14.1 Correction: the first Robust PCA solver stopped early

Found when Kartikey reran the check on his laptop: the scores matched ours to 4 decimals, but in the trial log Robust PCA's score moved a lot with rho, a solver setting (0.86 at rho 1.2, 1.21 at rho 1.5, near λ = 1). The inexact augmented Lagrangian method stopped as soon as L + S added up to X, which with rho 1.5 happened after 20 to 40 iterations while the split was still far from the optimum (one window: objective 89.8 against 87.4, in-band NMSE 5.4 against 1.8). So tuning rho was tuning how early the solver stopped. Replaced by a fixed-penalty solver that also requires the dual residual to be small; it matched solves run far past convergence to 0.0002 in NMSE on our test windows, and a test now checks it against such a solve. With the faulty solver, Robust PCA had scored 0.84; correctly solved and retuned, 0.81. No other method was affected, and no benchmark run had used it.

### 14.2 The wavelet + PCA hybrid (25 Dec 2026)

`swt_pca` (`methods/hybrid.py`) chains Devika's SWT (tag swt-v1, copied into `vendor/`) and our PCA, in either order (methods guide 5.4). Search ranges for her SWT and for the hybrid were checked on the same test windows first ([docs/our_methods.md](docs/our_methods.md)):

1. Her SWT did best at level 3 on noisy windows and level 2 on clean ones (the guide says 3 to 6), with a threshold near 2 to 3 on noisy windows and 0.75 on clean ones (the guide says 0.5 to 1.5). Dropping the deepest band, meant for slow drift, always lost: in theta that drift is already gone and the band holds the person's slow movement.
2. SWT first, then PCA, beat both parts by a wide margin on noisy windows (0.51 against 0.69 for SWT and 0.76 for PCA alone) and tied SWT on clean ones (0.192 against 0.195). PCA first was in between (about 0.6).
3. The guide's sanity test holds: the hybrid is never worse than 1.1 times the better part, and on a common sine or a step plus a sine it beats both.
4. Limit, shared with PCA alone: with every component equally strong (30 independent signals), the noise-floor rule keeps nothing and the output is flat. This should not arise for one moving person, whose part is low rank by physics.

Tuned with 50 trials and checked on separate windows: hybrid 0.58, SWT 0.71, STFT mask 0.73, Robust PCA 0.81, PCA 0.81, Butterworth 0.96, SSA 0.96. The hybrid is the best on arm swings, sitting and standing, and walking; PCA alone stays the best on falls. Not the benchmark: the ranking comes from Devika's benchmark set.


## 15. Noise profile version 2: the recipe for simulator v2 (26 Dec 2026)

`experiments/noise_profile.py` now also writes a `simulator` section in `results/noise_profile.json`: each impairment of a real still period as what to apply, how often and how big, with a reference implementation in `core/impairments.py`. Every parameter is explained in [docs/noise_profile.md](docs/noise_profile.md). Version 1 numbers are unchanged; a test compares them with the old script's output on the same mock recording.

The new measures were checked by putting known impairments on a clean channel and measuring them back. That caught six mistakes before any real number was used:

1. Receiver noise from the two-antenna phase (`phase_white / sqrt 2`) reads about 11% high, because the per-antenna phase offset adds to it. The recipe uses the amplitude of each antenna after taking out the shared per-packet change, which comes back exactly.
2. The per-antenna phase offset was divided by sqrt 2 where it needs 2.
3. (Bursts, jumps and wobble were redone after the first real run, see section 16.) With the window median as reference, every packet after a gain jump counted as a burst. Bursts now use a running median of 41 packets and are at most 3 ms long.
4. The correlation of the gain wobble between antennas came out diluted by receiver noise; it is now corrected for it.
5. The share of one antenna's events also seen on the other is not the probability that an event is on both. The recipe converts it: p = f / (2 - f), rate = 2 r / (1 + p).
6. (The wander recipe was replaced, see section 17.) Wander spectra below the noise floor were mostly estimation noise. Only bands at least 1.5 times the floor count, the rest are 0, and windows with a gain jump are left out of them. A series made from the recipe now falls to 0 above the last such band instead of staying flat, which had added noise at high frequencies.

Closing the loop on a mock recording (measure, build the simulator parameters from the recipe, simulate, measure again) gives the recipe numbers back.

One more thing the hand-off has to say: the profile is per packet at about 1550 packets/s, and a simulator at 500 Hz that adds the same noise per sample puts about 3 times more noise per Hz into the band the methods see (5 dB). Values that are new every packet need scaling by sqrt(500 / 1550), about 0.57 (`core/impairments.params_from_profile(..., fs=500)`). A set simulated that way from the mock's recipe matches the mock within 2 dB in every band from 2 to 128 Hz (`experiments/check_simulator_realism.py`, K-D2); without the scaling, the check finds the noise 5 dB too high and suggests the factor. Limits: the wander spectrum is reliable from 2 Hz up and reads low at 2 Hz; jumps under 1 dB and small bursts are not detected; whether the two antennas share amplitude wander is not measured.

## 16. The receiver gain flickers (27 Dec 2026)

The first run of the version 2 profile on real data gave two numbers that could not be right: up to 1290 bursts per minute in four room 2 recordings, and a wobble correlation of exactly 1.0. The first guess, that rounding in the stored CSI makes the noise estimate 0, was wrong (it was 0 on no subcarrier). The packets themselves showed the cause.

**What it is.** The level of the whole CSI switches between 2 to 4 fixed values, mostly 1.0 to 1.4 dB apart, from one packet to the next. All subcarriers and both antennas switch together (correlation of the steps 0.996 to 0.999 in all 12 recordings). It is frequent in 10 of 12 recordings (rare in exp001 and exp055, both empty rooms) and comes and goes: in one recording the share of packets off the main level can be near 0 in one window and near one half in another. The stored values are whole numbers times one fixed factor (0.5596), so it does not come from the scaling of the CSI tool afterwards but is already in what the card reports. The likely cause is the card's own gain control; we did not prove the mechanism. The step sizes look like ratios of small whole numbers (8/7, 7/6), but shifted sets fitted as well, so we do not claim that.

**What it had been counted as.**

| Old measure | What it really was |
|---|---|
| Bursts | 99 to 100% of them in every recording sit on a shared level step. No single-antenna burst in the 15 real windows we looked at |
| Gain jumps | When each level holds about half the packets, a median hops between them. With block means, exp059 goes from 11.6 to 1.2 jumps per minute and exp018 from 5.4 to 0 |
| Gain wobble | Partly flicker. The correlation of 1.0 was a robust spread mixed with an ordinary correlation, then clipped |

**What changed.** The flicker is measured on its own and the others count what is left (`core/noise_measures.py`), the recipe has a `gain_flicker` part, and the realism check looks for it. On the real level changes, the recipe matches the spectrum at 32 to 256 Hz within 1.5 dB in 10 of 12 recordings (average over windows). The other two: exp019 flickers in a regular pattern near 130 Hz, and exp055 has a few windows with large changes of another kind. The middle window is matched less well in exp030 (up to 3.9 dB low), exp056 and exp060 (up to 2 dB high), because the flicker differs so much between windows.

**What it does to the pipelines.** Known walking person, moving/static ratio 0.16, flicker share 0.2, gap 1.2 dB, no other noise; in-band error relative to the signal:

| Pipeline | Flicker | Receiver noise alone (0.025) |
|---|---|---|
| conj | 0.00 | 0.18 |
| conj_static_removed | 2.3 | 1.1 |
| amplitude | 0.06 | 0.01 |

`paper` uses the phase of one antenna, which a gain cannot change either. So the main pipeline is safe and `conj_static_removed` is not: the static part changes by about 1 dB per switch and no longer cancels. Dividing each packet by its overall level removes the flicker completely, but it also changes the signal, so the clean target would have to be made the same way.

**Repeated packets.** exp029 stores 38% of its packets as exact copies of the one before; no other development recording has any. Its noise had looked half as large as the others' for this reason. The version 2 measures leave copies out.

**The moving/static ratio.** Experiment 4 works from amplitude, so flicker was inside its raw estimate, in the activity and in the still period it is compared with. The main estimate now has it taken out (section 18).

## 17. Slow wander and phase offsets, corrected (27 Dec 2026)

Before handing the recipe over we built a simulated set from the real numbers and ran our own realism check on it. With a person standing still, its phase noise came out 4 to 6 dB too low, and the empty-room set was off as well. Three things were wrong in the recipe:

1. **Averages over subcarriers were ruled by faded ones.** The phase of a subcarrier in a deep fade slips whole turns. In one real window the mean spectrum over the 30 subcarriers was 36000 times the median at 2 Hz. The spectra now use the median subcarrier.
2. **The slow wander is not independent on every subcarrier.** In the still windows with measurable wander, the strongest pattern over the subcarriers holds about 55% of it and the three strongest about 83% (medians over 13 windows). That is what a few moving reflections do. The recipe now adds 3 slowly wandering paths to the channel instead of a separate phase on each subcarrier. The old version would have hurt PCA-type methods for no real reason.
3. **The common phase offset is not always uniform.** In the room 1 recordings with a person, the packet-to-packet step has a resultant length of up to about 0.37 (0 is uniform). The recipe now gives the spread per recording. This only matters for the `paper` pipeline; the two-antenna product cancels it either way.

Also changed: values are drawn per recording, not from medians that mix very different recordings, and the realism check no longer calls two unmeasurably small numbers different.

**Check on real data.** We measured each of the 15 real windows, rebuilt it from its own values on its own static channel, and measured it again. Simulated minus real in the middle window: phase per subcarrier within 1.2 dB from 2 to 128 Hz, amplitude per subcarrier within 1.1 dB from 4 to 128 Hz and 2.5 dB low at 2 Hz. Single windows scatter more (up to about 6 dB), mostly where the flicker has more than two levels.

**Final check of the recipe (rerun of 27 Dec, 14:00).** A 500 Hz set simulated from the final `results/noise_profile.json`, one recording after another, against the real medians, on the real static channels (taken from one still window per recording, with the per-packet phase and slope aligned):

| Condition | Phase per subcarrier, 2 to 128 Hz | All rows from 4 Hz up |
|---|---|---|
| Person standing still | within 1.2 dB | within 3.1 dB |
| Empty room | within 1.2 dB | within 1.2 dB |

All 46 and 45 rows of the realism check pass. With a person, the 2 Hz amplitude reads 3 to 5 dB low, the edge of what a 2 s window can show. On a flat made-up channel the phase of all subcarriers together is up to 7 dB too high at 4 to 8 Hz: that is the channel, not the noise, because in the real rooms the phase between the antennas changes strongly over the subcarriers.

## 18. Experiment 4 corrected: gain flicker, false zeros, ratios above 1 (27 Dec 2026)

**Gain flicker was not the problem.** The overall level of all channels is split at 40 Hz and only its fast part is divided out (`remove_fast_gain` in `core/dynamic_ratio.py`). On the 9 development recordings (6943 windows) the median went from 0.158 to 0.157, and windows that read exactly 0 went from 21.2% to 20.0%. We had expected the flicker to explain the zeros. It does not.

**The zeros come from restless still periods.** Noise widens the amplitude swing, so a noise level is subtracted, and it was taken from the nearest still period. If the person moved a little there, real motion is subtracted too. The zeros come in whole stretches that share one still period, which fits. Now the noise level is the 25th percentile over all still periods of the recording. We also report an upper bound with nothing subtracted.

**A ratio above 1 can read below 1.** To tell r from 1/r the estimator compares with the still amplitude. In OPERAnet the person is in the room then too, so that amplitude already contains the person. Counting windows that reach 1 is therefore not evidence. A second, independent test was added: the phase between two receive antennas, averaged over each window. It stays fixed while the room is the stronger part and moves around with the person's position when the person is.

**Check with known truth** (`python -m experiments.check_ratio_estimator`, table in `results/check_ratio_estimator.txt`). Person in the room all the time, swaying by 1 mm to 6 cm in the still periods, measured noise, flicker and offsets, 360 windows per row:

| True ratio | Main / true, median [p10, p90] | Zeros, main | Zeros, old correction | Main reads | Reads >= 1 | Phase stability, median [min, max] | More than 90 deg off |
|---|---|---|---|---|---|---|---|
| 0.05 | 1.29 [1.06, 1.58] | 1% | 20% | 0.07 | 0% | 1.000 [1.000, 1.000] | 0% |
| 0.16 | 1.23 [1.09, 1.33] | 0% | 18% | 0.20 | 0% | 0.999 [0.995, 0.999] | 0% |
| 0.3 | 1.20 [1.05, 1.28] | 0% | 18% | 0.36 | 0% | 0.995 [0.973, 0.997] | 0% |
| 0.6 | 1.11 [0.95, 1.34] | 0% | 15% | 0.68 | 7% | 0.956 [0.728, 0.967] | 0.3% |
| 1 | 0.79 [0.66, 1.15] | 0% | 11% | 0.80 | 17% | 0.652 [0.420, 0.761] | 4% |
| 2 | 0.38 [0.30, 0.61] | 0% | 10% | 0.75 | 24% | 0.316 [0.133, 0.576] | 31% |
| 8 | 0.06 [0.05, 0.22] | 0% | 8% | 0.48 | 19% | 0.287 [0.038, 0.570] | 32% |

The main estimate reads 10 to 30% high for ratios up to 0.6, which is in the paper's favour. How low a ratio above 1 can read depends on how many reflections the simulated person has, so the case against large ratios rests on the antenna phase, not on the low reading alone.

**What would change our conclusion, fixed before the run on real data:** a phase stability below 0.95 in a recording, or more than 1% of its windows over 90 degrees off, means the person may be the stronger part there, and that recording cannot be counted as a violation of the paper's assumption. A new main median above 0.5 would do the same for all of them.

**Results on the 9 development recordings** (6943 windows, `results/exp4_real_ratio_summary.txt`):

| Estimate | p10 | Median | p90 | Windows at 0 |
|---|---|---|---|---|
| Main | 0.054 | 0.193 | 0.476 | 3.9% |
| Upper (nothing subtracted) | 0.098 | 0.216 | 0.489 | 0% |
| Normalised (lower bound) | 0.043 | 0.167 | 0.440 | 3.6% |
| Old correction | 0.000 | 0.157 | 0.451 | 20.0% |

* **Walking** has the highest typical ratio: median 0.264 overall, 0.15 to 0.40 per recording. The other activities are at 0.12 to 0.21.
* **The explanation of the zeros holds.** Where the old correction read 0, the nearest still period spread 2.2 times as much as a calm one, against 1.3 times elsewhere. With the new correction 16.6% of those windows still read 0.
* **Body rotation in room 2 was an artefact.** It read about 0 in three of the four recordings and now reads 0.10 to 0.24. Section 7's "bodyrotate about 0" is wrong.
* **Weak activities are close to a still person.** Two halves of a still period give a median of 0.058 and a 90th percentile of 0.147. Lying down, standing up and standing (0.115 to 0.146) sit inside that range, so use walking when one number is needed.

**The rule above, applied as written:**

| Check | Limit | Result |
|---|---|---|
| Main median | at most 0.5 | 0.193, passed |
| Windows more than 90 degrees off | at most 1% per recording | 0 in all 9, passed |
| Phase stability | at least 0.95 | 0.954 to 0.995 in 8 recordings, passed. **exp031 (person Six, room 1): 0.947, not passed** |

So exp031 is not counted as a violation of the paper's assumption. The other 8 are. They cover both rooms and all four persons, since person Six is also in exp059. All 4 windows where the main estimate reaches 1 are in exp031.

**The numbers to report, without exp031** (main estimate, 6363 windows, from `results/exp4_real_ratio_windows.csv`):

| Windows | n | p10 | Median | p90 | Max |
|---|---|---|---|---|---|
| All activities | 6363 | 0.053 | 0.193 | 0.474 | 0.885 |
| Room 1 | 3126 | 0.056 | 0.197 | 0.489 | 0.885 |
| Room 2 | 3237 | 0.052 | 0.189 | 0.457 | 0.800 |
| Walking | 1879 | 0.122 | 0.258 | 0.522 | 0.766 |
| Walking, room 1 | 831 | 0.152 | 0.310 | 0.549 | 0.766 |
| Walking, room 2 | 1048 | 0.099 | 0.240 | 0.499 | 0.701 |

The median per person is 0.148 (One), 0.191 (Three), 0.210 (Two) and 0.233 (Six). No window reaches 1, also not with the upper estimate (max 0.924). Leaving exp031 out changes the overall median by less than 0.001 and the walking median from 0.264 to 0.258, so the conclusion does not depend on that recording.

**What 0.947 means, looked at after seeing the result** (part 3 of `results/check_ratio_estimator.txt`). The limit came from simulated windows with full motion only. Real sit, stand and lie windows often hold a short move, and then the person's part does not average out within the window, which moves the phase more. Simulated with the measured spread of ratios:

| Person strength | Motion | Phase stability, median [min, max] | Off by, 99th percentile | More than 90 deg off |
|---|---|---|---|---|
| as measured | full | 0.995 [0.989, 0.997] | 20 deg | 0% |
| as measured | short | 0.987 [0.954, 0.992] | 30 deg | 0% |
| 2 times as measured | short | 0.928 [0.799, 0.957] | 76 deg | 0.3% |
| ratio 1 in every window | short | 0.629 [0.462, 0.723] | 107 deg | 3.9% |
| **real recordings** | | **0.967 [0.947, 0.995]** | **31 deg** | **0%** |

A ratio of 1 gives at most 0.78 with either kind of motion, far below every real recording, exp031 included. The largest real deviations look like the measured ratios and not like twice those. The typical real deviation (7.5 degrees) is larger than simulated (1.8 to 4.0), so the ratios may be somewhat higher than the amplitude says, but not near 1. This part was done after seeing the data, so it explains the number and does not overrule the rule.

With short moves the main estimate still reads about 14% high in the middle, with a wider spread (0.90 to 1.44 times the true ratio at 0.3).

## 19. The Butterworth baseline was damaged at the window ends (29 Dec 2026)

**What we saw.** While checking Devika's new HG methods, a Butterworth band-pass from 1 to 30 Hz scored 1.28 where an HG basis with nearly the same reach scored 0.76. Two filters that keep the same frequencies should score about the same.

**Cause.** A zero-phase filter has to continue the signal past both ends of the window. scipy's default mirrors it around the end sample (padtype "odd"). That fits a smooth signal. Our input is a phase difference, where a single sample is mostly noise, so the continuation starts from a wrong level and the filter turns the step into a slow swing. With pure noise in, the default leaves 11 times more in the first 0.1 s than in the middle of the window. With the whole window mirrored plainly (padtype "even") it is 1.3 times.

**Effect on our test windows** (`python -m experiments.check_window_ends`, same trials and windows for both):

| Butterworth | Tuning | Check |
|---|---|---|
| scipy's default | 0.959 | 0.963 |
| Whole window mirrored | 0.708 | 0.710 |

So the simplest baseline looked far worse than it is. Fixed, it is level with SWT (0.712) and ahead of both HG methods (0.754 and 0.742). The hybrid still leads (0.577).

**The other methods do not have this problem.** Letting each one see the window with its ends mirrored outwards changed its score by at most 0.03, and none got better by more than 0.012.

**We had seen a part of it.** Section 13.5 found the ringing on real data on 18 Dec and cut the window ends for the motion proxy. We took it as a property of zero-phase filters and kept it in the simulation score. It is a property of one default setting.

**What it touches:**
* `comparison/methods/baselines.py` is Devika's file, so the fix is hers: `sosfiltfilt(sos, theta, axis=0, padtype="even", padlen=theta.shape[0] - 1)`. No Round 1 on the real benchmark has been run, so nothing has to be repeated.
* Our own `benchmark/reference.py` band-pass had the same default and is fixed.
* The classifier runs with a 2 to 80 Hz filter (0.272 against 0.311) used it, and one reason in `docs/ranking_rule.md` for scoring up to 200 Hz rests on them. **Rule for the recheck, fixed before running it:** if the fixed filter still scores below identity for all four development persons, the reason stands. If not, it is taken out and the band rests on the simulation part alone.

**Result of the recheck** (4014 windows, conj pipeline, macro-F1 with one person left out):

| | One | Two | Three | Six | Mean |
|---|---|---|---|---|---|
| Identity | 0.300 | 0.361 | 0.273 | 0.310 | 0.311 |
| 2 to 80 Hz, scipy's default | 0.257 | 0.295 | 0.267 | 0.268 | 0.272 |
| 2 to 80 Hz, fixed | 0.269 | 0.310 | 0.276 | 0.274 | 0.282 |

For person Three the fixed filter is not below identity (0.276 against 0.273), so by the rule the reason is taken out of `docs/ranking_rule.md`. The mean is still lower and three of the four persons still lose, so there may be something useful above 80 Hz, but this is not used as evidence. Scoring from 1 to 200 Hz now rests on the simulation alone: falling has 50% of its energy below 80 Hz and 99% below 200 Hz.
