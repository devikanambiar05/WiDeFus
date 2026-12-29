# Ranking rule (commit before any comparison run)

Date: 15 Dec 2026, updated 16 and 18 Dec 2026. Authors: Devika, Kartikey.
Status: draft. Becomes final when both of us have agreed and the open items at the end are settled.

Nothing below changes after the first comparison run. If something has to change, we write down what changed and why, and rerun everything it affects.

## Setup

- **World:** physical mode only. Paper mode is shown as one extra row and is never part of the ranking.
- **Main condition:** 2 antennas, per-packet offsets on, noise, slow drift, gain flicker, gain jumps and bursts on, at the sizes in the `simulator` section of `phase_model_study/results/noise_profile.json` (flicker added 27 Dec 2026, FINDINGS.md section 16). Use the empty-room numbers as the noise floor and the person-still numbers for extra slow wander when the person is not moving.
- **Person vs room strength (moving/static ratio):** sampled from 0.05 to 0.5. Real data has median 0.19 and 90% of windows below 0.48 (corrected 27 Dec 2026, FINDINGS.md section 18; the estimate reads about 20% high).
- **Main pipeline:** conj (P = H_rx1 x conj(H_rx2), unwrap, low-pass at the band's top edge (200 Hz), difference).
- **Target:** the same pipeline run on noise-free, offset-free CSI.
- **Windows:** 2 s at 500 Hz. Real data is resampled to 500 Hz only after the per-packet step (conj, phase or amplitude), using the packet timestamps.

## Scores

- **Main score:** in-band NMSE, band 1 to 200 Hz, mean over validation windows. Lower is better.
  Why 200 Hz: in simulation, falling has only 50% of its energy below 80 Hz but 99% below 200 Hz, and every motion is at 96% or more within 1 to 200 Hz. On real data, a 2 to 80 Hz filter lowered the classifier score for all 4 development persons (0.311 to 0.272), so content above 80 Hz carries information. (29 Dec 2026: that filter had the window-end problem of FINDINGS.md section 19, so this real-data part is being rechecked. The simulation part does not use the filter.)
- **Reported, not deciding:** full-band NMSE, correlation, SNR gain, runtime.
- **Comparing pipelines:** NMSE is only used to rank methods within one pipeline. Pipelines are compared by the Doppler match in simulation (output frequency vs the true Doppler), and by classifier accuracy and the motion-band proxy on real data.
- **Purity:** the score against the person's own path phase is one extra row.

## Picking winners

- **Tuning:** 50 trials per method, same validation windows and seeds for every method. The hybrid gets 50 in total.
- **Winner:** lowest main score. Methods within 0.02 NMSE of each other, or not significantly different by a paired Wilcoxon test with Holm correction, are tied.
- **Round 1:** all methods on the conj pipeline, on validation windows. The top 2 to 3 by the main score go on, plus HG. HG means both of Devika's versions, `hg_projection` and `hg_sparse`.
- **Round 2:** the finalists plus HG on all 4 pipelines (paper, conj, conj with static removal, amplitude), on test windows and real data. Settings stay as tuned in Round 1. No retuning.

## Real data (OPERAnet)

- **Score:** the frozen classifier (`phase_model_study/benchmark/classifier.py`, feature set v2): macro-F1 with one person left out, mean over One, Two, Three, Six. Read against the identity baseline, 0.311 on the conj pipeline.
- **Tie on real data:** a method beats another only if its mean is higher by more than 0.02 AND it is higher for at least 3 of the 4 persons. For scale: changing only the forest's random seed moves the mean by at most 0.005 (5 seeds).
- **Cross-room** (Room 1 to 2 and back) is reported, not deciding: it is near chance (0.13 to 0.23) even with no method applied.
- **Motion proxy** (motion vs still energy, 2 to 80 Hz, central 1.6 s of each window so filter ringing at the window ends does not count) is reported, not deciding.

- **Development:** persons One, Two, Three and Six (both rooms). Also: train on Room 1, test on Room 2.
- **Held out:** person Five (exp033, exp061) for the final numbers only. Person Seven (exp057, Room 2) as an extra unseen-person check. Nobody looks at these until Round 2.
- **Never split one recording** between training and testing.

## If they tie

If all methods score about the same on real data while HG loses in simulation, we report exactly that.

## Open before this is final

1. **Band:** Devika to agree to 1 to 200 Hz, and recheck the per-motion energy share once simulator v2 makes windows.
2. **Held-out set:** Devika to confirm person Five (final) and Seven (extra).
