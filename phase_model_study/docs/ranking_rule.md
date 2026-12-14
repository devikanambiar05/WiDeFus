# Ranking rule (commit before any comparison run)

Date: 15 Dec 2026. Authors: Devika, Kartikey.
Status: draft. Becomes final when both of us have agreed and the two open items at the end are filled in.

Nothing below changes after the first comparison run. If something has to change, we write down what changed and why, and rerun everything it affects.

## Setup

- **World:** physical mode only. Paper mode is shown as one extra row and is never part of the ranking.
- **Main condition:** 2 antennas, per-packet offsets on, noise, slow drift, gain jumps and bursts on, at the sizes in `phase_model_study/results/noise_profile.json`. Use the empty-room numbers as the noise floor and the person-still numbers for extra slow wander when the person is not moving.
- **Person vs room strength (moving/static ratio):** sampled from 0.05 to 0.5. Real data has median 0.16 and 90% of windows below 0.46.
- **Main pipeline:** conj (P = H_rx1 x conj(H_rx2), unwrap, low-pass at the band's top edge, difference).
- **Target:** the same pipeline run on noise-free, offset-free CSI.
- **Windows:** 2 s at 500 Hz. Real data is resampled to 500 Hz only after the per-packet step (conj, phase or amplitude), using the packet timestamps.

## Scores

- **Main score:** in-band NMSE, band 1 to 80 Hz, mean over validation windows. Lower is better.
- **Reported, not deciding:** full-band NMSE, correlation, SNR gain, runtime.
- **Comparing pipelines:** NMSE is only used to rank methods within one pipeline. Pipelines are compared by the Doppler match in simulation (output frequency vs the true Doppler), and by classifier accuracy and the motion-band proxy on real data.
- **Purity:** the score against the person's own path phase is one extra row.

## Picking winners

- **Tuning:** 50 trials per method, same validation windows and seeds for every method. The hybrid gets 50 in total.
- **Winner:** lowest main score. Methods within 0.02 NMSE of each other, or not significantly different by a paired Wilcoxon test with Holm correction, are tied.
- **Round 1:** all methods on the conj pipeline, on validation windows. The top 2 to 3 by the main score go on, plus HG.
- **Round 2:** the finalists plus HG on all 4 pipelines (paper, conj, conj with static removal, amplitude), on test windows and real data. Settings stay as tuned in Round 1. No retuning.

## Real data (OPERAnet)

- **Development:** persons One, Two, Three and Six (both rooms). Also: train on Room 1, test on Room 2.
- **Held out:** person Five (exp033, exp061) for the final numbers only. Person Seven (exp057, Room 2) as an extra unseen-person check. Nobody looks at these until Round 2.
- **Never split one recording** between training and testing.

## If they tie

If all methods score about the same on real data while HG loses in simulation, we report exactly that.

## Open before this is final

1. **Band top edge:** check per motion that 95% or more of the target's energy is inside 1 to 80 Hz. Falling reaches about 123 Hz in simulation; if it fails, the top edge becomes 125 Hz.
2. **Held-out set:** Devika to confirm person Five (final) and Seven (extra).
