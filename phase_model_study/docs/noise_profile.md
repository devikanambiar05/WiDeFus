# Noise profile of real OPERAnet CSI (hand-off K-D1)

This is what simulator v2 needs to add to clean CSI so that its still periods look like real
ones. Everything is measured on real OPERAnet still periods by `experiments/noise_profile.py`:
empty-room recordings (receiver only) and the `noactivity` stretches inside activity recordings
(a person in the room, not moving). Held-out persons Five and Seven are never used.

Files:

| File | What it is |
|---|---|
| `results/noise_profile.json` | all numbers. The `simulator` section is the recipe |
| `results/noise_profile_events.csv` | every gain jump and single-antenna burst found, once each (time, antenna or both, size) |
| `results/noise_profile_extra.csv` | the version 2 measures per 2 s window |
| `results/noise_profile_windows.csv` | the version 1 measures per 2 s window (unchanged) |
| `core/impairments.py` | a reference implementation of the recipe (ours; nothing in `comparison/` needs it) |
| `core/noise_measures.py` | the measures, shared with the realism check (K-D2) |

## The recipe in one paragraph

Start from clean CSI of the two antennas (packets x subcarriers x 2). Add, in this order:
slow wander (only for a person standing still), receiver noise, the gain flicker, a small
per-packet gain wobble, a few gain jumps, a few single-antenna bursts, and per-packet phase
offsets. Then make
packet times with the measured rate and lost-packet gaps, round them to 1 ms, and resample to
the uniform grid exactly as the real data is. Each step is one block below.

## Using it

```python
import json, numpy as np
from core import impairments as imp

prof = json.load(open("results/noise_profile.json"))
rng = np.random.default_rng(seed)
rec = str(rng.choice(imp.recordings(prof, "person_still")))       # or "empty_room"; one per simulated environment
p = imp.params_from_profile(prof, recording=rec, fs=500.0)        # leave fs out when simulating real packets
noisy, truth = imp.apply_impairments(clean, 500.0, rng, p)        # clean: (n, 30, 2)
t_true, t_stamp = imp.packet_times(duration_s, rng=rng, **imp.packet_timing_from_profile(prof, rec))
```

Draw one recording per simulated environment and take all its values together. The recordings
differ a lot, and medians over them give a mix that no recording has: exp019 flickers all the
time, exp001 almost never. A set drawn this way has the real spread.

Take jumps and bursts from the `simulator` section, not from the version 1 keys `gain_jumps` and
`bursts` at the top of the JSON. Those are kept unchanged for reference, but most of what they
count is the gain flicker (FINDINGS.md section 16).

## The static channel matters too

The recipe adds noise to a clean channel, and a part of what the realism check sees comes from that
channel. In the real recordings the weakest subcarrier has 0.06 to 0.46 of the median amplitude, the
mean power is 1.0 to 2.2 times the squared median amplitude, and the phase between the two antennas
changes over the 30 subcarriers by 0.3 to 8 rad (std, unwrapped; one still window per recording). A
channel with a strong direct path and a few weak echoes is much flatter, and then `phase_common`
comes out too high at 4 to 8 Hz although the noise is right. Eight echoes about as strong as the
direct path, 4 to 25 m long, came close.

## A simulator at 500 Hz

Every number here is per packet, at the real rate of about 1550 packets/s. What the methods see
is the noise per Hz below 200 Hz: real windows are low-passed at 200 Hz and brought to 500 Hz by
the pipeline. The same noise per sample at 500 Hz puts all its power below 250 Hz instead of
775 Hz, so it is about 3 times more noise per Hz (5 dB worse) than real data.

So a simulator that works at 500 Hz scales everything that is new every packet by
sqrt(500 / packet rate), about 0.57: receiver noise, flicker gap, gain wobble, phase slope,
per-antenna phase and burst size. Event rates, jump sizes, the shares seen on both antennas, the wobble
correlation and the wander spectra (already per Hz) stay as they are.
`params_from_profile(prof, fs=500.0)` does this. The other way works too: simulate packets at
the real rate with real packet times and resample with the same pipeline step as real data.
The realism check (K-D2) compares spectra per Hz, so it accepts either.

## Each part of `simulator`

Every part has a `model` line saying exactly what to apply. Per-recording entries
(`..._per_recording`) give each recording's value under `values` and their p10 to p90.

### receiver_noise

Complex white Gaussian noise `s (N(0,1) + j N(0,1))`, independent per antenna, packet and
subcarrier. `s = noise_rel x` the median over subcarriers of that antenna's mean |H|, the same
`s` on every subcarrier (so weak subcarriers are noisier in relative terms, as in a receiver).

How it is measured: the amplitude of each subcarrier after removing the change shared by all
subcarriers of that packet (the gain wobble), packet to packet. This gets `noise_rel` back
exactly in tests. The version 1 estimate from the two-antenna phase (`phase_white / sqrt 2`) is
about 11% high because it also contains the per-antenna phase offset, so use `noise_rel`.

SNR here is `|H|^2 / (2 s^2)`, the total noise power. The version 1 `snr_db` used only the
amplitude part and is 3 dB higher. Same noise, different definition.

### gain_flicker

The biggest amplitude effect in the real data. The receiver switches between a few fixed gain
levels, mostly 1.0 to 1.4 dB apart, from one packet to the next. All subcarriers and both antennas
switch together.

To simulate it: for every `redraw_every_s` (2 s) of data draw one `[share, gap_db]` pair from
`windows_per_recording`. Every packet is then on the upper level with probability `share`,
independently of the others, and otherwise on the lower one.

- `share` and `gap_db` hold their spread per condition. The share changes a lot over time, from
  almost 0 to 0.5, which is why the recipe gives pairs from real windows and not one number.
- `moves_conj_phase` is false on real data: a gain is a positive number, so it cancels in every
  phase. `paper` and `conj` do not see the flicker at all.
- `amplitude` sees it directly. `conj_static_removed` sees it strongly: when the gain moves by
  1 dB, the static part no longer cancels, and what is left of it is as large as the person.

How it is measured: packet-to-packet steps of the overall level above 0.3 dB that both antennas
make the same way. With independent draws the share of such steps is `2 p (1 - p)`, which gives `p`,
and the gap is set so that the power is right.

Limits: more than two levels are common, and the pair keeps their total power, not the exact
levels. exp019 flickers in a regular pattern (about 130 Hz) instead of at random; the recipe does
not copy that.

### gain_wobble

What is left without the flicker. Every packet, multiply all subcarriers of an antenna by
`(1 + e)`, `e ~ N(0, std_rel)`. The `e` of the two antennas are correlated by
`corr_between_antennas`. Measured on packets without a flicker step. The shared part is the
covariance of the two antennas, which receiver noise does not enter.

### gain_jumps

Steps of the whole level of an antenna that then stay. Poisson events at
`rate_per_min_per_recording`. Each is on both antennas with probability
`shared_by_both_antennas`, else on one of them at random. Size: magnitude drawn from
`abs_size_db_icdf` (the 0, 5, ..., 100th percentiles; draw u in [0, 100] and interpolate),
positive with probability `share_positive`.

How they are found: 50 ms block means of the level, a step above max(1 dB, 6 x the level noise).
Version 1 used block medians, which hop between the two flicker levels when each holds about half
the packets, and counted every hop as a jump.

Limit: steps below 1 dB are not detected (`detection_floor_db`), and a fast real change of the
channel on one antenna can look like a jump of that antenna.

### bursts

Single packets off by a relative amount on all subcarriers of ONE antenna (magnitude from
`abs_size_rel_icdf`, positive with probability `share_positive`), then back. The same change on
both antennas is flicker and is not counted here. Real data has next to none.
`moves_conj_phase` compares the phase step at burst packets with ordinary packets.

How they are found: packets where at least half the subcarriers are more than 6 robust sigmas
from a running median of 41 packets, at most 3 ms long, and the other antenna does not move the
same way. Smaller bursts are not seen.

### slow_wander

Slow changes while nobody walks. In an empty room there is next to nothing. With a person standing
still, breathing and small movements move a few weak reflections.

To simulate it: on each antenna add 3 paths with random lengths (4 to 12 m) and random phases, whose
complex gain wanders slowly. `psd_per_recording` is the power per Hz of the whole change on
`grid_hz` (2, 4, ..., 512 Hz), relative to the static power of the channel. Half of it goes to each
antenna, and `path_shares` splits it over the 3 paths. `core/impairments.colored_noise` makes a
series with such a spectrum: log-log between bands, flat below 2 Hz, falling to 0 after the last
band above 0.

Do not add a separate phase wander to every subcarrier. All subcarriers see the same few
reflections, and a subcarrier in a deep fade moves much more than the others. Both come out right
by themselves when the change is added to the channel. It also matters for the ranking: wander that
is independent on every subcarrier would be unfair to PCA-type methods.

How it is measured: the slow change of the two-antenna product with the gain of each packet taken
out, on one scale for all subcarriers, minus the noise floor (median of the bands from 128 Hz up).
Bands below 1.5 times the floor are 0, meaning "nothing measurable".

Limits: below 2 Hz nothing is measured. At 2 Hz simulated amplitude wander comes out 3 to 5 dB low.
The path lengths are an assumption: 4 to 20, 4 to 30 and 8 to 30 m gave nearly the same result. `block_std` has the spread of 0.25 s block means (version 1).

### per_packet_offsets

A new common phase every packet, the same on both antennas. `common_std_rad_per_recording` is its
spread: a normal angle with that std, or uniform where it is null. In some room 1 recordings it is
only partly random (about 1.0 to 1.5 rad), in room 2 it is close to uniform. On top come a phase slope
across subcarriers shared by both antennas (`slope_std_rad_per_subcarrier`, per subcarrier index
from the centre) and a small phase per antenna (`independent_rad`, not measurable in this data).
The two-antenna product cancels the common phase and the slope. The offset also drifts slowly
(over about 200 packets); this is left out, as it cancels too and is small next to the spread.

### packet_timing

`packets_per_s`, lost-packet gaps (`gaps_per_min`, lengths in `gap_ms_icdf`), `lost_time_share`,
and the timestamp resolution (1 ms in OPERAnet). `share_same_stamp` is the share of packets with
the same timestamp as the one before, which follows from 1 ms stamps at about 1500 packets/s.
`repeat_share_per_recording` is the share of packets that are an exact copy of the one before.
It is 0 except in exp029 (0.38). Copies are left out of all version 2 measures. Do not simulate them.

### moving_static_ratio

Moving/static amplitude ratio of 2 s activity windows against the nearest still period (Exp 4
estimator), overall and per activity. This is what the moving/static setting of the benchmark
should cover; it is checked in K-D2.

These are the first version of the estimate. The corrected one (FINDINGS.md section 18) has a 10th
percentile of 0.054, a median of 0.193 and a 90th percentile of 0.476, and reads about 20% high. A
range of 0.05 to 0.5 for the simulator covers both.

## How we know the measures are right

`tests/test_noise_profile.py`:

1. With the version 1 settings, the jump and burst rules give the same events and sizes as version 1.
2. Known impairments put on a clean channel by `core/impairments.py` are measured back:
   noise, wobble and its correlation, offsets, each jump with its antennas, and bursts within 10%.
3. Flicker with a share of 0.01 to 0.5 is measured back and adds no bursts, jumps or wobble.
   Plain noise gives none of them.
4. A 50/50 flicker gives false jumps with the version 1 rule and none with the version 2 rule, and
   exact copies of packets change nothing.
5. The whole script on a 60 s mock recording: every version 1 number is identical to the old
   script's output (`tests/frozen/noise_profile_v1_mock.json`), and the recipe holds the injected
   values.
6. The loop closes: measure the mock, build parameters from its recipe, simulate a new recording
   with them, measure again, and the recipe numbers come back.
7. The flicker recipe was also checked against the real level changes of all 12 recordings
   (FINDINGS.md section 16).
8. Slow wander made of a few reflections is measured back on a channel with a deep fade, and its
   patterns are few. Uniform and partly random offsets are told apart.
9. 15 real windows were rebuilt from their own measured values: the phase noise per subcarrier matches
   to about 1 dB from 2 to 128 Hz in the middle window (FINDINGS.md section 17).
10. `colored_noise` follows the recipe spectrum and puts nothing where the recipe has 0.

## Running it

From `phase_model_study/`, on the 12 recordings of version 1 (held-out ones are refused):

```bash
python -m experiments.noise_profile ~/research/data/operanet/wificsi1_exp001.mat ... 
```

It writes to `results/` (or `--out-dir`). The run prints a short summary of the recipe.
