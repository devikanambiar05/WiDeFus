# Noise profile of real OPERAnet CSI (hand-off K-D1)

This is what simulator v2 needs to add to clean CSI so that its still periods look like real
ones. Everything is measured on real OPERAnet still periods by `experiments/noise_profile.py`:
empty-room recordings (receiver only) and the `noactivity` stretches inside activity recordings
(a person in the room, not moving). Held-out persons Five and Seven are never used.

Files:

| File | What it is |
|---|---|
| `results/noise_profile.json` | all numbers. The `simulator` section is the recipe |
| `results/noise_profile_events.csv` | every gain jump and burst found (time, antenna, size, seen on both) |
| `results/noise_profile_extra.csv` | the version 2 measures per 2 s window |
| `results/noise_profile_windows.csv` | the version 1 measures per 2 s window (unchanged) |
| `core/impairments.py` | a reference implementation of the recipe (ours; nothing in `comparison/` needs it) |
| `core/noise_measures.py` | the measures, shared with the realism check (K-D2) |

## The recipe in one paragraph

Start from clean CSI of the two antennas (packets x subcarriers x 2). Add, in this order:
slow wander (only for a person standing still), receiver noise, a per-packet gain wobble,
sudden gain jumps, single-packet amplitude bursts, and per-packet phase offsets. Then make
packet times with the measured rate and lost-packet gaps, round them to 1 ms, and resample to
the uniform grid exactly as the real data is. Each step is one block below.

## Using it

```python
import json, numpy as np
from core import impairments as imp

prof = json.load(open("results/noise_profile.json"))
p = imp.params_from_profile(prof, condition="person_still")       # or "empty_room"
noisy, truth = imp.apply_impairments(clean, fs, np.random.default_rng(seed), p)   # clean: (n, 30, 2)
t_true, t_stamp = imp.packet_times(duration_s, rng=np.random.default_rng(seed + 1),
                                   **imp.packet_timing_from_profile(prof))
```

`params_from_profile(..., recording="wificsi1_exp018.mat")` takes one recording's values instead
of the median, so a simulator can draw a recording at random for each simulated environment and
get the real spread between recordings, not just the typical value.

## A simulator at 500 Hz

Every number here is per packet, at the real rate of about 1550 packets/s. What the methods see
is the noise per Hz below 200 Hz: real windows are low-passed at 200 Hz and brought to 500 Hz by
the pipeline. The same noise per sample at 500 Hz puts all its power below 250 Hz instead of
775 Hz, so it is about 3 times more noise per Hz (5 dB worse) than real data.

So a simulator that works at 500 Hz scales everything that is new every packet by
sqrt(500 / packet rate), about 0.57: receiver noise, gain wobble, phase slope, per-antenna
phase and burst size. Event rates, jump sizes, the shares seen on both antennas, the wobble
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

### gain_wobble

Every packet, multiply all subcarriers of an antenna by `(1 + e)`, `e ~ N(0, std_rel)`. The `e`
of the two antennas are correlated by `corr_between_antennas`. Measured from the per-packet
change shared by all subcarriers, minus what receiver noise alone would give.

### gain_jumps

Sudden steps of the whole level of an antenna that then stay. Poisson events at
`rate_per_min_per_recording` (events per minute, not per antenna). Each event is on both antennas
with probability `shared_by_both_antennas`, else on one of them at random. Size: magnitude drawn
from `abs_size_db_icdf` (the 0, 5, ..., 100th percentiles; draw u in [0, 100] and interpolate),
positive with probability `share_positive_events`.

What is measured is per antenna: `f`, the share of one antenna's jumps that also show on the
other, and `r`, jumps per minute on one antenna. A jump on both antennas is counted on both, so
the event numbers are `p = f / (2 - f)` and `rate = 2 r / (1 + p)`. The recipe already holds the
converted values; the raw ones are in `extra.jumps`.

Limit: steps below max(1 dB, 6 x the level noise) are not detected (`detection_floor_db`), so
small steps in the real data may be more common than the recipe says.

### bursts

Single packets whose amplitude is off on all subcarriers of an antenna by a relative amount
(magnitude from `abs_size_rel_icdf`, positive with probability `share_positive_events`), then
back. Poisson events, shared between the antennas as for jumps (same conversion).
`moves_conj_phase` says whether a burst also moves the two-antenna phase: it compares the phase
step at burst packets (`conj_phase_jump_rad.burst`) with ordinary packets. If false, bursts are
amplitude only and the phase-based methods never see them.

How they are found: packets where at least half the subcarriers are more than 6 robust sigmas
from a running median of 41 packets, at most 3 ms long. The running median matters: with the
window median, every packet after a gain jump looked like a burst. Smaller bursts are not seen.

### slow_wander

Slow changes while nothing moves: for an empty room this is close to nothing; for a person
standing still it is breathing and small body movements. Given as spectra on `grid_hz`
(2, 4, ..., 512 Hz), for each condition:

| Key | Meaning | Unit |
|---|---|---|
| `phase_shared_psd` | two-antenna phase, the part all subcarriers share | rad^2/Hz |
| `phase_independent_psd` | the part that differs per subcarrier | rad^2/Hz |
| `amp_shared_psd`, `amp_independent_psd` | the same for amplitude relative to its mean | 1/Hz |
| `*_reliable` | bands where the wander stands clear of the noise | |
| `block_std` | spread of 0.25 s block means over 2 s (version 1 measures) | rad, relative |

The receiver-noise floor (the median of the bands from 128 Hz up) has been taken off. A band
counts only if the measured spectrum is at least 1.5 times that floor; other bands are 0,
meaning "nothing measurable", not "measured to be zero". `core/impairments.colored_noise` makes
a series with this spectrum: log-log between bands, flat below 2 Hz, falling to 0 after the
last band above 0. Windows that contain a gain jump are left out, because a step would show up
as slow amplitude wander.

Limits: one spectrum segment over 2 s is reliable from 2 Hz up. At 2 Hz it reads about 30% low
for steep spectra, so treat the 2 Hz value as a lower bound. Below 2 Hz use `block_std`. Amplitude
wander is measured on antenna 1 and the reference implementation applies it to each antenna
independently; whether the two antennas share it is not measured.

### per_packet_offsets

A new common phase every packet (uniform, shared by both antennas: `common_R` near 0 means
uniform), a phase slope across subcarriers shared by both antennas
(`slope_std_rad_per_subcarrier`, per subcarrier index from the centre), and a small phase per
antenna per packet (`independent_rad`). The two-antenna product cancels the first two; the third
survives into it and adds to its noise.

### packet_timing

`packets_per_s`, lost-packet gaps (`gaps_per_min`, lengths in `gap_ms_icdf`), `lost_time_share`,
and the timestamp resolution (1 ms in OPERAnet). `share_same_stamp` is the share of packets with
the same timestamp as the one before, which follows from 1 ms stamps at about 1500 packets/s.

### moving_static_ratio

Moving/static amplitude ratio of 2 s activity windows against the nearest still period (Exp 4
estimator), overall and per activity. This is what the moving/static setting of the benchmark
should cover; it is checked in K-D2.

## How we know the measures are right

`tests/test_noise_profile.py`:

1. The version 2 jump and burst rules give the same events and sizes as version 1.
2. Known impairments put on a clean channel by `core/impairments.py` are measured back:
   noise, wobble and its correlation, offsets, each jump, bursts within 10%, and the share of
   events seen on both antennas.
3. Plain noise gives no jumps, no wobble and at most one burst per window.
4. The event conversion `p = f / (2 - f)`, `rate = 2 r / (1 + p)` is exact.
5. The whole script on a 60 s mock recording: every version 1 number is identical to the old
   script's output (`tests/frozen/noise_profile_v1_mock.json`), and the recipe holds the injected
   values.
6. The loop closes: measure the mock, build parameters from its recipe, simulate a new recording
   with them, measure again, and the recipe numbers come back.
7. `colored_noise` follows the recipe spectrum and puts nothing where the recipe has 0.

## Running it

From `phase_model_study/`, on the 12 recordings of version 1 (held-out ones are refused):

```bash
python -m experiments.noise_profile ~/research/data/operanet/wificsi1_exp001.mat ... 
```

It writes to `results/` (or `--out-dir`). The run prints a short summary of the recipe.
