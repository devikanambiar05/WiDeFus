# WiDeFus Implementation Notes

## 1. Session Log — 16 December 2026

### 1.1 Butterworth Band-Pass Baseline (D3)

Implemented the initial Butterworth band-pass filtering baseline in:

- `comparison/methods/baselines.py`
- `comparison/configs/baseline_config.yaml`
- `comparison/tests/test_baselines.py`

**Initial configuration:**

| Parameter | Value |
|---|---:|
| Lower cutoff frequency | 1 Hz |
| Upper cutoff frequency | 200 Hz |
| Filter order | 4 |
| Filter type | Butterworth band-pass |
| Filtering method | Zero-phase (`sosfiltfilt`) |

**Implementation details:**

- Added `ButterworthBandpass` as a method using the existing `Method` base class.
- Registered the method using `register_method`.
- Implemented input validation for:
  - Two-dimensional input (`time × subcarriers`).
  - Real-valued and finite data.
  - Positive sampling frequency.
  - Valid filter frequency range.
- Applied filtering along the time axis.
- Kept the initial filter parameters in `baseline_config.yaml`.

**Testing:**

Created synthetic tests to verify:
- Preservation of an in-band 10 Hz signal.
- Suppression of an out-of-band 230 Hz signal.
- Output shape consistency.
- Rejection of an invalid frequency range.

Command executed:

```powershell
python -m pytest -q comparison/tests
```

Result:

```text
12 passed in 1.42s
```

### 1.2 Git Commit

Committed the implementation:

```text
a5ae460 Add Butterworth bandpass baseline
```

Files included:
- `comparison/configs/baseline_config.yaml`
- `comparison/methods/baselines.py`
- `comparison/tests/test_baselines.py`

### 1.3 Pending Work

- Verify that commit `a5ae460` is present on the remote `main` branch.
- Connect the YAML configuration to the benchmark runner so the baseline reads its parameters from the configuration file.
- Tune the Butterworth baseline's lower and upper cutoff frequencies using the prescribed 50-trial budget.
- Record subsequent experiments and their actual commands and outputs here.

## 17 December 2026 — Optional auxiliary argument

- Updated the shared Method interface:
  `extract_human(self, theta, fs, aux=None)`.
- Updated IdentityMethod and ButterworthBandpass to accept the optional argument.
- Existing calls without aux remain compatible.
- Added an Identity test confirming that passing aux={} preserves the output.
- Tests: `python -m pytest -q comparison/tests`
- Result: 12 passed.


## 18 December 2026 — STFT Mask Baseline (D3)

### Implementation

Implemented the STFT-based hard frequency and magnitude mask baseline.

**Files updated:**
- `comparison/methods/baselines.py`
- `comparison/configs/baseline_config.yaml`
- `comparison/tests/test_baselines.py`

**Initial configuration:**

| Parameter | Value |
|---|---:|
| Window duration | 0.256 s |
| Overlap | 0.75 |
| Lower frequency | 1 Hz |
| Upper frequency | 200 Hz |
| Threshold scale | 1.0 |
| Window function | Hann |

**Implementation details:**

- Added `STFTMask` using the existing `Method` interface.
- Registered the method using `register_method`.
- Applied STFT to all subcarrier columns together along the time axis.
- Calculated the median magnitude noise floor separately for each subcarrier.
- Applied a hard binary mask using both conditions:
  - Frequency must lie within the configured frequency range.
  - Magnitude must exceed the scaled median noise floor.
- Reconstructed the signal using inverse STFT.
- Ensured the output retains the original input shape.
- Added input and parameter validation.
- Preserved the existing Butterworth implementation.

### Testing

Added four synthetic tests:

1. Full-band reconstruction (NMSE < 1e-10).
2. Preservation of a 5 Hz sine wave in noise (correlation > 0.9).
3. Suppression of an out-of-band 120 Hz component.
4. Multiple-subcarrier processing and output shape consistency.

**Command executed:**

```powershell
python -m pytest -q comparison/tests
```

**Result:**

```text
16 passed in 1.75s
```

### Status

- Butterworth baseline: implemented and tested.
- STFT mask baseline: implemented and tested.
- STFT hyperparameters: initial values recorded; tuning remains pending.
- Soft/Wiener masking: deferred as specified in the implementation guide.


## HG Projection Baseline

- Added `HGProjection` to `comparison/methods/baselines.py`.
- Uses the vendored Hermite-Gaussian basis from `comparison/vendor/hermite_basis.py`.
- Source: `decomp/hermite_basis.py`
- Source commit: `2866d5002845c2be61f3dd47780c18071fd57bff`.
- Parameters: `K` and `f_max_hz`.
- Converts temporal spread from seconds to samples using the sampling frequency.
- Uses SVD-based least-squares projection (`numpy.linalg.lstsq`).
- Rejects invalid inputs and basis support exceeding the available window.
- Added configuration to `comparison/configs/baseline_config.yaml`.

### Verification

Command: `python -m pytest comparison/tests -q`

Result: `19 passed in 1.43s`

Tests cover basis-span signal recovery, multiple subcarriers, and Nyquist validation.