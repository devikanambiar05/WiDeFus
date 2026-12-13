# Hermite vs Fourier vs Wavelet: comparison plan (Devika)

**Question:** when all three methods get the same clean input, does the Hermite-Gaussian (HG) decomposition give better features for activity recognition than STFT or wavelets?

A tie or a loss is still a result we can publish. The only thing that matters is that the comparison is fair. So the rules below are fixed **before** anything is run.

**Who does what**
- Kartikey: data loading, antenna-pair cleaning, windowing, giving `windows.npz` (the "pre" part). Statistics, figures and writing (the "post" part).
- Devika: everything in between: the three feature extractors, the classifiers, the runs, and `results.csv`.

---

## 1. Input you'll get from us: `windows.npz`

| Key | Shape | Meaning |
|---|---|---|
| `X` | (N, C, T) float32 | Cleaned phase-difference windows (antenna-pair product, static removed) |
| `X_amp` | (N, C, T) float32 | Amplitude windows, same timing (for the optional extra run) |
| `y` | (N,) int | Activity label (mapping in `label_names`) |
| `session` | (N,) int | OPERAnet experiment ID, e.g. 2, 3, 56 |
| `room` | (N,) int | 1 or 2 |
| `fs` | scalar | Sample rate after resampling (planned: 100 Hz) |
| `label_names` | list | Label names: noactivity, walk, sit, stand, liedown, standfromlie, bodyrotate |

`windows.npz` will be shared through Drive, not git, because it is too large for GitHub. Windows are 2 s long (T = 200 at 100 Hz) and C is the number of subcarrier channels.

**Until the real file arrives,** build and test on a fake file with the same keys:

```python
import numpy as np
rng = np.random.default_rng(0)
N, C, T, fs = 600, 30, 200, 100
t = np.arange(T) / fs
y = rng.integers(0, 7, N)
f = 1 + 3 * y  # each fake class gets its own dominant frequency
X = (np.sin(2*np.pi*f[:, None, None]*t) + 0.5*rng.standard_normal((N, C, T))).astype("float32")
np.savez("fake_windows.npz", X=X, X_amp=np.abs(X), y=y,
         session=rng.integers(0, 6, N), room=rng.integers(1, 3, N), fs=fs,
         label_names=np.array(["noactivity","walk","sit","stand","liedown","standfromlie","bodyrotate"]))
```

Do **not** add any filtering or preprocessing of your own on top of `X`. All three methods must see exactly the same input.

---

## 2. Three feature extractors, one signature

Your code goes in a new `comparison/` folder at the repo root, which is yours. Our folder is `phase_model_study/`. Put these in `comparison/features.py`, all with this signature:

```python
def features(X, fs, F, **params) -> np.ndarray  # returns (N, C*F)
```

Each method produces **F features per channel**, and F is the same for all three. Concatenate across channels.

| Method | What to compute | Natural parameter to sweep |
|---|---|---|
| **HG** | Project each channel onto the first F HG functions (your `generate_hermite_basis`). Features = coefficients. | sigma |
| **STFT** | Gaussian window. Features = log energy in F frequency bands (pooled over frames if several). | window std |
| **Wavelet** | CWT (Morlet, F scales) or DWT. Features = log energy per scale or sub-band, giving F per channel. | Morlet width / wavelet family |

**Matching rule:** all three cover the same frequency range, from about 0.5 Hz up to f_max. Use the HG band edge for the sigma you choose:

f_max = sqrt(2F + 1) / (2 pi sigma_t), where sigma_t is sigma in **seconds**.

Then each method gets a small sweep over its own parameter. Pick the best setting on **validation data only** (see section 4). Each method gets its best fair shot; nobody gets extra tuning.

**Unit checks** (do these on the fake file first):
- A pure sine at frequency f puts the STFT and wavelet peak at f.
- HG energy for that sine lands in the expected coefficients.
- All three outputs have shape (N, C*F), with no NaN or inf values.

---

## 3. Classifiers (same for all three methods)

1. **Logistic regression** (standardise features first; L2 penalty; pick C from {0.01, 0.1, 1, 10} on validation).
2. **Random forest** (300 trees, default settings, fixed seed).

No deep networks; they're out of scope. The question is about the features, not the model.

F values to run: **{8, 12, 16, 20}**.

---

## 4. Splits: the most important part

- **Never split windows randomly.** Neighbouring windows from the same recording are nearly identical, so a random split leaks test data into training.
- **Split A, leave-one-session-out:** train on all sessions but one, test on the held-out one. Repeat for each session.
- **Split B, cross-room:** train on room 1, test on room 2, then the reverse.
- Choose sigma, window settings and C only **inside the training sessions**, using an inner leave-one-session-out. Never look at the test session while tuning.
- Use **5 seeds** (0 to 4) for anything random.

We'll add more OPERAnet sessions so there are enough to hold out; that's on our side.

---

## 5. Output: `comparison/results/results.csv`, one row per run

```
method, input, classifier, split, test_fold, seed, F, chosen_param, acc, macro_f1
```

- `input` is `phase` (the main run) or `amp` (optional extra).
- Also save one confusion matrix per method (best F, split A) as `.npy`.
- Save the per-fold rows. Don't average them yourself; we do the statistics.

Write a short `comparison/NOTES.md` covering what you ran, anything that broke, and **any deviation from this plan**.

---

## 6. Decision rule (fixed now; we apply it in post-analysis)

Per test fold, we compare HG against the better of STFT and wavelet, using macro-F1 with the same classifier and the same F:
- **HG wins** if the mean gain is > 2 percentage points **and** HG is ahead in at least 80% of folds (we'll also run a Wilcoxon signed-rank test).
- **Tie** if the mean difference is within plus or minus 2 percentage points.
- **HG loses** otherwise.

Knowing this rule is exactly why nothing should be re-tuned after looking at test numbers.

---

## 7. Don'ts

- Don't use random window splits.
- Don't give one method more features, more tuning or extra preprocessing.
- Don't tune anything on the test session.
- Don't drop a fold because it looks bad.

## 8. Timeline

| By | What |
|---|---|
| 20 Dec | Extractors and unit checks working on the fake file |
| 16 to 18 Dec (us) | Real `windows.npz` handed over |
| 27 Dec | All runs done on the real data |
| 31 Dec | `results.csv`, confusion matrices and `NOTES.md` pushed |
