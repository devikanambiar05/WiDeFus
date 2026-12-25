"""
Our methods for the benchmark: the PCA family (methods guide 5.2, 6.1 and 7).

    pca_denoise   PCA/SVD across subcarriers: keep a few principal components
    robust_pca    Robust PCA (principal component pursuit): low-rank part + sparse part
    ssa_denoise   singular spectrum analysis: SVD of time-lagged copies of the signal

They use Devika's method format (vendor/comparison_methods/base.py): settings go to __init__,
extract_human(theta, fs, aux=None) returns an array of the same shape as theta, time along
axis 0 and subcarriers along axis 1. aux is accepted and not used.

The column means are taken out before each decomposition and added back afterwards, so with
every component kept a method returns its input exactly. Means sit at 0 Hz, outside the
1-200 Hz scoring band, so they do not change the main score either way.

How the settings and their search ranges were chosen: configs/search_spaces/<name>.yaml and
docs/our_methods.md.
"""

import warnings

import numpy as np

from vendor.comparison_methods.base import Method


def _check_theta(theta, fs):
    theta = np.asarray(theta)
    if theta.ndim != 2 or theta.shape[0] < 2 or theta.shape[1] == 0:
        raise ValueError("theta must be a 2D array (time, subcarriers) with at least 2 time samples.")
    if not np.isrealobj(theta):
        raise ValueError("theta must contain real-valued data.")
    if not np.all(np.isfinite(theta)):
        raise ValueError("theta must contain only finite values.")
    if not np.isfinite(fs) or fs <= 0:
        raise ValueError("Sampling frequency must be positive and finite.")
    return theta.astype(float)


def _as_bool(value, name):
    """YAML and JSON give real booleans; also accept 0 and 1. Strings such as "false" are refused,
    because bool("false") is True."""
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, (int, np.integer)) and value in (0, 1):
        return bool(value)
    raise ValueError(f"{name} must be true or false, got {value!r}.")


def _as_count(value, name):
    if isinstance(value, (bool, np.bool_)) or float(value) != int(value) or int(value) < 1:
        raise ValueError(f"{name} must be a whole number of at least 1, got {value!r}.")
    return int(value)


# ----------------------------------------------------------------------------------------------
# PCA / SVD across subcarriers
# ----------------------------------------------------------------------------------------------

def noise_floor(sv, n_rows, n_cols):
    """Gavish and Donoho (2014) hard threshold for an unknown noise level:
    w(beta) * median singular value, w(beta) = 0.56 b^3 - 0.95 b^2 + 1.82 b + 1.43."""
    b = min(n_rows, n_cols) / max(n_rows, n_cols)
    return (0.56 * b ** 3 - 0.95 * b ** 2 + 1.82 * b + 1.43) * float(np.median(sv))


class PCADenoise(Method):
    """PCA across subcarriers (methods guide 5.2).

    Every subcarrier sees the same moving person, so the person's part of theta has a low rank
    across subcarriers (about 2 per moving path: the sine and cosine of that path's phase).
    Noise that is independent per subcarrier spreads over all components. Keeping the strongest
    components keeps the person and drops most of the noise.

    Settings:
      rule          "count": keep n_components components.
                    "energy": keep the fewest components that hold at least `energy` of the
                    energy left after the optional drop.
                    "noise_floor": keep the components that stand above the noise, judged
                    window by window: singular values above floor_scale * w(beta) * median
                    singular value (Gavish and Donoho, 2014, unknown noise level;
                    beta = min(T, M) / max(T, M)). Noisy windows keep few components, clean
                    windows keep more. The energy rule does the opposite: more noise means
                    more energy to reach, so it keeps more components.
      n_components  components kept with rule "count" (capped at the number available).
      energy        fraction, 0 < energy <= 1, used with rule "energy".
      floor_scale   multiplies the noise-floor threshold, used with rule "noise_floor"
                    (1 = the published threshold for white noise).
      drop_first    skip the strongest component (where common-mode offsets or leakage
                    may sit). With "count" the next n_components are kept, with "energy"
                    the share is counted from the second one, with "noise_floor" the
                    components above the floor are kept except the first.
      scale         "none": PCA on theta as it is (all subcarriers in radians).
                    "std": each subcarrier divided by its own standard deviation first (and
                    multiplied back after), so a few very noisy subcarriers cannot take over
                    the leading components.
    """

    name = "pca_denoise"

    def __init__(self, rule, n_components, energy, floor_scale, drop_first, scale):
        super().__init__(rule=rule, n_components=n_components, energy=energy,
                         floor_scale=floor_scale, drop_first=drop_first, scale=scale)
        if rule not in ("count", "energy", "noise_floor"):
            raise ValueError("rule must be 'count', 'energy' or 'noise_floor'.")
        if scale not in ("none", "std"):
            raise ValueError("scale must be 'none' or 'std'.")
        self.rule = rule
        self.n_components = _as_count(n_components, "n_components")
        self.energy = float(energy)
        if not (0 < self.energy <= 1):
            raise ValueError("energy must be in (0, 1].")
        self.floor_scale = float(floor_scale)
        if not (np.isfinite(self.floor_scale) and self.floor_scale > 0):
            raise ValueError("floor_scale must be positive and finite.")
        self.drop_first = _as_bool(drop_first, "drop_first")
        self.scale = scale

    def extract_human(self, theta, fs, aux=None):
        mean, s, scores, rows = self.decompose(_check_theta(theta, fs))
        return (scores @ rows) * s + mean

    def decompose(self, x):
        """The kept components of x (already checked): returns (mean, s, scores, rows) with
        x ~ (scores @ rows) * s + mean, scores (T, k) and rows (k, M). k can be 0. Used by
        extract_human and by the wavelet + PCA hybrid (methods/hybrid.py)."""
        mean = x.mean(axis=0, keepdims=True)
        xc = x - mean
        if self.scale == "std":
            s = xc.std(axis=0, keepdims=True)
            s = np.where(s > 0, s, 1.0)
        else:
            s = np.ones((1, x.shape[1]))

        u, sv, vt = np.linalg.svd(xc / s, full_matrices=False)
        start = 1 if self.drop_first else 0
        energy = sv[start:] ** 2
        if energy.size == 0 or energy.sum() == 0:
            k = 0
        elif self.rule == "count":
            k = min(self.n_components, energy.size)
        elif self.rule == "noise_floor":
            above = int(np.count_nonzero(sv > self.floor_scale * noise_floor(sv, *x.shape)))
            k = max(above - start, 0)
        else:
            share = np.cumsum(energy) / energy.sum()
            k = int(np.searchsorted(share, self.energy - 1e-12) + 1)
            k = min(k, energy.size)

        keep = slice(start, start + k)
        return mean, s, u[:, keep] * sv[keep], vt[keep]


# ----------------------------------------------------------------------------------------------
# Robust PCA (principal component pursuit, alternating directions)
# ----------------------------------------------------------------------------------------------

def _svt(a, tau):
    """Singular value thresholding: shrink every singular value of a by tau.

    The SVD comes from the eigen-decomposition of the small Gram matrix (30 x 30 for theta),
    much faster than a full SVD of a tall matrix. Only singular values above tau are used, and
    tau is far above the Gram matrix's rounding level, so nothing is lost.
    """
    tall = a.shape[0] >= a.shape[1]
    b = a if tall else a.T
    w, v = np.linalg.eigh(b.T @ b)
    sv = np.sqrt(np.maximum(w, 0.0))
    keep = sv > tau
    if not np.any(keep):
        return np.zeros_like(a)
    v, sv = v[:, keep], sv[keep]
    u = (b @ v) / sv
    out = (u * (sv - tau)) @ v.T
    return out if tall else out.T


def _soft(a, tau):
    return np.sign(a) * np.maximum(np.abs(a) - tau, 0.0)


def rpca_pcp(x, lam, tol_primal=1e-6, tol_dual=1e-5, max_iter=20000):
    """Split x into L (low rank) + S (sparse): minimise ||L||_* + lam ||S||_1 with L + S = x.

    Alternating directions with a fixed penalty mu = (T M) / (4 ||x||_1) (Candes, Li, Ma and
    Wright, 2011, Algorithm 1). It stops only when both optimality conditions hold:
      primal: ||x - L - S||_F / ||x||_F < tol_primal          (L + S adds up to x)
      dual:   mu ||S_k - S_(k-1)||_F / ||Y||_F < tol_dual       (the split has stopped moving
                                                               for the right reason)
    Checking only the first is not enough: a solver whose penalty grows quickly (the inexact
    augmented Lagrangian, rho = 1.5) meets it while the split is still far from the optimum,
    and then its answer depends on how fast the penalty grew (docs/our_methods.md).
    Returns (L, S, iterations used, converged).
    """
    norm_x = np.linalg.norm(x)
    if norm_x == 0:
        return np.zeros_like(x), np.zeros_like(x), 0, True
    mu = x.size / (4.0 * np.abs(x).sum())
    s = np.zeros_like(x)
    y = np.zeros_like(x)
    low = np.zeros_like(x)
    for it in range(1, max_iter + 1):
        low = _svt(x - s + y / mu, 1.0 / mu)
        s_old = s
        s = _soft(x - low + y / mu, lam / mu)
        r = x - low - s
        y = y + mu * r
        primal = np.linalg.norm(r) / norm_x
        dual = mu * np.linalg.norm(s - s_old) / max(np.linalg.norm(y), 1e-300)
        if primal < tol_primal and dual < tol_dual:
            return low, s, it, True
    return low, s, max_iter, False


class RobustPCA(Method):
    """Robust PCA (methods guide 6.1): theta = L (low rank) + S (sparse).

    The person's part is low rank across subcarriers, as for PCA, so it goes to L. Short spikes
    that hit only a few samples (packet bursts) are sparse and go to S, where PCA would keep
    them. The output is L. (The guide offers S or x - L as the person's part; that holds when
    the static channel is the low-rank part. In theta the static channel is already gone:
    differencing removed it, and the column means are taken out first. What is left that is
    low rank is the person.)

    Setting:
      lam_scale  multiplies the standard weight lam = 1 / sqrt(max(T, M)). Smaller puts more
                 into S (more of the noise leaves L); larger keeps more in L.
    The guide's rho (how fast the solver's penalty grows) is gone: with a solver that stops
    only at the optimum it changes the speed, never the answer, so there is nothing to tune.
    Fixed: tolerances 1e-6 (primal) and 1e-5 (dual), at most 20000 iterations; against a fully
    converged solve, the in-band NMSE differed by at most 0.0002 on our test windows. Real
    windows needed up to about 2700 iterations (20 checked). A solve that hits the limit
    still returns its last split, with a warning, so it cannot pass unnoticed.
    """

    name = "robust_pca"

    def __init__(self, lam_scale):
        super().__init__(lam_scale=lam_scale)
        self.lam_scale = float(lam_scale)
        if not (np.isfinite(self.lam_scale) and self.lam_scale > 0):
            raise ValueError("lam_scale must be positive and finite.")
        self.iterations = None        # of the last call, for timing checks
        self.converged = None

    def extract_human(self, theta, fs, aux=None):
        x = _check_theta(theta, fs)
        mean = x.mean(axis=0, keepdims=True)
        lam = self.lam_scale / np.sqrt(max(x.shape))
        low, _, self.iterations, self.converged = rpca_pcp(x - mean, lam)
        if not self.converged:
            warnings.warn(f"robust_pca: no convergence in {self.iterations} iterations "
                          f"(lam_scale {self.lam_scale}); the result is the last split.",
                          RuntimeWarning, stacklevel=2)
        return low + mean


# ----------------------------------------------------------------------------------------------
# Singular spectrum analysis
# ----------------------------------------------------------------------------------------------

class SSADenoise(Method):
    """Singular spectrum analysis (methods guide 7).

    Each subcarrier's series is cut into overlapping pieces of length L = win_s * fs (the rows
    of a trajectory matrix). The leading eigenvectors of that matrix are the time patterns
    that hold most of the energy; the series is rebuilt from the n_components strongest and
    the rest (spread-out noise) is dropped. Rebuilding averages the overlapping pieces
    (diagonal averaging), so the output has the input's length.

    Settings:
      win_s         piece length in seconds (L = round(win_s * fs) samples, 2 <= L <= T - 1).
      n_components  leading components kept (capped at L).
      channels      "each": one decomposition per subcarrier (the classic method).
                    "joint": one set of time patterns shared by all subcarriers (multichannel
                    SSA), which also uses the correlation between subcarriers.
    """

    name = "ssa_denoise"

    def __init__(self, win_s, n_components, channels):
        super().__init__(win_s=win_s, n_components=n_components, channels=channels)
        self.win_s = float(win_s)
        self.n_components = _as_count(n_components, "n_components")
        if not (np.isfinite(self.win_s) and self.win_s > 0):
            raise ValueError("win_s must be positive and finite.")
        if channels not in ("each", "joint"):
            raise ValueError("channels must be 'each' or 'joint'.")
        self.channels = channels

    def extract_human(self, theta, fs, aux=None):
        x = _check_theta(theta, fs)
        n, m = x.shape
        lag = int(round(self.win_s * fs))
        if not (2 <= lag <= n - 1):
            raise ValueError(f"win_s gives {lag} samples; it must be between 2 and {n - 1}.")
        k = min(self.n_components, lag)

        mean = x.mean(axis=0, keepdims=True)
        xc = np.ascontiguousarray((x - mean).T)                       # (M, T)
        traj = np.ascontiguousarray(np.lib.stride_tricks.sliding_window_view(xc, lag, axis=1))
        cov = np.matmul(traj.transpose(0, 2, 1), traj)                 # (M, L, L) lag covariance

        if self.channels == "joint":
            _, vec = np.linalg.eigh(cov.sum(axis=0))
            basis = np.broadcast_to(vec[:, ::-1][:, :k], (m, lag, k))  # same patterns for all
        else:
            _, vec = np.linalg.eigh(cov)
            basis = vec[:, :, ::-1][:, :, :k]                          # (M, L, k)

        scores = np.matmul(traj, basis)                                # (M, K, k)
        # Diagonal averaging: sum each component's rank-1 piece along anti-diagonals, which is
        # the full convolution of the pattern with its scores, then divide by the counts.
        nfft = 1 << (n - 1).bit_length()
        full = np.fft.irfft(np.fft.rfft(basis, nfft, axis=1) * np.fft.rfft(scores, nfft, axis=1),
                            nfft, axis=1)[:, :n, :].sum(axis=2)       # (M, T)
        t = np.arange(n)
        counts = np.minimum.reduce([t + 1, np.full(n, lag), np.full(n, n - lag + 1), n - t])
        return (full / counts).T + mean
