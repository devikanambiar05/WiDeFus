"""
Copied from Devika's comparison/vendor/sparse_decomp.py (commit 15e2250, tag swt-v1, 22 Dec 2026).
Do not edit here: when her file changes, copy it again.
Only change: none.
"""

"""
Source: WiDeFus shared repository
Original path: phase_model_study/core/sparse_decomp.py

Copied into comparison/vendor/ for use by the
HGSparse baseline. Original implementation preserved.
"""



"""
Sparse HP / DIP decomposition from the WiDeFus paper (Eq. 11-16).

    min_{Ch, Cd}  1/2 ||Theta - H (Ch + Cd)||_F^2
                  + lam_h * sum_k ||Ch[k, :]||_2      (group sparsity, one group = one HG mode
                                                      shared across all M channels)
                  + lam_d * ||Cd||_1                  (element-wise sparsity)

Solved with proximal gradient descent (the paper's "quantum proximal gradient", Eq. 12-14).

Note on the 1/2: the paper writes the loss without it but its gradient (Eq. 12) is
H^T(H(Ch+Cd) - Theta), which is the gradient of the 1/2 version. We follow the gradient.
"""

import numpy as np


def group_soft_threshold(C, tau):
    """Row-wise group soft-thresholding (Eq. 13): shrink each row's L2 norm by tau."""
    norms = np.linalg.norm(C, axis=1, keepdims=True)
    scale = np.maximum(1.0 - tau / np.maximum(norms, 1e-12), 0.0)
    return scale * C


def soft_threshold(C, tau):
    """Element-wise soft-thresholding (Eq. 14)."""
    return np.sign(C) * np.maximum(np.abs(C) - tau, 0.0)


def objective(Theta, H, Ch, Cd, lam_h, lam_d):
    R = Theta - H @ (Ch + Cd)
    return (
        0.5 * np.sum(R ** 2)
        + lam_h * np.sum(np.linalg.norm(Ch, axis=1))
        + lam_d * np.sum(np.abs(Cd))
    )


def default_lambdas(Theta, H, alpha_h=0.05, alpha_d=0.05):
    """
    Scale-free regularisation: lambda = alpha * (value at which everything would be zeroed).
    For the group term that value is max_k ||(H^T Theta)[k,:]||_2, for L1 it is max |H^T Theta|.
    alpha in (0, 1): small = keep more, large = keep less.
    """
    G = H.T @ Theta
    lam_h = alpha_h * np.max(np.linalg.norm(G, axis=1))
    lam_d = alpha_d * np.max(np.abs(G))
    return lam_h, lam_d


def sparse_decompose(Theta, H, lam_h, lam_d, n_iter=3000, tol=1e-9, track=False,
                     accelerated=True):
    """
    Returns dict with Ch, Cd, objective history (if track), iterations used.
    Step size 1/L with L = 2 * ||H||_2^2 (Lipschitz constant of the joint gradient,
    because the variable [Ch; Cd] enters through [H, H]).

    accelerated=True uses FISTA momentum (same fixed point as the paper's plain proximal
    gradient, Eq. 12, just reaches it in far fewer iterations). Set False for the literal
    paper iteration.
    """
    K, M = H.shape[1], Theta.shape[1]
    Ch = np.zeros((K, M))
    Cd = np.zeros((K, M))
    Yh, Yd = Ch.copy(), Cd.copy()
    t_k = 1.0

    L = 2.0 * np.linalg.norm(H, 2) ** 2
    eta = 1.0 / L
    history = []
    prev = np.inf

    for it in range(n_iter):
        G = H.T @ (H @ (Yh + Yd) - Theta)                          # shared gradient
        Ch_new = group_soft_threshold(Yh - eta * G, eta * lam_h)   # Eq. 12, first line
        Cd_new = soft_threshold(Yd - eta * G, eta * lam_d)         # Eq. 12, second line

        if accelerated:
            t_next = 0.5 * (1 + np.sqrt(1 + 4 * t_k ** 2))
            w = (t_k - 1) / t_next
            Yh = Ch_new + w * (Ch_new - Ch)
            Yd = Cd_new + w * (Cd_new - Cd)
            t_k = t_next
        else:
            Yh, Yd = Ch_new, Cd_new
        Ch, Cd = Ch_new, Cd_new

        if track or tol > 0:
            f = objective(Theta, H, Ch, Cd, lam_h, lam_d)
            if track:
                history.append(f)
            if abs(prev - f) <= tol * max(abs(f), 1.0):
                break
            prev = f

    return {"Ch": Ch, "Cd": Cd, "history": history, "iterations": it + 1}


def reconstruct_hp(H, Ch, eps_rel=1e-3):
    """Eq. 15: keep only HG modes whose Ch row norm exceeds eps (relative to the largest)."""
    norms = np.linalg.norm(Ch, axis=1)
    if norms.max() == 0:
        return np.zeros((H.shape[0], Ch.shape[1])), np.zeros(0, dtype=int)
    keep = np.where(norms > eps_rel * norms.max())[0]
    return H[:, keep] @ Ch[keep, :], keep


def wiener_denoise(X, hf_fraction=0.5):
    """
    Eq. 16: per-channel Wiener filter in the Fourier domain.
    sigma_h^2 is estimated, as in the paper, from the high-frequency part of the signal
    (here: mean power of the top `hf_fraction` of rFFT bins).
    """
    F = np.fft.rfft(X, axis=0)
    P = np.abs(F) ** 2
    n_hf = max(1, int(hf_fraction * P.shape[0]))
    noise = np.mean(P[-n_hf:, :], axis=0, keepdims=True)
    gain = P / (P + noise + 1e-20)
    return np.fft.irfft(gain * F, n=X.shape[0], axis=0)
