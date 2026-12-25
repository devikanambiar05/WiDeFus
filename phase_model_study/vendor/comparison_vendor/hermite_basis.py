"""
Copied from Devika's comparison/vendor/hermite_basis.py (commit 15e2250, tag swt-v1, 22 Dec 2026).
Do not edit here: when her file changes, copy it again.
Only change: none.
"""

"""
Vendored Hermite-Gaussian basis implementation.

Source: decomp/hermite_basis.py
Source commit: 2866d5002845c2be61f3dd47780c18071fd57bff
Source date: 2026-12-10

Copied unchanged for use by comparison methods.
"""

import numpy as np


def generate_hermite_basis(
    num_samples,
    num_basis=30,
    sigma=60.0,
    normalize_columns=True
):
    """
    Generate a Hermite-Gaussian basis matrix.

    Parameters
    ----------
    num_samples : int
        Number of time samples.

    num_basis : int
        Number of Hermite basis functions.

    sigma : float
        Temporal spread parameter in sample units.

    normalize_columns : bool
        Normalize each sampled basis column to unit L2 norm.

    Returns
    -------
    H : np.ndarray
        Hermite-Gaussian basis matrix of shape
        (num_samples, num_basis).

    """

    if not isinstance(num_samples, int) or num_samples < 2:
        raise ValueError("num_samples must be an integer >= 2.")

    if not isinstance(num_basis, int) or num_basis < 1:
        raise ValueError("num_basis must be a positive integer.")

    if not np.isfinite(sigma) or sigma <= 0:
        raise ValueError("sigma must be positive and finite.")

    # Center the time axis
    t = np.linspace(
        -num_samples / 2,
        num_samples / 2,
        num_samples
    )

    # Scale the time axis
    x = t / sigma

    # Allocate basis matrix
    H = np.zeros(
        (num_samples, num_basis),
        dtype=np.float64
    )

    # Zeroth normalized Hermite function
    H[:, 0] = (
        np.pi ** (-0.25)
        * np.exp(-0.5 * x**2)
    )

    # First normalized Hermite function
    if num_basis > 1:
        H[:, 1] = (
            np.sqrt(2.0)
            * x
            * H[:, 0]
        )

    # Generate higher-order functions
    for n in range(1, num_basis - 1):

        H[:, n + 1] = (
            np.sqrt(2.0 / (n + 1))
            * x
            * H[:, n]
            -
            np.sqrt(n / (n + 1))
            * H[:, n - 1]
        )

    # Apply time scaling from Equation 10
    H /= np.sqrt(sigma)

    # Normalize sampled columns if requested
    if normalize_columns:

        norms = np.linalg.norm(H, axis=0)

        if np.any(norms < 1e-12):
            raise ValueError(
                "A basis column has near-zero norm."
            )

        H /= norms

    return H
