
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

from decomp.hermite_basis import generate_hermite_basis


def main():

    # Current preprocessing output dimensions
    num_samples = 999
    num_basis = 30

    # Generate Hermite-Gaussian basis
    H = generate_hermite_basis(
        num_samples=num_samples,
        num_basis=num_basis,
        sigma=60.0
    )

    print("Hermite-Gaussian Basis Test")
    print("---------------------------")

    # 1. Check dimensions
    print("Basis matrix shape:", H.shape)
    assert H.shape == (num_samples, num_basis)

    # 2. Check numerical validity
    assert np.all(np.isfinite(H))
    print("All values are finite.")

    # 3. Check column normalization
    column_norms = np.linalg.norm(H, axis=0)

    assert np.allclose(
        column_norms,
        np.ones(num_basis)
    )

    print("All columns have unit norm.")

    # 4. Calculate Gram matrix
    gram_matrix = H.T @ H

    identity = np.eye(num_basis)

    # Overall orthogonality error
    orthogonality_error = np.linalg.norm(
        gram_matrix - identity,
        ord="fro"
    )

    print("Orthogonality error:", orthogonality_error)

    # Only examine off-diagonal elements
    off_diagonal = gram_matrix - np.diag(
        np.diag(gram_matrix)
    )

    max_off_diagonal = np.max(np.abs(off_diagonal))

    print(
        "Maximum off-diagonal correlation:",
        max_off_diagonal
    )

    print("\nHermite basis tests completed!")

    # 5. Visualize first eight basis functions
    figures_dir = Path("figures")
    figures_dir.mkdir(exist_ok=True)

    t = np.linspace(
        -num_samples / 2,
        num_samples / 2,
        num_samples
    )

    plt.figure(figsize=(12, 7))

    for n in range(8):
        plt.plot(
            t,
            H[:, n],
            label=f"Order {n}"
        )

    plt.title("First Eight Hermite-Gaussian Basis Functions")
    plt.xlabel("Time (samples)")
    plt.ylabel("Normalized Amplitude")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        figures_dir / "hermite_basis.png",
        dpi=300
    )

    plt.show()

    print("Basis visualization saved successfully.")


if __name__ == "__main__":
    main()
