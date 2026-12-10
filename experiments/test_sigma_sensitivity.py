
import numpy as np

from decomp.hermite_basis import generate_hermite_basis


def main():

    num_samples = 999
    num_basis = 30

    sigma_values = [30, 60, 100, 150, 200]

    print("Sigma Sensitivity Experiment")
    print("-" * 55)

    for sigma in sigma_values:

        H = generate_hermite_basis(
            num_samples=num_samples,
            num_basis=num_basis,
            sigma=sigma
        )

        gram = H.T @ H

        error = np.linalg.norm(
            gram - np.eye(num_basis),
            ord="fro"
        )

        max_correlation = np.max(
            np.abs(
                gram - np.eye(num_basis)
            )
        )

        print(
            f"Sigma: {sigma:3d} | "
            f"Orthogonality error: {error:.6f} | "
            f"Max correlation: {max_correlation:.6f}"
        )


if __name__ == "__main__":
    main()
