
import numpy as np

from sim.csi_simulator import SimulationConfig, generate_csi
from decomp.hermite_basis import generate_hermite_basis


def main():
    # 1. Configure and generate simulated CSI data
    config = SimulationConfig()

    data = generate_csi(
        config=config,
        motion_type="arm_swing",
        mode="paper",
        phase_offset=False
    )

    # 2. Extract the known clean human-motion phase difference
    target = data["true_hp_delta"]

    num_samples = target.shape[0]
    num_basis = 30
    sigma_values = [30, 60, 100, 150, 200]

    print("Hermite Basis Representation Experiment")
    print("-" * 65)
    print(f"Target signal shape: {target.shape}")
    print()

    denominator = np.linalg.norm(target, ord="fro")

    if denominator == 0:
        raise ValueError("Target signal has zero norm.")

    # 3. Test different sigma values
    for sigma in sigma_values:
        H = generate_hermite_basis(
            num_samples=num_samples,
            num_basis=num_basis,
            sigma=sigma
        )

        # Least-squares coefficients and numerical rank
        coefficients, residuals, rank, singular_values = np.linalg.lstsq(
            H, target, rcond=None
        )

        # Reconstruct the human-motion signal
        reconstructed = H @ coefficients

        # Relative reconstruction error
        error = (
            np.linalg.norm(target - reconstructed, ord="fro")
            / denominator
        )

        # Numerical stability diagnostics
        condition_number = np.linalg.cond(H)
        coefficient_norm = np.linalg.norm(coefficients, ord="fro")

        print(f"Sigma: {sigma}")
        print(f"  Relative reconstruction error: {error:.12e}")
        print(f"  Condition number:              {condition_number:.6e}")
        print(f"  Numerical rank:                {rank}/{num_basis}")
        print(f"  Coefficient Frobenius norm:    {coefficient_norm:.6e}")
        print()


if __name__ == "__main__":
    main()
