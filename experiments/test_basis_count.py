
import numpy as np

from sim.csi_simulator import SimulationConfig, generate_csi
from decomp.hermite_basis import generate_hermite_basis


def main():
    config = SimulationConfig()

    data = generate_csi(
        config=config,
        motion_type="arm_swing",
        mode="paper",
        phase_offset=False
    )

    target = data["true_hp_delta"]
    num_samples = target.shape[0]

    sigma = 100
    basis_counts = [10, 15, 20, 25, 30, 35, 40]

    denominator = np.linalg.norm(target, ord="fro")

    print("Hermite Basis Count Experiment")
    print("-" * 65)
    print(f"Sigma: {sigma}")
    print(f"Target shape: {target.shape}")
    print()

    for num_basis in basis_counts:
        H = generate_hermite_basis(
            num_samples=num_samples,
            num_basis=num_basis,
            sigma=sigma
        )

        coefficients, _, rank, _ = np.linalg.lstsq(
            H, target, rcond=None
        )

        reconstructed = H @ coefficients

        error = (
            np.linalg.norm(target - reconstructed, ord="fro")
            / denominator
        )

        condition_number = np.linalg.cond(H)

        print(
            f"Basis count: {num_basis:2d} | "
            f"Error: {error:.8e} | "
            f"Condition: {condition_number:.3e} | "
            f"Rank: {rank}/{num_basis}"
        )


if __name__ == "__main__":
    main()
