
import numpy as np

from sim.csi_simulator import (
    SimulationConfig,
    generate_csi
)

from preprocessing.preprocessing import (
    extract_unwrapped_phase,
    butterworth_filter,
    compute_phase_difference
)


def main():

    # Generate CSI
    config = SimulationConfig()

    results = generate_csi(
        config=config,
        motion_type="arm_swing",
        mode="paper",
        phase_offset=False
    )

    csi = results["csi"]

    # Step 1: Extract wrapped and unwrapped phase
    phase, unwrapped_phase = extract_unwrapped_phase(csi)

    print("CSI shape:", csi.shape)
    print("Wrapped phase shape:", phase.shape)
    print("Unwrapped phase shape:", unwrapped_phase.shape)

    assert phase.shape == (1000, 30)
    assert unwrapped_phase.shape == (1000, 30)

    assert np.all(np.isfinite(phase))
    assert np.all(np.isfinite(unwrapped_phase))

    assert np.allclose(
        unwrapped_phase,
        results["unwrapped_phase"]
    )

    print("\nPhase extraction test passed!")

    # Step 2: Apply Butterworth filtering
    filtered_phase = butterworth_filter(
        unwrapped_phase,
        sampling_rate=config.sampling_rate,
        cutoff=10.0,
        filter_order=4
    )

    assert filtered_phase.shape == (1000, 30)
    assert np.all(np.isfinite(filtered_phase))

    print("Filtered phase shape:", filtered_phase.shape)
    print("\nButterworth filtering test passed!")

    # Step 3: Compute phase differences
    phase_difference = compute_phase_difference(
        filtered_phase
    )

    # Verify output dimensions
    assert phase_difference.shape == (999, 30)

    # Verify numerical validity
    assert np.all(np.isfinite(phase_difference))

    # Verify mathematical correctness
    assert np.allclose(
        phase_difference,
        np.diff(filtered_phase, axis=0)
    )

    print("Phase difference shape:", phase_difference.shape)
    print("\nPhase differencing test passed!")

    print("\nAll preprocessing tests passed!")


if __name__ == "__main__":
    main()
