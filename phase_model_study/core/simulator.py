"""
CSI simulator.

Copied from sim/csi_simulator.py at the repo root (Devika's version) and extended. With default
arguments it gives the same output as the original. Additions:
  * dip_mode="coupled": interference paths that move with the person (the paper's DIP definition)
  * hp_amplitude: strength of the human reflection (line of sight = 1.0)
  * motion_jitter: randomises each motion's amplitude, speed and timing per seed
  * outputs true_hp_path_delta / true_dip_path_delta: phase increment of the human / DIP path
    itself, which is what WiDeFus claims to extract

The root copy is left untouched.
"""
import numpy as np
import matplotlib.pyplot as plt

from dataclasses import dataclass


# ============================================================
# 1. SIMULATION CONFIGURATION
# ============================================================

@dataclass
class SimulationConfig:
    carrier_frequency: float = 5.3e9
    sampling_rate: float = 500.0
    duration: float = 2.0

    num_subcarriers: int = 30
    subcarrier_spacing: float = 1.25e6

    snr_db: float = 20.0
    random_seed: int = 42

    @property
    def num_samples(self):
        return int(self.sampling_rate * self.duration)

    @property
    def wavelength(self):
        speed_of_light = 3e8
        return speed_of_light / self.carrier_frequency

    @property
    def time(self):
        return np.arange(self.num_samples) / self.sampling_rate

    @property
    def frequencies(self):
        offsets = (
            np.arange(self.num_subcarriers)
            - (self.num_subcarriers - 1) / 2
        ) * self.subcarrier_spacing

        return self.carrier_frequency + offsets


# ============================================================
# 2. HUMAN MOTION MODELS
# ============================================================

def generate_human_motion(time, motion_type, d0=3.0, rng=None, jitter=0.0):
    """
    jitter > 0 (with rng) randomises each motion's amplitude, speed and timing by up to
    +/- jitter (fraction), so different seeds give different trajectories.
    jitter = 0 reproduces the original fixed trajectories exactly.
    """

    def j(value):
        if rng is None or jitter <= 0:
            return value
        return value * (1.0 + jitter * rng.uniform(-1.0, 1.0))

    if motion_type == "arm_swing":

        amplitude = j(0.12)
        activity_frequency = j(1.5)

        human_path = (
            d0
            + amplitude
            * np.sin(2 * np.pi * activity_frequency * time)
        )

    elif motion_type == "walking":

        velocity = j(-0.5)

        human_path = d0 + velocity * time

    elif motion_type == "sitting_standing":

        transition_time = j(1.0)
        amplitude = j(0.5)
        transition_speed = j(10.0)

        sigmoid = 1 / (
            1 + np.exp(
                -transition_speed * (time - transition_time)
            )
        )

        human_path = d0 + amplitude * sigmoid

    elif motion_type == "falling":

        transition_time = j(0.8)
        amplitude = j(0.8)
        transition_speed = j(35.0)

        sigmoid = 1 / (
            1 + np.exp(
                -transition_speed * (time - transition_time)
            )
        )

        settle = np.exp(
            -4.0 * np.maximum(time - transition_time, 0)
        )

        human_path = d0 + amplitude * sigmoid * settle

    else:
        raise ValueError(
            f"Unknown motion type: {motion_type}"
        )

    return human_path


# ============================================================
# 3. GENERATE MULTIPATH COMPONENTS
# ============================================================

def generate_paths(config, rng, human_path, dip_mode="random",
                   dip_coupling=(1.4, 1.7), hp_amplitude=0.2):
    """
    dip_mode:
      "random"  - DIP lengths drift as independent random walks (original behaviour).
      "coupled" - DIP = multi-bounce paths (human -> wall -> Rx) whose length changes
                  WITH the human path: d_dip(t) = d0 + kappa * (d_h(t) - d_h(0)) + jitter.
                  This matches the paper's own definition of DIP (Sec. III-C).
    """

    T = config.num_samples

    # Line-of-sight path
    los_length = 4.0
    los_amplitude = 1.0

    # Static indirect paths
    sip_lengths = np.array([
        5.0,
        6.2,
        7.5,
        8.0
    ])

    sip_amplitudes = np.array([
        0.4,
        0.3,
        0.25,
        0.2
    ])

    # Human path amplitude (relative to LoS = 1.0); passed in so it can be swept

    # Dynamic interference paths
    dip_amplitudes = np.array([
        0.08,
        0.05
    ])

    num_dip = len(dip_amplitudes)

    dip_lengths = np.zeros((T, num_dip))

    for p in range(num_dip):

        initial_length = 6.0 + p

        random_walk = np.cumsum(
            rng.normal(
                loc=0.0,
                scale=0.0005,
                size=T
            )
        )

        fast_jitter = rng.normal(
            loc=0.0,
            scale=0.001,
            size=T
        )

        if dip_mode == "random":
            dip_lengths[:, p] = (
                initial_length
                + random_walk
                + fast_jitter
            )
        elif dip_mode == "coupled":
            kappa = dip_coupling[p % len(dip_coupling)]
            dip_lengths[:, p] = (
                initial_length
                + kappa * (human_path - human_path[0])
                + fast_jitter
            )
        else:
            raise ValueError("dip_mode must be 'random' or 'coupled'")

    return {
        "los_length": los_length,
        "los_amplitude": los_amplitude,

        "sip_lengths": sip_lengths,
        "sip_amplitudes": sip_amplitudes,

        "human_path": human_path,
        "hp_amplitude": hp_amplitude,

        "dip_lengths": dip_lengths,
        "dip_amplitudes": dip_amplitudes
    }


# ============================================================
# 4. MAIN CSI GENERATOR
# ============================================================

def generate_csi(
    config,
    motion_type="arm_swing",
    mode="physical",
    phase_offset=False,
    dip_mode="random",
    hp_amplitude=0.2,
    motion_jitter=0.0
):

    rng = np.random.default_rng(config.random_seed)

    time = config.time
    frequencies = config.frequencies

    T = config.num_samples
    M = config.num_subcarriers

    speed_of_light = 3e8

    # Generate human motion
    human_path = generate_human_motion(
        time,
        motion_type,
        rng=rng,
        jitter=motion_jitter
    )

    # Generate multipath components
    paths = generate_paths(
        config,
        rng,
        human_path,
        dip_mode=dip_mode,
        hp_amplitude=hp_amplitude
    )

    # --------------------------------------------------------
    # Calculate propagation phase for a path
    # --------------------------------------------------------

    def path_phase(length):

        return (
            -2
            * np.pi
            * frequencies[None, :]
            * length[:, None]
            / speed_of_light
        )

    # LoS phase
    theta_los = np.broadcast_to(
        -2
        * np.pi
        * frequencies
        * paths["los_length"]
        / speed_of_light,
        (T, M)
    )

    # Human-path phase
    theta_hp = path_phase(human_path)

    # Static indirect-path phase
    theta_sip = np.zeros((T, M))

    for length in paths["sip_lengths"]:

        static_phase = (
            -2
            * np.pi
            * frequencies
            * length
            / speed_of_light
        )

        theta_sip += static_phase[None, :]

    # Dynamic interference phase
    theta_dip = np.zeros((T, M))

    for p in range(len(paths["dip_amplitudes"])):

        theta_dip += path_phase(
            paths["dip_lengths"][:, p]
        )

    # ========================================================
    # MODE A: PAPER-STYLE ADDITIVE PHASE MODEL
    # ========================================================

    if mode == "paper":

        # Approximate phase noise controlled by SNR.
        # This is a phase-domain noise approximation.
        noise_std = 10 ** (-config.snr_db / 20)

        theta_noise = rng.normal(
            0.0,
            noise_std,
            size=(T, M)
        )

        total_phase = (
            theta_los
            + theta_hp
            + theta_sip
            + theta_dip
            + theta_noise
        )

        # Constant synthetic amplitude envelope.
        # Motion is represented by phase in this mode.
        total_amplitude = (
            paths["los_amplitude"]
            + paths["hp_amplitude"]
            + np.sum(paths["sip_amplitudes"])
            + np.sum(paths["dip_amplitudes"])
        )

        csi = (
            total_amplitude
            * np.exp(1j * total_phase)
        )

        # Exact human phase ground truth in this model
        true_hp_phase = theta_hp.copy()

    # ========================================================
    # MODE B: PHYSICAL COMPLEX-PHASOR MODEL
    # ========================================================

    elif mode == "physical":

        def build_phasors(hp_lengths):

            # Start with LoS contribution
            los_phase = np.broadcast_to(
                -2
                * np.pi
                * frequencies
                * paths["los_length"]
                / speed_of_light,
                (T, M)
            )

            channel = (
                paths["los_amplitude"]
                * np.exp(1j * los_phase)
            )

            # Add human path
            hp_phase = path_phase(hp_lengths)

            channel += (
                paths["hp_amplitude"]
                * np.exp(1j * hp_phase)
            )

            # Add static indirect paths
            for length, amplitude in zip(
                paths["sip_lengths"],
                paths["sip_amplitudes"]
            ):

                sip_phase = (
                    -2
                    * np.pi
                    * frequencies
                    * length
                    / speed_of_light
                )

                channel += (
                    amplitude
                    * np.exp(1j * sip_phase[None, :])
                )

            # Add dynamic interference paths
            for p in range(len(paths["dip_amplitudes"])):

                dip_phase = path_phase(
                    paths["dip_lengths"][:, p]
                )

                channel += (
                    paths["dip_amplitudes"][p]
                    * np.exp(1j * dip_phase)
                )

            return channel

        # CSI with moving human path
        clean_csi = build_phasors(human_path)

        # Calculate complex Gaussian noise power
        signal_power = np.mean(
            np.abs(clean_csi) ** 2
        )

        noise_power = (
            signal_power
            / (10 ** (config.snr_db / 10))
        )

        noise = np.sqrt(noise_power / 2) * (
            rng.normal(size=(T, M))
            + 1j * rng.normal(size=(T, M))
        )

        csi = clean_csi + noise

        # Baseline CSI: human path held at its initial length
        baseline_human_path = np.full(
            T,
            human_path[0]
        )

        baseline_csi = build_phasors(
            baseline_human_path
        )

        # Approximate human-induced phase component
        moving_phase = np.unwrap(
            np.angle(clean_csi),
            axis=0
        )

        baseline_phase = np.unwrap(
            np.angle(baseline_csi),
            axis=0
        )

        true_hp_phase = (
            moving_phase - baseline_phase
        )

    else:

        raise ValueError(
            "mode must be 'paper' or 'physical'"
        )

    # ========================================================
    # 5. OPTIONAL PACKET PHASE OFFSETS
    # ========================================================

    if phase_offset:

        # Common offset across all subcarriers
        common_offset = rng.uniform(
            -np.pi,
            np.pi,
            size=(T, 1)
        )

        # Linear offset across subcarriers
        subcarrier_indices = np.arange(M)

        linear_offset = (
            rng.normal(
                0.0,
                0.02,
                size=(T, 1)
            )
            * subcarrier_indices[None, :]
        )

        total_offset = (
            common_offset + linear_offset
        )

        csi *= np.exp(1j * total_offset)

    # ========================================================
    # 6. EXTRACT AMPLITUDE AND PHASE
    # ========================================================

    amplitude = np.abs(csi)

    phase = np.angle(csi)

    unwrapped_phase = np.unwrap(
        phase,
        axis=0
    )

    # First difference of human ground-truth phase
    true_hp_delta = np.diff(
        true_hp_phase,
        axis=0
    )

    # Mode-independent ground truth: the human PATH's own phase increment.
    # This is exactly the quantity the paper claims to recover (Eq. 8, Delta theta_h).
    # In "paper" mode it equals true_hp_delta; in "physical" mode it does not,
    # which is the whole point of the comparison.
    true_hp_path_delta = np.diff(theta_hp, axis=0)
    true_dip_path_delta = np.diff(theta_dip, axis=0)

    # ========================================================
    # 7. RETURN RESULTS
    # ========================================================

    return {
        "time": time,
        "frequencies": frequencies,

        "csi": csi,

        "amplitude": amplitude,
        "phase": phase,
        "unwrapped_phase": unwrapped_phase,

        "human_path": human_path,

        "true_hp_phase": true_hp_phase,
        "true_hp_delta": true_hp_delta,

        "true_hp_path_delta": true_hp_path_delta,
        "true_dip_path_delta": true_dip_path_delta,

        "paths": paths
    }


# ============================================================
# 8. PLOT CSI AMPLITUDE AND PHASE
# ============================================================

def plot_csi_results(
    results,
    motion_type,
    mode
):

    time = results["time"]

    amplitude = results["amplitude"]
    phase = results["phase"]
    unwrapped_phase = results["unwrapped_phase"]

    # Select three subcarriers:
    # first, middle and last
    selected_subcarriers = [
        0,
        amplitude.shape[1] // 2,
        amplitude.shape[1] - 1
    ]

    fig, axes = plt.subplots(
        3,
        1,
        figsize=(11, 10),
        sharex=True
    )

    for k in selected_subcarriers:

        axes[0].plot(
            time,
            amplitude[:, k],
            label=f"Subcarrier {k}"
        )

        axes[1].plot(
            time,
            phase[:, k],
            label=f"Subcarrier {k}"
        )

        axes[2].plot(
            time,
            unwrapped_phase[:, k],
            label=f"Subcarrier {k}"
        )

    axes[0].set_title(
        f"CSI Amplitude - {motion_type} ({mode})"
    )

    axes[0].set_ylabel("Amplitude")
    axes[0].grid(True)
    axes[0].legend()

    axes[1].set_title("Raw Wrapped CSI Phase")
    axes[1].set_ylabel("Phase (radians)")
    axes[1].grid(True)
    axes[1].legend()

    axes[2].set_title("Unwrapped CSI Phase")
    axes[2].set_xlabel("Time (seconds)")
    axes[2].set_ylabel("Phase (radians)")
    axes[2].grid(True)
    axes[2].legend()

    plt.tight_layout()
    plt.show()


# ============================================================
# 9. VERIFY SIMULATOR OUTPUT
# ============================================================

def verify_simulator(config, results):

    print("\n===================================")
    print("CSI SIMULATOR VERIFICATION")
    print("===================================")

    print(
        "Number of samples:",
        results["csi"].shape[0]
    )

    print(
        "Number of subcarriers:",
        results["csi"].shape[1]
    )

    print(
        "CSI matrix shape:",
        results["csi"].shape
    )

    print(
        "Amplitude shape:",
        results["amplitude"].shape
    )

    print(
        "Phase shape:",
        results["phase"].shape
    )

    print(
        "Human ground truth shape:",
        results["true_hp_delta"].shape
    )

    print(
        "Wavelength:",
        config.wavelength,
        "meters"
    )

    print(
        "Mean CSI amplitude:",
        np.mean(results["amplitude"])
    )

    print(
        "Mean CSI phase:",
        np.mean(results["phase"])
    )

    # Expected dimensions
    assert results["csi"].shape == (1000, 30)

    assert results["amplitude"].shape == (1000, 30)

    assert results["phase"].shape == (1000, 30)

    assert results["true_hp_delta"].shape == (999, 30)

    # Check for invalid numerical values
    assert np.all(np.isfinite(results["csi"]))

    assert np.all(np.isfinite(results["amplitude"]))

    assert np.all(np.isfinite(results["phase"]))

    assert np.all(
        np.isfinite(results["true_hp_delta"])
    )

    print("\nAll verification checks passed!")


# ============================================================
# 10. CHECK SAMPLING RATE
# ============================================================

def check_sampling_rate(config):

    print("\n===================================")
    print("SAMPLING RATE CHECK")
    print("===================================")

    wavelength = config.wavelength

    maximum_path_speed = 1.0

    phase_rate = (
        2
        * np.pi
        * maximum_path_speed
        / wavelength
    )

    phase_rotation_frequency = (
        phase_rate / (2 * np.pi)
    )

    nyquist_frequency = (
        config.sampling_rate / 2
    )

    print(
        "Wavelength:",
        wavelength,
        "meters"
    )

    print(
        "Assumed maximum path speed:",
        maximum_path_speed,
        "m/s"
    )

    print(
        "Phase rotation rate:",
        phase_rate,
        "rad/s"
    )

    print(
        "Equivalent phase rotation frequency:",
        phase_rotation_frequency,
        "Hz"
    )

    print(
        "Nyquist frequency:",
        nyquist_frequency,
        "Hz"
    )

    if phase_rotation_frequency < nyquist_frequency:

        print(
            "Sampling rate is sufficient "
            "for this assumed motion speed."
        )

    else:

        print(
            "Warning: sampling rate may be insufficient."
        )


# ============================================================
# 11. MAIN PROGRAM
# ============================================================

def main():

    # Create simulation configuration
    config = SimulationConfig()

    print("WiDeFus CSI Simulator")
    print("---------------------")

    print(
        "Carrier frequency:",
        config.carrier_frequency / 1e9,
        "GHz"
    )

    print(
        "Sampling rate:",
        config.sampling_rate,
        "Hz"
    )

    print(
        "Duration:",
        config.duration,
        "seconds"
    )

    print(
        "Number of samples:",
        config.num_samples
    )

    print(
        "Number of subcarriers:",
        config.num_subcarriers
    )

    print(
        "Wavelength:",
        config.wavelength,
        "meters"
    )

    # Check sampling rate
    check_sampling_rate(config)

    # Four motion types from the implementation guide
    motion_types = [
        "arm_swing",
        "walking",
        "sitting_standing",
        "falling"
    ]

    # Choose the model:
    # "paper"    = additive phase model
    # "physical" = complex phasor model
    simulation_mode = "paper"

    # Enable or disable packet phase offsets
    enable_phase_offset = False

    # Run all four motion simulations
    for motion in motion_types:

        print("\n\nGenerating motion:", motion)

        results = generate_csi(
            config=config,
            motion_type=motion,
            mode=simulation_mode,
            phase_offset=enable_phase_offset
        )

        # Verify output
        verify_simulator(
            config,
            results
        )

        # Plot amplitude and phase
        plot_csi_results(
            results,
            motion,
            simulation_mode
        )


# ============================================================
# 12. RUN PROGRAM
# ============================================================

if __name__ == "__main__":

    main()
