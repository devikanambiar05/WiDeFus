import numpy as np
import scipy
import matplotlib.pyplot as plt

# Generate a sample signal
t = np.linspace(0, 2, 1000)
signal = np.sin(2 * np.pi * 2 * t)

# Plot the signal
plt.figure(figsize=(10, 4))
plt.plot(t, signal)

plt.title("WiDeFus - Environment Test")
plt.xlabel("Time (seconds)")
plt.ylabel("Amplitude")

plt.grid(True)
plt.show()

print("Environment test successful!")
print("NumPy:", np.__version__)
print("SciPy:", scipy.__version__)