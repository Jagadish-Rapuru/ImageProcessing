import numpy as np
import matplotlib.pyplot as plt

def compute_custom_dft(signal):
    N = len(signal)
    F = np.zeros(N, dtype=complex)

    for k in range(N):
        F[k] = np.sum(signal * np.exp(-2j * np.pi * k * np.arange(N) / N))

    F /= N
    return F

rectangular_data = np.loadtxt("/mnt/c/Masters/CS674/Images/Rect_128.txt")
N_rectangular = len(rectangular_data)

x_rectangular = np.arange(N_rectangular)
shifted_rectangular = rectangular_data * (-1) ** x_rectangular

dft_result_rectangular = compute_custom_dft(shifted_rectangular)

fig, axs = plt.subplots(5, 1, figsize=(10, 18), gridspec_kw={'height_ratios': [2, 1, 1, 1, 1]})

axs[0].plot(rectangular_data, 'b-', linewidth=0.5)
axs[0].plot(rectangular_data, 'bo', markersize=2)  # Dots
axs[0].set_title('Original Rectangular Function - {} Samples'.format(N_rectangular))
axs[0].set_xlabel('Sample Index')
axs[0].set_ylabel('Amplitude')
axs[0].grid(True)

axs[1].plot(x_rectangular, np.real(dft_result_rectangular), 'g-', linewidth=0.5)
axs[1].plot(x_rectangular, np.real(dft_result_rectangular), 'go', markersize=2)  # Dots
axs[1].set_title('Real Part of DFT (Shifted Frequencies) - {} Samples'.format(N_rectangular))
axs[1].set_xlabel('Sample Index')
axs[1].set_ylabel('Amplitude')
axs[1].grid(True)

axs[2].plot(x_rectangular, np.imag(dft_result_rectangular), 'r-', linewidth=0.5)
axs[2].plot(x_rectangular, np.imag(dft_result_rectangular), 'ro', markersize=2)  # Dots
axs[2].set_title('Imaginary Part of DFT (Shifted Frequencies) - {} Samples'.format(N_rectangular))
axs[2].set_xlabel('Sample Index')
axs[2].set_ylabel('Amplitude')
axs[2].grid(True)

magnitude_rectangular = np.sqrt(np.real(dft_result_rectangular)**2 + np.imag(dft_result_rectangular)**2)
axs[3].plot(x_rectangular, magnitude_rectangular, 'c-', linewidth=0.5)
axs[3].plot(x_rectangular, magnitude_rectangular, 'co', markersize=2)  # Dots
axs[3].set_title('Magnitude of DFT - {} Samples'.format(N_rectangular))
axs[3].set_xlabel('Sample Index')
axs[3].set_ylabel('Amplitude')
axs[3].grid(True)

phase_rectangular = np.arctan2(np.imag(dft_result_rectangular), np.real(dft_result_rectangular))

phase_rectangular_unwrapped = np.unwrap(phase_rectangular)

axs[4].plot(x_rectangular, phase_rectangular_unwrapped, 'm-', linewidth=0.3)
axs[4].plot(x_rectangular, phase_rectangular_unwrapped, 'mo', markersize=2)  # Dots
axs[4].set_title('Unwrapped Phase of DFT - {} Samples'.format(N_rectangular))
axs[4].set_xlabel('Sample Index')
axs[4].set_ylabel('Phase (radians)')
axs[4].set_yticks(np.linspace(-np.pi, np.pi, 5))
axs[4].set_yticklabels(['-π', '-π/2', '0', 'π/2', 'π'])
axs[4].grid(True)

plt.tight_layout()

plt.show()
