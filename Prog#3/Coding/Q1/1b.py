import numpy as np
import matplotlib.pyplot as plt

def compute_custom_dft(signal):
    N = len(signal)
    F = np.zeros(N, dtype=complex)

    for k in range(N):
        F[k] = np.sum(signal * np.exp(-2j * np.pi * k * np.arange(N) / N))

    F /= N
    return F

def compute_magnitude_and_phase(dft_result):
    magnitude = np.sqrt(np.real(dft_result)**2 + np.imag(dft_result)**2)
    phase = np.arctan2(np.imag(dft_result), np.real(dft_result))
    return magnitude, phase

u = 8
N = 128
y = np.linspace(0, 1, N)
x = np.arange(N)
cosine_wave = np.cos(2 * np.pi * u * y)

shifted_cosine_wave = cosine_wave * (-1) ** x  

dft_result = compute_custom_dft(shifted_cosine_wave)

magnitude, phase = compute_magnitude_and_phase(dft_result)

fig, axs = plt.subplots(5, 1, figsize=(10, 18), gridspec_kw={'height_ratios': [2, 1, 1, 1, 1]})

axs[0].plot(y, cosine_wave, 'b-', linewidth=0.5)
axs[0].plot(y, cosine_wave, 'bo', markersize=2)  # Dots
axs[0].set_title('Original Cosine Wave - {} Samples'.format(N))
axs[0].set_xlabel('Normalized Sample Index')
axs[0].set_ylabel('Amplitude')
axs[0].grid(True)

axs[1].plot(x, np.real(dft_result), 'g-', linewidth=0.5)
axs[1].plot(x, np.real(dft_result), 'go', markersize=2)  # Dots
axs[1].set_title('Real Part of DFT (Shifted Frequencies) - {} Samples'.format(N))
axs[1].set_xlabel('Sample Index')
axs[1].set_ylabel('Amplitude')
axs[1].grid(True)

axs[2].plot(x, np.imag(dft_result), 'r-', linewidth=0.5)
axs[2].plot(x, np.imag(dft_result), 'ro', markersize=2)  # Dots
axs[2].set_title('Imaginary Part of DFT (Shifted Frequencies) - {} Samples'.format(N))
axs[2].set_xlabel('Sample Index')
axs[2].set_ylabel('Amplitude')
axs[2].grid(True)

axs[3].plot(x, magnitude, 'c-', linewidth=0.5)
axs[3].plot(x, magnitude, 'co', markersize=2)  
axs[3].set_title('Magnitude of DFT - {} Samples'.format(N))
axs[3].set_xlabel('Sample Index')
axs[3].set_ylabel('Amplitude')
axs[3].grid(True)

axs[4].plot(x, np.degrees(phase), 'm-', linewidth=0.5)  
axs[4].plot(x, np.degrees(phase), 'mo', markersize=2)  
axs[4].set_title('Phase of DFT - {} Samples'.format(N))
axs[4].set_xlabel('Sample Index')
axs[4].set_ylabel('Phase (degrees)')
axs[4].set_yticks(np.linspace(-180, 180, 5))
axs[4].set_yticklabels(['-180', '-90', '0', '90', '180'])
axs[4].grid(True)

plt.tight_layout()

plt.show()
