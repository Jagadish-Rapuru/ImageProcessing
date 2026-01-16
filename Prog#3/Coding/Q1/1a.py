import numpy as np
import matplotlib.pyplot as plt

signal = np.array([2, 3, 4, 4])

def compute_dft(signal):
    N = len(signal)
    F = np.zeros(N, dtype=complex)

    for k in range(N):
        F[k] = np.sum(signal * np.exp(-2j * np.pi * k * np.arange(N) / N))

    F /= N
    return F

dft_result = compute_dft(signal)

def compute_idft(F):
    N = len(F)
    signal = np.zeros(N, dtype=complex)

    for n in range(N):
        signal[n] = np.sum(F * np.exp(2j * np.pi * n * np.arange(N) / N))

    return signal

inverse_dft_result = compute_idft(dft_result)

plt.figure(figsize=(12, 6))

plt.subplot(231)
plt.stem(np.real(dft_result))
plt.title('Real Part of the DFT')

plt.subplot(232)
plt.stem(np.imag(dft_result))
plt.title('Imaginary Part of the DFT')

plt.subplot(233)
plt.stem(np.sqrt(np.real(dft_result)**2 + np.imag(dft_result)**2))  
plt.title('Magnitude of the DFT')

plt.subplot(234)
plt.stem(np.real(inverse_dft_result))
plt.title('Real Part of the Inverse DFT')

plt.subplot(235)
plt.stem(np.imag(inverse_dft_result))
plt.title('Imaginary Part of the Inverse DFT')

plt.subplot(236)
plt.stem(np.sqrt(np.real(inverse_dft_result)**2 + np.imag(inverse_dft_result)**2))  
plt.title('Magnitude of the Inverse DFT')

plt.tight_layout()
plt.show()

print("Original Signal:", signal)
print("Inverse DFT Result:", inverse_dft_result.real)
