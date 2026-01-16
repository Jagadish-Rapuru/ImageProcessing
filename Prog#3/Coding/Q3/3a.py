import numpy as np
import cv2
import matplotlib.pyplot as plt

def compute_custom_dft(signal):
    N = len(signal)
    F = np.zeros(N, dtype=complex)

    for k in range(N):
        F[k] = np.sum(signal * np.exp(-2j * np.pi * k * np.arange(N) / N))

    F /= N
    return F

def compute_2d_dft(image):
    rows, cols = image.shape
    dft_rows = np.zeros_like(image, dtype=complex)

    for i in range(rows):
        dft_rows[i, :] = compute_custom_dft(image[i, :])

    dft_image = np.zeros_like(image, dtype=complex)

    for j in range(cols):
        dft_image[:, j] = compute_custom_dft(dft_rows[:, j])

    return dft_image

def compute_custom_idft(input_spectrum):
    N = len(input_spectrum)
    n_values = np.arange(N)
    k_values = n_values.reshape((N, 1))
    exponent_term = np.exp(2j * np.pi * k_values * n_values / N)
    idft_result = np.zeros(N, dtype=np.complex128)
    for n in range(N):
        idft_result[n] = np.sum(exponent_term[:, n] * input_spectrum)
    return idft_result

def compute_2d_idft(image_spectrum):
    rows, cols = image_spectrum.shape
    idft_rows = np.zeros_like(image_spectrum, dtype=complex)

    for i in range(rows):
        idft_rows[i, :] = compute_custom_idft(image_spectrum[i, :])

    idft_image = np.zeros_like(image_spectrum, dtype=complex)

    for j in range(cols):
        idft_image[:, j] = compute_custom_idft(idft_rows[:, j])

    return idft_image.real  

input_image = cv2.imread('/mnt/c/Masters/CS674/Images/lenna.pgm', cv2.IMREAD_GRAYSCALE)

dft_image = compute_2d_dft(input_image)

magnitude = np.sqrt(np.real(dft_image)**2 + np.imag(dft_image)**2).astype(np.uint8)

complex_array = magnitude * np.exp(0j)

output_image = compute_2d_idft(complex_array)

output_image_log = np.log(1 + np.abs(output_image))

plt.figure(figsize=(12, 4))

plt.subplot(131)
plt.imshow(input_image, cmap='gray')
plt.title('Original Image')

plt.subplot(132)
plt.imshow(magnitude, cmap='gray')
plt.title('Magnitude of Output Image')

plt.subplot(133)
plt.imshow(output_image_log, cmap='gray')
plt.title('Output Image after Log Transformation (Increased Contrast)')

plt.show()
