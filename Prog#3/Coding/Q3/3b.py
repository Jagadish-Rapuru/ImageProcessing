import numpy as np
import cv2
import matplotlib.pyplot as plt

def compute_dft(signal):
    N = len(signal)
    F = np.zeros(N, dtype=complex)

    for k in range(N):
        F[k] = np.sum(signal * np.exp(-2j * np.pi * k * np.arange(N) / N))

    F /= N
    return F

def compute_idft(input_spectrum):
    N = len(input_spectrum)
    n_values = np.arange(N)
    k_values = n_values.reshape((N, 1))
    exponent_term = np.exp(2j * np.pi * k_values * n_values / N)
    idft_result = np.zeros(N, dtype=np.complex128)
    for n in range(N):
        idft_result[n] = np.sum(exponent_term[:, n] * input_spectrum)
    return idft_result

def compute_2d_dft(image):
    rows, cols = image.shape
    dft_rows = np.zeros_like(image, dtype=complex)

    for i in range(rows):
        dft_rows[i, :] = compute_dft(image[i, :])

    dft_image = np.zeros_like(image, dtype=complex)

    for j in range(cols):
        dft_image[:, j] = compute_dft(dft_rows[:, j])

    return dft_image

def compute_2d_idft(input_spectrum):
    rows, cols = input_spectrum.shape
    idft_rows = np.zeros_like(input_spectrum, dtype=complex)

    for i in range(rows):
        idft_rows[i, :] = compute_idft(input_spectrum[i, :])

    idft_image = np.zeros_like(input_spectrum, dtype=complex)

    for j in range(cols):
        idft_image[:, j] = compute_idft(idft_rows[:, j])

    return idft_image

input_image = cv2.imread('/mnt/c/Masters/CS674/Images/lenna.pgm', cv2.IMREAD_GRAYSCALE)

dft_image = compute_2d_dft(input_image)

magnitude = np.sqrt(np.real(dft_image)**2 + np.imag(dft_image)**2)

small_magnitude = 0.1
dft_image = dft_image * (small_magnitude / magnitude)

result = compute_2d_idft(dft_image).real

result = result - result.min()
result = result / result.max()
result = result * 255
result = result.astype(np.uint8)

plt.subplot(121), plt.imshow(input_image, cmap='gray')
plt.title('Original Image')

plt.subplot(122), plt.imshow(result, cmap='gray')
plt.title('Reconstructed Image with Small Magnitude')

plt.show()
