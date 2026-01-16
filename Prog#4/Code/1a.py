import cv2
import numpy as np
from matplotlib import pyplot as plt
from FFT_Manual import *  

image_path = "/mnt/c/Masters/CS674/Images/boy_noisy.png"
original_image = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)

f_transform = fft_2D(original_image)
f_transform_shifted = manual_fftshift(f_transform)

rows, cols = original_image.shape
center = (rows // 2, cols // 2)

def gaussian_band_reject_filter(shape, center, radius, bandwidth):
    x, y = np.ogrid[:shape[0], :shape[1]]
    d_square = (x - center[0]) ** 2 + (y - center[1]) ** 2
    exponent = -((d_square - radius ** 2) ** 2) / (2 * (radius * bandwidth) ** 2)
    return 1 - np.exp(exponent)

center_band_reject = center
radius_band_reject = 37  
bandwidth_band_reject = 10  

gaussian_band_reject = gaussian_band_reject_filter((rows, cols), center_band_reject, radius_band_reject, bandwidth_band_reject)

f_transform_shifted_filtered_gaussian = f_transform_shifted * gaussian_band_reject

magnitude_spectrum = magnitude(f_transform_shifted)
magnitude_filtered_gaussian_spectrum = magnitude(f_transform_shifted_filtered_gaussian)

image_filtered_gaussian = ifft_2D(manual_ifftshift(f_transform_shifted_filtered_gaussian)).real

plt.figure(figsize=(12, 8))

plt.subplot(231), plt.imshow(original_image, cmap='gray'), plt.title('Original Image')
plt.subplot(232), plt.imshow(np.log(1 + magnitude_spectrum), cmap='gray'), plt.title('Frequency Spectrum')
plt.subplot(233), plt.imshow(gaussian_band_reject, cmap='gray'), plt.title('Gaussian Band Reject Filter')
plt.subplot(234), plt.imshow(np.log(1 + magnitude_filtered_gaussian_spectrum), cmap='gray'), plt.title('Filtered Spectrum (Gaussian Band Reject)')
plt.subplot(235), plt.imshow(image_filtered_gaussian, cmap='gray'), plt.title('Filtered Image (Gaussian Band Reject)')

plt.show()
