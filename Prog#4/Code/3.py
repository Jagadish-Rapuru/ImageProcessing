import cv2
import numpy as np
import matplotlib.pyplot as plt
from FFT_Manual import *

image_path = "/mnt/c/Masters/CS674/Images/girl.png"
original_image = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)

def log_transform(image):
    return np.log1p(image.astype("float"))
log_image = log_transform(original_image)

def compute_fft(image):
    return manual_fftshift(fft_2D(image))

fft_log_image = compute_fft(log_image)

def high_pass_filter(shape, cutoff_frequency, low_gain, high_gain):
    rows, cols = shape
    center_row, center_col = rows // 2, cols // 2
    u = np.arange(-center_row, center_row)
    v = np.arange(-center_col, center_col)
    uu, vv = np.meshgrid(u, v)
    distance = np.sqrt(uu**2 + vv**2)
    filter_mask = low_gain + (high_gain - low_gain) * (1 - np.exp(-distance**2 / (2 * cutoff_frequency**2)))
    return filter_mask

def apply_high_pass_filter(fft_image, filter_mask):
    return fft_image * filter_mask

cutoff_frequency = 1.8
low_gain = 0.5
high_gain = 1.9

filter_mask = high_pass_filter(original_image.shape, cutoff_frequency, low_gain, high_gain)
filtered_fft_log_image = apply_high_pass_filter(fft_log_image, filter_mask)

def inverse_fft(filtered_fft):
    return ifft_2D(manual_ifftshift(filtered_fft)).real

filtered_image = inverse_fft(filtered_fft_log_image)

filtered_fft_log_image_spectrum = magnitude(filtered_fft_log_image)

plt.figure(figsize=(12, 3))
plt.subplot(231), plt.imshow(original_image, cmap='gray'), plt.title('Original Image')
plt.subplot(232), plt.imshow(np.log1p(filtered_fft_log_image_spectrum), cmap='gray'), plt.title('Filtered Spectrum') 
plt.subplot(233), plt.imshow(filtered_image, cmap='gray'), plt.title('Filtered Image') 
plt.show()
