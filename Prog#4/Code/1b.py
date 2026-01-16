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

def notch_pass_filter(shape, center, radius, bandwidth):
    x, y = np.ogrid[:shape[0], :shape[1]]
    mask = np.zeros((shape[0], shape[1]))
    mask[((x - center[0]) ** 2 + (y - center[1]) ** 2 >= radius ** 2) &
         ((x - center[0]) ** 2 + (y - center[1]) ** 2 <= (radius + bandwidth) ** 2)] = 1
    return mask

center_notch_pass = center
radius_notch_pass = 35.7
bandwidth_notch_pass = 10


notch_pass_filter = notch_pass_filter((rows, cols), center_notch_pass, radius_notch_pass, bandwidth_notch_pass)

f_transform_shifted_filtered_notch_pass = f_transform_shifted * notch_pass_filter

image_filtered_notch_pass = ifft_2D(manual_ifftshift(f_transform_shifted_filtered_notch_pass)).real

plt.figure(figsize=(12, 2))

plt.subplot(231), plt.imshow(original_image, cmap='gray'), plt.title('Original Image')
plt.subplot(232), plt.imshow(image_filtered_notch_pass, cmap='gray'), plt.title('Filtered Image')

plt.show()
