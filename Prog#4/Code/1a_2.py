import numpy as np
import matplotlib.pyplot as plt
from FFT_Manual import *

image = plt.imread('/mnt/c/Masters/CS674/Images/boy_noisy.png')

kernel_7x7 = gaussian_kernel(7, 2)
kernel_15x15 = gaussian_kernel(15, 3)

filtered_image_7x7 = convolution(image, kernel_7x7)

filtered_image_15x15 = convolution(image, kernel_15x15)

plt.figure(figsize=(15, 5))

plt.subplot(1, 3, 1)
plt.imshow(image, cmap='gray')
plt.title('Original Image')
plt.axis('off')

plt.subplot(1, 3, 2)
plt.imshow(filtered_image_7x7, cmap='gray')
plt.title('Filtered Image (7x7 Kernel)')
plt.axis('off')

plt.subplot(1, 3, 3)
plt.imshow(filtered_image_15x15, cmap='gray')
plt.title('Filtered Image (15x15 Kernel)')
plt.axis('off')

plt.show()
