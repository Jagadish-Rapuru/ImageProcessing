from PIL import Image
import numpy as np
import matplotlib.pyplot as plt

# Lets start by opening the "lenna.pgm" and "peppers.pgm" images
lenna_pgm_image = Image.open(r'C:\Users\rapur\OneDrive\Desktop\Images\lenna.pgm')
peppers_pgm_image = Image.open(r'C:\Users\rapur\OneDrive\Desktop\Images\peppers.pgm')

def reduce_gray_levels(image, num_levels):
    # Once they are opened we can convert them into NumPy arrays
    img_array = np.array(image)
    
    # Next we need to calculate the quantization step so that we can reduce the number of levels in the images
    quantization_step = 256 // num_levels
    
    reduced_img_array = (img_array // quantization_step) * quantization_step
    
    # Create a new image from the reduced array
    reduced_image = Image.fromarray(reduced_img_array.astype(np.uint8))
    return reduced_image

# For both the "lenna" and "peppers" images we will be reducing levels to 128, 32 8 and 2.
lenna_reduced_128 = reduce_gray_levels(lenna_pgm_image, 128)
lenna_reduced_32 = reduce_gray_levels(lenna_pgm_image, 32)
lenna_reduced_8 = reduce_gray_levels(lenna_pgm_image, 8)
lenna_reduced_2 = reduce_gray_levels(lenna_pgm_image, 2)

peppers_reduced_128 = reduce_gray_levels(peppers_pgm_image, 128)
peppers_reduced_32 = reduce_gray_levels(peppers_pgm_image, 32)
peppers_reduced_8 = reduce_gray_levels(peppers_pgm_image, 8)
peppers_reduced_2 = reduce_gray_levels(peppers_pgm_image, 2)

# Finally we can display both the reduced images side, by side for comparison.
plt.figure(figsize=(20, 6))

# Display lenna images
plt.subplot(2, 5, 1), plt.imshow(lenna_pgm_image, cmap='gray'), plt.title('Original (L=256)')
plt.subplot(2, 5, 2), plt.imshow(lenna_reduced_128, cmap='gray'), plt.title('L=128')
plt.subplot(2, 5, 3), plt.imshow(lenna_reduced_32, cmap='gray'), plt.title('L=32')
plt.subplot(2, 5, 4), plt.imshow(lenna_reduced_8, cmap='gray'), plt.title('L=8')
plt.subplot(2, 5, 5), plt.imshow(lenna_reduced_2, cmap='gray'), plt.title('L=2')

# Display peppers images
plt.subplot(2, 5, 6), plt.imshow(peppers_pgm_image, cmap='gray'), plt.title('Original (L=256)')
plt.subplot(2, 5, 7), plt.imshow(peppers_reduced_128, cmap='gray'), plt.title('L=128')
plt.subplot(2, 5, 8), plt.imshow(peppers_reduced_32, cmap='gray'), plt.title('L=32')
plt.subplot(2, 5, 9), plt.imshow(peppers_reduced_8, cmap='gray'), plt.title('L=8')
plt.subplot(2, 5, 10), plt.imshow(peppers_reduced_2, cmap='gray'), plt.title('L=2')

plt.tight_layout()
plt.show()

