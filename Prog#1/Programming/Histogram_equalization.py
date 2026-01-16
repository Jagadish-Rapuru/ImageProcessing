from PIL import Image
import numpy as np
import matplotlib.pyplot as plt

# histogram creation function 
def compute_histogram(image):
    histogram = np.zeros(256, dtype=int)
    for pixel_value in image.getdata():
        histogram[pixel_value] += 1
    return histogram

# histogram equalization function
def histogram_equalization(image):
    histogram = compute_histogram(image)
    cumulative_histogram = histogram.cumsum()
    # Calculate the normalization factor
    normalization_factor = (cumulative_histogram.max() - cumulative_histogram.min()) / 255
   # Apply histogram equalization without interpolation and reshape
    equalized_image = np.array(image)
    for i in range(equalized_image.shape[0]):
        for j in range(equalized_image.shape[1]):
            equalized_image[i, j] = int((cumulative_histogram[equalized_image[i, j]] - cumulative_histogram.min()) / normalization_factor)
    return Image.fromarray(equalized_image.astype(np.uint8))


# Reading the GIF images and test image
boat_gif = Image.open(r'C:\Users\rapur\OneDrive\Desktop\Images\boat.gif')
f16_gif = Image.open(r'C:\Users\rapur\OneDrive\Desktop\Images\f_16.gif')

# Test image
test_image = np.array([[1, 2, 3, 4, 5],
                      [6, 7, 8, 9, 10],
                      [11, 12, 13, 14, 15],
                      [16, 17, 18, 19, 20],
                      [21, 22, 23, 24, 25]])

# Compute histograms for the images
boat_histogram = compute_histogram(boat_gif)
f16_histogram = compute_histogram(f16_gif)
test_image_histogram = compute_histogram(Image.fromarray(test_image))

# Perform histogram equalization on GIF images and test image
equalized_boat_gif = histogram_equalization(boat_gif)
equalized_f16_gif = histogram_equalization(f16_gif)
equalized_test_image = histogram_equalization(Image.fromarray(test_image))

equalized_boat_histogram = compute_histogram(equalized_boat_gif)
equalized_f16_histogram = compute_histogram(equalized_f16_gif)
equalized_test_image_histogram = compute_histogram(equalized_test_image)


# Plotting original images, histograms, equalized images, and histograms
plt.figure(figsize=(15, 10))

# Original Boat GIF Image
plt.subplot(3, 4, 1)
plt.imshow(boat_gif, cmap='gray')
plt.title('Original Boat GIF')
plt.axis('off')

plt.subplot(3, 4, 3)
plt.plot(boat_histogram, color='black')
plt.title('Histogram')
plt.grid()

plt.subplot(3, 4, 2)
plt.imshow(equalized_boat_gif, cmap='gray')
plt.title('Equalized Boat GIF')
plt.axis('off')

plt.subplot(3, 4, 4)
plt.plot(equalized_boat_histogram, color='black')
plt.title('Equalized Histogram')
plt.grid()

# Original F16 GIF Image
plt.subplot(3, 4, 5)
plt.imshow(f16_gif, cmap='gray')
plt.title('Original F16 GIF')
plt.axis('off')

plt.subplot(3, 4, 7)
plt.plot(f16_histogram, color='black')
plt.title('Histogram')
plt.grid()

plt.subplot(3, 4, 6)
plt.imshow(equalized_f16_gif, cmap='gray')
plt.title('Equalized F16 GIF')
plt.axis('off')

plt.subplot(3, 4, 8)
plt.plot(equalized_f16_histogram, color='black')
plt.title('Equalized Histogram')
plt.grid()

# Original Test Image
plt.subplot(3, 4, 9)
plt.imshow(test_image, cmap='gray')
plt.title('Original Test Image')
plt.axis('off')

plt.subplot(3, 4, 10)
plt.plot(test_image_histogram, color='black')
plt.title('Histogram')
plt.grid()

plt.subplot(3, 4, 11)
plt.imshow(equalized_test_image, cmap='gray')
plt.title('Equalized Test Image')
plt.axis('off')

plt.subplot(3, 4, 12)
plt.plot(equalized_test_image_histogram, color='black')
plt.title('Equalized Histogram')
plt.grid()
plt.tight_layout()
plt.show()
