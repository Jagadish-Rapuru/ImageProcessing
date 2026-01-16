import numpy as np
import cv2
import matplotlib.pyplot as plt

# Lets start by defining a function that can be used for median filtering
def median_filter_operation(image, kernel_size):
  padded_image = np.pad(image, kernel_size//2, mode='constant')
  output = np.zeros_like(image)
  for i in range(image.shape[0]):
    for j in range(image.shape[1]):
      window = padded_image[i:i+kernel_size, j:j+kernel_size]
      median = np.median(window)
      output[i,j] = median
  return output


# Next we will create another function to add salt and pepper noise to an image.
def salt_and_pepper(image, ratio):
  noisy_image = image.copy()
  num_pixels = int(ratio * image.size)
  row_indices = np.random.randint(0, image.shape[0], num_pixels)
  col_indices = np.random.randint(0, image.shape[1], num_pixels)
  noisy_image[row_indices, col_indices] = np.random.choice([0,255], num_pixels)
  return noisy_image

# We should also have a function to apply an averaging filter for comparision
def average_filter_operation(image, kernel_size):
  kernel = np.ones((kernel_size, kernel_size)) / (kernel_size**2)
  smoothed_image = cv2.filter2D(image, -1, kernel)
  return smoothed_image

# We will load the lenna and boat in grayscale.
lenna_capture = cv2.VideoCapture(r'C:\Users\rapur\OneDrive\Desktop\Images\lenna.gif')
boat_capture = cv2.VideoCapture(r'C:\Users\rapur\OneDrive\Desktop\Images\boat.gif')

# lets read frames from the GIFs.
success, lenna_frame = lenna_capture.read()
success, boat_frame = boat_capture.read()

# we will load the boat images in grayscale well.
lenna = cv2.cvtColor(lenna_frame, cv2.COLOR_BGR2GRAY)
boat = cv2.cvtColor(boat_frame, cv2.COLOR_BGR2GRAY)

# We will then introduce some corruption to the images by adding salt and pepper noise with ratios of 0.3 and 0.5
lenna_03 = salt_and_pepper(lenna, 0.3)
lenna_05 = salt_and_pepper(lenna, 0.5)
boat_03 = salt_and_pepper(boat, 0.3)
boat_05 = salt_and_pepper(boat, 0.5)

# Now it's time to apply filtering and averaging techniques to each of the corrupted images using kernel sizes of 7 and 15 respectively.
lenna_03_median_7 = median_filter_operation(lenna_03, 7)
lenna_03_median_15 = median_filter_operation(lenna_03, 15)
lenna_03_average_7 = average_filter_operation(lenna_03, 7)
lenna_03_average_15 = average_filter_operation(lenna_03, 15)

lenna_05_median_7 = median_filter_operation(lenna_05, 7)
lenna_05_median_15 = median_filter_operation(lenna_05, 15)
lenna_05_average_7 = average_filter_operation(lenna_05, 7)
lenna_05_average_15 = average_filter_operation(lenna_05, 15)

boat_03_median_7 = median_filter_operation(boat_03, 7)
boat_03_median_15 = median_filter_operation(boat_03, 15)
boat_03_average_7 = average_filter_operation(boat_03, 7)
boat_03_average_15 = average_filter_operation(boat_03, 15)

boat_05_median_7 = median_filter_operation(boat_05, 7)
boat_05_median_15 = median_filter_operation(boat_05, 15)
boat_05_average_7 = average_filter_operation(boat_05, 7)
boat_05_average_15 = average_filter_operation(boat_05, 15)

# Finally we can plot the resulting images.

plt.subplot(1, 2, 1)
plot_image(lenna, 'Original Lenna')
plt.subplot(1, 2, 2)
plot_image(boat, 'Original Boat')
plt.tight_layout()
plt.show()

plt.figure(figsize=(18, 6))
plt.subplot(1, 2, 1)
plot_image(lenna_03, 'Lenna with salt and pepper (0.3)')
plt.subplot(1, 2, 2)
plot_image(boat_03, 'Boat with salt and pepper (0.3)')
plt.tight_layout()
plt.show()

plt.figure(figsize=(18, 6))
plt.subplot(1, 2, 1)
plot_image(lenna_05, 'Lenna with salt and pepper (0.5)')
plt.subplot(1, 2, 2)
plot_image(boat_05, 'Boat with salt and pepper (0.5)')
plt.tight_layout()
plt.show()

plt.figure(figsize=(18, 6))
plt.subplot(1, 3, 1)
plot_image(lenna_03_median_7, 'Lenna Median Filtered (kernel size = 7 with noise ratio of 0.3 )')
plt.subplot(1, 3, 2)
plot_image(lenna_03_average_7, 'Lenna Average Filtered (kernel size = 7 with noise ratio of 0.3)')
plt.subplot(1, 3, 3)
plot_image(np.abs(lenna_03_median_7 - lenna_03_average_7), 'Difference (kernel size=7 with noise ratio of 0.3)')
plt.tight_layout()
plt.show()

plt.figure(figsize=(18, 6))
plt.subplot(1, 3, 1)
plot_image(lenna_03_median_15, 'Lenna Median Filtered (kernel size = 15 with noise ratio of 0.3)')
plt.subplot(1, 3, 2)
plot_image(lenna_03_average_15, 'Lenna Average Filtered (kernel size = 15 with noise ratio of 0.3 )')
plt.subplot(1, 3, 3)
plot_image(np.abs(lenna_03_median_15 - lenna_03_average_15), 'Difference (kernel size = 15 with noise ratio of 0.3)')
plt.tight_layout()
plt.show()

plt.figure(figsize=(18, 6))
plt.subplot(1, 3, 1)
plot_image(lenna_05_median_7, 'Lenna Median Filtered (kernel size = 7 with noise ratio of 0.5)')
plt.subplot(1, 3, 2)
plot_image(lenna_05_average_7, 'Lenna Average Filtered (kernel size = 7 with noise ratio of 0.5)')
plt.subplot(1, 3, 3)
plot_image(np.abs(lenna_05_median_7 - lenna_05_average_7), 'Difference (kernel size = 7 with noise ratio of 0.5 )')
plt.tight_layout()
plt.show()

plt.figure(figsize=(18, 6))
plt.subplot(1, 3, 1)
plot_image(lenna_05_median_15, 'Lenna Median Filtered (kernel size = 15 with noise ratio of 0.5)')
plt.subplot(1, 3, 2)
plot_image(lenna_05_average_15, 'Lenna Average Filtered (kernel size = 15 with noise ratio of 0.5)')
plt.subplot(1, 3, 3)
plot_image(np.abs(lenna_05_median_15 - lenna_05_average_15), 'Difference (kernel size = 15 with noise ratio of 0.5)')
plt.tight_layout()
plt.show()

plt.figure(figsize=(18, 6))
plt.subplot(1, 3, 1)
plot_image(boat_03_median_7, 'Boat Median Filtered (kernel size = 7 with noise ratio of 0.3)')
plt.subplot(1, 3, 2)
plot_image(boat_03_average_7, 'Boat Average Filtered (kernel size = 7 with noise ratio of 0.3)')
plt.subplot(1, 3, 3)
plot_image(np.abs(boat_03_median_7 - boat_03_average_7), 'Difference (kernel size = 7 with noise ratio of 0.3)')
plt.tight_layout()
plt.show()

plt.figure(figsize=(18, 6))
plt.subplot(1, 3, 1)
plot_image(boat_03_median_15, 'Boat Median Filtered (kernel size = 15 with noise ratio of 0.3)')
plt.subplot(1, 3, 2)
plot_image(boat_03_average_15, 'Boat Average Filtered (kernel size = 15 with noise ratio of 0.3)')
plt.subplot(1, 3, 3)
plot_image(np.abs(boat_03_median_15 - boat_03_average_15), 'Difference ( k= 5 with noise ratio of 0.3)')
plt.tight_layout()
plt.show()

plt.figure(figsize=(18, 6))
plt.subplot(1, 3, 1)
plot_image(boat_05_median_7, 'Boat Median Filtered (kernel size = 7 with noise ratio of 0.5 )')
plt.subplot(1, 3, 2)
plot_image(boat_05_average_7, 'Boat Average Filtered (kernel size = 7 with noise ratio of 0.5 )')
plt.subplot(1, 3, 3)
plot_image(np.abs(boat_05_median_7 - boat_05_average_7), 'Difference (kernel size = 7 with noise ratio of 0.5)')
plt.tight_layout()
plt.show()

plt.figure(figsize=(18, 6))
plt.subplot(1, 3, 1)
plot_image(boat_05_median_15, 'Boat Median Filtered (kernel size = 15 with noise ratio of 0.5)')
plt.subplot(1, 3, 2)
plot_image(boat_05_average_15, 'Boat Average Filtered (kernel size = 15 with noise ratio of 0.5)')
plt.subplot(1, 3, 3)
plot_image(np.abs(boat_05_median_15 - boat_05_average_15), 'Difference (kernel size = 15 with noise ratio of 0.5)')
plt.tight_layout()
plt.show()
