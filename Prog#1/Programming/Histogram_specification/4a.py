import numpy as np
import matplotlib.pyplot as plt

def histogram_equalization(image):
    hist, bins = np.histogram(image.flatten(), 256, [0,256])
    cdf = hist.cumsum()
    cdf_normalized = cdf * float(hist.max()) / cdf.max()
    equalized_image = (cdf_normalized[image] * 255).astype(np.uint8)
    return equalized_image.reshape(image.shape)

def histogram_specification(image, specified_histogram):
    hist, bins = np.histogram(image.flatten(), 256, [0,256])
    cdf = hist.cumsum()
    cdf_normalized = cdf * float(hist.max()) / cdf.max()
    
    specified_cdf = specified_histogram.cumsum()
    specified_cdf_normalized = specified_cdf * float(specified_histogram.max()) / specified_cdf.max()
    
    mapping = (np.interp(cdf_normalized, specified_cdf_normalized, range(256))).astype(np.uint8)
    specified_image = mapping[image]
    return specified_image.reshape(image.shape)

# Test images
test_image = np.array([[10, 20, 30, 40, 50],
                       [40, 20, 30, 30, 10],
                       [10, 20, 30, 50, 40],
                       [10, 40, 30, 50, 20],
                       [10, 10, 40, 30, 30]], dtype=np.uint8)

specified_image = np.array([[10, 10, 20, 30, 50],
                            [10, 10, 30, 40, 10],
                            [10, 20, 30, 10, 20],
                            [30, 30, 50, 40, 40],
                            [20, 40, 30, 20, 10]], dtype=np.uint8)

# calculate histogram equalization and specification
equalized_image = histogram_equalization(test_image)
specified_histogram = np.histogram(specified_image.flatten(), 256, [0,256])[0]
specified_image_equalized = histogram_specification(test_image, specified_histogram)

# Plotting
plt.figure(figsize=(10, 5))
plt.subplot(2, 3, 1)
plt.imshow(test_image, cmap='gray')
plt.title('Original Image')
plt.axis('off')

plt.subplot(2, 3, 3)
plt.imshow(equalized_image, cmap='gray')
plt.title('Histogram Equalized Image')
plt.axis('off')

plt.subplot(2, 3, 2)
plt.imshow(specified_image, cmap='gray')
plt.title('Specified Image')
plt.axis('off')

plt.subplot(2, 3, 4)
plt.hist(test_image.flatten(), bins=256, range=[0,256], color='blue', alpha=0.7)
plt.title('Original Image Histogram')

plt.subplot(2, 3, 6)
plt.hist(equalized_image.flatten(), bins=256, range=[0,256], color='green', alpha=0.7)
plt.title('Equalized Image Histogram')

plt.subplot(2, 3, 5)
plt.hist(specified_image.flatten(), bins=256, range=[0,256], color='red', alpha=0.7)
plt.title('Specified Image Histogram')

plt.tight_layout()
plt.show()
