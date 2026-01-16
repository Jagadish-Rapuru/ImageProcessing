import numpy as np
import matplotlib.pyplot as plt
from PIL import Image

def importImage(imagePath):
    image = Image.open(imagePath).convert('L')  
    return np.array(image)

def histogram(image):
    hist = np.zeros(256)
    for pixel_value in image.flatten():
        hist[pixel_value] += 1
    return hist

def cumulative_histogram(hist):
    cumulative_hist = np.cumsum(hist)
    cumulative_hist_normalized = cumulative_hist / cumulative_hist[-1] * 255
    return cumulative_hist_normalized

def histogram_equalization(image):
    hist = histogram(image)
    cdf = cumulative_histogram(hist)
    equalized_image = (cdf[image] + 0.5).astype(np.uint8)  
    return equalized_image

def histogram_specification(image, specified_image):
    hist = histogram(image)
    cdf = cumulative_histogram(hist)
    
    specified_hist = histogram(specified_image)
    specified_cdf = cumulative_histogram(specified_hist)
    
    mapping = np.interp(cdf, specified_cdf, range(256))
    specified_image_equalized = (mapping[image] + 0.5).astype(np.uint8)  
    return specified_image_equalized

imagePath1 = 'C:/Users/rapur/OneDrive/Desktop/Images/boat.pgm'
originalImage = importImage(imagePath1)

imagePath2 = 'C:/Users/rapur/OneDrive/Desktop/Images/sf.pgm'
histSpecifiedImage = importImage(imagePath2)

# Histogram equalization
equalizedImage = histogram_equalization(originalImage)

# Histogram specification
specified_image_equalized = histogram_specification(originalImage, histSpecifiedImage)

plt.figure(figsize=(10, 5))
plt.subplot(2, 3, 1)
plt.imshow(originalImage, cmap='gray')
plt.title('Original Image')
plt.axis('off')

plt.subplot(2, 3, 3)
plt.imshow(equalizedImage, cmap='gray')
plt.title('Histogram Equalized Image')
plt.axis('off')

plt.subplot(2, 3, 2)
plt.imshow(histSpecifiedImage, cmap='gray')
plt.title('Specified Image')
plt.axis('off')

plt.subplot(2, 3, 4)
plt.hist(originalImage.flatten(), bins=256, range=[0,256], color='blue', alpha=0.7)
plt.title('Original Image Histogram')

plt.subplot(2, 3, 6)
plt.hist(equalizedImage.flatten(), bins=256, range=[0,256], color='green', alpha=0.7)
plt.title('Equalized Image Histogram')

plt.subplot(2, 3, 5)
plt.hist(specified_image_equalized.flatten(), bins=256, range=[0,256], color='red', alpha=0.7)
plt.title('Specified Image Histogram')

plt.tight_layout()
plt.show()



import numpy as np
import matplotlib.pyplot as plt
from PIL import Image

def importImage(imagePath):
    image = Image.open(imagePath).convert('L')  # Convert the image to grayscale
    return np.array(image)

def histogram(image):
    hist = np.zeros(256)
    for pixel_value in image.flatten():
        hist[pixel_value] += 1
    return hist

def cumulative_histogram(hist):
    cumulative_hist = np.cumsum(hist)
    cumulative_hist_normalized = cumulative_hist / cumulative_hist[-1] * 255
    return cumulative_hist_normalized

def histogram_equalization(image):
    hist = histogram(image)
    cdf = cumulative_histogram(hist)
    equalized_image = cdf[image].astype(np.uint8)  # Apply histogram equalization
    return equalized_image

def histogram_specification(image, specified_image):
    hist = histogram(image)
    cdf = cumulative_histogram(hist)
    
    specified_hist = histogram(specified_image)
    specified_cdf = cumulative_histogram(specified_hist)
    
    mapping = np.zeros(256)
    for i in range(256):
        mapping[i] = np.argmin(np.abs(cdf[i] - specified_cdf))
    
    specified_image_equalized = mapping[image].astype(np.uint8)  # Apply histogram specification
    return specified_image_equalized


imagePath1 = 'C:/Users/rapur/OneDrive/Desktop/Images/f_16.pgm'
originalImage = importImage(imagePath1)

imagePath2 = 'C:/Users/rapur/OneDrive/Desktop/Images/peppers.pgm'
histSpecifiedImage = importImage(imagePath2)

# perform Histogram equalization
equalizedImage = histogram_equalization(originalImage)

# perform Histogram specification
specified_image_equalized = histogram_specification(originalImage, histSpecifiedImage)

# Plotting the images 
plt.figure(figsize=(10, 5))
plt.subplot(2, 3, 1)
plt.imshow(originalImage, cmap='gray')
plt.title('Original Image')
plt.axis('off')

plt.subplot(2, 3, 3)
plt.imshow(equalizedImage, cmap='gray')
plt.title('Histogram Equalized Image')
plt.axis('off')

plt.subplot(2, 3, 2)
plt.imshow(histSpecifiedImage, cmap='gray')
plt.title('Specified Image')
plt.axis('off')

plt.subplot(2, 3, 4)
plt.hist(originalImage.flatten(), bins=256, range=[0,256], color='blue', alpha=0.7)
plt.title('Original Image Histogram')

plt.subplot(2, 3, 6)
plt.hist(equalizedImage.flatten(), bins=256, range=[0,256], color='green', alpha=0.7)
plt.title('Equalized Image Histogram')

plt.subplot(2, 3, 5)
plt.hist(specified_image_equalized.flatten(), bins=256, range=[0,256], color='red', alpha=0.7)
plt.title('Specified Image Histogram')

plt.tight_layout()
plt.show()
