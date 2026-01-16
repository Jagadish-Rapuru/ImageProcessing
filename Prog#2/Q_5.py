import cv2
import numpy as np
import matplotlib.pyplot as plt

# Load the images
lenna = cv2.imread("lenna.jpg", cv2.IMREAD_GRAYSCALE)
sf = cv2.imread("sf.jpg", cv2.IMREAD_GRAYSCALE)

# Define Prewitt and Sobel operators
prewitt_x = np.array([[-1, -1, -1], [0, 0, 0], [1, 1, 1]])
prewitt_y = np.array([[-1, 0, 1], [-1, 0, 1], [-1, 0, 1]])

sobel_x = np.array([[-1, -2, -1], [0, 0, 0], [1, 2, 1]])
sobel_y = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]])

# Apply Prewitt and Sobel operators to calculate gradient magnitude and partial derivatives
lenna_prewitt_x = cv2.filter2D(lenna, -1, prewitt_x)
lenna_prewitt_y = cv2.filter2D(lenna, -1, prewitt_y)
lenna_sobel_x = cv2.filter2D(lenna, -1, sobel_x)
lenna_sobel_y = cv2.filter2D(lenna, -1, sobel_y)

sf_prewitt_x = cv2.filter2D(sf, -1, prewitt_x)
sf_prewitt_y = cv2.filter2D(sf, -1, prewitt_y)
sf_sobel_x = cv2.filter2D(sf, -1, sobel_x)
sf_sobel_y = cv2.filter2D(sf, -1, sobel_y)

# Calculate gradient magnitude
lenna_gradient_magnitude = np.sqrt(lenna_sobel_x**2 + lenna_sobel_y**2)
sf_gradient_magnitude = np.sqrt(sf_sobel_x**2 + sf_sobel_y**2)

# Laplacian operator
laplacian = np.array([[0, 1, 0], [1, 4, 1], [0, 1, 0]])
lenna_laplacian = cv2.filter2D(lenna, -1, laplacian)
sf_laplacian = cv2.filter2D(sf, -1, laplacian)

# Display and compare the results
plt.figure(figsize=(15, 10))
plt.subplot(3, 3, 1), plt.imshow(lenna, cmap='gray'), plt.title('Original Lenna')
plt.subplot(3, 3, 2), plt.imshow(lenna_prewitt_x, cmap='gray'), plt.title('Prewitt X')
plt.subplot(3, 3, 3), plt.imshow(lenna_prewitt_y, cmap='gray'), plt.title('Prewitt Y')
plt.subplot(3, 3, 4), plt.imshow(lenna_sobel_x, cmap='gray'), plt.title('Sobel X')
plt.subplot(3, 3, 5), plt.imshow(lenna_sobel_y, cmap='gray'), plt.title('Sobel Y')
plt.subplot(3, 3, 6), plt.imshow(lenna_gradient_magnitude, cmap='gray'), plt.title('Gradient Magnitude')
plt.subplot(3, 3, 7), plt.imshow(lenna_laplacian, cmap='gray'), plt.title('Laplacian')

# Repeat the same process for the "sf" image
plt.figure(figsize=(15, 10))
plt.subplot(3, 3, 1), plt.imshow(sf, cmap='gray'), plt.title('Original SF')
plt.subplot(3, 3, 2), plt.imshow(sf_prewitt_x, cmap='gray'), plt.title('Prewitt X')
plt.subplot(3, 3, 3), plt.imshow(sf_prewitt_y, cmap='gray'), plt.title('Prewitt Y')
plt.subplot(3, 3, 4), plt.imshow(sf_sobel_x, cmap='gray'), plt.title('Sobel X')
plt.subplot(3, 3, 5), plt.imshow(sf_sobel_y, cmap='gray'), plt.title('Sobel Y')
plt.subplot(3, 3, 6), plt.imshow(sf_gradient_magnitude, cmap='gray'), plt.title('Gradient Magnitude')
plt.subplot(3, 3, 7), plt.imshow(sf_laplacian, cmap='gray'), plt.title('Laplacian')

plt.show()
