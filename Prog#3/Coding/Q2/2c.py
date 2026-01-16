import numpy as np
import cv2
import matplotlib.pyplot as plt

def generate_image(size, square_size):
    # Create a size x size black image
    image = np.zeros((size, size), dtype=np.uint8)

    # Define the position of the square
    center_x, center_y = size // 2, size // 2

    # Draw a white square on the black image
    cv2.rectangle(image, (center_x - square_size // 2, center_y - square_size // 2),
                  (center_x + square_size // 2, center_y + square_size // 2), 255, thickness=-1)

    return image

def display_spectrum(magnitude_spectrum):
    # Display the magnitude spectrum without shifting
    plt.imshow(np.log(1 + magnitude_spectrum), cmap='gray')
    plt.title("Magnitude Spectrum")
    plt.show()

    # Shift the magnitude to the center of the frequency domain
    shifted_magnitude = np.fft.fftshift(magnitude_spectrum)

    # Display the shifted magnitude spectrum
    plt.imshow(np.log(1 + shifted_magnitude), cmap='gray')
    plt.title("Shifted Magnitude Spectrum")
    plt.show()

# (2.a) Generate a 512 x 512 image with a 128 x 128 square
image_a = generate_image(512, 128)

# Compute the DFT of the image
dft_a = np.fft.fft2(image_a)

# Compute the magnitude spectrum
magnitude_spectrum_a = np.abs(dft_a)

# Display the generated image
plt.imshow(image_a, cmap='gray')
plt.title("Generated Image (128x128 square)")
plt.show()

# Display the magnitude spectrum
display_spectrum(magnitude_spectrum_a)
