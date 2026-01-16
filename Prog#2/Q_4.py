import numpy as np
import cv2
import matplotlib.pyplot as plt

# Lets create a function that implements masking
def unsharp_masking_operation(image, k):
    blurred_image = cv2.GaussianBlur(image, (7,7), 0)
    mask = image - blurred_image
    sharpened_image = image + k * mask
    return sharpened_image

# We can define a function, for high boost filtering
def high_boost_filtering_operation(image, k):
    blurred_image = cv2.GaussianBlur(image, (7,7), 0)
    mask = image - blurred_image
    high_boosted_image = image + (k - 1) * mask
    return high_boosted_image

# We should load the lenna and f_16 images, as grayscale
lenna_capture = cv2.VideoCapture(r'C:\Users\rapur\OneDrive\Desktop\Images\lenna.gif')
f_16_capture = cv2.VideoCapture(r'C:\Users\rapur\OneDrive\Desktop\Images\f_16.gif')

# Next we need to read frames from the GIFs
success, lenna_frame = lenna_capture.read()
success, f_16_frame = f_16_capture.read()

# To ensure consistency lets convert all frames to grayscale
lenna = cv2.cvtColor(lenna_frame, cv2.COLOR_BGR2GRAY)
f_16 = cv2.cvtColor(f_16_frame, cv2.COLOR_BGR2GRAY)

# Lastly we will apply masking and high boost filtering to both images using k values.
lenna_unsharp_1 = unsharp_masking_operation(lenna, k=1)
lenna_high_boost_3 = high_boost_filtering_operation(lenna, k=3)
lenna_high_boost_5 = high_boost_filtering_operation(lenna, k=5)

f_16_unsharp_1 = unsharp_masking_operation(f_16, k=1)
f_16_high_boost_3 = high_boost_filtering_operation(f_16, k=3)
f_16_high_boost_5 = high_boost_filtering_operation(f_16, k=5)

plt.figure(figsize=(20, 10))

plt.subplot(2, 4, 1)
plot_image(lenna, 'Original Lenna')
plt.subplot(2, 4, 2)
plot_image(lenna_unsharp_1, 'Lenna unsharp masking (k=1)')
plt.subplot(2, 4, 3)
plot_image(lenna_high_boost_3, 'Lenna high-boost filtering (k=3)')
plt.subplot(2, 4, 4)
plot_image(lenna_high_boost_5, 'Lenna high-boost filtering (k=5)')

plt.subplot(2, 4, 5)
plot_image(f_16, 'Original Boat')
plt.subplot(2, 4, 6)
plot_image(f_16_unsharp_1, 'Boat unsharp masking (k=1)')
plt.subplot(2, 4, 7)
plot_image(f_16_high_boost_3, 'Boat high-boost filtering (k=3)')
plt.subplot(2, 4, 8)
plot_image(f_16_high_boost_5, 'Boat high-boost filtering (k=5)')

plt.tight_layout()

plt.show()
