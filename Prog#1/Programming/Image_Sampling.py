from PIL import Image
import numpy as np
import matplotlib.pyplot as plt

# Define the subsampling and resizing factors
factors = [2, 4, 8]

# Reading the GIF images
boat_gif = Image.open(r'C:\Users\rapur\OneDrive\Desktop\Images\lenna.gif')
f16_gif_image = Image.open(r'C:\Users\rapur\OneDrive\Desktop\Images\peppers.gif')

# Converting GIF images to arrays
lenna_array = np.array(boat_gif)
peppers_array = np.array(f16_gif_image)

# Defining the images and their corresponding numpy arrays
images = [("lenna", lenna_array), ("peppers", peppers_array)]

# Nearest neighbor interpolation function definition
def nearest_neighbor_interpolation(img, x, y):
    x_rounded, y_rounded = int(round(x)), int(round(y))
    x_rounded = min(max(x_rounded, 0), img.shape[1] - 1)
    y_rounded = min(max(y_rounded, 0), img.shape[0] - 1)
    return img[y_rounded, x_rounded]

# Iterating through the images
for image_name, img_array in images:
   # Retrieving the size of the image
    original_size = img_array.shape[:2]
    # Plotting the images in a row, for comparison
    plt.figure(figsize=(15, 5))
    # Plotting the image on subplot
    plt.subplot(1, len(factors) + 1, 1)
    plt.imshow(img_array, cmap='gray')  
    plt.title("Original: " + image_name)
    plt.axis("off")
    
    # Iterating through the factors
    for i, factor in enumerate(factors):
        
        sub_img_array = img_array[::factor, ::factor]
        
        resize_img_array = np.empty(original_size, dtype=np.uint8)
        
        # Use neighbor interpolation to resize the subsampled image to its original size
        
        for y in range(original_size[0]):
            for x in range(original_size[1]):
                resize_img_array[y, x] = nearest_neighbor_interpolation(sub_img_array, x / factor, y / factor)
                
        # Display the resized image
        plt.subplot(1, len(factors) + 1, i + 2)
        plt.imshow(resize_img_array, cmap='gray') 
        plt.title("Factor " + str(factor))
        plt.axis("off")
        
    # Show all the plots
    plt.show()
