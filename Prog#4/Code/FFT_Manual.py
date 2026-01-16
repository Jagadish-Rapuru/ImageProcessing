import numpy as np
import matplotlib.pyplot as plt
import cmath 


def manual_fftshift(x):
    rows, cols = x.shape
    mid_row = rows // 2
    mid_col = cols // 2
    x[:mid_row, :mid_col], x[mid_row:, mid_col:] = x[mid_row:, mid_col:].copy(), x[:mid_row, :mid_col].copy()
    x[:mid_row, mid_col:], x[mid_row:, :mid_col] = x[mid_row:, :mid_col].copy(), x[:mid_row, mid_col:].copy()
    return x


def manual_ifftshift(x, axes=None):
    shape = x.shape
    ndim = x.ndim
    if axes is None:
        axes = range(ndim)   
    order = range(-1, -ndim - 1, -1)  
    for k, n in zip(axes, order):
        shift = shape[k] // 2
        x = np.roll(x, shift, axis=k)   
    return x

def fft_1D(x):
    x = [complex(a) for a in x]
    N = len(x)
    if N == 1:
        return x
    x_even = fft_1D(x[0::2])
    x_odd = fft_1D(x[1::2])
    w = [cmath.exp(-2j * cmath.pi * k / N) for k in range(N)]  
    y = [0] * N
    for k in range(N // 2):
        y[k] = x_even[k] + w[k] * x_odd[k]
        y[k + N // 2] = x_even[k] - w[k] * x_odd[k]
    return y


def fft_2D(image):
    image = np.array([[complex(a) for a in row] for row in image])  
    rows, cols = image.shape
    image = np.array([fft_1D(row) for row in image])
    image = image.T
    image = np.array([fft_1D(col) for col in image])
    image = image.T
    return image

def ifft_1D(x):
    x = [complex(a) for a in x]
    N = len(x)
    if N == 1:
        return x
    x_even = ifft_1D(x[0::2])
    x_odd = ifft_1D(x[1::2])
    w = [cmath.exp(2j * cmath.pi * k / N) for k in range(N)] 
    y = [0] * N
    for k in range(N // 2):
        y[k] = x_even[k] + w[k] * x_odd[k]
        y[k + N // 2] = x_even[k] - w[k] * x_odd[k]
    return [a / N for a in y]

def ifft_2D(image):
    image = np.array([[complex(a) for a in row] for row in image])  
    rows, cols = image.shape
    image = np.array([ifft_1D(row) for row in image])
    image = image.T
    image = np.array([ifft_1D(col) for col in image])
    image = image.T
    return image


def gaussian_kernel(size, sigma=1):
    kernel_1d = np.linspace(-(size // 2), size // 2, size)
    kernel_1d = np.exp(-kernel_1d**2 / (2 * sigma**2))
    kernel_1d /= kernel_1d.sum()
    kernel_2d = np.outer(kernel_1d, kernel_1d)
    return kernel_2d


def convolution(image, kernel):
    image_h, image_w = image.shape[:2]
    kernel_h, kernel_w = kernel.shape[:2]
    output = np.zeros_like(image)
    pad_h = kernel_h // 2
    pad_w = kernel_w // 2
    padded_image = np.zeros((image_h + pad_h * 2, image_w + pad_w * 2))
    padded_image[pad_h:-pad_h, pad_w:-pad_w] = image
    for i in range(image_h):
        for j in range(image_w):
            sub_image = padded_image[i:i + kernel_h, j:j + kernel_w]
            output[i, j] = (sub_image * kernel).sum()
    return output

def magnitude(image):
    return np.sqrt(image.real**2 + image.imag**2)