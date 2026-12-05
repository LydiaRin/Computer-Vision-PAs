import numpy as np
from PIL import Image
import matplotlib.pyplot as plt
from scipy import ndimage
import os

def get_gaussian_values(x, sigma):
    """
    Evaluate the 1D Gaussian function at position x:
        g(x) = (1 / sqrt(2*pi*sigma^2)) * exp(-x^2 / (2*sigma^2))

    Parameters:
        x (int): position relative to the kernel center.
        sigma (int or float): standard deviation of the Gaussian.

    Returns:
        float: value of the Gaussian at x.
    """

    v = np.exp((-0.5) * ((x**2)/(sigma**2)))

    c = 1 / (np.sqrt(2 * np.pi * sigma**2))

    output = c * v
    return output

def get_gaussian_kernel(size, sigma):
    """
    Build a 1D Gaussian kernel centered at 0. 

    Parameters:
        size (int): Gaussian kernel size
        sigma (int or float): standard deviation of the Gaussian.

    Returns:
        np.ndarray: normalized Gaussian kernel
    """
    kernel = []
    
    for i in range(-1 * (size // 2), (size // 2) + 1):
        val = get_gaussian_values(i, sigma)
        kernel.append(val)

    kernel = np.array(kernel)
    return kernel / np.sum(kernel)

def conv_1d(x, kernel):
    """
    Convolve a 1D signal with a 1D kernel.
    The signal is zero padded on both sides and the kernel is flipped.

    Parameters:
        x (np.ndarray): image vector 1xm (one row of image).
        kernel (np.ndarray): 1D kernel 1xn (Gaussian or derivative of Gaussian).

    Returns:
        np.ndarray: convolved vector 1xm.
    """

    y = []

    pad = len(kernel) // 2
    x = np.pad(x, (pad, pad), mode="constant")
    for i in range(len(x) - len(kernel) + 1):
        val = 0
        for j in range(len(kernel)):
            val += x[i + j] * kernel[-j - 1 ]
        y.append(val)
    
    return np.array(y)

def conv_x(img, kernel):
    """
    Convolve every row of an image with a 1D kernel (convolution along x).
    Calls conv_1d on each row. 

    Parameters:
        img (np.ndarray): grayscale image matrix.
        kernel (np.ndarray): 1D kernel (Gaussian or derivative of Gaussian).

    Returns:
        np.ndarray: convolved image, same shape as img.
    """
    result = []

    for i in range(img.shape[0]):
        result.append(conv_1d(img[i, :], kernel))

    return np.array(result)

def get_gaussian_1der_values(x, sigma):
    """
    Evaluate the 1D derivative Gaussian function at position x:
        g'(x) = g(x) * ((-1) x / sigma^2)

    Parameters:
        x (int): position relative to the kernel center.
        sigma (int or float): standard deviation of the Gaussian.

    Returns:
        float: value of the Gaussian's first derivative at x.
    """
    v = get_gaussian_values(x, sigma)
    
    c =  (-1 * x ) / (sigma**2)

    output = v * c

    return output

def get_gaussian_1der_kernel(size, sigma):
    """
    Build a 1D derivative Gaussian kernel centered at 0. 

    Parameters:
        size (int): Gaussian kernel size
        sigma (int or float): standard deviation of the Gaussian.

    Returns:
        np.ndarray: Gaussian's first derivative kernel
    """
    kernel = []
    
    for i in range(-1 * (size // 2), (size // 2) + 1):
        val = get_gaussian_1der_values(i, sigma)
        kernel.append(val)

    return np.array(kernel)

def non_max_suppression(M, theta):
    """
    Thin edges with non-maximum suppression.

    Each pixel's gradient angle is rounded to 0, 45, 90, or 135 degrees.
    The pixel is kept only if its magnitude is >= both neighbors along
    that direction; otherwise it is set to 0.

    Parameters:
        M (np.ndarray): gradient magnitude of each pixel.
        theta (np.ndarray): gradient angle of each pixel.

    Returns:
        np.ndarray: magnitude matrix after non-max suppression.
    """
    angle = np.degrees(theta) % 180
    angle_q = (np.round(angle / 45) % 4) * 45

    M_nms = np.zeros(M.shape)

    offsets = {0: (0, 1), 45: (1, 1), 90: (1, 0), 135: (1, -1)}

    for i in range(1, M.shape[0] - 1):
        for j in range(1, M.shape[1] - 1):
            di, dj = offsets[angle_q[i, j]]
            if(M[i + di, j + dj] <= M[i, j] and M[i - di, j - dj] <= M[i, j]):
                M_nms[i,j] = M[i, j]
    return M_nms

def hys_thresholding(M_nms, low_ratio, high_ratio):

    """
    Hysteresis thresholding to produce the final edge map.

    Pixels >= high threshold are strong edges. Pixels between low and
    high are kept only if connected to a strong edge.

    Parameters:
        M_nms (np.ndarray): gradient magnitude after non-max suppression.
        low_ratio (float): low threshold, as a fraction of max magnitude.
        high_ratio (float): high threshold, as a fraction of max magnitude.

    Returns:
        np.ndarray: boolean edge map (True = edge).
    """
    high = high_ratio * M_nms.max()
    low = low_ratio * M_nms.max()

    mask = M_nms >= low
    labels, num_labels = ndimage.label(mask, structure=np.ones((3, 3)))
    strong = M_nms >= high
    strong_labels = np.unique(labels[strong])

    return np.isin(labels, strong_labels)

def canny(I, sigma, low_ratio=0.1, high_ratio=0.2):
    """
    Run the full Canny edge detection pipeline on a grayscale image.

    Steps: Gaussian smoothing along x and y, convolution with the
    derivative of Gaussian, gradient magnitude and direction,
    non-max suppression, and hysteresis thresholding.

    Parameters:
        I (np.ndarray): grayscale image as a float matrix.
        sigma (int or float): standard deviation of the Gaussian.
        low_ratio (float): low hysteresis threshold, as a fraction of max magnitude.
        high_ratio (float): high hysteresis threshold, as a fraction of max magnitude.

    Returns:
        tuple of np.ndarray: (Ix, Iy, Ix_prime, Iy_prime, M, M_nms, edges)
            smoothed images, derivative images, magnitude,
            magnitude after non-max suppression, and final edge map.
    """

    size = 2 * int(np.ceil(3 * sigma)) + 1

    # Gaussian mask
    G = get_gaussian_kernel(size, sigma)

    # Gaussian 1 derivative masks (Gy is the same mask as Gx, applied along y)
    Gx = get_gaussian_1der_kernel(size, sigma)
    Gy = Gx

    # x direction: smooth with G, then apply derivative mask Gx
    Ix = conv_x(I, G)
    Ix_prime = conv_x(Ix, Gx)

    # transpose I (so Gy can be applied along y using conv_x)
    I_t = np.transpose(I)

    Iy_t = conv_x(I_t, G)
    Iy_prime_t = conv_x(Iy_t, Gy)

    # transpose back
    Iy = np.transpose(Iy_t)
    Iy_prime = np.transpose(Iy_prime_t)

    # gradient magnitude and direction
    M = np.sqrt(Ix_prime**2 + Iy_prime**2)
    theta = np.arctan2(Iy_prime, Ix_prime)

    # non-max suppression
    M_nms = non_max_suppression(M, theta)

    # hysteresis thresholds
    edges = hys_thresholding(M_nms, low_ratio, high_ratio)
    
    return Ix, Iy, Ix_prime, Iy_prime, M, M_nms, edges


def main():
    """
    Run Canny edge detection on three BSDS300 training images with
    three sigma values.

    For each image and sigma, saves a 2x3 figure of the intermediate
    results. For each image, saves and shows a 1x3 figure comparing
    the final edges for each sigma.

    Best sigma: 2. It gives the best trade-off between suppressing
    noise (sigma = 1 keeps many noisy edges) and keeping important
    edges (sigma = 3 breaks edges apart and loses detail).
    """
    img_files = ["21077.jpg", "16077.jpg", "19021.jpg"]
    sigmas = [1, 2, 3]

    SHOW_PLT = True

    for filename in img_files:
        # load image as a grayscale float matrix I
        name = os.path.splitext(filename)[0]
        I = np.array(Image.open(filename).convert("L"), dtype=float)
        edges_per_sigma = []

        for sigma in sigmas:
            Ix, Iy, Ix_prime, Iy_prime, M, M_nms, edges = canny(I, sigma)
            edges_per_sigma.append(edges)

            # 2x3 grid with intermediate results
            results = [Ix, Iy, Ix_prime, Iy_prime, M, M_nms]
            titles = ["(a)", "(b)", "(c)", "(d)", "(e)", "(f)"]

            plt.figure(figsize=(12, 7))
            for k in range(6):
                plt.subplot(2, 3, k + 1)
                plt.imshow(results[k], cmap="gray")
                plt.title(titles[k])
                plt.axis("off")

            plt.figtext(0.3, 0.02, f"Intermediate and final result for edge detection (sigma = {sigma})")
            plt.tight_layout()
            plt.savefig(f"{name}_sigma{sigma}.png")

        # 1x3 grid comparing the final edges for each sigma
        plt.figure(figsize=(12, 4))
        for i in range(len(sigmas)):
            plt.subplot(1, 3, i + 1)
            plt.imshow(edges_per_sigma[i], cmap="gray")
            plt.title(f"sigma = {sigmas[i]}")
            plt.axis("off")

        plt.figtext(0.4, 0.03, f"{name}: Edges by Sigma value")
        plt.tight_layout()
        plt.savefig(f"{name}_Edges_by_Sigma.png")
        if(SHOW_PLT):
            plt.show()
        plt.close()
        SHOW_PLT = False


if __name__ == "__main__":
    main()