"""
pa5.py

CAP 5415 PA5: image segmentation with simple thresholding and Otsu thresholding.

For each of the three input images (converted to grayscale), the script computes
the intensity histogram, binarizes the image at three manually chosen thresholds
(picked by looking at the histogram), and binarizes it at the threshold found by
Otsu's method. Outputs, per image:
    <name>_histogram.png   histogram only (when no manual thresholds are set yet)
    <name>_results.png     original, histogram with all thresholds marked,
                           Otsu result and the three manual results

Functions: load_gray, compute_histogram, binarize, otsu_threshold,
save_histogram, plot_results, main.

Usage:
    python pa5.py
"""

import numpy as np
from PIL import Image
import matplotlib.pyplot as plt
import os

img_files = ["21077.jpg", "16077.jpg", "19021.jpg"]

# filled after looking at the histograms
MANUAL_THRESHOLDS = {
    "21077.jpg": [75, 170, 230],
    "16077.jpg": [80, 115, 225],
    "19021.jpg": [40, 70, 145],
}

def load_gray(filename):
    """
    Load an image as a grayscale intensity matrix.
    Parameters: filename (str): path to the image file.
    Returns: np.ndarray: 2D uint8 array, values 0 (black) to 255 (white).
    """
    return np.array(Image.open(filename).convert("L"), dtype=np.uint8)

def compute_histogram(I):
    """
    Count how many pixels have each intensity value.
    Parameters: I (np.ndarray): grayscale image (uint8).
    Returns: np.ndarray: 256 counts, histogram[v] = number of pixels with value v.
    """
    histogram = np.zeros(256, dtype=int)
    for row in I:
        for p_val in row: 
            histogram[p_val] += 1
    return histogram

def binarize(I, t):
    """
    Binarize an image with a single global threshold.
    Parameters: I (np.ndarray): grayscale image.
                t (int): threshold, 0 to 255.
    Returns: np.ndarray: boolean image, same shape as I.
    """
    return I > t

def otsu_threshold(hist):
    """
    Find the Otsu threshold of an image from its histogram.
    Parameters: hist (np.ndarray): 256-bin intensity histogram.
    Returns: int: Otsu threshold.
    """
    N = np.sum(hist)                #number of pixels
    p = hist / N                    # probability of each intensity 
    best_t, best_var = 0, 0
    i = np.arange(256)  

    for t in range(256):
        w0 = np.sum(p[:t + 1])      # weight of class 0 (dark, ≤ t)
        w1 = 1 - w0                 # weight of class 1 (bright, > t)
        if w0 == 0 or w1 == 0: continue
        mu0 = np.sum(i[:t + 1] * p[:t + 1]) / w0
        mu1 = np.sum(i[t + 1:] * p[t + 1:]) / w1
        sigma_B2 = w0 *w1 * np.square(mu0 - mu1)
        if sigma_B2 > best_var: 
            best_var = sigma_B2
            best_t = t
    return best_t

def save_histogram(name, hist):
    """
    Save the histogram of one image (used to choose the manual thresholds).
    Parameters: name (str): image name, used in the title and file name.
                hist (np.ndarray): 256-bin intensity histogram.
    """
    plt.figure(figsize=(8, 4))
    plt.bar(range(256), hist, width=1)     # one bar per intensity 0–255
    plt.xlabel("Intensity")
    plt.ylabel("Number of pixels")
    plt.title(f"{name}: histogram")
    plt.xlim(0, 255)
    plt.savefig(f"{name}_histogram.png")
    plt.close()
    return 0

def plot_results(name, I, hist, manual_ts, t_otsu):
    """
    Save the 2x3 results figure of one image.

    Top row: original image, histogram with the manual thresholds (orange,
    dashed) and the Otsu threshold (red), Otsu binarization.
    Bottom row: binarization at each of the three manual thresholds.

    Parameters: name (str): image name, used in the file name.
                I (np.ndarray): grayscale image.
                hist (np.ndarray): 256-bin intensity histogram.
                manual_ts (list of int): the three manual thresholds.
                t_otsu (int): Otsu threshold.
    """
    images = [I, binarize(I, t_otsu)] + [binarize(I, t) for t in manual_ts]
    titles = ["Original", f"Otsu (t = {t_otsu})"] + [f"t = {t}" for t in manual_ts]
    positions = [1, 3, 4, 5, 6]               # 2 is kept for the histogram

    plt.figure(figsize=(14, 7))
    for pos, img, title in zip(positions, images, titles):
        plt.subplot(2, 3, pos)
        plt.imshow(img, cmap="gray")
        plt.title(title)
        plt.axis("off")

    # position 2: histogram with the thresholds marked
    plt.subplot(2, 3, 2)
    plt.bar(range(256), hist, width=1)
    plt.axvline(t_otsu, color="red", linewidth=3, label=f"Otsu = {t_otsu}")
    for k, t in enumerate(manual_ts):
        plt.axvline(t, color="orange", linestyle="--", linewidth=1.5,
                    label="manual" if k == 0 else None)
    plt.legend()
    plt.title("Histogram + thresholds")
    plt.tight_layout()
    plt.xlim(0, 255)
    plt.savefig(f"{name}_results.png")
    plt.close()

def main():
    """
    Run the segmentation on each input image.

    For each image: load it in grayscale -> compute its histogram + Otsu
    threshold (printed). If manual thresholds are set in MANUAL_THRESHOLDS,
    save the full results figure; otherwise save only the histogram, so
    the thresholds can be chosen from it.
    """
    for img in img_files:
        # load image (grayscale -> values = 0 to 255)
        I = load_gray(img)
        name = os.path.splitext(img)[0]
        #  compute histogram
        histogram = compute_histogram(I)
        # get otsu threshold
        t_otsu = otsu_threshold(histogram)
        print(f"Filename: {img} - t_otsu = {t_otsu}")
        ts = MANUAL_THRESHOLDS[img]
        # if manual threshold were inputed, plot results
        if ts: 
            plot_results(name, I, histogram, ts, t_otsu)
        else:
            save_histogram(name, histogram)
    return 0

if __name__ == "__main__":
    main()