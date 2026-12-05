"""
evaluate_KNN.py

CAP 5415 PA3, Question 2: Nearest neighbor classification on the sklearn
digits dataset (1,797 images, 8x8, 1 channel, 10 classes).

Splits the dataset into 500 test images (50 random images per class) and
1,297 training images, then classifies the test images with a k-nearest
neighbor classifier (pixels as features, L2 distance) for k = 1, 3, 5, 7
and prints the accuracy of each. k = 1 is the plain nearest neighbor
classifier.

Usage:
    python evaluate_KNN.py
"""

import numpy as np
from sklearn.datasets import load_digits
from KNNClassifier import KNNClassifier

# ---- Experiment settings ----
K_VALUES = [1, 3, 5, 7]   # k = 1 is nearest neighbor, 3 / 5 / 7 are k-NN
TEST_PER_CLASS = 50       # 50 test images per digit -> 500 test images
SEED = 0                  # fixes the random split so results are reproducible


def split_data(X, y, test_per_class, seed):
    """
    Randomly split the dataset into training and test sets, with the same
    number of test images for each class.

    Parameters:
        X (np.ndarray): all images, shape (N, 64).
        y (np.ndarray): all labels, shape (N,).
        test_per_class (int): number of test images to pick for each digit.
        seed (int): random seed, so the split is the same on every run.

    Returns:
        tuple of np.ndarray: (X_train, y_train, X_test, y_test)
    """
    # Random generator with a fixed seed
    rng = np.random.default_rng(seed)
    test_idx = []
    for d in range(10):
        # Positions of all images of digit d
        positions = np.where(y == d)[0]
        # Pick test_per_class of them at random, without picking the same image twice
        chosen = rng.choice(positions, test_per_class, replace=False)
        # Add them one by one to the test indices (flat list)
        test_idx.extend(chosen)

    test_idx = np.array(test_idx)
    # Training set = every position that is not in the test set
    train_idx = np.setdiff1d(np.arange(len(y)), test_idx)
    return X[train_idx], y[train_idx], X[test_idx], y[test_idx]


def main():
    """
    Load the digits dataset, split it, and print the test accuracy of the
    k-nearest neighbor classifier for each k in K_VALUES.
    """
    # Load the dataset
    digits = load_digits()
    X = digits.data             # (1797, 64): each 8x8 image flattened to 64 pixels
    y = digits.target           # (1797,): the digit label of each image, 0–9

    # 500 test images (50 per class), 1297 training images
    X_train, y_train, X_test, y_test = split_data(X, y, TEST_PER_CLASS, SEED)

    # Evaluate each value of k on the same split
    for k in K_VALUES:
        knn = KNNClassifier(k)
        # Store the training data
        knn.fit(X_train, y_train)
        # Predict a label for every test image
        pred = knn.predict(X_test)
        acc = np.mean(y_test == pred)
        print('\nk = {} : accuracy = {}%'.format(k, acc * 100))

if __name__ == '__main__':
    main()