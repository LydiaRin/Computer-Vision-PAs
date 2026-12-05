"""
KNNClassifier.py

CAP 5415 PA3, Question 2: k-nearest neighbor classifier.

Uses the raw pixel values as features and the L2 (Euclidean) distance.
With k = 1 it is the plain nearest neighbor classifier, so both variations
of the assignment share this one implementation.
"""

import numpy as np

class KNNClassifier():
    """
    k-nearest neighbor classifier.

    fit stores the training data, and
    predict compares each test image to every stored training image.
    """

    def __init__(self, k):
        """
        Parameters:
            k (int): number of nearest neighbors used in the vote
        """
        self.k = k

    def fit(self, X_train, y_train):
        """
        Store the training data.

        Parameters:
            X_train (np.ndarray): training images, shape (N_train, 64).
            y_train (np.ndarray): training labels, shape (N_train,).
        """
        self.X_train = X_train
        self.y_train = y_train

    def predict(self, X):
        """
        Predict a label for each image in X.

        For each image: compute the L2 distance to every training image,
        take the k nearest, and predict the most common label among them.
        On a tie, np.bincount(...).argmax() picks the smallest label.

        Parameters:
            X (np.ndarray): images to classify, shape (N, 64).

        Returns:
            np.ndarray: predicted labels, shape (N,).
        """
        pred = []
        for x in X:
            # L2 distance from x to every training image
            distances = np.linalg.norm(self.X_train - x, axis=1)
            # Indices of the k closest training images
            idx = np.argsort(distances)[:self.k]
            # Labels of those k neighbors
            labels = self.y_train[idx]
            # Majority vote: count each label, keep the most frequent one
            label = np.bincount(labels).argmax()
            pred.append(label)
        return np.array(pred)