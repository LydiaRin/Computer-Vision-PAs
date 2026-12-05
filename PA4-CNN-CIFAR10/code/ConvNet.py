"""
ConvNet.py

CAP 5415 PA4: CNN classifiers for CIFAR-10 (32x32 RGB images, 10 classes),
extended from the PA2 ConvNet.

Two networks, selected with mode:
    mode 1: 3 conv layers  (one conv per block)
    mode 2: 9 conv layers  (three convs per block)
Both use the same channel widths (32 / 64 / 128), the same pooling and the
same two fully connected layers, so the only difference between them is the
number of conv layers.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

class ConvNet(nn.Module):
    """
    CNN for CIFAR-10 classification with two variants (mode 1 / mode 2).

    The network outputs raw class scores (10 values per image). No softmax
    layer is applied here: CrossEntropyLoss applies softmax internally.
    """

    def __init__(self, mode):
        """
        Build all layers and select the forward pass for the given mode.

        All conv layers use 3x3 kernels, stride 1 and padding 1;
        only the max-pool layers shrink the image
        (32 -> 16 -> 8 -> 4).

        Parameters:
            mode (int): 1 = 3 conv layers (model_1), 2 = 9 conv layers (model_2).
        """
        super(ConvNet, self).__init__()
        # Conv layers, grouped in 3 blocks (one block per pooling stage)
        # mode 1 uses only conv1_a, conv2_a, conv3_a; mode 2 uses all 9
        # Block 1: 32 kernels of 3x3, stride 1, same padding (3 -> 32 channels)
        self.conv1_a = nn.Conv2d(3, 32, 3, stride=1, padding=1)
        self.conv1_b = nn.Conv2d(32, 32, 3, stride=1, padding=1)
        self.conv1_c = nn.Conv2d(32, 32, 3, stride=1, padding=1)
        # Block 2: 64 kernels of 3x3, stride 1, same padding (32 -> 64 channels)
        self.conv2_a = nn.Conv2d(32, 64, 3, stride=1, padding=1)
        self.conv2_b = nn.Conv2d(64, 64, 3, stride=1, padding=1)
        self.conv2_c = nn.Conv2d(64, 64, 3, stride=1, padding=1)
        # Block 3: 128 kernels of 3x3, stride 1, same padding (64 -> 128 channels)
        self.conv3_a = nn.Conv2d(64, 128, 3, stride=1, padding=1)
        self.conv3_b = nn.Conv2d(128, 128, 3, stride=1, padding=1)
        self.conv3_c = nn.Conv2d(128, 128, 3, stride=1, padding=1)

        # 2x2 max pooling (stride 2), halves height and width after each block
        self.pool = nn.MaxPool2d(2)

        # Hidden FC layer (128 x 4 x 4 = 2048 -> 100) and output layer (100 -> 10 classes)
        self.fc = nn.Linear(2048, 100)
        self.fc_out = nn.Linear(100, 10)

        # Forward pass mode: fixes which network is used for the whole training/testing
        if mode == 1:
            self.forward = self.model_1
        elif mode == 2:
            self.forward = self.model_2
        else:
            print("Invalid mode ", mode, "selected. Select between 1-5")
            exit(0)

    # ======================================================================
    # Three convolutional layers + two fully connected layers, with ReLU.
    # Conv blocks (conv -> ReLU -> pool)
    def model_1(self, X):
        """
        Forward pass of network 1 (3 conv layers).

        [conv -> ReLU -> pool] x 3 -> flatten -> FC -> ReLU -> FC

        Parameters:
            X (torch.Tensor): batch of images, shape (N, 3, 32, 32).

        Returns:
            torch.Tensor: raw class scores, shape (N, 10).
        """
        # ======================================================================
        # Conv blocks (conv -> ReLU -> pool)
        X = self.pool(torch.relu(self.conv1_a(X)))   # -> (N, 32, 16, 16)
        X = self.pool(torch.relu(self.conv2_a(X)))   # -> (N, 64, 8, 8)
        X = self.pool(torch.relu(self.conv3_a(X)))   # -> (N, 128, 4, 4)

        # Flatten to [batch, 2048]
        X = torch.flatten(X, 1)
        # Hidden FC layer with ReLU
        X= torch.relu(self.fc(X))
        # Output FC layer: 10 raw class scores (softmax is applied by CrossEntropyLoss)
        return self.fc_out(X)

    # ======================================================================
    # Nine convolutional layers + two fully connected layers, with ReLU.
    # Conv blocks (conv -> ReLU -> conv -> ReLU -> conv -> ReLU -> pool)
    def model_2(self, X):
        """
        Forward pass of network 2 (9 conv layers).

        [conv -> ReLU -> conv -> ReLU -> conv -> ReLU -> pool] x 3
        -> flatten -> FC -> ReLU -> FC

        Same pooling, channel widths and FC layers as network 1; each block
        has 3 conv layers instead of 1.

        Parameters:
            X (torch.Tensor): batch of images, shape (N, 3, 32, 32).

        Returns:
            torch.Tensor: raw class scores, shape (N, 10).
        """
        # Block 1: conv1_a -> ReLU -> conv1_b -> ReLU -> conv1_c -> ReLU -> pool
        X = torch.relu(self.conv1_b(torch.relu(self.conv1_a(X))))
        X = self.pool(torch.relu(self.conv1_c(X)))   # -> (N, 32, 16, 16)
        # Block 2: conv2_a -> ReLU -> conv2_b -> ReLU -> conv2_c -> ReLU -> pool
        X = torch.relu(self.conv2_b(torch.relu(self.conv2_a(X))))
        X = self.pool(torch.relu(self.conv2_c(X)))   # -> (N, 64, 8, 8)
        # Block 3: conv3_a -> ReLU -> conv3_b -> ReLU -> conv3_c -> ReLU -> pool
        X = torch.relu(self.conv3_b(torch.relu(self.conv3_a(X))))
        X = self.pool(torch.relu(self.conv3_c(X)))   # -> (N, 128, 4, 4)

        # Flatten to [batch, 2048]
        X = torch.flatten(X, 1)
        # Hidden FC layer with ReLU
        X= torch.relu(self.fc(X))
        # Output FC layer: 10 raw class scores (softmax is applied by CrossEntropyLoss)
        return self.fc_out(X)