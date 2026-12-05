"""
Autoencoder.py

CAP 5415 PA3, Question 1: the two autoencoder models for MNIST (28x28, 1 channel).

    FCAutoencoder    fully connected encoder / decoder
    ConvAutoencoder  convolutional encoder / decoder

Both models store their two parts as self.encoder and self.decoder, so the
number of parameters of each part can be counted separately.
"""

import torch
import torch.nn as nn

class FCAutoencoder(nn.Module):
    """
    Fully connected autoencoder.

    Encoder: 784 -> 256 -> 128 (latent code of 128 values)
    Decoder: 128 -> 256 -> 784, reshaped back to a 1x28x28 image
    """

    def __init__(self):
        """Build the encoder and decoder layers."""
        super(FCAutoencoder, self).__init__()
        # Encoder: flattened image (784) -> 256 -> 128
        self.encoder = nn.Sequential(
            nn.Linear(28 * 28, 256),
            nn.ReLU(),
            nn.Linear(256, 128)
        )

        # Decoder: 128 -> 256 -> 784 pixels
        # Sigmoid keeps the output pixels in [0, 1], same range as the input
        self.decoder = nn.Sequential(
            nn.Linear(128, 256),
            nn.ReLU(),
            nn.Linear(256, 784),
            nn.Sigmoid()
        )

    def forward(self, X):
        """
        Encode and reconstruct a batch of images.

        Parameters:
            X (torch.Tensor): batch of images, shape (N, 1, 28, 28).

        Returns:
            torch.Tensor: reconstructed images, shape (N, 1, 28, 28).
        """
        # Flatten each image to 784 values (keep the batch dimension), then encode
        h = self.encoder(torch.flatten(X, 1))
        # Decode, then reshape the 784 values back to (N, 1, 28, 28) to match the input for the MSE loss
        return self.decoder(h).view(-1, 1, 28, 28)

class ConvAutoencoder(nn.Module):
    """
    Convolutional autoencoder.

    All convolutions use 3x3 kernels, stride 1 and padding 1, so they keep
    the height and width of the feature map.

    Encoder: 1x28x28 -> 16x14x14 -> 32x7x7 (each conv followed by 2x2 max-pooling)
    Decoder: 32x7x7 -> 16x14x14 -> 16x28x28 -> 1x28x28
             (the first two convs are followed by x2 bilinear upsampling)
    """

    def __init__(self):
        """Build the encoder and decoder layers."""
        super(ConvAutoencoder, self).__init__()
        # Encoder: conv -> ReLU -> max-pool, twice
        self.encoder = nn.Sequential(
            nn.Conv2d(1, 16, 3, stride=1, padding=1),    # 1x28x28 -> 16x28x28
            nn.ReLU(),
            nn.MaxPool2d(2),                             # -> 16x14x14
            nn.Conv2d(16, 32, 3, stride=1, padding=1),   # -> 32x14x14
            nn.ReLU(),
            nn.MaxPool2d(2)                              # -> 32x7x7
        )

        # Decoder: conv -> ReLU -> upsample, twice, then a final conv to 1 channel
        self.decoder = nn.Sequential(
            nn.Conv2d(32, 16, 3, stride=1, padding=1),   # 32x7x7 -> 16x7x7
            nn.ReLU(),
            nn.Upsample(scale_factor=2, mode="bilinear"), # -> 16x14x14 (interpolation, no parameters)
            nn.Conv2d(16, 16, 3, stride=1, padding=1),   # -> 16x14x14
            nn.ReLU(),
            nn.Upsample(scale_factor=2, mode="bilinear"), # -> 16x28x28
            nn.Conv2d(16, 1, 3, stride=1, padding=1)     # -> 1x28x28 (grayscale image)
        )

    def forward(self, X):
        """
        Encode and reconstruct a batch of images.

        Parameters:
            X (torch.Tensor): batch of images, shape (N, 1, 28, 28).

        Returns:
            torch.Tensor: reconstructed images, shape (N, 1, 28, 28).
        """
        # Encode to a 32x7x7 feature map
        h = self.encoder(X)
        # Decode back to a 1x28x28 image
        return self.decoder(h)