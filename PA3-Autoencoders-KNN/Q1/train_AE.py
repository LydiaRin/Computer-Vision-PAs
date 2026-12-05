"""
train_AE.py

CAP 5415 PA3, Question 1: Autoencoders on MNIST.

Trains two autoencoders, one fully connected and one convolutional, to
reconstruct MNIST digits (28x28, 1 channel). Each model is trained for
EPOCHS epochs with MSE loss and the Adam optimizer. After training, the
script prints the number of parameters in the encoder and the decoder,
and saves a figure of 20 test images (2 per digit) next to their
reconstructions.

Usage:
    python train_AE.py
"""

from __future__ import print_function
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from Autoencoder import FCAutoencoder, ConvAutoencoder 
import numpy as np
import matplotlib.pyplot as plt

# ---- Training settings (same for both models) ----
EPOCHS = 10         # number of passes over the training set
BATCH_SIZE = 128    # images per batch
LR = 1e-3           # learning rate for Adam

def train(model, device, train_loader, optimizer, criterion, epoch):
    '''
    Trains the model for an epoch and optimizes it.
    model: The model to train. Should already be in correct device.
    device: 'cuda' or 'cpu'.
    train_loader: dataloader for training samples.
    optimizer: optimizer to use for model parameter updates.
    criterion: used to compute loss for original and reconstructed image
    epoch: Current epoch to train for.

    The labels are not used: the target of the autoencoder is the input
    image itself.

    Returns:
        float: average training loss over all batches of the epoch.
    '''
    
    # Set model to train mode before each epoch
    model.train()
    
    # Empty list to store losses 
    losses = []
    
    # Iterate over entire training samples (1 epoch)
    for _, batch_sample in enumerate(train_loader):
        # Get images, labels are ignored
        data, _ = batch_sample
        data = data.to(device)

        optimizer.zero_grad()
        
        # Predict
        output = model(data)
        
        # Compute MSE loss between reconstructed and original image
        loss = criterion(output, data)
        
        # Computes gradient based on final loss
        loss.backward()
        
        # Store loss
        losses.append(loss.item())
        
        # Optimize model parameters based on learning rate and gradient 
        optimizer.step()
        
    # Average loss over all batches of this epoch
    train_loss = float(np.mean(losses))
    print('\nEpoch {}: \nTrain set - Average loss = {:.4f}'.format(epoch, train_loss))
    return train_loss
    

def test(model, device, test_loader, criterion):
    '''
    Tests the model on the test set (no parameter updates).
    model: The model to evaluate. Should already be in correct device.
    device: 'cuda' or 'cpu'.
    test_loader: dataloader for test samples.
    criterion: used to compute loss for original and reconstructed image

    Returns:
        float: average test loss over all batches.
    '''
    
    # Set model to eval mode to notify all layers.
    model.eval()
        
    # Store loss
    losses = []
    
    # Set torch.no_grad() to disable gradient computation and backpropagation
    with torch.no_grad():
        for _, sample in enumerate(test_loader):
            # Get images, labels are ignored
            data, _ = sample
            data = data.to(device)
            
            # Predict
            output = model(data)

            # MSE between reconstructed and original image, pixel by pixel
            loss = criterion(output, data)
            
            # Append loss to overall test loss
            losses.append(loss.item())


    # Average loss over all test batches
    test_loss = float(np.mean(losses))
    print('Test set - Average loss = {:.4f}'.format(test_loss))
    return test_loss




def save_reconstructions(model, device, images, name):
    """
    Reconstruct a fixed set of test images and save them next to the originals.

    The figure is a 10x4 grid: one row per digit (0-9), with the columns
    original 1, reconstruction 1, original 2, reconstruction 2.

    Parameters:
        model: trained autoencoder. Should already be in correct device.
        device: 'cuda' or 'cpu'.
        images (torch.Tensor): 20 test images, shape (20, 1, 28, 28),
            ordered 2 per digit (two 0s, two 1s, ..., two 9s).
        name (str): model name, used in the figure title and the file name
            (<name>_reconstructions.png).
    """
    # Eval mode and no gradients
    model.eval()
    with torch.no_grad():
        recon = model(images.to(device))  # forward pass -> 20 reconstructed images
    # Move back to CPU for matplotlib
    recon = recon.cpu()

    # Reconstructions on the same scale as the originals
    recon = recon.clamp(0, 1)

    # Grid: 10 rows (one per digit) x 4 columns
    plt.figure(figsize=(4, 10))
    for k in range(20):
        # images are ordered 2 per digit
        row = k // 2
        col = (k % 2) * 2

        # original
        plt.subplot(10, 4, row * 4 + col + 1)
        plt.imshow(images[k][0], cmap="gray")
        plt.axis("off")
        if row == 0:
            plt.title("original", fontsize=8)

        # reconstruction
        plt.subplot(10, 4, row * 4 + col + 2)
        plt.imshow(recon[k][0], cmap="gray")
        plt.axis("off")
        if row == 0:
            plt.title("reconstruction", fontsize=8)

    # Title and save (one file per model)
    plt.suptitle(f"{name}")
    plt.tight_layout()
    plt.savefig(f"{name}_reconstructions.png")
    plt.close()


def main():
    """
    Train and evaluate the fully connected and convolutional autoencoders
    on MNIST.

    For each model: trains for EPOCHS epochs with MSE loss and the Adam
    optimizer (lr = LR), printing the train and test loss after each epoch.
    Then prints the number of parameters in the encoder, the decoder, and
    the total, and saves a figure of 20 test images (2 per class) with
    their reconstructions as <name>_reconstructions.png.
    """
    
    # Check if cuda is available
    use_cuda = torch.cuda.is_available()
    
    # Set proper device based on cuda availability 
    device = torch.device("cuda" if use_cuda else "cpu")
    print("Torch device selected: ", device)
    
    # Initialize models and send to device 
    model_fc = FCAutoencoder().to(device)
    model_conv = ConvAutoencoder().to(device)

    # (name, model) pairs; the name is used in the output and in the figure file names
    models = [("Fully-Connected Autoencoder", model_fc), ("Convolutional Autoencoder", model_conv)]
    # ======================================================================
    # MSE loss function
    criterion = nn.MSELoss()
        
    
    # Transformations to apply to each data sample
    # ToTensor only (no normalization): pixels stay in [0, 1], same range as the reconstruction target
    transform=transforms.Compose([transforms.ToTensor()])
    
    # Load datasets for training and testing
    dataset1 = datasets.MNIST('./data/', train=True, download=True,
                                transform=transform)
    dataset2 = datasets.MNIST('./data/', train=False,
                                transform=transform)
    train_loader = DataLoader(dataset1, batch_size = BATCH_SIZE, 
                                shuffle=True, num_workers=4)
    test_loader = DataLoader(dataset2, batch_size = BATCH_SIZE, 
                                shuffle=False, num_workers=4)

    # Pick the 20 test images for the figures, once, so both models are shown the same images:
    # first 2 indices of test images with digit = d, for d from 0 to 9
    idx = []
    for d in range(10):
        idx += (dataset2.targets == d).nonzero()[:2].flatten().tolist()
    images = torch.stack([dataset2[i][0] for i in idx])  # shape (20, 1, 28, 28)

    for name, model in models:
        print('\nModel: ' + name)
        # Adam optimizer with learning rate = LR (=1e-3)
        optimizer = optim.Adam(model.parameters(), lr=LR)
        # Run training for n_epochs specified in config 
        for epoch in range(1, EPOCHS + 1):
            train_loss = train(model, device, train_loader,
                                optimizer, criterion, epoch)
            test_loss = test(model, device, test_loader, criterion)

        # number of parameters (numel = number of values in each weight / bias tensor)
        enc = sum(p.numel() for p in model.encoder.parameters())
        dec = sum(p.numel() for p in model.decoder.parameters())
        print('\nEncoder => number of parameters: {}'.format(enc))
        print('Decoder => number of parameters: {}'.format(dec))
        print('Total parameters: {}'.format(enc + dec))

        # Save the 20 originals + reconstructions figure for this model
        save_reconstructions(model, device, images, name)

    
    print("Training and evaluation finished")
    
    
if __name__ == '__main__':
    main()