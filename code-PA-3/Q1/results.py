"""
results.py

Plots the train and test loss curves of each autoencoder from the
output log of train_AE.py.

This script splits the log by model, extracts the losses,
and saves one plot per model:
    <name>_loss.png      train and test loss per epoch

Usage:
    python results.py <output_file>
"""

import re
import sys
import matplotlib.pyplot as plt


def plot_losses(name, train_loss, test_loss):
    """
    Save the train and test loss curves of one model.

    Parameters:
        name (str): model name, used in the plot title and file name.
        train_loss (list of float): average train loss / epoch.
        test_loss (list of float): average test loss / epoch.
    """
    epochs = range(1, len(test_loss) + 1)

    plt.figure()
    plt.plot(epochs, train_loss, label="Train")
    plt.plot(epochs, test_loss, label="Test")
    plt.xlabel("Epoch")
    plt.ylabel("Loss (MSE)")
    plt.title(f"{name}: Loss")
    plt.legend()
    plt.xticks(epochs)
    plt.xlim(1, len(test_loss))
    plt.savefig(f"{name}_loss.png")
    plt.close()


def main(file):
    """
    Parse an output log and save the loss plot of each model in it.

    Parameters:
        file (str): path to the output log of train_AE.py.
    """
    # read the file
    with open(file, "r", encoding="utf-8") as f:
        results = f.read()

    # split the log into one block per model
    parts = re.split(r"Model: (.+)", results)

    for name, block in zip(parts[1::2], parts[2::2]):
        name = name.strip()

        # re.findall for the Train and Test loss of each epoch
        train_loss = [float(v) for v in re.findall(r"Train set[^\n]*?Average loss\s*[:=]\s*([\d.]+)", block)]
        test_loss = [float(v) for v in re.findall(r"Test set[^\n]*?Average loss\s*[:=]\s*([\d.]+)", block)]

        plot_losses(name, train_loss, test_loss)
        print(f"{name}: {len(test_loss)} epochs -> {name}_loss.png")


if __name__ == '__main__':
    main(sys.argv[1])