"""
results.py

Plots the training and test curves of one PA2 step from its output log.

The log is the text printed by train_evaluate_CNN.py, which contains one
"Train set: ..." line and one "Test set: ..." line per epoch. This script
extracts the loss and accuracy from those lines and saves two plots:
    step<N>_loss.png      train and test loss per epoch
    step<N>_acc.png       train and test accuracy (%) per epoch

Usage:
    python results.py <output_file> <step_number>
"""

import re
import sys
import matplotlib.pyplot as plt


def main(file, step):
    """
    Parse an output log and save its loss and accuracy plots.

    Parameters:
        file (str): path to the output log of one training run.
        step (int): step number (1-5), used in the plot titles and file names.
    """
    # read the file
    with open(file, "r", encoding="utf-8") as f:
        results = f.read()
    # re.findall for Train and Test lines
    # Each match is a tuple (loss, correct, total), one per epoch
    train = re.findall(r"Train set: Average loss: ([\d.]+), Accuracy: (\d+)/(\d+)", results)
    test = re.findall(r"Test set: Average loss: ([\d.]+), Accuracy: (\d+)/(\d+)", results)

    # convert to numbers / compute accuracies
    # Accuracy is computed from the counts (more precise than the rounded % in the log)
    epochs = range(1, len(test) + 1)
    train_loss = [float(loss) for loss, _, _ in train]
    train_acc = [100 * int(correct)/int(total) for _, correct, total in train]

    test_loss = [float(loss) for loss, _, _ in test]
    test_acc = [100 * int(correct)/int(total) for _, correct, total in test]

    # plot loss and save
    plt.figure()
    plt.plot(epochs, train_loss, label="Train")
    plt.plot(epochs, test_loss, label="Test")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title(f"Step {step}: Loss")
    plt.legend()
    plt.xlim(left=0)
    plt.savefig(f"step{step}_loss.png")
    plt.close()

    # plot accuracy and save

    plt.figure()
    plt.plot(epochs, train_acc, label="Train")
    plt.plot(epochs, test_acc, label="Test")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy (%)")
    plt.title(f"Step {step}: Accuracy")
    plt.legend()
    plt.xlim(left=0)
    plt.savefig(f"step{step}_acc.png")
    plt.close()
    return

if __name__ == '__main__':
    # Command-line arguments: output log file and step number
    main(sys.argv[1], int(sys.argv[2]))