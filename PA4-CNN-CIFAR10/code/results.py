"""
results.py

Plots the training and test curves of each PA4 network from the output log.

The log is the text printed by train_evaluate_CNN.py. It contains a
"Model: mode <N>" line for each network (inside a dashed banner), followed by one "Train set: ..."
line and one "Test set: ..." line per epoch. This script splits the log
by network, extracts the loss and accuracy from those lines, and saves
two plots per network:
    <name>_loss.png      train and test loss per epoch
    <name>_acc.png       train and test accuracy (%) per epoch

Usage:
    python results.py <output_file>
"""

import re
import sys
import matplotlib.pyplot as plt


def plot_curves(name, train_values, test_values, ylabel, kind):
    """
    Save one plot with the train and test curves of one network.

    Parameters:
        name (str): network name, used in the plot title and file name.
        train_values (list of float): train value for each epoch.
        test_values (list of float): test value for each epoch.
        ylabel (str): y-axis label.
        kind (str): "loss" or "acc", used in the title and file name.
    """
    epochs = range(1, len(test_values) + 1)

    plt.figure()
    plt.plot(epochs, train_values, label="Train")
    plt.plot(epochs, test_values, label="Test")
    plt.xlabel("Epoch")
    plt.ylabel(ylabel)
    plt.title(f"{name}: {'Loss' if kind == 'loss' else 'Accuracy'}")
    plt.legend()
    # x-axis from epoch 1 to the last epoch, one tick every 5 epochs
    plt.xticks(range(1, len(test_values) + 1, 5))
    plt.xlim(1, len(test_values))
    plt.savefig(f"{name}_{kind}.png")
    plt.close()


def main(file):
    """
    Parse an output log and save the loss and accuracy plots of each network in it.

    Parameters:
        file (str): path to the output log of train_evaluate_CNN.py.
    """
    # read the file
    with open(file, "r", encoding="utf-8") as f:
        results = f.read()

    # split the log into one block per network
    # re.split keeps the captured names: ['', name1, block1, name2, block2]
    # only "mode <N>" is captured, so the dashes around it are not part of the name
    parts = re.split(r"Model: (mode \d+)", results)

    for name, block in zip(parts[1::2], parts[2::2]):
        name = name.strip()

        # re.findall for the Train and Test lines of this network
        # Each match is a tuple (loss, accuracy %), one per epoch
        train = re.findall(r"Train set: Average loss: ([\d.]+), Accuracy: ([\d.]+)%", block)
        test = re.findall(r"Test set: Average loss: ([\d.]+), Accuracy: ([\d.]+)%", block)

        # convert to numbers (accuracy is already a percentage in the log)
        train_loss = [float(loss) for loss, _ in train]
        train_acc = [float(acc) for _, acc in train]
        test_loss = [float(loss) for loss, _ in test]
        test_acc = [float(acc) for _, acc in test]

        # one loss plot and one accuracy plot per network
        plot_curves(name, train_loss, test_loss, "Loss", "loss")
        plot_curves(name, train_acc, test_acc, "Accuracy (%)", "acc")

        print(f"{name}: {len(test)} epochs, final test accuracy = {test_acc[-1]:.2f}%")


if __name__ == '__main__':
    # Command-line argument: output log file
    main(sys.argv[1])