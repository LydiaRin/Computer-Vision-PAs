"""
    train_evaluate_CNN.py

    CAP 5415 PA4: trains and evaluates a ConvNet on CIFAR-10, extended from the
    PA2 solution.

    Trains the network selected with --mode (1 = 3 conv layers, 2 = 9 conv
    layers) for --num_epochs epochs with cross-entropy loss and SGD (momentum
    0.9), and prints the train and test loss and accuracy after every epoch.
    The output format is the one parsed by results.py to make the plots.

    Usage:
        python train_evaluate_CNN.py --mode 1
        python train_evaluate_CNN.py --mode 2
"""
from __future__ import print_function
import argparse
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from ConvNet import ConvNet 
import numpy as np 


def print_results(epoch, train_loss, train_acc, test_loss, test_acc):
    '''
    Prints training and testing loss and accuracy for given epoch.
    epoch: Current epoch to train for.
    train_loss: training loss for epoch
    train_acc:training accuracy for epoch
    test_loss:testing loss for epoch
    test_acc:testing accuracy for epoch
    '''
    
    print(f'Epoch {epoch}:')
    print(f'Train set: Average loss: {train_loss:.4f}, Accuracy: {train_acc:.2f}%')
    print(f'Test set: Average loss: {test_loss:.4f}, Accuracy: {test_acc:.2f}%\n')


    
def train(model, device, train_loader, optimizer, criterion, batch_size):
    '''
    Trains the model for an epoch and optimizes it.
    model: The model to train. Should already be in correct device.
    device: 'cuda' or 'cpu'.
    train_loader: dataloader for training samples.
    optimizer: optimizer to use for model parameter updates.
    criterion: used to compute loss for prediction and target 
    batch_size: Batch size to be used.
    '''
    
    # Set model to train mode before each epoch
    model.train()
    
    # Empty list to store losses 
    losses = []
    correct = 0
    
    # Iterate over entire training samples (1 epoch)
    for batch_idx, batch_sample in enumerate(train_loader):
        data, target = batch_sample
        
        # Push data/label to correct device
        data, target = data.to(device), target.to(device)
        
        # Reset optimizer gradients. Avoids grad accumulation (accumulation used in RNN).
        optimizer.zero_grad()
        
        # Do forward pass for current set of data
        output = model(data)
        
        # ======================================================================
        # Compute loss based on criterion
        # Cross-entropy loss between predicted class scores and true labels
        loss = criterion(output, target)
        
        # Computes gradient based on final loss
        loss.backward()
        
        # Store loss
        losses.append(loss.item())
        
        # Optimize model parameters based on learning rate and gradient 
        optimizer.step()
        
        # Get predicted index
        pred = output.argmax(dim=1, keepdim=True)
        
        # ======================================================================
        # Count correct predictions overall 
        # Number of predictions in this batch that match the labels, added to the total
        correct += (pred.squeeze() == target).sum().item()
        
        
    train_loss = float(np.mean(losses))
    train_acc = 100 * correct / (len(train_loader.dataset))
    return train_loss, train_acc
    

def test(model, device, test_loader):
    '''
    Tests the model.
    model: The model to evaluate. Should already be in correct device.
    device: 'cuda' or 'cpu'.
    test_loader: dataloader for test samples.
    '''
    
    # Set model to eval mode to notify all layers.
    model.eval()
    
    losses = []
    correct = 0
    
    # Same loss function as in training (cross-entropy)
    criterion = nn.CrossEntropyLoss()    
    
    # Set torch.no_grad() to disable gradient computation and backpropagation
    with torch.no_grad():
        for batch_idx, sample in enumerate(test_loader):
            data, target = sample
            data, target = data.to(device), target.to(device)
            

            # Predict for data by doing forward pass
            output = model(data)
            
            # ======================================================================
            # Compute loss based on same criterion as training

            # Cross-entropy loss between predicted class scores and true labels
            loss = criterion(output, target)
            
            # Append loss to overall test loss
            losses.append(loss.item())
            
            # Get predicted index by selecting maximum log-probability
            pred = output.argmax(dim=1, keepdim=True)
            
            # ======================================================================
            # Count correct predictions overall 
            correct += (pred.squeeze() == target).sum().item()


    test_loss = float(np.mean(losses))
    test_acc = 100. * correct / len(test_loader.dataset)
    
    return test_loss, test_acc
    

def run_main(FLAGS):
    # Check if cuda is available
    use_cuda = torch.cuda.is_available()
    
    # Set proper device based on cuda availability 
    device = torch.device("cuda" if use_cuda else "cpu")
    print("Torch device selected: ", device)

    print("\n=============================================================")

    # Print Model used
    print(f"--------------------    Model: mode {FLAGS.mode}    --------------------\n")
    
    # Initialize the model and send to device 
    model = ConvNet(FLAGS.mode).to(device)
    
    # ======================================================================
    # Cross-entropy loss for 10-class classification
    criterion = nn.CrossEntropyLoss() # with Softmax
    
    # ======================================================================
    # Define optimizer function.
    # SGD with the learning rate from the command line (--learning_rate)
    optimizer = optim.SGD(model.parameters(), lr=FLAGS.learning_rate, momentum=0.9)
        
    
    # Create transformations to apply to each data sample 
    # Can specify variations such as image flip, color flip, random crop, ...
    transform=transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616))
    ])
     # Load datasets for training and testing
    # Inbuilt datasets available in torchvision (check documentation online)
    dataset1 = datasets.CIFAR10('./data/', train=True, download=True,
                                transform=transform)
    dataset2 = datasets.CIFAR10('./data/', train=False,
                                transform=transform)
    train_loader = DataLoader(dataset1, batch_size = FLAGS.batch_size, 
                                shuffle=True, num_workers=4)
    test_loader = DataLoader(dataset2, batch_size = FLAGS.batch_size, 
                                shuffle=False, num_workers=4)
    
    # Run training for n_epochs specified in config 
    for epoch in range(1, FLAGS.num_epochs + 1):
        train_loss, train_accuracy = train(model, device, train_loader,
                                            optimizer, criterion, FLAGS.batch_size)
        test_loss, test_accuracy = test(model, device, test_loader)
        print_results(epoch, train_loss, train_accuracy, test_loss, test_accuracy)
    
    print("Last epoch's accuracy is {:2.2f}".format(test_accuracy))
    
    print("Training and evaluation finished")
    
    
if __name__ == '__main__':
    # Set parameters 
    parser = argparse.ArgumentParser('CNN Exercise.')
    parser.add_argument('--mode',
                        type=int, default=1,
                        help='1 = 3 conv layer, 2 = 9 conv layers')
    parser.add_argument('--learning_rate',
                        type=float, default=0.01,
                        help='SGD learning rate.')
    parser.add_argument('--num_epochs',
                        type=int,
                        default=30,
                        help='Number of epochs to train.')
    parser.add_argument('--batch_size',
                        type=int, default=128,
                        help='Batch size.')
    
    FLAGS = None
    FLAGS, unparsed = parser.parse_known_args()    
    run_main(FLAGS)