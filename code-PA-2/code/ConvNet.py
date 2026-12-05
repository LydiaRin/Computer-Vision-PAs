import time
import torch
import torch.nn as nn
import torch.nn.functional as F

class ConvNet(nn.Module):
    def __init__(self, mode):
        super(ConvNet, self).__init__()
        # Step 1
        # Hidden FC layer (784 -> 100) and output layer (100 -> 10 classes)
        self.fc1 = nn.Linear (1 * 28 * 28, 100)
        self.fc_out = nn.Linear(100, 10)

        # Step 2
        # Two conv layers: 40 kernels of 5x5, stride 1, no padding
        self.conv1 = nn.Conv2d(1, 40, 5, stride=1, padding=0)
        self.conv2 = nn.Conv2d(40, 40, 5, stride=1, padding=0)
        # 2x2 max pooling (stride 2)
        self.pool = nn.MaxPool2d(2)
        # Hidden FC layer on the flattened conv output (40 x 4 x 4 = 640 -> 100)
        self.fc1_conv = nn.Linear(40 *4 * 4, 100)

        # Step 4
        # Second hidden FC layer
        self.fc2_conv = nn.Linear(100, 100)

        # Step 5
        # Hidden FC layers with 1000 neurons
        self.fc1_conv_1000 = nn.Linear(40 *4 * 4, 1000)
        self.fc2_conv_1000 = nn.Linear(1000, 1000)
        self.fc_out_1000 = nn.Linear(1000, 10)

        # Forward pass mode
        if mode == 1:
            self.forward = self.model_1
        elif mode == 2:
            self.forward = self.model_2
        elif mode == 3:
            self.forward = self.model_3
        elif mode == 4:
            self.forward = self.model_4
        elif mode == 5:
            self.forward = self.model_5
        else:
            print("Invalid mode ", mode, "selected. Select between 1-5")
            exit(0)
    # Baseline model. step 1
    def model_1(self, X):
        # ======================================================================
        # One fully connected layer.
        # Flatten each image to 784 values, keeping the batch dimension
        X = torch.flatten(X, 1)
        # Hidden layer with sigmoid, then output layer
        fcl = self.fc_out(torch.sigmoid(self.fc1(X)))
        return  fcl
    # Use two convolutional layers.
    def model_2(self, X):
        # ======================================================================
        # Two convolutional layers + one fully connnected layer.
        # Conv block 1 (conv -> sigmoid -> pool)
        X = self.pool(torch.sigmoid(self.conv1(X)))
        # Conv block 2 (conv -> sigmoid -> pool)
        X = self.pool(torch.sigmoid(self.conv2(X)))
        # Flatten to [batch, 640]
        X = torch.flatten(X, 1)
        # Hidden FC layer with sigmoid, then output layer
        fcl = self.fc_out(torch.sigmoid(self.fc1_conv(X)))
        return  fcl

    # Replace sigmoid with ReLU.
    def model_3(self, X):
        # ======================================================================
        # Two convolutional layers + one fully connected layer, with ReLU.
        # Conv blocks (conv -> ReLU -> pool)
        X = self.pool(torch.relu(self.conv1(X)))
        X = self.pool(torch.relu(self.conv2(X)))
        # Flatten to [batch, 640]
        X = torch.flatten(X, 1)
        # Hidden FC layer with ReLU, then output layer
        fcl = self.fc_out(torch.relu(self.fc1_conv(X)))
        return  fcl

    # Add one extra fully connected layer.
    def model_4(self, X):
        # ======================================================================
        # Two convolutional layers + two fully connected layers, with ReLU.
        # Conv blocks (conv -> ReLU -> pool)
        X = self.pool(torch.relu(self.conv1(X)))
        X = self.pool(torch.relu(self.conv2(X)))
        # Flatten to [batch, 640]
        X = torch.flatten(X, 1)
        # First hidden FC layer (100 neurons) with ReLU
        X = torch.relu(self.fc1_conv(X))
        # Second hidden FC layer (100 neurons) with ReLU, then output layer
        fcl = self.fc_out(torch.relu(self.fc2_conv(X)))
        return  fcl

    # Use Dropout now.
    def model_5(self, X):
        # ======================================================================
        # Two convolutional layers + two fully connected layers, with ReLU.
        # and  + Dropout.
        # Conv blocks (conv -> ReLU -> pool)
        X = self.pool(torch.relu(self.conv1(X)))
        X = self.pool(torch.relu(self.conv2(X)))

        # Flatten to [batch, 640]
        X = torch.flatten(X, 1)
        # First hidden FC layer (1000 neurons) with ReLU, then dropout
        X = torch.relu(self.fc1_conv_1000(X))
        X = F.dropout(X, p=0.5, training=self.training)

        # Second hidden FC layer (1000 neurons) with ReLU, then dropout 
        X = torch.relu(self.fc2_conv_1000(X))
        X = F.dropout(X, p=0.5, training=self.training)

        # Output layer
        fcl = self.fc_out_1000(X)
        return  fcl