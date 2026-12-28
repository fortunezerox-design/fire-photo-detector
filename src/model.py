"""The neural network: a small CNN written in PyTorch.

Run this file to see the shape of one batch after every step:
    python src/model.py
"""
import torch
from torch import nn


class FireCNN(nn.Module):
    def __init__(self, filters=24, dropout=0.3):
        super().__init__()
        self.conv1 = nn.Conv2d(3, filters, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(filters, filters * 2, kernel_size=3, padding=1)
        self.conv3 = nn.Conv2d(filters * 2, filters * 4, kernel_size=3, padding=1)
        self.pool = nn.MaxPool2d(2)          # halves the height and width
        self.dropout = nn.Dropout(dropout)   # switches off random values while training
        self.fc1 = nn.Linear(filters * 4 * 8 * 8, 64)
        self.fc2 = nn.Linear(64, 3)          # 3 classes: fire, smoke, normal

    def forward(self, x, show=False):
        if show: print("input  ", tuple(x.shape))
        x = self.pool(torch.relu(self.conv1(x)))
        if show: print("conv1  ", tuple(x.shape))
        x = self.pool(torch.relu(self.conv2(x)))
        if show: print("conv2  ", tuple(x.shape))
        x = self.pool(torch.relu(self.conv3(x)))
        if show: print("conv3  ", tuple(x.shape))
        x = torch.flatten(x, start_dim=1)
        if show: print("flatten", tuple(x.shape))
        x = torch.relu(self.fc1(self.dropout(x)))
        if show: print("fc1    ", tuple(x.shape))
        x = self.fc2(self.dropout(x))
        if show: print("fc2    ", tuple(x.shape))
        return x   # 3 raw scores per photo; the loss function applies softmax itself


if __name__ == "__main__":
    batch = torch.zeros(32, 3, 64, 64)   # 32 photos, 3 colours, 64 x 64 pixels
    FireCNN()(batch, show=True)
