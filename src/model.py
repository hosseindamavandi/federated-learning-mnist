import torch.nn as nn
import torch.nn.functional as F

FLATTEN_SIZE = 64 * 7 * 7

class CNN(nn.Module):
    def __init__(self):
        super(CNN, self).__init__()
        self.conv1 = nn.Conv2d(in_channels=1, out_channels=32, kernel_size=3, padding=1, stride=1)  # Output: (32, 28, 28)
        self.conv2 = nn.Conv2d(in_channels=32, out_channels=64, kernel_size=3, padding=1, stride=1)  # Output: (64, 14, 14)
        
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)

        self.fc1 = nn.Linear(FLATTEN_SIZE, 128)
        self.fc2 = nn.Linear(128, 10)

        self.dropout = nn.Dropout(0.25)

    def forward(self, x):

        x = F.relu(self.conv1(x))
        x = self.pool(x)

        x = F.relu(self.conv2(x))
        x = self.pool(x)  

        x = x.view(-1, FLATTEN_SIZE)


        x = F.relu(self.fc1(x))
        x = self.dropout(x)

        x = self.fc2(x)
        pred = F.log_softmax(x, dim=1)
        return pred