
import torch.nn as nn

class CNNBlock(nn.Module):
    def __init__(self,in_channels, out_channels, kernel_size=2, padding=1):
        super().__init__()
        
        self.block = nn.Sequential(
            nn.Conv2d(in_channels=in_channels,
                      out_channels=out_channels,
                      kernel_size=kernel_size,
                      padding=padding),
            nn.BatchNorm2d(num_features=out_channels),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2,stride=2)
        )
        
    def forward(self,x):
        return self.block(x)
    
class MNISTModel(nn.Module):
    def __init__(self,num_classes=10):
        super().__init__()
        self.conv1 = CNNBlock(in_channels= 1,out_channels=32)
        self.conv2 = CNNBlock(in_channels=32,out_channels=64)
        
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64*7*7,128),
            nn.ReLU(),
            nn.Dropout(p=0.6),
            nn.Linear(128,num_classes)
        )
        
    def forward(self,x):
        x = self.conv1(x)
        x = self.conv2(x)
        x = self.classifier(x)
        return x