import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from tqdm import tqdm


class CNC_VGG(nn.Module):
    _CFG = [64, 64, 'M',
            128, 128, 'M',
            256, 256, 'M',
            512, 512, 'M',
            512, 512, 'M']
    
    def __init__(self, args):
        super(CNC_VGG, self).__init__()
        
        self.X = args['X']
        self.drop = args['drop']
        self.batch = args['batch']
        self.features_out = {
            32: 512,
            64: 2048,
            128: 8192,
            240: 25088
        }
        
        in_channels = 1
        layers = []
        
        for v in self._CFG:
            if v == 'M':
                layers.append(nn.MaxPool2d(kernel_size=2, stride=2))
            else:
                layers.append(nn.Conv2d(in_channels, v, kernel_size=3, padding=1))
                layers.append(nn.BatchNorm2d(v))
                layers.append(nn.ReLU())
                in_channels = v
        self.features = nn.Sequential(*layers)
        
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(self.features_out[self.X], self.X), nn.ReLU(),
            nn.Dropout(self.drop),
            nn.Linear(self.X, self.X), nn.ReLU(),
            nn.Dropout(self.drop),
            nn.Linear(self.X, 2)
        )
        
    def forward(self, x):
        x = self.features(x)
        x = self.classifier(x)
        return x