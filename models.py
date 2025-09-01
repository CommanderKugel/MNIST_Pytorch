
from torch import nn

class FeedForward(nn.Module):

    def __init__(self, hlSize, activation):
        super().__init__()

        # 28x28 -> 16 -> 16 -> 10
        self.linear_relu_stack = nn.Sequential(
            nn.Linear(28 * 28, hlSize),
            activation(),
            nn.Linear(hlSize, hlSize),
            activation(),
            nn.Linear(hlSize, 10),
        )

    def forward(self, x):
        x = nn.Flatten(x)
        logits = self.linear_relu_stack(x)
        return logits

class Convolutional(nn.Module):

    def __init__(self, activation):
        super().__init__()
        
        self.pooling_into_linear_stack = nn.Sequential(

            # increases 1x28x28 to 16x28x28
            nn.Conv2d(1, 16, kernel_size=3, padding=1),
            activation(),
            # reduces 16x28x28 to 16x14x14
            nn.MaxPool2d(2, 2),

            # increases 16x14x14 to 32x14x14 
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            activation(),
            # reduces 32x14x14 to 64x7x7
            nn.MaxPool2d(2, 2),
            
            # transforms 32x7x7 3D-tensor to 1D-vector with 32*7*7 elements
            nn.Flatten(),

            # flattened -> 16 -> 10
            nn.Linear(32 * 7 * 7, 16),
            activation(),
            nn.Linear(16, 10),
        )

    def forward(self, x):
        # flatten is part of the stack 
        x = self.pooling_into_linear_stack(x)
        return x
