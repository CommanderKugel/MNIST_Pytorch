
from torch.utils.data import DataLoader
from torchvision import datasets
import torchvision.transforms as transforms

"""
train batch shape(X) = torch.Size([64, 1, 28, 28])
64 samles, 1 grey-scale value, 28 x 28 piexels

train batch shape(Y) = torch.Size([64]) torch.int64
64 labels to index classes between 0 and 9
"""

transform = transforms.Compose([
    transforms.RandomRotation(10),
    transforms.ToTensor(),
    transforms.Normalize((0.1307,), (0.3081,))
])

training_data = datasets.FashionMNIST(
    root="data",
    train=True,
    download=True,
    transform=transform,
)

test_data = datasets.FashionMNIST(
    root="data",
    train=False,
    download=True,
    transform=transform,
)


batch_size = 128

train_dataloader = DataLoader(training_data, batch_size=batch_size)
test_dataloader = DataLoader(test_data, batch_size=batch_size)
