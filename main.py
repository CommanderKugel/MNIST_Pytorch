import torch
from torch import nn

import matplotlib.pyplot as plt
import pandas as pd

from dataloader import *
from models import *


device = torch.accelerator.current_accelerator().type if torch.accelerator.is_available() else "cpu"


def train(dataloader: DataLoader, model: nn.Module, loss_fn, optimizer):
    train_loss = 0
    model.train()
    model.to(device)

    for batch, (X, y) in enumerate(dataloader):
        X, y = X.to(device), y.to(device)

        pred = model(X)
        loss = loss_fn(pred, y)
        train_loss += loss.item()

        loss.backward()
        optimizer.step()
        optimizer.zero_grad()

    train_loss /= len(dataloader)            
    print(f"Train Loss: {train_loss:>7f}")
    return train_loss


def test(dataloader, model, loss_fn):
    model.eval()
    model.to(device)

    test_loss, correct = 0, 0

    with torch.no_grad():
        for X, y in dataloader:
            X, y = X.to(device), y.to(device)
            pred = model(X)

            test_loss += loss_fn(pred, y).item()
            correct += (pred.argmax(1) == y).type(torch.float).sum().item()
    
    test_loss /= len(dataloader)
    correct /= len(dataloader.dataset)

    print(f"Test Loss: {test_loss:>8f}, Accuracy: {(100 * correct):>0.01f}%")
    return (test_loss, correct)


def save(model_name, dir, train_loss, test_loss, accuracy):
    df = pd.DataFrame(columns=["test_loss", "train_loss", "accuracy"])
    df["test_loss"] = test_loss
    df["train_loss"] = train_loss
    df["accuracy"] = accuracy
    df.to_csv(f"{dir}/{model_name}.csv", index=False)


def plot_loss(epochs, train_loss, test_loss):
    iterations = range(1, epochs + 1)
    plt.figure()
    plt.plot(iterations, train_loss, label='Train Loss', marker='o')
    plt.plot(iterations, test_loss, label='Test Loss', marker='s')

    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Test- and Train-Loss")
    plt.legend()
    plt.grid(True)
    plt.show()


# # # # # # #
# MAIN LOOP #
# # # # # # #

model_name = "Convolutional_784-16x-32x-16-10_AdamW_normalize_randrot10"

epochs = 25
lr = 1e-3

model = Convolutional(nn.ReLU)

loss_fn = nn.CrossEntropyLoss() # often called Criterion nowadays
optimizer = torch.optim.AdamW(model.parameters(), lr=lr)


test_loss, train_loss, accuracy = [], [], []
for t in range(epochs):
    print(f"Epoch {t+1}\n-------------------------------")

    current_train_loss = train(train_dataloader, model, loss_fn, optimizer)
    current_test_loss, current_accuracy = test(test_dataloader, model, loss_fn)
    
    train_loss.append(current_train_loss)
    test_loss.append(current_test_loss)
    accuracy.append(current_accuracy)


save(model_name, "results", train_loss, test_loss, accuracy)
plot_loss(epochs, train_loss, test_loss)
