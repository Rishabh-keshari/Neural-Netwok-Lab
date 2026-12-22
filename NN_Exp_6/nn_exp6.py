# ============================================================
# NN LAB 6: CONVOLUTIONAL NEURAL NETWORK (CNN)
# MNIST DATASET USING PYTORCH
# ============================================================

# Install required packages if not already installed
#!pip install -q torch torchvision matplotlib scikit-learn


# ============================================================
# 1. IMPORT REQUIRED PACKAGES
# ============================================================

import torch
import torch.nn as nn
import torch.optim as optim

from torch.utils.data import DataLoader
from torchvision import datasets, transforms

import matplotlib.pyplot as plt
import numpy as np

from sklearn.metrics import confusion_matrix


# ============================================================
# 2. DOWNLOAD MNIST DATASET
# ============================================================

transform = transforms.ToTensor()

train_data = datasets.MNIST(
    root="./data",
    train=True,
    download=True,
    transform=transform
)

test_data = datasets.MNIST(
    root="./data",
    train=False,
    download=True,
    transform=transform
)

print("Train:", len(train_data))
print("Test:", len(test_data))
print("Image shape:", train_data[0][0].shape)
print("Label:", train_data[0][1])


# ============================================================
# 3. LOAD DATASET FROM LOCAL DISK
# ============================================================

train_data = datasets.MNIST(
    root="./data",
    train=True,
    download=False,
    transform=transform
)

test_data = datasets.MNIST(
    root="./data",
    train=False,
    download=False,
    transform=transform
)

print("\nDataset loaded from local disk.")
print("Train:", len(train_data))
print("Test:", len(test_data))
print("Image shape:", train_data[0][0].shape)
print("Label:", train_data[0][1])


# ============================================================
# 4. CREATE DATALOADERS
# ============================================================

BATCH_SIZE = 16

train_loader = DataLoader(
    train_data,
    batch_size=BATCH_SIZE,
    shuffle=True
)

test_loader = DataLoader(
    test_data,
    batch_size=BATCH_SIZE,
    shuffle=False
)

images, labels = next(iter(train_loader))

print("\nDataLoader shapes:")
print("Images:", images.shape)
print("Labels:", labels.shape)


# ============================================================
# 5. DEFINE CNN
# ============================================================

class SimpleCNN(nn.Module):

    def __init__(self):
        super().__init__()

        self.cnn = nn.Sequential(

            # Conv2d(1, 8, k=3, p=1)
            nn.Conv2d(
                in_channels=1,
                out_channels=8,
                kernel_size=3,
                padding=1
            ),

            nn.ReLU(),

            # MaxPool2d(k=2, s=2)
            nn.MaxPool2d(
                kernel_size=2,
                stride=2
            ),

            # Conv2d(8, 16, k=3, p=1)
            nn.Conv2d(
                in_channels=8,
                out_channels=16,
                kernel_size=3,
                padding=1
            ),

            nn.ReLU(),

            # MaxPool2d(k=2, s=2)
            nn.MaxPool2d(
                kernel_size=2,
                stride=2
            )
        )

        self.classifier = nn.Sequential(

            # 16 x 7 x 7 = 784
            nn.Flatten(),

            # 784 -> 128
            nn.Linear(16 * 7 * 7, 128),

            nn.ReLU(),

            # 128 -> 10
            nn.Linear(128, 10)
        )

    def forward(self, x):
        return self.classifier(self.cnn(x))


model = SimpleCNN()

print("\nCNN Model:")
print(model)


# ============================================================
# 6. LOSS FUNCTION AND OPTIMIZER
# ============================================================

criterion = nn.CrossEntropyLoss()

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=0.001
)


# ============================================================
# 7. TRAINING
# ============================================================

train_losses = []
test_losses = []

train_accuracies = []
test_accuracies = []

for epoch in range(20):

    # ---------------- TRAINING ----------------
    model.train()

    running_loss = 0
    correct = 0
    total = 0

    for images, labels in train_loader:

        # Clear old gradients
        optimizer.zero_grad()

        # Forward pass
        outputs = model(images)

        # Calculate loss
        loss = criterion(outputs, labels)

        # Backpropagation
        loss.backward()

        # Update weights
        optimizer.step()

        running_loss += loss.item()

        _, predicted = torch.max(outputs, 1)

        total += labels.size(0)

        correct += (predicted == labels).sum().item()

    train_loss = running_loss / len(train_loader)

    train_accuracy = 100 * correct / total


    # ---------------- TESTING ----------------
    model.eval()

    test_running_loss = 0
    test_correct = 0
    test_total = 0

    with torch.no_grad():

        for images, labels in test_loader:

            outputs = model(images)

            loss = criterion(outputs, labels)

            test_running_loss += loss.item()

            _, predicted = torch.max(outputs, 1)

            test_total += labels.size(0)

            test_correct += (predicted == labels).sum().item()

    test_loss = test_running_loss / len(test_loader)

    test_accuracy = 100 * test_correct / test_total


    # Store values for graphs
    train_losses.append(train_loss)
    test_losses.append(test_loss)

    train_accuracies.append(train_accuracy)
    test_accuracies.append(test_accuracy)


    print(
        f"Epoch {epoch + 1}: "
        f"Train Loss = {train_loss:.4f}, "
        f"Train Accuracy = {train_accuracy:.2f}%, "
        f"Test Loss = {test_loss:.4f}, "
        f"Test Accuracy = {test_accuracy:.2f}%"
    )


# ============================================================
# 8. EVALUATE THE MODEL
# ============================================================

model.eval()

correct = 0
total = 0

with torch.no_grad():

    for images, labels in test_loader:

        outputs = model(images)

        _, predicted = torch.max(outputs, 1)

        total += labels.size(0)

        correct += (predicted == labels).sum().item()

accuracy = 100 * correct / total

print("\n========================================")
print(f"Test Accuracy = {accuracy:.2f}%")
print("========================================")


# ============================================================
# 9. CONFUSION MATRIX
# ============================================================

model.eval()

all_labels = []
all_predictions = []

with torch.no_grad():

    for images, labels in test_loader:

        outputs = model(images)

        _, predicted = torch.max(outputs, 1)

        all_labels.extend(labels.numpy())
        all_predictions.extend(predicted.numpy())

cm = confusion_matrix(
    all_labels,
    all_predictions
)

print("\nConfusion Matrix:")
print(cm)


# ============================================================
# 10. PLOT CONFUSION MATRIX
# ============================================================

plt.figure(figsize=(8, 6))

plt.imshow(cm)

plt.title("Confusion Matrix for MNIST Dataset")
plt.xlabel("Predicted Value")
plt.ylabel("Actual Value")

plt.colorbar()

plt.xticks(np.arange(10), np.arange(10))
plt.yticks(np.arange(10), np.arange(10))

for i in range(10):
    for j in range(10):
        plt.text(
            j,
            i,
            cm[i, j],
            ha="center",
            va="center"
        )

plt.show()


# ============================================================
# 11. TEST SAMPLES
# ============================================================

model.eval()

images, labels = next(iter(test_loader))

with torch.no_grad():

    outputs = model(images)

    _, predictions = torch.max(outputs, 1)

plt.figure(figsize=(12, 8))

for i in range(16):

    plt.subplot(4, 4, i + 1)

    plt.imshow(
        images[i].squeeze(),
        cmap="gray"
    )

    plt.title(
        f"True: {labels[i].item()}\n"
        f"Pred: {predictions[i].item()}"
    )

    plt.axis("off")

plt.suptitle("MNIST Predictions")

plt.tight_layout()

plt.show()


# ============================================================
# 12. TRAIN & TEST LOSS GRAPH
# ============================================================

epochs = range(1, 21)

plt.figure(figsize=(8, 5))

plt.plot(
    epochs,
    train_losses,
    label="Train Loss"
)

plt.plot(
    epochs,
    test_losses,
    label="Test Loss"
)

plt.xlabel("Epoch")
plt.ylabel("Loss")

plt.title("Train and Test Loss")

plt.legend()

plt.show()


# ============================================================
# 13. TRAIN & TEST ACCURACY GRAPH
# ============================================================

plt.figure(figsize=(8, 5))

plt.plot(
    epochs,
    train_accuracies,
    label="Train Accuracy"
)

plt.plot(
    epochs,
    test_accuracies,
    label="Test Accuracy"
)

plt.xlabel("Epoch")
plt.ylabel("Accuracy (%)")

plt.title("Train and Test Accuracy")

plt.legend()

plt.show()