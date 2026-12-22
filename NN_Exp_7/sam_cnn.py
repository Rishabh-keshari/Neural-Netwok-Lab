# ============================================================
# NN LAB 7: STUDY OF CNN ARCHITECTURE AND HYPERPARAMETERS
# Dataset: Fashion-MNIST
# Framework: PyTorch
# ============================================================

import time
import torch
import torch.nn as nn
import torch.optim as optim
import matplotlib.pyplot as plt
import seaborn as sns

from torchvision import datasets, transforms
from torch.utils.data import DataLoader
from sklearn.metrics import confusion_matrix, classification_report

# ------------------------------------------------------------
# 1. DEVICE CONFIGURATION
# ------------------------------------------------------------

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Device:", device)

# ------------------------------------------------------------
# 2. LOAD AND PREPROCESS FASHION-MNIST
# ------------------------------------------------------------

transform = transforms.ToTensor()

train_data = datasets.FashionMNIST(
    root="./data",
    train=True,
    download=True,
    transform=transform
)

test_data = datasets.FashionMNIST(
    root="./data",
    train=False,
    download=True,
    transform=transform
)

print("Training images:", len(train_data))
print("Testing images :", len(test_data))
print("Image shape    :", train_data[0][0].shape)

# ------------------------------------------------------------
# 3. CREATE DATA LOADERS
# ------------------------------------------------------------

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

# Fashion-MNIST class names
classes = [
    "T-shirt/top", "Trouser", "Pullover", "Dress", "Coat",
    "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot"
]

# ------------------------------------------------------------
# 4. DEFINE CNN ARCHITECTURES
# ------------------------------------------------------------

# CNN-A: One convolutional layer, kernel size 3
class CNN_A(nn.Module):

    def __init__(self):
        super().__init__()

        self.conv = nn.Conv2d(
            in_channels=1,
            out_channels=16,
            kernel_size=3,
            padding=1
        )

        self.relu = nn.ReLU()
        self.pool = nn.MaxPool2d(kernel_size=2)

        self.flatten = nn.Flatten()
        self.fc = nn.Linear(16 * 14 * 14, 10)

    def forward(self, x):
        x = self.conv(x)
        x = self.relu(x)
        x = self.pool(x)
        x = self.flatten(x)
        x = self.fc(x)

        return x


# CNN-B: One convolutional layer, kernel size 5
class CNN_B(nn.Module):

    def __init__(self):
        super().__init__()

        self.conv = nn.Conv2d(
            in_channels=1,
            out_channels=16,
            kernel_size=5,
            padding=2
        )

        self.relu = nn.ReLU()
        self.pool = nn.MaxPool2d(kernel_size=2)

        self.flatten = nn.Flatten()
        self.fc = nn.Linear(16 * 14 * 14, 10)

    def forward(self, x):
        x = self.conv(x)
        x = self.relu(x)
        x = self.pool(x)
        x = self.flatten(x)
        x = self.fc(x)

        return x


# CNN-C: Two convolutional layers and two FC layers
class CNN_C(nn.Module):

    def __init__(self):
        super().__init__()

        self.features = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2)
        )

        self.flatten = nn.Flatten()

        self.classifier = nn.Sequential(
            nn.Linear(32 * 7 * 7, 128),
            nn.ReLU(),
            nn.Linear(128, 10)
        )

    def forward(self, x):
        x = self.features(x)
        x = self.flatten(x)
        x = self.classifier(x)

        return x


# CNN-D: Three convolutional layers and two FC layers
class CNN_D(nn.Module):

    def __init__(self):
        super().__init__()

        self.features = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2)
        )

        self.flatten = nn.Flatten()

        self.classifier = nn.Sequential(
            nn.Linear(64 * 3 * 3, 128),
            nn.ReLU(),
            nn.Linear(128, 10)
        )

    def forward(self, x):
        x = self.features(x)
        x = self.flatten(x)
        x = self.classifier(x)

        return x


# ------------------------------------------------------------
# 5. COMMON TRAINING CONFIGURATION
# ------------------------------------------------------------

EPOCHS = 20
LEARNING_RATE = 0.001

criterion = nn.CrossEntropyLoss()

models = {
    "CNN-A": CNN_A,
    "CNN-B": CNN_B,
    "CNN-C": CNN_C,
    "CNN-D": CNN_D
}

# ------------------------------------------------------------
# 6. COUNT TRAINABLE PARAMETERS
# ------------------------------------------------------------

def count_parameters(model):
    return sum(
        p.numel()
        for p in model.parameters()
        if p.requires_grad
    )


# ------------------------------------------------------------
# 7. TRAINING FUNCTION
# ------------------------------------------------------------

def train_model(model, train_loader, criterion, optimizer):

    model.train()

    total_loss = 0.0
    correct = 0
    total = 0

    for images, labels in train_loader:

        images = images.to(device)
        labels = labels.to(device)

        # Reset gradients
        optimizer.zero_grad()

        # Forward propagation
        outputs = model(images)

        # Calculate loss
        loss = criterion(outputs, labels)

        # Backpropagation
        loss.backward()

        # Update weights
        optimizer.step()

        total_loss += loss.item() * labels.size(0)

        # Predicted class
        _, predicted = torch.max(outputs, dim=1)

        correct += (predicted == labels).sum().item()
        total += labels.size(0)

    average_loss = total_loss / total
    accuracy = 100.0 * correct / total

    return average_loss, accuracy


# ------------------------------------------------------------
# 8. EVALUATION FUNCTION
# ------------------------------------------------------------

def evaluate_model(model, data_loader, criterion):

    model.eval()

    total_loss = 0.0
    correct = 0
    total = 0

    all_labels = []
    all_predictions = []

    with torch.no_grad():

        for images, labels in data_loader:

            images = images.to(device)
            labels = labels.to(device)

            outputs = model(images)
            loss = criterion(outputs, labels)

            total_loss += loss.item() * labels.size(0)

            _, predicted = torch.max(outputs, dim=1)

            correct += (predicted == labels).sum().item()
            total += labels.size(0)

            all_labels.extend(labels.cpu().numpy())
            all_predictions.extend(predicted.cpu().numpy())

    average_loss = total_loss / total
    accuracy = 100.0 * correct / total

    return (
        average_loss,
        accuracy,
        all_labels,
        all_predictions
    )


# ------------------------------------------------------------
# 9. TRAIN AND COMPARE ALL FOUR ARCHITECTURES
# ------------------------------------------------------------

results = {}
trained_models = {}
training_histories = {}

for name, ModelClass in models.items():

    print("\n" + "=" * 60)
    print("Training:", name)
    print("=" * 60)

    model = ModelClass().to(device)

    optimizer = optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE
    )

    parameters = count_parameters(model)

    print("Trainable parameters:", parameters)

    history = {
        "train_loss": [],
        "train_accuracy": [],
        "test_loss": [],
        "test_accuracy": []
    }

    start_time = time.perf_counter()

    for epoch in range(EPOCHS):

        train_loss, train_acc = train_model(
            model,
            train_loader,
            criterion,
            optimizer
        )

        test_loss, test_acc, _, _ = evaluate_model(
            model,
            test_loader,
            criterion
        )

        history["train_loss"].append(train_loss)
        history["train_accuracy"].append(train_acc)
        history["test_loss"].append(test_loss)
        history["test_accuracy"].append(test_acc)

        print(
            f"Epoch [{epoch + 1:02d}/{EPOCHS}] "
            f"Train Loss: {train_loss:.4f} | "
            f"Train Accuracy: {train_acc:.2f}% | "
            f"Test Loss: {test_loss:.4f} | "
            f"Test Accuracy: {test_acc:.2f}%"
        )

    training_time = time.perf_counter() - start_time

    # Final evaluation
    train_loss, train_acc, _, _ = evaluate_model(
        model,
        train_loader,
        criterion
    )

    test_loss, test_acc, y_true, y_pred = evaluate_model(
        model,
        test_loader,
        criterion
    )

    results[name] = {
        "Train Accuracy (%)": train_acc,
        "Test Accuracy (%)": test_acc,
        "Parameters": parameters,
        "Training Time (seconds)": training_time
    }

    trained_models[name] = model
    training_histories[name] = history

    print("\nFinal results for", name)
    print(f"Train Accuracy: {train_acc:.2f}%")
    print(f"Test Accuracy : {test_acc:.2f}%")
    print(f"Training Time : {training_time:.2f} seconds")


# ------------------------------------------------------------
# 10. EXPERIMENTAL COMPARISON TABLE
# ------------------------------------------------------------

print("\n\nEXPERIMENTAL COMPARISON TABLE")
print("-" * 95)

print(
    f"{'Model':<12}"
    f"{'Train Acc (%)':<17}"
    f"{'Test Acc (%)':<16}"
    f"{'Parameters':<18}"
    f"{'Time (sec)':<12}"
)

print("-" * 95)

for name, values in results.items():

    print(
        f"{name:<12}"
        f"{values['Train Accuracy (%)']:<17.2f}"
        f"{values['Test Accuracy (%)']:<16.2f}"
        f"{values['Parameters']:<18}"
        f"{values['Training Time (seconds)']:<12.2f}"
    )

# ------------------------------------------------------------
# 11. SELECT THE BEST ARCHITECTURE
# ------------------------------------------------------------

best_name = max(
    results,
    key=lambda name: results[name]["Test Accuracy (%)"]
)

best_model = trained_models[best_name]
best_result = results[best_name]

print("\nBEST PERFORMING ARCHITECTURE")
print("Best architecture:", best_name)
print(
    "Test accuracy:",
    f"{best_result['Test Accuracy (%)']:.2f}%"
)
print("Trainable parameters:", best_result["Parameters"])
print(
    "Training time:",
    f"{best_result['Training Time (seconds)']:.2f} seconds"
)

# ------------------------------------------------------------
# 12. PLOT TRAINING AND TEST ACCURACY
# ------------------------------------------------------------

plt.figure(figsize=(10, 6))

for name, history in training_histories.items():

    plt.plot(
        range(1, EPOCHS + 1),
        history["test_accuracy"],
        label=name
    )

plt.xlabel("Epoch")
plt.ylabel("Test Accuracy (%)")
plt.title("Test Accuracy Comparison of CNN Architectures")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()

# ------------------------------------------------------------
# 13. PLOT TRAINING AND TEST LOSS
# ------------------------------------------------------------

plt.figure(figsize=(10, 6))

for name, history in training_histories.items():

    plt.plot(
        range(1, EPOCHS + 1),
        history["test_loss"],
        label=name
    )

plt.xlabel("Epoch")
plt.ylabel("Cross-Entropy Loss")
plt.title("Test Loss Comparison of CNN Architectures")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()

# ------------------------------------------------------------
# 14. CONFUSION MATRIX FOR THE BEST MODEL
# ------------------------------------------------------------

_, best_test_acc, y_true, y_pred = evaluate_model(
    best_model,
    test_loader,
    criterion
)

cm = confusion_matrix(
    y_true,
    y_pred,
    labels=list(range(10))
)

plt.figure(figsize=(11, 8))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=classes,
    yticklabels=classes
)

plt.xlabel("Predicted Class")
plt.ylabel("Actual Class")
plt.title(f"Confusion Matrix - {best_name}")
plt.xticks(rotation=45, ha="right")
plt.yticks(rotation=0)
plt.tight_layout()
plt.show()

# ------------------------------------------------------------
# 15. CLASSIFICATION REPORT
# ------------------------------------------------------------

print("\nCLASSIFICATION REPORT FOR", best_name)

print(
    classification_report(
        y_true,
        y_pred,
        labels=list(range(10)),
        target_names=classes,
        zero_division=0
    )
)

# ------------------------------------------------------------
# 16. DISPLAY FINAL RESULTS
# ------------------------------------------------------------

print("\nFINAL RESULTS")
print("=" * 45)
print("Best architecture:", best_name)
print(f"Test accuracy: {best_test_acc:.2f}%")
print("Trainable parameters:", best_result["Parameters"])
print(
    f"Training time: "
    f"{best_result['Training Time (seconds)']:.2f} seconds"
)