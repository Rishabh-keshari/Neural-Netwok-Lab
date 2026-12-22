import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import confusion_matrix
import seaborn as sns
import random
import time

# 1. Data Loading
transform = transforms.ToTensor()
train_data = datasets.FashionMNIST(
    root="./data",
    train=True,
    download=True,
    transform=transform)

test_data = datasets.FashionMNIST(
    root="./data",
    train=False,
    download=True,
    transform=transform)

# 7. Common Training Configuration
BATCH_SIZE = 16
EPOCHS = 20
LR = 0.001

print(f"Train samples: {len(train_data)}, Test samples: {len(test_data)}")
train_loader = DataLoader(train_data, batch_size=BATCH_SIZE, shuffle=True)
test_loader  = DataLoader(test_data,  batch_size=BATCH_SIZE, shuffle=False)

classes = ["T-shirt/top", "Trouser", "Pullover", "Dress", "Coat", 
           "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot"]

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

# 5. & 6. Experimental Architectures
class CNNA(nn.Module):
    def __init__(self):
        super(CNNA, self).__init__()
        self.conv1 = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2)
        )
        self.fc = nn.Linear(16 * 14 * 14, 10)

    def forward(self, x):
        x = self.conv1(x)
        x = torch.flatten(x, 1)
        return self.fc(x)

class CNNB(nn.Module):
    def __init__(self):
        super(CNNB, self).__init__()
        self.conv1 = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=5, padding=2),
            nn.ReLU(),
            nn.MaxPool2d(2)
        )
        self.fc = nn.Linear(16 * 14 * 14, 10)

    def forward(self, x):
        x = self.conv1(x)
        x = torch.flatten(x, 1)
        return self.fc(x)

class CNNC(nn.Module):
    def __init__(self):
        super(CNNC, self).__init__()
        self.conv1 = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2)
        )
        self.conv2 = nn.Sequential(
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2)
        )
        self.fc = nn.Sequential(
            nn.Linear(32 * 7 * 7, 128),
            nn.ReLU(),
            nn.Linear(128, 10)
        )

    def forward(self, x):
        x = self.conv1(x)
        x = self.conv2(x)
        x = torch.flatten(x, 1)
        return self.fc(x)

class CNND(nn.Module):
    def __init__(self):
        super(CNND, self).__init__()
        self.conv1 = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2)
        )
        self.conv2 = nn.Sequential(
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2)
        )
        self.conv3 = nn.Sequential(
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2)
        )
        self.fc = nn.Sequential(
            nn.Linear(64 * 3 * 3, 128),
            nn.ReLU(),
            nn.Linear(128, 10)
        )

    def forward(self, x):
        x = self.conv1(x)
        x = self.conv2(x)
        x = self.conv3(x)
        x = torch.flatten(x, 1)
        return self.fc(x)

def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

models = {
    "CNN-A": CNNA(),
    "CNN-B": CNNB(),
    "CNN-C": CNNC(),
    "CNN-D": CNND()
}

results = []

def train_and_eval(model_name, model):
    print(f"\n--- Training {model_name} ---")
    model = model.to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=LR)
    
    train_losses, test_losses = [], []
    train_accuracies, test_accuracies = [], []
    
    start_time = time.time()
    
    for epoch in range(1, EPOCHS + 1):
        # Train
        model.train()
        running_loss, correct, total = 0.0, 0, 0
        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            
            running_loss += loss.item() * images.size(0)
            _, predicted = outputs.max(1)
            correct += predicted.eq(labels).sum().item()
            total += labels.size(0)
            
        train_acc = 100.0 * correct / total
        train_loss = running_loss / total
        train_losses.append(train_loss)
        train_accuracies.append(train_acc)
        
        # Evaluate
        model.eval()
        running_loss, correct, total = 0.0, 0, 0
        with torch.no_grad():
            for images, labels in test_loader:
                images, labels = images.to(device), labels.to(device)
                outputs = model(images)
                loss = criterion(outputs, labels)
                running_loss += loss.item() * images.size(0)
                _, predicted = outputs.max(1)
                correct += predicted.eq(labels).sum().item()
                total += labels.size(0)
                
        test_acc = 100.0 * correct / total
        test_loss = running_loss / total
        test_losses.append(test_loss)
        test_accuracies.append(test_acc)
        print(f"Epoch [{epoch}/{EPOCHS}] Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.2f}% | Test Loss: {test_loss:.4f} | Test Acc: {test_acc:.2f}%")
        
    train_time = time.time() - start_time
    num_params = count_parameters(model)
    
    # Store predictions for confusion matrix
    model.eval()
    all_preds, all_labels = [], []
    with torch.no_grad():
        for images, labels in test_loader:
            images = images.to(device)
            outputs = model(images)
            _, predicted = outputs.max(1)
            all_preds.extend(predicted.cpu().numpy())
            all_labels.extend(labels.numpy())
            
    return {
        "name": model_name,
        "model": model,
        "train_acc": train_accuracies[-1],
        "test_acc": test_accuracies[-1],
        "train_losses": train_losses,
        "test_losses": test_losses,
        "train_accuracies": train_accuracies,
        "test_accuracies": test_accuracies,
        "time": train_time,
        "params": num_params,
        "preds": all_preds,
        "labels": all_labels
    }

for name, model in models.items():
    res = train_and_eval(name, model)
    results.append(res)

# 8. Experimental Comparison Table
print("\n" + "="*85)
print(f"{'Model':<10} | {'Train Acc (%)':<15} | {'Test Acc (%)':<15} | {'Parameters':<15} | {'Time (s)':<10}")
print("-" * 85)
for r in results:
    print(f"{r['name']:<10} | {r['train_acc']:<15.2f} | {r['test_acc']:<15.2f} | {r['params']:<15} | {r['time']:<10.2f}")
print("="*85 + "\n")

# 9. Final Results - Best Performing Architecture
best_result = max(results, key=lambda x: x['test_acc'])
print("9. Final Results - Best Performing Architecture")
print(f"Best architecture: {best_result['name']}")
print(f"Test accuracy: {best_result['test_acc']:.2f}%")
print(f"Trainable parameters: {best_result['params']}")
print(f"Training time: {best_result['time']:.2f} seconds\n")

# Plot Confusion Matrix and Curves for the Best Model
best_model = best_result["model"]
cm = confusion_matrix(best_result["labels"], best_result["preds"])
plt.figure(figsize=(12, 10))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=classes, yticklabels=classes)
plt.title(f"Confusion Matrix - {best_result['name']}")
plt.xlabel("Predicted Label")
plt.ylabel("True Label")
plt.tight_layout()
plt.savefig(f"best_model_{best_result['name']}_confusion_matrix.png", dpi=150)
plt.show()

epochs_range = range(1, EPOCHS + 1)
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
ax1.plot(epochs_range, best_result['train_losses'], "b-o", label="Train Loss")
ax1.plot(epochs_range, best_result['test_losses'], "r-o", label="Test Loss")
ax1.set_title(f"Loss vs Epochs ({best_result['name']})")
ax1.set_xlabel("Epoch")
ax1.set_ylabel("Loss")
ax1.legend()
ax1.grid(True)

ax2.plot(epochs_range, best_result['train_accuracies'], "b-o", label="Train Accuracy")
ax2.plot(epochs_range, best_result['test_accuracies'], "r-o", label="Test Accuracy")
ax2.set_title(f"Accuracy vs Epochs ({best_result['name']})")
ax2.set_xlabel("Epoch")
ax2.set_ylabel("Accuracy (%)")
ax2.legend()
ax2.grid(True)

plt.suptitle(f"CNN Training on Fashion MNIST - {best_result['name']}", fontsize=14)
plt.tight_layout()
plt.savefig(f"best_model_{best_result['name']}_accuracy_loss_graph.png", dpi=150)
plt.show()

# Random Sample Predictions from Test Set for best model
best_model.eval()
num_samples = 10
indices = random.sample(range(len(test_data)), num_samples)
fig, axes = plt.subplots(2, 5, figsize=(16, 6))
axes = axes.flatten()

with torch.no_grad():
    for i, idx in enumerate(indices):
        image, true_label = test_data[idx]
        output = best_model(image.unsqueeze(0).to(device))
        pred_label = output.argmax(dim=1).item()

        axes[i].imshow(image.squeeze(), cmap="gray")
        color = "green" if pred_label == true_label else "red"
        axes[i].set_title(f"True: {classes[true_label]}\nPred: {classes[pred_label]}", color=color, fontsize=10)
        axes[i].axis("off")

plt.suptitle(f"Random Test Samples ({best_result['name']})  Green=Correct  Red=Wrong", fontsize=12)
plt.tight_layout()
plt.savefig(f"best_model_{best_result['name']}_sample_predictions.png", dpi=150)
plt.show()