import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
import time
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix
import numpy as np

# Set device
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# ---------------------------------------------------------
# 1. Download and Load Fashion-MNIST
# ---------------------------------------------------------
transform = transforms.ToTensor()

# Using download=True safely checks and downloads only if missing
train_data = datasets.FashionMNIST(
    root="./data", train=True,
    download=True, transform=transform
)
test_data = datasets.FashionMNIST(
    root="./data", train=False,
    download=True, transform=transform
)

print(f"Train samples: {len(train_data)}")
print(f"Test samples: {len(test_data)}")
print(f"Image Shape: {train_data[0][0].shape}\n")

# Dataloaders (Batch size = 16)
batch_size = 16
train_loader = DataLoader(train_data, batch_size=batch_size, shuffle=True)
test_loader = DataLoader(test_data, batch_size=batch_size, shuffle=False)


# ---------------------------------------------------------
# 2. Define CNN Architectures
# ---------------------------------------------------------
class CNNA(nn.Module):
    """Baseline: 1 Conv (k=3, p=1), 1 FC"""

    def __init__(self):
        super(CNNA, self).__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2)
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(16 * 14 * 14, 10)
        )

    def forward(self, x):
        return self.classifier(self.features(x))


class CNNB(nn.Module):
    """1 Conv (k=5, p=2), 1 FC"""

    def __init__(self):
        super(CNNB, self).__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=5, padding=2),
            nn.ReLU(),
            nn.MaxPool2d(2)
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(16 * 14 * 14, 10)
        )

    def forward(self, x):
        return self.classifier(self.features(x))


class CNNC(nn.Module):
    """2 Convs (k=3, p=1), 2 FCs"""

    def __init__(self):
        super(CNNC, self).__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),  # Output: 16 x 14 x 14
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2)  # Output: 32 x 7 x 7
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(32 * 7 * 7, 128),
            nn.ReLU(),
            nn.Linear(128, 10)
        )

    def forward(self, x):
        return self.classifier(self.features(x))


class CNND(nn.Module):
    """3 Convs (k=3, p=1), 2 FCs"""

    def __init__(self):
        super(CNND, self).__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),  # Output: 16 x 14 x 14
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),  # Output: 32 x 7 x 7
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2)  # Output: 64 x 3 x 3 (floor division)
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 3 * 3, 128),
            nn.ReLU(),
            nn.Linear(128, 10)
        )

    def forward(self, x):
        return self.classifier(self.features(x))


# ---------------------------------------------------------
# 3. Training and Evaluation Functions
# ---------------------------------------------------------
def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def train_and_evaluate(model, name, epochs=20, lr=0.001):
    model = model.to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)

    print(f"--- Training {name} ---")
    start_time = time.time()

    for epoch in range(epochs):
        model.train()
        running_loss, correct, total = 0.0, 0, 0
        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)

            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            running_loss += loss.item()
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()

        train_acc = 100 * correct / total

        # Test loop (optional per epoch, tracking final only here for speed)

    training_time = time.time() - start_time

    # Final Evaluation on Test Set
    model.eval()
    test_correct, test_total = 0, 0
    all_preds, all_labels = [], []
    with torch.no_grad():
        for images, labels in test_loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            _, predicted = torch.max(outputs.data, 1)
            test_total += labels.size(0)
            test_correct += (predicted == labels).sum().item()

            all_preds.extend(predicted.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

    test_acc = 100 * test_correct / test_total

    return {
        'model_name': name,
        'model_instance': model,
        'train_acc': train_acc,
        'test_acc': test_acc,
        'params': count_parameters(model),
        'time': training_time,
        'preds': all_preds,
        'labels': all_labels
    }


# ---------------------------------------------------------
# 4. Run Experiment
# ---------------------------------------------------------
models_to_test = [
    (CNNA(), "CNN-A"),
    (CNNB(), "CNN-B"),
    (CNNC(), "CNN-C"),
    (CNND(), "CNN-D")
]

results = []
for model, name in models_to_test:
    res = train_and_evaluate(model, name, epochs=20)
    results.append(res)

# Print Experimental Comparison Table
print("\n--- Experimental Comparison Table ---")
print(f"{'Model':<10} | {'Train Accuracy':<15} | {'Test Accuracy':<15} | {'Parameters':<10} | {'Time (s)'}")
print("-" * 75)
for r in results:
    print(
        f"{r['model_name']:<10} | {r['train_acc']:<15.2f} | {r['test_acc']:<15.2f} | {r['params']:<10} | {r['time']:.2f}")

# ---------------------------------------------------------
# 5. Select Best Architecture & Plot Confusion Matrix
# ---------------------------------------------------------
# Selection criterion: Highest test accuracy
best_result = max(results, key=lambda x: x['test_acc'])

print("\n--- Final Results ---")
print("Best Performing Architecture:")
print(f"Best architecture:      {best_result['model_name']}")
print(f"Test accuracy:          {best_result['test_acc']:.2f} %")
print(f"Trainable parameters:   {best_result['params']}")
print(f"Training time:          {best_result['time']:.2f} seconds")

# Plot Confusion Matrix
classes = ['T-shirt/top', 'Trouser', 'Pullover', 'Dress', 'Coat',
           'Sandal', 'Shirt', 'Sneaker', 'Bag', 'Ankle boot']

cm = confusion_matrix(best_result['labels'], best_result['preds'])
plt.figure(figsize=(10, 8))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=classes, yticklabels=classes)
plt.title(f"Confusion Matrix for {best_result['model_name']}")
plt.ylabel('Actual Label')
plt.xlabel('Predicted Label')
plt.tight_layout()
plt.show()