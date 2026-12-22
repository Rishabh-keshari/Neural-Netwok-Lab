import numpy as np
import matplotlib.pyplot as plt

# ==========================================
# 1. Synthetic Data Generation
# ==========================================
np.random.seed(42)

n = 1000
n0 = n // 2
n1 = n - n0

# Class 0: uniform-area samples in inner disk
theta0 = np.random.uniform(0, 2 * np.pi, n0)
r0 = np.sqrt(np.random.uniform(0.0, 0.25, n0))
X0 = np.c_[r0 * np.cos(theta0), r0 * np.sin(theta0)]

# Class 1: uniform-area samples in outer ring
theta1 = np.random.uniform(0, 2 * np.pi, n1)
r1 = np.sqrt(np.random.uniform(0.64, 1.0, n1))
X1 = np.c_[r1 * np.cos(theta1), r1 * np.sin(theta1)]

X = np.vstack((X0, X1))
y = np.r_[np.zeros(n0), np.ones(n1)].reshape(-1, 1)

# Shuffle dataset
idx = np.random.permutation(n)
X, y = X[idx], y[idx]

# 2. Prepare Training and Test Sets
# Manual 80/20 split (no scikit-learn)
split = int(0.8 * len(X))
X_train, X_test = X[:split], X[split:]
y_train, y_test = y[:split], y[split:]

# Standardize using training statistics only
mu = X_train.mean(axis=0, keepdims=True)
std = X_train.std(axis=0, keepdims=True)
std[std == 0] = 1.0

X_train = (X_train - mu) / std
X_test = (X_test - mu) / std

print(f"Dataset split: {len(X_train)} training samples, {len(X_test)} test samples.")

# 3. Configure RBF Network Architecture
K = 20  # Number of radial basis units
learning_rate = 0.02
epochs = 100

# Select K centres randomly from training samples
centre_idx = np.random.choice(len(X_train), size=K, replace=False)
centres = X_train[centre_idx]

# Compute spread sigma: mean pairwise centre distance
diffs = centres[:, np.newaxis, :] - centres[np.newaxis, :, :]
pairwise_dists = np.linalg.norm(diffs, axis=-1)
# Use distinct pairs (upper triangle excluding diagonal)
sigma = pairwise_dists[np.triu_indices(K, k=1)].mean()
print(f"Selected {K} centres. Shared spread sigma = {sigma:.4f}")

def compute_rbf_phi(X_input, centres, sigma):
    """
    Compute Gaussian RBF activations:
    phi_j(x) = exp(-||x - c_j||^2 / (2 * sigma^2))
    """
    dists_sq = np.sum((X_input[:, np.newaxis, :] - centres[np.newaxis, :, :]) ** 2, axis=-1)
    return np.exp(-dists_sq / (2 * (sigma ** 2)))

def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -500, 500)))

# Initialize trainable output weights and bias
np.random.seed(42)
W = np.random.randn(K, 1) * 0.1
b = 0.0

# 4. Training using Gradient Descent (MSE Loss)
Phi_train = compute_rbf_phi(X_train, centres, sigma)

loss_history = []

for epoch in range(1, epochs + 1):
    # Forward Pass
    z = Phi_train @ W + b
    y_hat = sigmoid(z)
    
    # Loss: (1/2) * sum((y_hat - y)^2)
    loss = 0.5 * np.sum((y_hat - y_train) ** 2)
    loss_history.append(loss)
    
    # Gradients using Chain Rule
    # delta = (y_hat - y) * y_hat * (1 - y_hat)
    delta = (y_hat - y_train) * y_hat * (1.0 - y_hat)
    
    dW = Phi_train.T @ delta
    db = np.sum(delta)
    
    # Gradient Descent Update
    W -= learning_rate * dW
    b -= learning_rate * db
    
    if epoch % 10 == 0 or epoch == 1:
        print(f"Epoch {epoch:3d}/{epochs} - Loss (MSE): {loss:.4f}")

# 5. Evaluate on Test Set
Phi_test = compute_rbf_phi(X_test, centres, sigma)
z_test = Phi_test @ W + b
y_hat_test = sigmoid(z_test)
y_pred_test = (y_hat_test >= 0.5).astype(int)
# Accuracy
accuracy = np.mean(y_pred_test == y_test) * 100

# Confusion Matrix
cm = np.zeros((2, 2), dtype=int)
for true_label, pred_label in zip(y_test.ravel(), y_pred_test.ravel()):
    cm[int(true_label), int(pred_label)] += 1

print("\n" + "="*40)
print(f"Test Accuracy: {accuracy:.2f}%")
print("Confusion Matrix:")
print("                 Predicted 0   Predicted 1")
print(f"Actual Class 0:  {cm[0, 0]:^11d}   {cm[0, 1]:^11d}")
print(f"Actual Class 1:  {cm[1, 0]:^11d}   {cm[1, 1]:^11d}")
print("="*40)

# 6. Plotting Decision Boundary
# Create grid for decision boundary
x1_min, x1_max = X_train[:, 0].min() - 0.5, X_train[:, 0].max() + 0.5
x2_min, x2_max = X_train[:, 1].min() - 0.5, X_train[:, 1].max() + 0.5
xx1, xx2 = np.meshgrid(np.linspace(x1_min, x1_max, 300),
                       np.linspace(x2_min, x2_max, 300))
grid_points = np.c_[xx1.ravel(), xx2.ravel()]

Phi_grid = compute_rbf_phi(grid_points, centres, sigma)
z_grid = Phi_grid @ W + b
y_grid = sigmoid(z_grid).reshape(xx1.shape)

plt.figure(figsize=(8, 7))

# Contour plot of probability field
contour_filled = plt.contourf(xx1, xx2, y_grid, levels=20, cmap='viridis', alpha=0.8)
plt.colorbar(contour_filled, label=r'Predicted Probability $\hat{y}$')

# Decision boundary threshold at 0.5
plt.contour(xx1, xx2, y_grid, levels=[0.5], colors='black', linewidths=2)

# Scatter plot of training data points
class0_train = (y_train.ravel() == 0)
class1_train = (y_train.ravel() == 1)

plt.scatter(X_train[class0_train, 0], X_train[class0_train, 1],
            c='indigo', edgecolors='k', s=25, label='Class 0 (Inner Disk)')
plt.scatter(X_train[class1_train, 0], X_train[class1_train, 1],
            c='gold', edgecolors='k', s=25, label='Class 1 (Outer Ring)')

plt.title('RBF Network Decision Boundary', fontsize=14)
plt.xlabel('x1 (standardized)', fontsize=12)
plt.ylabel('x2 (standardized)', fontsize=12)
plt.legend(loc='upper right')
plt.grid(True, linestyle='--', alpha=0.3)
plt.tight_layout()
plt.show()