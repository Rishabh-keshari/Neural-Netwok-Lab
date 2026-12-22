
import numpy as np
import matplotlib.pyplot as plt

# 1. Training data
x = np.linspace(-np.pi, np.pi, 100)
d = np.sin(x)

eta = 0.05          # <-- now stable at this value
hidden = 10
clip_val = 0.5      # gradient clipping threshold (prevents explosion)

# 2. Initialize weights and biases
np.random.seed(10)

W1 = np.random.uniform(-0.5, 0.5, (hidden, 1))
b1 = np.random.uniform(-0.5, 0.5, (hidden, 1))

W2 = np.random.uniform(-0.5, 0.5, (1, hidden))
b2 = np.random.uniform(-0.5, 0.5, (1, 1))


# 3. Sigmoid function (clipped input avoids overflow -> NaN)
def sigmoid(z):
    z = np.clip(z, -500, 500)
    return 1 / (1 + np.exp(-z))


# 4. Prediction function
def predict(x):
    output = []

    for xi in x:
        xi = np.array([[xi]])

        # Hidden layer
        ah = sigmoid(W1 @ xi + b1)

        # Output layer
        y = W2 @ ah + b2

        output.append(y[0, 0])

    return np.array(output)


# Store results
results = {}


# 5. Training
for epoch in range(1, 1001):

    # Shuffle sample order each epoch - big stability improvement for
    # pure per-sample ("online") backprop, especially at higher eta.
    order = np.random.permutation(len(x))

    for i in order:

        xi = np.array([[x[i]]])
        di = np.array([[d[i]]])

        # Forward pass
        ah = sigmoid(W1 @ xi + b1)
        y = W2 @ ah + b2

        # Error
        e = di - y

        # Backpropagation (with gradient clipping to prevent blow-up)
        delta_o = np.clip(e, -clip_val, clip_val)
        delta_h = ah * (1 - ah) * (W2.T @ delta_o)
        delta_h = np.clip(delta_h, -clip_val, clip_val)

        # Update weights and biases
        W2 += eta * delta_o @ ah.T
        b2 += eta * delta_o

        W1 += eta * delta_h @ xi.T
        b1 += eta * delta_h

    # Save results at selected epochs
    if epoch in [100, 500, 1000]:

        y_pred = predict(x)
        mse = np.mean((d - y_pred) ** 2)

        results[epoch] = (y_pred.copy(), mse)

        print(f"Epoch = {epoch:4d}   MSE = {mse:.6f}")


# 6. Plot - Epoch 100
plt.figure(1)

y_pred, mse = results[100]

plt.plot(x, d, linewidth=2, label="Target sin(x)")
plt.plot(x, y_pred, '--', linewidth=2, label="MLP Output")

plt.xlabel("x")
plt.ylabel("Output")
plt.title(f"Sine Approximation - 100 Epochs (MSE = {mse:.6f})")
plt.legend()
plt.grid(True)
plt.tight_layout()


# 7. Plot - Epoch 500
plt.figure(2)

y_pred, mse = results[500]

plt.plot(x, d, linewidth=2, label="Target sin(x)")
plt.plot(x, y_pred, '--', linewidth=2, label="MLP Output")

plt.xlabel("x")
plt.ylabel("Output")
plt.title(f"Sine Approximation - 500 Epochs (MSE = {mse:.6f})")
plt.legend()
plt.grid(True)
plt.tight_layout()


# 8. Plot - Epoch 1000
plt.figure(3)

y_pred, mse = results[1000]

plt.plot(x, d, linewidth=2, label="Target sin(x)")
plt.plot(x, y_pred, '--', linewidth=2, label="MLP Output")

plt.xlabel("x")
plt.ylabel("Output")
plt.title(f"Sine Approximation - 1000 Epochs (MSE = {mse:.6f})")
plt.legend()
plt.grid(True)
plt.tight_layout()


# Display all three windows
plt.show()