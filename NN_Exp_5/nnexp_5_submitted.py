import numpy as np
import matplotlib.pyplot as plt

x = np.linspace(0, 1, 100)
d = 1 + np.sin(2 * np.pi * x)

hidden = 10
clip_val = 0.5
learning_rates = [0.05, 0.1, 0.6]

def sigmoid(z):
    z = np.clip(z, -500, 500)
    return 1 / (1 + np.exp(-z))

def predict(x, W1, b1, W2, b2):
    output = []

    for xi in x:
        xi = np.array([[xi]])

        ah = sigmoid(W1 @ xi + b1)
        y = W2 @ ah + b2

        output.append(y[0, 0])

    return np.array(output)

def train(eta):
    np.random.seed(10)
    W1 = np.random.uniform(-0.5, 0.5, (hidden, 1))
    b1 = np.random.uniform(-0.5, 0.5, (hidden, 1))
    W2 = np.random.uniform(-0.5, 0.5, (1, hidden))
    b2 = np.random.uniform(-0.5, 0.5, (1, 1))
    results = {}
    for epoch in range(1, 1001):
        order = np.random.permutation(len(x))
        for i in order:
            xi = np.array([[x[i]]])
            di = np.array([[d[i]]])
            ah = sigmoid(W1 @ xi + b1)
            y = W2 @ ah + b2
            e = di - y
            delta_o = np.clip(e, -clip_val, clip_val)
            delta_h = ah * (1 - ah) * (W2.T @ delta_o)
            delta_h = np.clip(delta_h, -clip_val, clip_val)

            W2 += eta * delta_o @ ah.T
            b2 += eta * delta_o
            W1 += eta * delta_h @ xi.T
            b1 += eta * delta_h

        if epoch in [100, 500, 1000]:
            y_pred = predict(x, W1, b1, W2, b2)
            mse = np.mean((d - y_pred) ** 2)
            results[epoch] = (y_pred.copy(), mse)

    return results

# Training for all learning rates
all_results = {}
for eta in learning_rates:
    all_results[eta] = train(eta)
    print(f"\nLearning Rate = {eta}")
    for epoch in [100, 500, 1000]:
        mse = all_results[eta][epoch][1]
        print(f"Epoch = {epoch:4d}   MSE = {mse:.6f}")

# Learning Rate = 0.05
eta = 0.05
for epoch in [100, 500, 1000]:
    y_pred, mse = all_results[eta][epoch]
    plt.figure()
    plt.plot(x, d, linewidth=2, label="Target sin(x)")
    plt.plot(x, y_pred, '--', linewidth=2, label="MLP Output")
    plt.xlabel("x")
    plt.ylabel("Output")
    plt.title(
        f"Sine Approximation - η = {eta}, "
        f"Epoch = {epoch} (MSE = {mse:.6f})"
    )
    plt.legend()
    plt.grid(True)
    plt.tight_layout()

# Learning Rate = 0.1
eta = 0.1
for epoch in [100, 500, 1000]:
    y_pred, mse = all_results[eta][epoch]
    plt.figure()
    plt.plot(x, d, linewidth=2, label="Target sin(x)")
    plt.plot(x, y_pred, '--', linewidth=2, label="MLP Output")
    plt.xlabel("x")
    plt.ylabel("Output")
    plt.title(
        f"Sine Approximation - η = {eta}, "
        f"Epoch = {epoch} (MSE = {mse:.6f})"
    )
    plt.legend()
    plt.grid(True)
    plt.tight_layout()

# Learning Rate = 0.6
eta = 0.6
for epoch in [100, 500, 1000]:
    y_pred, mse = all_results[eta][epoch]
    plt.figure()
    plt.plot(x, d, linewidth=2, label="Target sin(x)")
    plt.plot(x, y_pred, '--', linewidth=2, label="MLP Output")
    plt.xlabel("x")
    plt.ylabel("Output")
    plt.title(
        f"Sine Approximation - η = {eta}, "
        f"Epoch = {epoch} (MSE = {mse:.6f})"
    )
    plt.legend()
    plt.grid(True)
    plt.tight_layout()

plt.show()