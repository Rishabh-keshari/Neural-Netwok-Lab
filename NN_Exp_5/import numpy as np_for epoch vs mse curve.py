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

    mse_epochs = []
    mse_values = []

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

        # Store MSE every 50 epochs
        if epoch % 50 == 0:

            y_pred = predict(x, W1, b1, W2, b2)
            mse = np.mean((d - y_pred) ** 2)

            mse_epochs.append(epoch)
            mse_values.append(mse)

            print(
                f"Learning Rate = {eta}, "
                f"Epoch = {epoch}, "
                f"MSE = {mse:.6f}"
            )

    return mse_epochs, mse_values


# Train for each learning rate
all_mse = {}

for eta in learning_rates:
    epochs, mse = train(eta)
    all_mse[eta] = (epochs, mse)


# Separate MSE vs Epoch plots
for eta in learning_rates:

    epochs, mse = all_mse[eta]

    plt.figure(figsize=(8, 5))

    plt.plot(
        epochs,
        mse,
        marker='o',
        linewidth=2
    )

    plt.xlabel("Epochs")
    plt.ylabel("MSE")

    plt.title(
        f"MSE vs Epochs for Learning Rate η = {eta}"
    )

    plt.xlim(0, 1000)

    plt.grid(True)
    plt.tight_layout()


plt.show()