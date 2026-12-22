import numpy as np
import matplotlib.pyplot as plt

def sigmoid(z):
    return 1 / (1 + np.exp(-z))

def mlp_sine_approximation(X, D, learning_rate=0.5, epochs=1000, threshold=1e-4, hidden_units=6):
    num_samples, input_dim = X.shape
    output_dim = D.shape[1] if len(D.shape) > 1 else 1
    if output_dim == 1 and len(D.shape) == 1:
        D = D.reshape(-1, 1)

    W1 = np.random.uniform(-0.5, 0.5, (hidden_units, input_dim))
    b1 = np.random.uniform(-0.5, 0.5, (hidden_units, 1))
    W2 = np.random.uniform(-0.5, 0.5, (output_dim, hidden_units))
    b2 = np.random.uniform(-0.5, 0.5, (output_dim, 1))

    eta = learning_rate

    for epoch in range(1, epochs + 1):
        predictions = []

        for i in range(num_samples):
            x_i = X[i].reshape(-1, 1)
            d_i = D[i].reshape(-1, 1)

            z_h = np.dot(W1, x_i) + b1
            a_h = sigmoid(z_h)
            z_o = np.dot(W2, a_h) + b2
            y_hat = z_o

            predictions.append(y_hat)

            e = d_i - y_hat

            delta_o = e
            delta_h = a_h * (1 - a_h) * np.dot(W2.T, delta_o)

            W2 = W2 + eta * np.dot(delta_o, a_h.T)
            b2 = b2 + eta * delta_o
            W1 = W1 + eta * np.dot(delta_h, x_i.T)
            b1 = b1 + eta * delta_h

        predictions = np.array(predictions).reshape(D.shape)
        mse = np.mean((D - predictions) ** 2)

        if mse < threshold:
            print(f"Converged at epoch {epoch} with MSE: {mse:.6f}")
            break

        if epoch % 100 == 0:
            print(f"Epoch {epoch}/{epochs} - MSE: {mse:.6f}")

    return W1, b1, W2, b2

if __name__ == "__main__":
    np.random.seed(42)
    X_train = np.linspace(-np.pi, np.pi, 100).reshape(-1, 1)
    D_train = np.sin(X_train)

    W1, b1, W2, b2 = mlp_sine_approximation(X_train, D_train, learning_rate=0.05, epochs=1000, threshold=1e-4, hidden_units=10)
    print("Training successfully completed and parameters returned!")

    predictions = []
    for x_i in X_train:
        x_i = x_i.reshape(-1, 1)
        z_h = np.dot(W1, x_i) + b1
        a_h = sigmoid(z_h)
        z_o = np.dot(W2, a_h) + b2
        predictions.append(z_o[0, 0])
    predictions = np.array(predictions)

    plt.figure(figsize=(10, 5))
    plt.plot(X_train, D_train, label="True Sine Wave ($sin(x)$)", color="blue", linewidth=2)
    plt.plot(X_train, predictions, label="MLP Approximation", color="red", linestyle="--", linewidth=2)
    plt.title("MLP Backpropagation Sine Approximation", fontsize=14)
    plt.xlabel("Input ($x$)", fontsize=12)
    plt.ylabel("Output ($y$)", fontsize=12)
    plt.axhline(0, color='gray', linestyle='--', linewidth=0.7)
    plt.axvline(0, color='gray', linestyle='--', linewidth=0.7)
    plt.legend(fontsize=12)
    plt.grid(True, linestyle=":", alpha=0.6)
    plt.tight_layout()
    plt.show()