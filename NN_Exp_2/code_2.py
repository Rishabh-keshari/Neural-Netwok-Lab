import numpy as np
import matplotlib.pyplot as plt

def hebbian_train(X, y, w, b, lr, max_epochs=100):
    w = np.array(w, dtype=float)
    b = float(b)
    for epoch in range(1, max_epochs):
        err = 0
        for i in range(len(X)):
            z = np.dot(X[i], w) + b
            out = 1 if z >= 0 else -1
            if out != y[i]:
                w = w + lr * y[i] * X[i]
                b = b + lr * y[i]
                err += 1
        if err == 0:
            print("Converged at epoch", epoch, " w:", w, " b:", b)
            return w, b, epoch
    print("Did not converge w:", w, " b:", b)
    return w, b, -1


def run_experiment(X, y, init_w, init_b, lrs, gate_name):
    fig, ax = plt.subplots(3, 3, figsize=(10, 10))
    fig.suptitle(gate_name + " Gate", fontsize=14)
    for i in range(3):
        for j in range(3):
            print("Set", i + 1, " lr=", lrs[j], " w=", init_w[i], " b=", init_b[i])
            w, b, ep = hebbian_train(X, y, init_w[i], init_b[i], lr=lrs[j])
            for k in range(len(X)):
                c = "blue" if y[k] == 1 else "red"
                ax[i][j].scatter(X[k][0], X[k][1], color=c, s=150, edgecolors="black", zorder=5)
            has_boundary = False
            if w[1] != 0:
                x_line = np.linspace(-1.5, 1.5, 100)
                y_line = -(w[0] * x_line + b) / w[1]
                ax[i][j].plot(x_line, y_line, "g--", linewidth=2, label="Decision Boundary")
                has_boundary = True
            ep_str = str(ep) + " epochs" if ep > 0 else "No convergence"
            ax[i][j].set_title("Set " + str(i + 1) + " lr=" + str(lrs[j]) + "\nw=" + str(w) + " b=" + str(b) + "\n" + ep_str)
            ax[i][j].set_xlabel("x1")
            ax[i][j].set_ylabel("x2")
            ax[i][j].set_xlim(-1.5, 1.5)
            ax[i][j].set_ylim(-1.5, 1.5)
            ax[i][j].axhline(0, color="gray", linewidth=0.5)
            ax[i][j].axvline(0, color="gray", linewidth=0.5)
            ax[i][j].grid(True, alpha=0.3)
            if has_boundary:
                ax[i][j].legend()
    plt.tight_layout()
    plt.show()


X = np.array([[-1, -1], [-1, 1], [1, -1], [1, 1]])

# Different initial weight/bias sets
init_w = [[0.3, -0.6], [-0.8, 0.4], [0.6, -0.9]]
init_b = [0.2, -0.3, 0.7]

# First learning rate kept the same (0.1); other two changed
lrs = [0.1, 0.3, 0.8]

gate_options = {
    "AND": np.array([-1, -1, -1, 1]),
    "OR": np.array([-1, 1, 1, 1]),
}

choice = input("Which logic gate do you want to implement? (AND/OR): ").strip().upper()

if choice in gate_options:
    run_experiment(X, gate_options[choice], init_w, init_b, lrs, choice)
else:
    print("Invalid choice. Please enter 'AND' or 'OR'.")