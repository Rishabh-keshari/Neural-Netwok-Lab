import numpy as np
import matplotlib.pyplot as plt

def f(W):
    W1, W2 = W
    return W1**3 + W1 * W2 - (W1**2) * (W2**2)
def gradient(W):
    W1, W2 = W
    df_dW1 = 3 * W1**2 + W2 - 2 * W1 * W2**2
    df_dW2 = W1 - 2 * W1**2 * W2
    return np.array([df_dW1, df_dW2])
def hessian(W):
    W1, W2 = W
    d2f_dW1W1 = 6 * W1 - 2 * W2**2
    d2f_dW1W2 = 1 - 4 * W1 * W2
    d2f_dW2W2 = -2 * W1**2
    return np.array([[d2f_dW1W1, d2f_dW1W2],
                      [d2f_dW1W2, d2f_dW2W2]])
# Table Formation:
HEADERS = ["Iter", "W(n)", "g(n)", "H^-1(n)", "f(W(n))"]
WIDTHS  = [4, 20, 18, 24, 12]
def fmt_vec(v, dec=4):
    if v is None:
        return "-"
    return "[" + ", ".join(f"{x:.{dec}f}" for x in v) + "]"
def fmt_mat_lines(m, dec=4):
    if m is None:
        return ["-"]
    return ["[" + ", ".join(f"{x:.{dec}f}" for x in row) + "]" for row in m]
def sep_line():
    return "+" + "+".join("-" * (w + 2) for w in WIDTHS) + "+"
def fmt_row(cells):
    return "|" + "|".join(f" {c:<{w}} " for c, w in zip(cells, WIDTHS)) + "|"
def print_table(rows):
    print(sep_line())
    print(fmt_row(HEADERS))
    print(sep_line())
    for (it, Wc, gc, Hlines, fc) in rows:
        n_lines = max(len(Hlines), 1)
        for i in range(n_lines):
            cells = [
                str(it) if i == 0 else "",
                Wc if i == 0 else "",
                gc if i == 0 else "",
                Hlines[i] if i < len(Hlines) else "",
                fc if i == 0 else "",
            ]
            print(fmt_row(cells))
        print(sep_line())

# newton's optimization method:
def newtons_method(W0, epsilon=1e-4, max_iter=100):
    W = np.array(W0, dtype=float)
    f_history = [f(W)]
    W_history = [W.copy()]
    table_rows = [(0, fmt_vec(W), "-", ["-"], f"{f(W):.6f}")]

    n = 0
    while True:
        g = gradient(W)
        grad_norm = np.linalg.norm(g)

        if grad_norm < epsilon: 
            converged_at = n
            converged_norm = grad_norm
            break

        H = hessian(W)
        H_inv = np.linalg.inv(H)
        correction = H_inv @ g        
        W_new = W - correction
        n += 1

        table_rows.append((
            n, fmt_vec(W_new), fmt_vec(g), fmt_mat_lines(H_inv),
            f"{f(W_new):.6f}"
        ))

        f_history.append(f(W_new))
        W_history.append(W_new.copy())
        W = W_new

        if n >= max_iter:
            converged_at, converged_norm = n, grad_norm
            break

    print_table(table_rows)
    print(f"\nConverged after {converged_at} iterations "
          f"(||grad f(W)|| = {converged_norm:.2e} < {epsilon})")

    return W, f_history, W_history

if __name__ == "__main__":

    W0 = [-1, 1]
    W_final, f_history, W_history = newtons_method(W0, epsilon=1e-4)

    print(f"\nFinal optimum: W* = {W_final}")
    print(f"f(W*) = {f(W_final):.6e}")

    plt.figure(figsize=(8, 5))
    plt.plot(range(len(f_history)), f_history, marker='o', linestyle='-', color='b')
    plt.xticks(range(len(f_history)))
    plt.xlabel('Iteration (n)')
    plt.ylabel('f(W)')
    plt.title("Convergence of f(W) using Newton's Optimization Method")
    plt.grid(True)
    plt.tight_layout()
    plt.savefig('convergence_plot.png', dpi=150)
    print("\nConvergence plot saved as 'convergence_plot.png'")
    plt.show()