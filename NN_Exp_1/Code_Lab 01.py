import matplotlib.pyplot as plt


def activation(v):
    return 1 if v >= 0 else 0


def net_input(w, b, x):
    return w[0] * x[0] + w[1] * x[1] + b


def train(data, w, b, lr):
    epoch = 0

    while True:
        epoch += 1
        errors = 0

        for i, x in enumerate(data, 1):
            v = net_input(w, b, x)
            y = activation(v)
            e = x[2] - y

            if e:
                errors += 1
                w = [w[0] + lr * e * x[0],
                     w[1] + lr * e * x[1]]
                b += lr * e

            print(f"E:{epoch} I:{i} | X:{x[:2]} T:{x[2]} "
                  f"Y:{y} Err:{e} W:{w} B:{b}")

        if errors == 0:
            break

    return w, b, epoch


def test(data, w, b):
    print("\nX1 X2 | Target Output")
    print("-" * 22)

    for x in data:
        y = activation(net_input(w, b, x))
        print(f"{x[0]}  {x[1]}  |   {x[2]}      {y}")


def plot(data, w, b, gate):
    plt.figure(figsize=(6, 6))

    for x in data:
        plt.scatter(
            x[0], x[1],
            s=120,
            color="green" if x[2] else "red",
            marker="o" if x[2] else "x"
        )

    if w[1] != 0:
        slope = -w[0] / w[1]
        intercept = -b / w[1]
        plt.axline(
            (0, intercept),
            slope=slope,
            linewidth=2,
            label="Decision Boundary"
        )
    else:
        plt.axvline(
            -b / w[0],
            linewidth=2,
            label="Decision Boundary"
        )

    plt.xlim(-0.4, 1.4)
    plt.ylim(-0.4, 1.4)
    plt.xticks([0, 1])
    plt.yticks([0, 1])
    plt.axhline(0, color="black", linewidth=0.8)
    plt.axvline(0, color="black", linewidth=0.8)
    plt.xlabel("x₁")
    plt.ylabel("x₂")
    plt.title(f"Perceptron Decision Boundary - {gate}")
    plt.grid(True)
    plt.legend()
    plt.show()


def main():
    choice = int(input("Enter 0 for NAND and 1 for NOR: "))

    if choice == 0:
        gate = "NAND"
        data = [[0, 0, 1], [0, 1, 1], [1, 0, 1], [1, 1, 0]]
        w, b = [2, -4], 1

    elif choice == 1:
        gate = "NOR"
        data = [[0, 0, 1], [0, 1, 0], [1, 0, 0], [1, 1, 0]]
        w, b = [-2, -2], 1

    else:
        print("Invalid choice.")
        return

    lr = 1

    print(f"\n{gate} Gate")
    print(f"Initial Weight: {w}, Initial Bias: {b}")

    w, b, epochs = train(data, w, b, lr)

    print(f"\nFinal Weight: {w}")
    print(f"Final Bias: {b}")
    print(f"Epochs: {epochs}")

    test(data, w, b)
    plot(data, w, b, gate)


if __name__ == "__main__":
    main()