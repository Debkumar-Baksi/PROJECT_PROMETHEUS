import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split

# scikit-learn is only used for the dataset and the split.
# The network, backpropagation and optimizer below are pure NumPy.

SEED = 42
HIDDEN_SIZES = [64, 32]
EPOCHS = 40
BATCH_SIZE = 32
LEARNING_RATE = 1e-3
WEIGHT_DECAY = 1e-4

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PLOT_DIR = os.path.join(BASE_DIR, "neural_network_plots")
MODEL_PATH = os.path.join(BASE_DIR, "digits_model.npz")


class Linear:
    """y = xW + b"""

    def __init__(self, in_size, out_size, rng):
        # He initialization keeps the signal size stable through ReLU layers
        self.W = rng.normal(0, np.sqrt(2 / in_size), (in_size, out_size))
        self.b = np.zeros(out_size)

    def forward(self, x):
        self.x = x
        return x @ self.W + self.b

    def backward(self, grad):
        # grad is dLoss/dy; store dLoss/dW and dLoss/db, return dLoss/dx
        self.dW = self.x.T @ grad
        self.db = grad.sum(axis=0)
        return grad @ self.W.T


class ReLU:
    """y = max(0, x)"""

    def forward(self, x):
        self.mask = x > 0
        return x * self.mask

    def backward(self, grad):
        return grad * self.mask


def softmax(logits):
    # Subtracting the max avoids overflow in exp and does not change the result
    exp = np.exp(logits - logits.max(axis=1, keepdims=True))
    return exp / exp.sum(axis=1, keepdims=True)


def cross_entropy(logits, y):
    """Return the mean loss and its gradient with respect to the logits."""
    n = len(y)
    probs = softmax(logits)
    loss = -np.log(probs[np.arange(n), y] + 1e-12).mean()
    grad = probs.copy()
    grad[np.arange(n), y] -= 1
    return loss, grad / n


class NeuralNetwork:
    def __init__(self, sizes, seed=SEED):
        rng = np.random.default_rng(seed)
        self.layers = []
        for i in range(len(sizes) - 1):
            self.layers.append(Linear(sizes[i], sizes[i + 1], rng))
            if i < len(sizes) - 2:
                self.layers.append(ReLU())
        self.linears = [l for l in self.layers if isinstance(l, Linear)]

    def forward(self, x):
        for layer in self.layers:
            x = layer.forward(x)
        return x

    def backward(self, grad):
        for layer in reversed(self.layers):
            grad = layer.backward(grad)

    def params(self):
        return [p for l in self.linears for p in (l.W, l.b)]

    def grads(self):
        return [g for l in self.linears for g in (l.dW, l.db)]

    def predict(self, x):
        return self.forward(x).argmax(axis=1)

    def save(self, path):
        np.savez(path, *self.params())

    def load(self, path):
        with np.load(path) as data:
            for i, p in enumerate(self.params()):
                p[...] = data[f"arr_{i}"]


class Adam:
    def __init__(self, params, lr, weight_decay=0.0, beta1=0.9, beta2=0.999):
        self.params = params
        self.lr = lr
        self.weight_decay = weight_decay
        self.beta1 = beta1
        self.beta2 = beta2
        self.m = [np.zeros_like(p) for p in params]
        self.v = [np.zeros_like(p) for p in params]
        self.t = 0

    def step(self, grads):
        self.t += 1
        for p, g, m, v in zip(self.params, grads, self.m, self.v):
            m[...] = self.beta1 * m + (1 - self.beta1) * g
            v[...] = self.beta2 * v + (1 - self.beta2) * g ** 2
            m_hat = m / (1 - self.beta1 ** self.t)
            v_hat = v / (1 - self.beta2 ** self.t)
            if p.ndim > 1:  # decay weights, not biases
                p -= self.lr * self.weight_decay * p
            p -= self.lr * m_hat / (np.sqrt(v_hat) + 1e-8)


def gradient_check(x, y, eps=1e-5, samples=20):
    """Compare backpropagation with numerical gradients on a small network.

    Returns the largest relative error found. It should be close to zero.
    """
    rng = np.random.default_rng(SEED)
    model = NeuralNetwork([x.shape[1], 10, 10])
    _, grad = cross_entropy(model.forward(x), y)
    model.backward(grad)

    worst = 0.0
    for p, g in zip(model.params(), model.grads()):
        for _ in range(samples):
            idx = tuple(rng.integers(0, s) for s in p.shape)
            original = p[idx]
            p[idx] = original + eps
            loss_plus, _ = cross_entropy(model.forward(x), y)
            p[idx] = original - eps
            loss_minus, _ = cross_entropy(model.forward(x), y)
            p[idx] = original

            numeric = (loss_plus - loss_minus) / (2 * eps)
            error = abs(numeric - g[idx]) / max(1e-6, abs(numeric) + abs(g[idx]))
            worst = max(worst, error)
    return worst


def evaluate(model, x, y):
    logits = model.forward(x)
    loss, _ = cross_entropy(logits, y)
    return loss, (logits.argmax(axis=1) == y).mean()


def train(model, x_train, y_train, x_val, y_val):
    rng = np.random.default_rng(SEED)
    optimizer = Adam(model.params(), LEARNING_RATE, WEIGHT_DECAY)
    history = {"train_loss": [], "val_loss": [], "val_acc": []}
    best_loss = float("inf")

    for epoch in range(1, EPOCHS + 1):
        order = rng.permutation(len(x_train))
        for start in range(0, len(order), BATCH_SIZE):
            batch = order[start:start + BATCH_SIZE]
            _, grad = cross_entropy(model.forward(x_train[batch]), y_train[batch])
            model.backward(grad)
            optimizer.step(model.grads())

        train_loss, _ = evaluate(model, x_train, y_train)
        val_loss, val_acc = evaluate(model, x_val, y_val)
        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)

        # Keep the epoch with the lowest validation loss
        if val_loss < best_loss:
            best_loss = val_loss
            model.save(MODEL_PATH)

        if epoch == 1 or epoch % 5 == 0:
            print(
                f"Epoch {epoch:3d} | train loss {train_loss:.4f} | "
                f"val loss {val_loss:.4f} | val accuracy {val_acc:.4f}"
            )
    return history


def save_plots(history, x_test, y_test, preds):
    os.makedirs(PLOT_DIR, exist_ok=True)
    epochs = range(1, len(history["train_loss"]) + 1)

    plt.figure(figsize=(8, 6))
    plt.plot(epochs, history["train_loss"], label="Train")
    plt.plot(epochs, history["val_loss"], label="Validation")
    plt.title("Loss per Epoch")
    plt.xlabel("Epoch")
    plt.ylabel("Cross-entropy loss")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(PLOT_DIR, "loss_curve.png"))
    plt.close()

    cm = np.zeros((10, 10), dtype=int)
    np.add.at(cm, (y_test, preds), 1)
    plt.figure(figsize=(8, 6))
    plt.imshow(cm, cmap="Blues")
    for i in range(10):
        for j in range(10):
            color = "white" if cm[i, j] > cm.max() / 2 else "black"
            plt.text(j, i, cm[i, j], ha="center", va="center", color=color)
    plt.title("Confusion Matrix (Test Set)")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.xticks(range(10))
    plt.yticks(range(10))
    plt.tight_layout()
    plt.savefig(os.path.join(PLOT_DIR, "confusion_matrix.png"))
    plt.close()

    fig, axes = plt.subplots(2, 5, figsize=(10, 5))
    for ax, image, label, pred in zip(axes.flat, x_test, y_test, preds):
        ax.imshow(image.reshape(8, 8), cmap="gray_r")
        ax.set_title(f"Pred {pred} / True {label}",
                     color="green" if pred == label else "red")
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(os.path.join(PLOT_DIR, "sample_predictions.png"))
    plt.close(fig)


def main():
    digits = load_digits()
    X = digits.data / 16.0  # pixel values go from 0 to 16
    y = digits.target

    # 70% train, 15% validation, 15% test
    x_train, x_rest, y_train, y_rest = train_test_split(
        X, y, test_size=0.3, random_state=SEED, stratify=y
    )
    x_val, x_test, y_val, y_test = train_test_split(
        x_rest, y_rest, test_size=0.5, random_state=SEED, stratify=y_rest
    )
    print(f"Train: {len(x_train)}  Validation: {len(x_val)}  Test: {len(x_test)}")

    error = gradient_check(x_train[:16], y_train[:16])
    print(f"Gradient check, largest relative error: {error:.2e}")
    if error > 1e-4:
        raise RuntimeError("Backpropagation does not match numerical gradients!")

    sizes = [X.shape[1]] + HIDDEN_SIZES + [10]
    model = NeuralNetwork(sizes)
    print(f"Layers: {sizes}")
    print(f"Parameters: {sum(p.size for p in model.params())}\n")

    history = train(model, x_train, y_train, x_val, y_val)

    # Load the best epoch, then use the test set once
    model.load(MODEL_PATH)
    test_loss, test_acc = evaluate(model, x_test, y_test)
    print(f"\nTest loss: {test_loss:.4f}")
    print(f"Test accuracy: {test_acc:.4f}")

    save_plots(history, x_test, y_test, model.predict(x_test))
    print(f"\nModel saved as: {os.path.basename(MODEL_PATH)}")
    print(f"Plots saved in folder: {os.path.basename(PLOT_DIR)}")


if __name__ == "__main__":
    main()
