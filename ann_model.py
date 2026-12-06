import numpy as np

X = np.random.rand(100, 4)
y = (X.mean(axis=1, keepdims=True) > 0.5).astype(float)

np.random.seed(1)
W1 = np.random.randn(4, 8) * 0.5
W2 = np.random.randn(8, 1) * 0.5

for _ in range(500):
    h = np.maximum(0, X @ W1)
    out = 1 / (1 + np.exp(-(h @ W2)))
    grad2 = (out - y) / len(X)
    grad1 = (grad2 @ W2.T) * (h > 0)
    W2 -= 0.5 * (h.T @ grad2)
    W1 -= 0.5 * (X.T @ grad1)

acc = np.mean((out >= 0.5) == y) * 100
print(f"ANN Training Accuracy: {acc:.2f}%")
