import numpy as np

def sigmoid(x):
    return 1 / (1 + np.exp(-x))

def sigmoid_deriv(x):
    return x * (1 - x)

X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])
y = np.array([[0], [1], [1], [0]])

np.random.seed(42)
W1 = np.random.uniform(-1, 1, (2, 4))
W2 = np.random.uniform(-1, 1, (4, 1))

for _ in range(10000):
    h = sigmoid(X @ W1)
    out = sigmoid(h @ W2)
    d_out = (y - out) * sigmoid_deriv(out)
    d_h = (d_out @ W2.T) * sigmoid_deriv(h)
    W2 += 0.5 * (h.T @ d_out)
    W1 += 0.5 * (X.T @ d_h)

print("XOR MLP Predictions:")
for xi, pi in zip(X, np.round(out, 3)):
    print(f"{xi} -> {int(pi[0] >= 0.5)} (prob={pi[0]})")
