import numpy as np

X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])
y = np.array([0, 0, 0, 1])
w, b, lr = np.zeros(2), 0.0, 0.1

for _ in range(20):
    for xi, target in zip(X, y):
        pred = 1 if (np.dot(xi, w) + b) >= 0 else 0
        error = target - pred
        w += lr * error * xi
        b += lr * error

print("AND Gate Weights:", w, "Bias:", b)
for xi in X:
    print(f"{xi} -> {1 if (np.dot(xi, w) + b) >= 0 else 0}")
