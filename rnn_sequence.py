import numpy as np

np.random.seed(0)
Wxh = np.random.randn(1, 4) * 0.3
Whh = np.random.randn(4, 4) * 0.3
Why = np.random.randn(4, 1) * 0.3

sequence = [0.1, 0.3, 0.6, 0.9]
h = np.zeros((1, 4))
for x_t in sequence:
    h = np.tanh(np.array([[x_t]]) @ Wxh + h @ Whh)

y_pred = 1 / (1 + np.exp(-(h @ Why)))
print(f"RNN Sequence Output Probability: {y_pred[0][0]:.4f}")
