import numpy as np

# Simulate a 28x28 grayscale handwritten digit image (MNIST format)
np.random.seed(42)
image = np.random.rand(28, 28)

# 3x3 edge-detection convolution kernel
kernel = np.array([
    [-1, -1, -1],
    [ 0,  0,  0],
    [ 1,  1,  1]
], dtype=float)

# Conv2D + ReLU forward pass
conv_out = np.zeros((26, 26))
for i in range(26):
    for j in range(26):
        conv_out[i, j] = np.maximum(0, np.sum(image[i:i+3, j:j+3] * kernel))

# 2x2 MaxPooling
pool_out = conv_out.reshape(13, 2, 13, 2).max(axis=(1, 3))

# Dense Softmax layer across 10 digit classes (0-9)
W = np.random.randn(13 * 13, 10) * 0.1
logits = pool_out.flatten() @ W
probs = np.exp(logits) / np.sum(np.exp(logits))

print("MNIST Conv2D Output Shape:", conv_out.shape)
print("MNIST MaxPool Output Shape:", pool_out.shape)
print("Predicted Digit Class (0-9):", int(np.argmax(probs)))
print("Confidence:", round(float(np.max(probs)) * 100, 2), "%")
