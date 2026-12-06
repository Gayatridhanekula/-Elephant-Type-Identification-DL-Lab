import numpy as np

def relu(x):
    return np.maximum(0, x)

def residual_block(x, W1, W2):
    # Main path: two linear/conv transformations
    f_x = relu(x @ W1) @ W2
    # Skip connection: adds original input x directly to f_x -> F(x) + x
    return relu(f_x + x)

np.random.seed(7)
# Simulated 64-feature embedding from an elephant image
x_input = np.random.rand(1, 64)
W1 = np.random.randn(64, 64) * 0.1
W2 = np.random.randn(64, 64) * 0.1

# Pass through Residual Block
res_out = residual_block(x_input, W1, W2)

# Classification head (0 = African Elephant, 1 = Asian Elephant)
W_head = np.random.randn(64, 2) * 0.2
logits = res_out @ W_head
probs = np.exp(logits) / np.sum(np.exp(logits))

classes = ["African Elephant", "Asian Elephant"]
pred_idx = int(np.argmax(probs))

print("ResNet Skip Connection Output Shape:", res_out.shape)
print("Predicted Species:", classes[pred_idx])
print("Confidence:", round(float(probs[0][pred_idx]) * 100, 2), "%")
