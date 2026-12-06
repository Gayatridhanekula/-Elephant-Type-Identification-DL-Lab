# 🐘 Elephant Type Identification & Deep Learning Lab

A full-stack Deep Learning web dashboard and modular Python experiment suite built with **Flask, NumPy, Pillow, and TensorFlow/Keras**. Classifies **African vs. Asian elephants** and demonstrates core neural network architectures from single-layer perceptrons to residual networks.

## 🚀 Project Versions & Milestones
- **v1.0 — Perceptron & MLP Logic Gates:** `and_perceptron.py`, `or_perceptron.py`, `xor_mlp.py`
- **v2.0 — Dataset & CNN Training:** `load_data.py`, `train_model.py`, and training accuracy visualizations (`841` labeled images)
- **v3.0 — Deep Neural Architectures:** `ann_model.py`, `rnn_sequence.py`, `mnist_cnn.py`, `resnet_model.py`
- **v4.0 — Full-Stack Web Dashboard:** Interactive Flask app (`explore.py`), dark-mode UI (`templates/`, `static/style.css`), and multi-model live image inference

## 🛠️ How to Run Locally
1. Activate your virtual environment and install dependencies:
   ```powershell
   .\.venv\Scripts\python.exe -m pip install flask numpy pillow
   ```
2. Start the web server:
   ```powershell
   .\.venv\Scripts\python.exe explore.py
   ```
3. Open **`http://127.0.0.1:5000`** in your browser.
