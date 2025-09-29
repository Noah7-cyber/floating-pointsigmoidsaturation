# --- Step 1: Imports ---
import numpy as np
import matplotlib.pyplot as plt

# Activation functions
def sigmoid(x): return 1 / (1 + np.exp(-x))
def tanh(x): return np.tanh(x)
def relu(x): return np.maximum(0, x)
def gelu(x): return 0.5 * x * (1 + np.tanh(np.sqrt(2/np.pi) * (x + 0.044715 * x**3)))

# --- Step 2: Plot them ---
x = np.linspace(-6, 6, 400)

plt.figure(figsize=(10,6))
plt.plot(x, sigmoid(x), label="Sigmoid", lw=2)
plt.plot(x, tanh(x), label="Tanh", lw=2)
plt.plot(x, relu(x), label="ReLU", lw=2)
plt.plot(x, gelu(x), label="GELU", lw=2)
plt.title("Activation Functions")
plt.xlabel("Input (z)")
plt.ylabel("Output")
plt.legend()
plt.grid(True)
plt.show()
