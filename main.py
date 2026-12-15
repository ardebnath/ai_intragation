
import numpy as np

x = np.array([[0,0],[0,1],[1,0],[1,1]])
y = np.array([[0],[1],[1],[0]])  # XOR output

rng = np.random.default_rng(32)  # Random number generator for reproducibility
w = rng.normal(size=(2, 2))  # Initialize hidden-layer weights randomly
v = rng.normal(size=(2, 1))  # Initialize output-layer weights randomly
b = np.zeros((1, 2))  # Hidden-layer bias
c = np.zeros((1, 1))  # Output-layer bias

def sig(x):
    return 1 / (1 + np.exp(-x))
for _ in range(10000):  # Training loop
    h = sig(x @ w + b)  # Hidden layer activation
    p = sig(h @ v + c)  # Output layer activation
    d =(p - y) / 4
    g = (d @ v.T) * h * (1 - h)  # Gradient for hidden layer
    v, c = v - h.T @ d, c - d.sum()  # Update weights and bias for output layer
    w, b = w - x.T @ g, b - g.sum(0)
h = sig(x @ w + b)
print(sig(h @ v + c).round(3))  # Print final output after training