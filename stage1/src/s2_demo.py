import numpy as np
from s2_neuron import forward, predict

# empty, left line, right line, blob (both pixels on)
X  = np.array([[0, 0], [1, 0], [0, 1], [1, 1]])
W1 = np.array([[1, 1], [1, 1]])
b1 = np.array([0, -1])
W2 = np.array([[0, 1], [0, -2]])
b2 = np.array([0.5, 0])

P = forward(X, W1, b1, W2, b2)
print(P)
print(predict(P))      # 1 = "there is a line", 0 = "no line"