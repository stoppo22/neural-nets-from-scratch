import numpy as np
from s1_numpy import dense


def neuron(x, w, b):
    # 1. weighted sum of the pixels (loop)
    # 2. add the bias, once
    # 3. ReLU: return max between 0 and the score
    add=0
    for i in range(x.shape[0]):
        add+=(x[i]*w[i])
        
    add+=b
    return max(0,add)

def relu(Z):
    # np.maximum compares every element of Z with one number
    
    return np.maximum(0,Z)

def softmax_vector(z):
    shifted = z - z.max()
    exps = np.exp(shifted)
    total = np.sum(exps)
    result = np.array(exps/total)
    return result

def softmax(Z):
    result = []
    for vector in Z:
        result.append(softmax_vector(vector))
    
    return np.array(result)

def forward(X, W1, b1, W2, b2):
    Z1 = dense(X,W1,b1)# dense on X, with W1 and b1
    H = relu(Z1)      # relu of Z1
    Z2 = dense(H,W2,b2)    # dense on H, with W2 and b2
    return softmax(Z2)  # softmax of Z2

def predict(P):
    # for each row of P: position of the biggest value (np.argmax)
    # same pattern as your softmax: loop, append, np.array
    arr = []
    for row in P:
        arr.append(np.argmax(row))
        
    return np.array(arr)