import numpy as np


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