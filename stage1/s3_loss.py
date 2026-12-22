import numpy as np


def loss_one(p, y):
    # p: probabilities of ONE image, shape (classes,)
    # y: index of the correct class
    # return the loss, one number
    return -(np.log(p[y]))

def loss(P,y):
    add = 0
    for i in range(P.shape[0]):
        add+= loss_one(P[i,:], y[i])
    
    mean = add / y.shape[0]
    
    return mean    