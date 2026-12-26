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


def slope(f, x, h=1e-5):
    # f: a function that takes one number and returns one number
    # return the approximate derivative of f at x
    return (f(x+h)-f(x-h)) / (2*h)

def descend(f, x, lr, steps):
    # repeat `steps` times: compute the slope at x, then update x
    # return the final x
    for _ in range(steps):
        x = x - (lr * slope(f,x))
    
    return x

def gradient(f,w,h = 1e-5):
    slopes = []
    for i in range(w.shape[0]):
        right = w.copy()
        left = w.copy()
        right[i]+=h
        left[i]-=h
        slopes.append((f(right)-f(left))/(2*h))
    
    return np.array(slopes)