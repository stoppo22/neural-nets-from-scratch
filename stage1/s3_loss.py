import numpy as np


def loss_one(p, y):
    # p: probabilities of ONE image, shape (classes,)
    # y: index of the correct class
    # return the loss, one number
    return -(np.log(p[y]))