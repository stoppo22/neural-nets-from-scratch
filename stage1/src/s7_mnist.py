import numpy as np

from s2_neuron import predict
from s5_backprop import Network

def prepare(images):
    n = images.shape[0]
    flat = images.reshape(n,784)
    return flat / 255

def accuracy(P,y):
    predictions = predict(P)
    return (predictions == y).mean()

def make_network(rng):
    W1 = rng.normal(size = (784,128)) *0.01
    b1 = np.zeros(128)
    W2 = rng.normal(size = (128,10)) *0.01
    b2 = np.zeros(10)
    
    return Network(W1, b1, W2, b2)