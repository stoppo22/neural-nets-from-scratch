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

def train_step(net,X,y,lr):
    loss = net.forward(X,y)
    net.backward()
    net.linear1.W = net.linear1.W - (lr * net.linear1.dW)
    net.linear1.b = net.linear1.b - (lr * net.linear1.db)
    net.linear2.W = net.linear2.W - (lr * net.linear2.dW)
    net.linear2.b = net.linear2.b - (lr * net.linear2.db)
    return loss

def train_epoch(net,X,y,lr,batch_size,rng):
    n = X.shape[0]
    order = rng.permutation(n)
    losses = []
    for start in range(0,n,batch_size):
        idx = order[start:batch_size+start] 
        losses.append(train_step(net,X[idx],y[idx],lr))

    return np.mean(losses)