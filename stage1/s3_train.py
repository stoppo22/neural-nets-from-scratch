import numpy as np
from s2_neuron import forward, predict
from s3_loss import loss, gradient

# empty, left line, right line, blob
X = np.array([[0, 0], [1, 0], [0, 1], [1, 1]])
y = np.array([0, 1, 1, 0])      # correct answers: 1 = line


def network(w):
    # cut the 12 numbers into weights and biases, then run the network
    W1 = w[0:4].reshape(2, 2)
    b1 = w[4:6]
    W2 = w[6:10].reshape(2, 2)
    b2 = w[10:12]
    return forward(X, W1, b1, W2, b2)


def loss_of_w(w):
    # probabilities from the network, then ONE number: the mean loss
    
    P = network(w)
    return loss(P,y)
    


w = np.random.default_rng(0).normal(size=12)
lr = 0.5
print("before:", loss_of_w(w), predict(network(w)))

for step in range(500):
    # one step of gradient descent on the whole vector w
    g = gradient(loss_of_w,w)
    w = w -(lr * g)
    if (step + 1) % 100 == 0:
        print(step + 1, loss_of_w(w))

print("after:", loss_of_w(w), predict(network(w)))