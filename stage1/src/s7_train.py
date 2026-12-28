import numpy as np
import matplotlib.pyplot as plt
from s7_mnist import prepare, accuracy, make_network, train_epoch

data = np.load("data/mnist.npz")
X_train = prepare(data["x_train"])
y_train = data["y_train"]
X_test = prepare(data["x_test"])
y_test = data["y_test"]

rng = np.random.default_rng(0)
net = make_network(rng)                        # a new network

losses= []
accuracies = []

for epoch in range(10):
    train_loss = train_epoch(net,X_train,y_train,lr= 0.1, batch_size=64,rng = rng)               # one epoch on the TRAINING images, lr 0.1, batches of 64
    net.forward(X_test, y_test)    # the network looks at the test images, no correction
    test_accuracy = accuracy(net.loss.P,y_test)# the probabilities are in net.loss.P
    print(f"epoch {epoch + 1:2d} | loss {train_loss:.3f} | test accuracy {test_accuracy:.2%}")
    losses.append(train_loss)
    accuracies.append(test_accuracy)
    

epochs = range(1, 11)
fig, (left, right) = plt.subplots(1, 2, figsize=(10, 4))   # two plots side by side
left.plot(epochs, losses, marker="o")
left.set_title("Training loss")
left.set_xlabel("epoch")
right.plot(epochs, accuracies, marker="o")
right.set_title("Test accuracy")
right.set_xlabel("epoch")
fig.tight_layout()
fig.savefig("stage1/figures/s7_training.png", dpi=150)