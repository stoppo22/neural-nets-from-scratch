# neural-nets-from-scratch

A neural network that reads handwritten digits, written from scratch with NumPy only: no PyTorch, no TensorFlow, no automatic differentiation.

**Result: 97.26% accuracy on the 10,000 MNIST test images**, after 10 epochs of training (a few seconds on a laptop CPU).

![Training loss and test accuracy over 10 epochs](stage1/figures/s7_training.png)

## The network

| Step | What it does | Output for 64 images |
| --- | --- | --- |
| Input | 28 × 28 pixels, flattened and scaled to 0-1 | (64, 784) |
| `Linear` | 128 neurons | (64, 128) |
| `ReLU` | sets negative values to zero | (64, 128) |
| `Linear` | 10 neurons, one score per digit | (64, 10) |
| `SoftmaxCrossEntropy` | scores to probabilities, then the loss | one number |

Each piece has a `forward` method, which computes the values, and a `backward` method, which computes the slopes used to correct the weights. Training is mini-batch gradient descent: batch size 64, learning rate 0.1, seed 0.

## How I know it is correct

- **Gradient check.** The slopes from `backward` are compared with slopes measured by brute force, moving one weight at a time. The relative error is about 1e-10.
- **Tests.** 81 tests, many of them on numbers small enough to check by hand.
- **Starting point.** An untrained network has a loss of 2.30, which is what guessing among 10 digits should give (-log 0.1).

## Run it

Tested with Python 3.13 and 3.15. Run these from the root of the repository. The dataset is an 11.5 MB download.

```bash
pip install numpy pytest matplotlib
mkdir -p data
curl -o data/mnist.npz https://storage.googleapis.com/tensorflow/tf-keras-datasets/mnist.npz

pytest
python3 stage1/src/s7_train.py
```

## What is where

| File in `stage1/src` | Content |
| --- | --- |
| `s1_numpy.py` | matrix product and broadcasting, written with loops |
| `s2_neuron.py` | neuron, ReLU, softmax |
| `s3_loss.py` | loss, numerical slope, gradient descent |
| `s5_backprop.py` | the network: `forward` and `backward` of every piece |
| `s6_gradcheck.py` | gradient check |
| `s7_mnist.py`, `s7_train.py` | data preparation, training loop, plot |

[JOURNAL.md](JOURNAL.md) is my log of the work: what I built, what I understood and where I got stuck.

## About this project

I am a first-year Computer Science student at Sapienza University of Rome, and I built this to understand neural networks before using a framework.
