import numpy as np
from s1_numpy import add_bias

class ReLU:
    def forward(self,Z):

        self.door = Z >0
        return Z * self.door
    
    def backward(self,dH):
        return dH * self.door

class Linear:
    def __init__(self,W,b):
        self.W = W
        self.b = b
    
    def forward(self,X):
        self.X = X
        return add_bias((X @ self.W),self.b)
    
    def backward(self,dZ):
        self.dW = self.X.T @ dZ
        self.db = dZ.sum(axis=0)
        return dZ @ self.W.T
        