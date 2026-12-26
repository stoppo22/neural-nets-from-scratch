import numpy as np
from s1_numpy import dense
from s2_neuron import relu, softmax
from s3_loss import loss

class Square:
    def forward(self,x):
        self.x = x
        return x**2
    
    def backward(self,d_out):
        
        return d_out * 2 * self.x
    
    

class ReLU:
    def forward(self,Z):
        self.Z = Z
        return relu(Z)
    
    def backward(self, dH):
        door = self.Z>0 
        
        return dH * door

class SoftmaxCrossEntropy:
    def forward(self, Z, y):
        self.P = softmax(Z)
        self.y = y
        
        return loss(self.P, self.y)
    
    def backward(self):
        dZ = self.P.copy()
        for x in range(dZ.shape[0]):
            dZ[x, self.y[x]]-=1
        
        return dZ / dZ.shape[0]
            
class Linear:
    def __init__(self,W,b):
        self.W = W
        self.b = b
    
    def forward(self,X):
        self.X = X
        return dense(self.X,self.W,self.b)
    
    def backward(self, dZ):
        self.dW = self.X.T @ dZ
        self.db = dZ.sum(axis=0)
        
        return dZ @ self.W.T
    

class Network:
    def __init__(self,W1,b1,W2,b2):
        self.linear1 = Linear(W1,b1)
        self.relu = ReLU()
        self.linear2 = Linear(W2,b2)
        self.loss = SoftmaxCrossEntropy()
    
    def forward(self,X,y):
        Z1 = self.linear1.forward(X)
        H = self.relu.forward(Z1)
        Z2 = self.linear2.forward(H)
        
        return self.loss.forward(Z2,y)
        
    
    def backward(self):
        dZ2 = self.loss.backward()
        dH = self.linear2.backward(dZ2)
        dZ1 = self.relu.backward(dH)
        self.linear1.backward(dZ1)
        