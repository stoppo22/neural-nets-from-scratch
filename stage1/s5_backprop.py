import numpy as np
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
            