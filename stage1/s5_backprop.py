import numpy as np
from s2_neuron import relu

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