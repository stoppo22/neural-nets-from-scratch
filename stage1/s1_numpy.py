import numpy as np
A = np.array([[1,2],[3,4]])
x = np.array([1,2])

print(A.shape)
print(x.shape)
print(A @ x)
print(A * 2)

def matvec(A,x):
    array = []
    for i in range(A.shape[0]):

        add=0
        for j in range(A.shape[1]):
            add+=A[i][j] * x[j]
        
        array.append(add)
    
    return np.array(array)


def matmul(A,B):
    if A.shape[1] != B.shape[0]:
        raise ValueError("Shape error")
    array = []
    
    for k in range(B.shape[1]):
        array.append(matvec(A, B [:, k]))
        
    
    return np.array(array).T
        
            
    
def add_bias(A, b):
    if A.shape[1] != b.shape[0]:
        raise ValueError("Shape error")
    
    out = np.zeros(A.shape)
    
    for i in range(A.shape[0]):
        for j in range(A.shape[1]):
            out[i,j] = A[i,j] + b[j]
            
    
    return out

def dense(X,W,b):
    return add_bias(matmul(X,W),b)